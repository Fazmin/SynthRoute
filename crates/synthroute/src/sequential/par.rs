//! PAR: the Probabilistic Auto-Regressive model (Zhang et al. 2022). Each row of a sequence
//! is predicted from the row before it. Values that stay the same through a sequence are
//! its context, which a Gaussian copula models.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use ndarray::{Array2, ArrayView1};
use serde::{Deserialize, Serialize};
use synthroute_core::{
    Column, ColumnData, ColumnMeta, Dataset, Job, Metadata, Result, SynthError, SynthRng, Table,
    TableMeta,
};
use synthroute_nn::{Adam, AdamOptions, Bound, Gru, Linear, Params, Tape, Var, swish};
use synthroute_stats::special::ln_gamma;

use crate::persist;
use crate::processor::{Encoded, EncodedColumn, EncodedKind, ProcessorOptions, TableProcessor};
use crate::single::config::{CommonOptions, GaussianCopulaConfig};
use crate::single::copula::CopulaModel;
use crate::transforms::FormatOptions;

/// Settings for PAR. Defaults follow the docs where they state one, and the rest are in
/// `docs/clean-room/DECISIONS.md`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ParConfig {
    pub common: CommonOptions,
    /// Columns that stay the same through a sequence.
    pub context_columns: Vec<String>,
    pub epochs: usize,
    /// Draws this many candidates per row and keeps the most likely.
    pub sample_size: usize,
    /// Cuts long sequences into pieces of this length for training.
    pub segment_size: Option<usize>,
    pub hidden_size: usize,
    pub learning_rate: f64,
    /// Sequences per training step.
    pub batch_size: usize,
}

impl Default for ParConfig {
    fn default() -> Self {
        Self {
            common: CommonOptions::default(),
            context_columns: Vec::new(),
            epochs: 128,
            sample_size: 1,
            segment_size: None,
            hidden_size: 64,
            learning_rate: 3e-3,
            batch_size: 32,
        }
    }
}

/// Column names for what the model derives from a sequence index. They can't collide with
/// a real column, since `fit` checks.
const FIRST_INDEX: &str = "__first_index";
const INDEX_GAP: &str = "__index_gap";
/// An integer column with a wider range than this is modeled as continuous, since a count
/// distribution fits it poorly and it trains slowly.
const MAX_COUNT_RANGE: f64 = 1000.0;
/// Keeps a learned spread or count shape away from zero.
const MIN_SPREAD: f32 = 1e-3;
/// Sequences generated together, sharing one random stream.
const SAMPLE_CHUNK: usize = 256;
/// A generated sequence can reach this many times the longest real one.
const MAX_LENGTH_FACTOR: usize = 2;

/// One modeled column's place in the network's input and output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
enum StepSpan {
    /// A number, as a z-score: the output is its mean and spread.
    Continuous {
        name: String,
        input: usize,
        output: usize,
        mean: f64,
        std: f64,
    },
    /// A whole number above a minimum: the output is a Negative Binomial's two parameters.
    Count {
        name: String,
        input: usize,
        output: usize,
        min: f64,
        range: f64,
    },
    /// A category: the output is one logit per category.
    Categorical {
        name: String,
        kind: EncodedKind,
        input: usize,
        output: usize,
        categories: usize,
    },
}

/// How a row's columns map to the network's input and output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct StepLayout {
    spans: Vec<StepSpan>,
    input_width: usize,
    output_width: usize,
}

fn mean_and_std(values: &[f64]) -> (f64, f64) {
    let n = values.len().max(1) as f64;
    let mean = values.iter().sum::<f64>() / n;
    let variance = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    // A column with no spread still needs a usable scale.
    (mean, variance.sqrt().max(1e-9))
}

impl StepLayout {
    fn fit(encoded: &Encoded) -> Self {
        let (mut spans, mut input, mut output) = (Vec::new(), 0, 0);
        for column in &encoded.columns {
            let name = column.name.clone();
            match &column.kind {
                EncodedKind::Discrete { shares, .. } => {
                    let categories = shares.len().max(1);
                    spans.push(StepSpan::Categorical {
                        name,
                        kind: column.kind.clone(),
                        input,
                        output,
                        categories,
                    });
                    input += categories;
                    output += categories;
                }
                EncodedKind::Continuous => {
                    let min = column.values.iter().copied().fold(f64::INFINITY, f64::min);
                    let max = column
                        .values
                        .iter()
                        .copied()
                        .fold(f64::NEG_INFINITY, f64::max);
                    let range = max - min;
                    let whole = column.values.iter().all(|value| value.fract() == 0.0);
                    if whole && range > 0.0 && range <= MAX_COUNT_RANGE {
                        spans.push(StepSpan::Count {
                            name,
                            input,
                            output,
                            min,
                            range,
                        });
                    } else {
                        let (mean, std) = mean_and_std(&column.values);
                        spans.push(StepSpan::Continuous {
                            name,
                            input,
                            output,
                            mean,
                            std,
                        });
                    }
                    input += 1;
                    output += 2;
                }
            }
        }
        Self {
            spans,
            input_width: input,
            output_width: output,
        }
    }

    /// Each span's training target, row by row: a z-score, a count, or a category.
    fn targets(&self, encoded: &Encoded) -> Array2<f32> {
        let mut targets = Array2::<f32>::zeros((encoded.rows, self.spans.len()));
        for (index, (span, column)) in self.spans.iter().zip(&encoded.columns).enumerate() {
            for (row, value) in column.values.iter().enumerate() {
                targets[[row, index]] = match span {
                    StepSpan::Continuous { mean, std, .. } => ((value - mean) / std) as f32,
                    StepSpan::Count { min, .. } => (value - min) as f32,
                    StepSpan::Categorical { .. } => *value as f32,
                };
            }
        }
        targets
    }

    /// Writes one row's values, in target form, as network input.
    fn write_input(&self, targets: ArrayView1<f32>, out: &mut [f32]) {
        for (span, target) in self.spans.iter().zip(targets.iter()) {
            match span {
                StepSpan::Continuous { input, .. } => out[*input] = *target,
                StepSpan::Count { input, range, .. } => {
                    out[*input] = (f64::from(*target) / range) as f32;
                }
                StepSpan::Categorical {
                    input, categories, ..
                } => {
                    let category = (*target as usize).min(categories - 1);
                    out[input + category] = 1.0;
                }
            }
        }
    }

    /// Draws one row from the network's output for it.
    fn draw_row(&self, output: ArrayView1<f32>, rng: &mut SynthRng) -> (Vec<f32>, f64) {
        let mut values = Vec::with_capacity(self.spans.len());
        let mut likelihood = 0.0;
        for span in &self.spans {
            match span {
                StepSpan::Continuous { output: at, .. } => {
                    let mean = f64::from(output[*at]);
                    let spread = spread_of(output[at + 1]);
                    let noise = rng.normal();
                    values.push((mean + spread * noise) as f32);
                    likelihood += -0.5 * noise * noise - spread.ln();
                }
                StepSpan::Count { output: at, .. } => {
                    let shape = spread_of(output[*at]);
                    let chance = sigmoid(f64::from(output[at + 1])).clamp(1e-6, 1.0 - 1e-6);
                    let rate = rng.gamma(shape) * chance / (1.0 - chance);
                    let count = rng.poisson(rate) as f64;
                    values.push(count as f32);
                    likelihood += ln_gamma(count + shape) - ln_gamma(shape) - ln_gamma(count + 1.0)
                        + shape * (1.0 - chance).ln()
                        + count * chance.ln();
                }
                StepSpan::Categorical {
                    output: at,
                    categories,
                    ..
                } => {
                    let logits = (0..*categories).map(|index| f64::from(output[at + index]));
                    let top = logits.clone().fold(f64::NEG_INFINITY, f64::max);
                    let total: f64 = logits.clone().map(|logit| (logit - top).exp()).sum();
                    let mut remaining = rng.uniform() * total;
                    let mut chosen = categories - 1;
                    for (index, logit) in logits.clone().enumerate() {
                        remaining -= (logit - top).exp();
                        if remaining < 0.0 {
                            chosen = index;
                            break;
                        }
                    }
                    values.push(chosen as f32);
                    likelihood += f64::from(output[at + chosen]) - top - total.ln();
                }
            }
        }
        (values, likelihood)
    }

    /// Generated values back to encoded columns.
    fn decode(&self, rows: &[Vec<f32>]) -> Encoded {
        let columns = self
            .spans
            .iter()
            .enumerate()
            .map(|(index, span)| {
                let values = rows.iter().map(|row| f64::from(row[index]));
                match span {
                    StepSpan::Continuous {
                        name, mean, std, ..
                    } => EncodedColumn {
                        name: name.clone(),
                        kind: EncodedKind::Continuous,
                        values: values.map(|z| mean + std * z).collect(),
                    },
                    StepSpan::Count { name, min, .. } => EncodedColumn {
                        name: name.clone(),
                        kind: EncodedKind::Continuous,
                        values: values.map(|count| min + count).collect(),
                    },
                    StepSpan::Categorical { name, kind, .. } => EncodedColumn {
                        name: name.clone(),
                        kind: kind.clone(),
                        values: values.collect(),
                    },
                }
            })
            .collect();
        Encoded {
            columns,
            rows: rows.len(),
        }
    }
}

fn sigmoid(value: f64) -> f64 {
    1.0 / (1.0 + (-value).exp())
}

/// A positive quantity from a raw output, matching the training loss's softplus.
fn spread_of(raw: f32) -> f64 {
    let raw = f64::from(raw);
    let soft = if raw > 40.0 { raw } else { raw.exp().ln_1p() };
    soft + f64::from(MIN_SPREAD)
}

/// A row's negative log likelihood under the network's output, per row of the batch.
/// Constants that don't affect training are left out.
fn row_loss(tape: &mut Tape<f32>, layout: &StepLayout, output: Var, targets: &Array2<f32>) -> Var {
    let rows = targets.nrows();
    let target_column = |index: usize| -> Array2<f32> {
        Array2::from_shape_fn((rows, 1), |(row, _)| targets[[row, index]])
    };
    let floor = tape.constant(Array2::from_elem((1, 1), MIN_SPREAD));
    let mut parts = Vec::with_capacity(layout.spans.len());
    for (index, span) in layout.spans.iter().enumerate() {
        let part = match span {
            StepSpan::Continuous { output: at, .. } => {
                let mean = tape.narrow(output, *at, 1);
                let raw = tape.narrow(output, at + 1, 1);
                let soft = tape.softplus(raw);
                let spread = tape.add(soft, floor);
                let target = tape.constant(target_column(index));
                let gap = tape.sub(target, mean);
                let scaled = tape.div(gap, spread);
                let squared = tape.square(scaled);
                let half = tape.scale(squared, 0.5);
                let log_spread = tape.ln(spread);
                tape.add(half, log_spread)
            }
            StepSpan::Count { output: at, .. } => {
                let raw = tape.narrow(output, *at, 1);
                let soft = tape.softplus(raw);
                let shape = tape.add(soft, floor);
                let logit = tape.narrow(output, at + 1, 1);
                // ln p = −softplus(−l) and ln(1 − p) = −softplus(l).
                let flipped = tape.scale(logit, -1.0);
                let log_chance = tape.softplus(flipped);
                let log_miss = tape.softplus(logit);
                let count = tape.constant(target_column(index));
                let sum = tape.add(count, shape);
                let top = tape.ln_gamma(sum);
                let bottom = tape.ln_gamma(shape);
                let gamma_part = tape.sub(bottom, top);
                let miss_part = tape.mul(shape, log_miss);
                let chance_part = tape.mul(count, log_chance);
                let both = tape.add(miss_part, chance_part);
                tape.add(gamma_part, both)
            }
            StepSpan::Categorical {
                output: at,
                categories,
                ..
            } => {
                let logits = tape.narrow(output, *at, *categories);
                let logs = tape.log_softmax(logits);
                let wanted = tape.constant(Array2::from_shape_fn(
                    (rows, *categories),
                    |(row, category)| {
                        f32::from(u8::from(targets[[row, index]] as usize == category))
                    },
                ));
                let matched = tape.mul(logs, wanted);
                let total = tape.sum_columns(matched);
                tape.scale(total, -1.0)
            }
        };
        parts.push(part);
    }
    let mut total = tape.constant(Array2::zeros((rows, 1)));
    for part in parts {
        total = tape.add(total, part);
    }
    total
}

/// The network: a dense layer with Swish, a GRU, then a dense layer to the outputs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Network {
    input: Linear,
    gru: Gru,
    output: Linear,
    hidden: usize,
}

impl Network {
    fn step(&self, tape: &mut Tape<f32>, bound: &Bound, x: Var, h: Var) -> (Var, Var) {
        let dense = self.input.forward(tape, bound, x);
        let active = swish(tape, dense);
        let next = self.gru.forward(tape, bound, active, h);
        (self.output.forward(tape, bound, next), next)
    }
}

/// One numeric form of a context column, as network input.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
enum ContextInput {
    Number { mean: f64, std: f64 },
    Category { categories: usize },
}

/// Turns encoded context columns into network input.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct ContextLayout {
    inputs: Vec<ContextInput>,
    width: usize,
}

impl ContextLayout {
    fn fit(encoded: &Encoded) -> Self {
        let mut width = 0;
        let inputs = encoded
            .columns
            .iter()
            .map(|column| match &column.kind {
                EncodedKind::Continuous => {
                    let (mean, std) = mean_and_std(&column.values);
                    width += 1;
                    ContextInput::Number { mean, std }
                }
                EncodedKind::Discrete { shares, .. } => {
                    let categories = shares.len().max(1);
                    width += categories;
                    ContextInput::Category { categories }
                }
            })
            .collect();
        Self { inputs, width }
    }

    fn encode(&self, encoded: &Encoded, rows: usize) -> Array2<f32> {
        let mut out = Array2::<f32>::zeros((rows, self.width));
        let mut at = 0;
        for (input, column) in self.inputs.iter().zip(&encoded.columns) {
            match input {
                ContextInput::Number { mean, std } => {
                    for (row, value) in column.values.iter().enumerate() {
                        out[[row, at]] = ((value - mean) / std) as f32;
                    }
                    at += 1;
                }
                ContextInput::Category { categories } => {
                    for (row, value) in column.values.iter().enumerate() {
                        out[[row, at + (*value as usize).min(categories - 1)]] = 1.0;
                    }
                    at += categories;
                }
            }
        }
        out
    }
}

/// A run of rows trained together.
#[derive(Debug, Clone, Copy)]
struct Segment {
    /// The first row of this segment in the step table.
    start: usize,
    len: usize,
    /// Whether this segment starts its sequence.
    begins: bool,
    /// Whether the sequence ends after this segment.
    ends: bool,
    /// Which sequence it belongs to.
    sequence: usize,
}

/// The parts of a table that the model treats differently.
struct Split {
    /// One row per sequence: its key, context and first index.
    context: Table,
    context_meta: TableMeta,
    /// Every row, sequence by sequence, in order.
    steps: Table,
    steps_meta: TableMeta,
    lengths: Vec<usize>,
    smallest_gap: f64,
}

fn split_table(table: &Table, meta: &TableMeta, context_columns: &[String]) -> Result<Split> {
    let key = meta.sequence_key.as_deref().ok_or_else(|| {
        SynthError::Metadata(
            "a sequential model needs a sequence key. Set one on the table's metadata.".to_string(),
        )
    })?;
    for name in context_columns {
        if !meta.columns.contains_key(name) {
            return Err(SynthError::UnknownColumn(name.clone()));
        }
        if name == key || meta.sequence_index.as_deref() == Some(name) {
            return Err(SynthError::Config(format!(
                "'{name}' is the sequence key or index, so it can't be a context column"
            )));
        }
    }
    if meta.columns.contains_key(FIRST_INDEX) || meta.columns.contains_key(INDEX_GAP) {
        return Err(SynthError::Config(format!(
            "the names {FIRST_INDEX} and {INDEX_GAP} are reserved"
        )));
    }

    let labels = table.column(key)?.data.as_labels();
    let mut groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (row, label) in labels.iter().enumerate() {
        let label = label.as_ref().ok_or_else(|| {
            SynthError::Data(format!(
                "row {} has no value in the sequence key '{key}'",
                row + 1
            ))
        })?;
        groups.entry(label.clone()).or_default().push(row);
    }

    let index_values = match &meta.sequence_index {
        Some(name) => {
            let numbers = table.column(name)?.data.as_numbers().ok_or_else(|| {
                SynthError::Data(format!(
                    "the sequence index '{name}' must be numbers or dates"
                ))
            })?;
            let mut present = Vec::with_capacity(numbers.len());
            for (row, value) in numbers.iter().enumerate() {
                present.push(value.ok_or_else(|| {
                    SynthError::Data(format!(
                        "row {} has no value in the sequence index '{name}'",
                        row + 1
                    ))
                })?);
            }
            Some(present)
        }
        None => None,
    };
    if let Some(values) = &index_values {
        for rows in groups.values_mut() {
            rows.sort_by(|a, b| values[*a].total_cmp(&values[*b]));
        }
    }

    for name in context_columns {
        let values = table.column(name)?.data.as_labels();
        for (sequence, rows) in &groups {
            if rows.iter().any(|row| values[*row] != values[rows[0]]) {
                return Err(SynthError::Data(format!(
                    "the context column '{name}' changes within sequence '{sequence}'. Context columns must stay the same through a sequence."
                )));
            }
        }
    }

    let firsts: Vec<usize> = groups.values().map(|rows| rows[0]).collect();
    let lengths: Vec<usize> = groups.values().map(Vec::len).collect();
    let order: Vec<usize> = groups.values().flatten().copied().collect();

    let mut context_columns_out = vec![Column::new(key, table.column(key)?.data.take(&firsts))];
    let mut context_meta = TableMeta {
        primary_key: Some(key.to_string()),
        ..TableMeta::default()
    };
    context_meta
        .columns
        .insert(key.to_string(), meta.columns[key].clone());
    for name in context_columns {
        context_columns_out.push(Column::new(name, table.column(name)?.data.take(&firsts)));
        context_meta
            .columns
            .insert(name.clone(), meta.columns[name].clone());
    }

    let is_step = |name: &str| {
        name != key
            && meta.sequence_index.as_deref() != Some(name)
            && !context_columns.iter().any(|column| column == name)
    };
    let mut step_columns = Vec::new();
    let mut steps_meta = TableMeta {
        primary_key: meta.primary_key.clone().filter(|name| is_step(name)),
        alternate_keys: meta
            .alternate_keys
            .iter()
            .filter(|name| is_step(name))
            .cloned()
            .collect(),
        ..TableMeta::default()
    };
    for (name, column_meta) in &meta.columns {
        if is_step(name) {
            step_columns.push(Column::new(name, table.column(name)?.data.take(&order)));
            steps_meta.columns.insert(name.clone(), column_meta.clone());
        }
    }
    steps_meta.column_relationships = meta
        .column_relationships
        .iter()
        .filter(|relationship| relationship.column_names.iter().all(|name| is_step(name)))
        .cloned()
        .collect();

    let mut smallest_gap = f64::INFINITY;
    if let (Some(name), Some(values)) = (&meta.sequence_index, &index_values) {
        context_columns_out.push(Column::new(
            FIRST_INDEX,
            table.column(name)?.data.take(&firsts),
        ));
        context_meta
            .columns
            .insert(FIRST_INDEX.to_string(), meta.columns[name].clone());
        let mut gaps = Vec::with_capacity(order.len());
        for rows in groups.values() {
            for (position, row) in rows.iter().enumerate() {
                let gap = if position == 0 {
                    0.0
                } else {
                    values[*row] - values[rows[position - 1]]
                };
                if gap > 0.0 {
                    smallest_gap = smallest_gap.min(gap);
                }
                gaps.push(Some(gap));
            }
        }
        step_columns.push(Column::num(INDEX_GAP, gaps));
        steps_meta
            .columns
            .insert(INDEX_GAP.to_string(), ColumnMeta::numerical());
    }

    Ok(Split {
        context: Table::new(context_columns_out)?,
        context_meta,
        steps: if step_columns.is_empty() {
            Table::default()
        } else {
            Table::new(step_columns)?
        },
        steps_meta,
        lengths,
        smallest_gap: if smallest_gap.is_finite() {
            smallest_gap
        } else {
            1.0
        },
    })
}

/// What fitting produced.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct FittedPar {
    context_processor: TableProcessor,
    context_model: Option<CopulaModel>,
    context_layout: ContextLayout,
    step_processor: TableProcessor,
    layout: StepLayout,
    network: Network,
    params: Params<f32>,
    /// The shortest gap between rows of a sequence, so generated indexes always rise.
    smallest_gap: f64,
    sequences: usize,
    longest: usize,
    rows: usize,
    data_fingerprint: String,
    losses: Vec<f64>,
}

/// A sequential synthesizer.
#[derive(Debug, Clone)]
pub struct SequentialSynthesizer {
    table_name: String,
    meta: TableMeta,
    config: ParConfig,
    seed: u64,
    fitted: Option<FittedPar>,
}

#[derive(Serialize, Deserialize)]
struct SavedSequential {
    table_name: String,
    /// JSON, because metadata has free-form properties that postcard can't hold.
    meta_json: String,
    config: ParConfig,
    seed: u64,
    fitted: Option<FittedPar>,
}

fn check_config(config: &ParConfig) -> Result<()> {
    let bad = |message: &str| Err(SynthError::Config(message.to_string()));
    if config.epochs == 0 {
        return bad("epochs must be at least 1");
    }
    if config.sample_size == 0 {
        return bad("the sample size must be at least 1");
    }
    if config.segment_size == Some(0) {
        return bad("the segment size must be at least 1");
    }
    if config.hidden_size == 0 {
        return bad("the hidden size must be at least 1");
    }
    if config.batch_size == 0 {
        return bad("the batch size must be at least 1");
    }
    if !(config.learning_rate.is_finite() && config.learning_rate > 0.0) {
        return bad("the learning rate must be above 0");
    }
    Ok(())
}

fn processor_options(common: &CommonOptions) -> ProcessorOptions {
    ProcessorOptions {
        format: FormatOptions {
            enforce_min_max: common.enforce_min_max_values,
            enforce_rounding: common.enforce_rounding,
        },
        locales: common.locales.clone(),
        pseudo_anonymized: common.pseudo_anonymized_columns.clone(),
        external: BTreeSet::new(),
    }
}

impl SequentialSynthesizer {
    /// Creates a synthesizer for the only table in `metadata`, which needs a sequence key.
    pub fn new(metadata: &Metadata, config: ParConfig) -> Result<Self> {
        metadata.validate()?;
        check_config(&config)?;
        let (name, meta) = metadata.only_table()?;
        if meta.sequence_key.is_none() {
            return Err(SynthError::Metadata(format!(
                "table '{name}' needs a sequence key for a sequential model"
            )));
        }
        Ok(Self {
            table_name: name.to_string(),
            meta: meta.clone(),
            config,
            seed: 0,
            fitted: None,
        })
    }

    /// Sets the seed used for fitting.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// The seed used for fitting.
    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn parameters(&self) -> ParConfig {
        self.config.clone()
    }

    pub fn metadata(&self) -> Metadata {
        Metadata::single(self.table_name.clone(), self.meta.clone())
    }

    pub fn table_name(&self) -> &str {
        &self.table_name
    }

    pub fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }

    /// The average loss per row at each epoch.
    pub fn loss_history(&self) -> &[f64] {
        self.fitted
            .as_ref()
            .map_or(&[], |fitted| fitted.losses.as_slice())
    }

    pub fn trained_rows(&self) -> Option<usize> {
        self.fitted.as_ref().map(|fitted| fitted.rows)
    }

    pub fn trained_sequences(&self) -> Option<usize> {
        self.fitted.as_ref().map(|fitted| fitted.sequences)
    }

    pub fn data_fingerprint(&self) -> Option<&str> {
        self.fitted
            .as_ref()
            .map(|fitted| fitted.data_fingerprint.as_str())
    }

    /// Trains on real data. Fitting again discards the previous model.
    pub fn fit(&mut self, data: &Table, job: &Job) -> Result<()> {
        self.fitted = None;
        job.check()?;
        job.stage("Checking the data");
        if data.nrows() == 0 {
            return Err(SynthError::Data(
                "the table has no rows to learn from".to_string(),
            ));
        }
        let mut dataset = Dataset::new();
        dataset.insert(self.table_name.clone(), data.clone());
        self.metadata().validate_data(&dataset)?;
        let table = data.conform(&self.meta)?;
        let split = split_table(&table, &self.meta, &self.config.context_columns)?;

        job.stage("Learning each sequence's context");
        let options = processor_options(&self.config.common);
        let context_processor =
            TableProcessor::fit(&split.context, &split.context_meta, &options, self.seed)?;
        let context_encoded = context_processor.encode(&split.context, self.seed)?;
        let context_model = if context_encoded.columns.is_empty() {
            None
        } else {
            Some(CopulaModel::fit(
                &context_encoded,
                &GaussianCopulaConfig {
                    common: self.config.common.clone(),
                    ..GaussianCopulaConfig::default()
                },
                self.seed,
                job,
            )?)
        };
        let context_layout = ContextLayout::fit(&context_encoded);
        let contexts = context_layout.encode(&context_encoded, split.lengths.len());

        job.stage("Encoding columns");
        let step_processor =
            TableProcessor::fit(&split.steps, &split.steps_meta, &options, self.seed)?;
        let encoded = step_processor.encode(&split.steps, self.seed)?;
        let layout = StepLayout::fit(&encoded);
        let targets = layout.targets(&encoded);

        let mut init = SynthRng::keyed(self.seed, "par-init");
        let mut params = Params::<f32>::new();
        let hidden = self.config.hidden_size;
        let width = layout.input_width + 1 + context_layout.width;
        let network = Network {
            input: Linear::new(&mut params, width, hidden, &mut init),
            gru: Gru::new(&mut params, hidden, hidden, &mut init),
            output: Linear::new(&mut params, hidden, layout.output_width + 1, &mut init),
            hidden,
        };
        let mut optimizer = Adam::new(
            &params,
            AdamOptions {
                learning_rate: self.config.learning_rate,
                ..AdamOptions::default()
            },
        );

        let segments = segments(&split.lengths, self.config.segment_size);
        let rows_seen = encoded.rows.max(1) as f64;
        let mut order: Vec<usize> = (0..segments.len()).collect();
        let mut losses = Vec::with_capacity(self.config.epochs);
        job.stage("Training the network");
        for epoch in 0..self.config.epochs {
            SynthRng::keyed_path(self.seed, "par-shuffle", &[epoch as u64]).shuffle(&mut order);
            let mut total = 0.0;
            for chunk in order.chunks(self.config.batch_size) {
                job.check()?;
                let batch: Vec<Segment> = chunk.iter().map(|index| segments[*index]).collect();
                let mut tape = Tape::new();
                let bound = params.bind(&mut tape);
                let loss = batch_loss(
                    &mut tape, &bound, &network, &layout, &targets, &contexts, &batch,
                );
                let value = f64::from(tape.scalar(loss));
                if !value.is_finite() {
                    return Err(SynthError::Numeric(format!(
                        "training stopped at epoch {} because the loss stopped being a number. Try a lower learning rate.",
                        epoch + 1
                    )));
                }
                let batch_rows: usize = batch.iter().map(|segment| segment.len).sum();
                total += value * batch_rows as f64;
                let grads = tape.backward(loss);
                optimizer.step(&mut params, &bound, &grads);
            }
            let average = total / rows_seen;
            losses.push(average);
            job.metric("loss", epoch as u64, average);
            job.progress_of(epoch + 1, self.config.epochs);
        }

        self.fitted = Some(FittedPar {
            context_processor,
            context_model,
            context_layout,
            step_processor,
            layout,
            network,
            params,
            smallest_gap: split.smallest_gap,
            sequences: split.lengths.len(),
            longest: split.lengths.iter().copied().max().unwrap_or(1),
            rows: encoded.rows,
            data_fingerprint: table.fingerprint(),
            losses,
        });
        Ok(())
    }

    fn fitted(&self) -> Result<&FittedPar> {
        self.fitted.as_ref().ok_or(SynthError::NotFitted)
    }

    /// Generates sequences: as many as the real data had, unless told otherwise.
    pub fn sample(&self, sequences: Option<usize>, seed: u64, job: &Job) -> Result<Table> {
        self.sample_with_length(sequences, None, seed, job)
    }

    /// Like [`SequentialSynthesizer::sample`], and `length` fixes every sequence's length.
    pub fn sample_with_length(
        &self,
        sequences: Option<usize>,
        length: Option<usize>,
        seed: u64,
        job: &Job,
    ) -> Result<Table> {
        let fitted = self.fitted()?;
        if length == Some(0) {
            return Err(SynthError::Config(
                "a sequence needs at least 1 row".to_string(),
            ));
        }
        let count = sequences.unwrap_or(fitted.sequences);
        let context = self.draw_contexts(fitted, count, seed, job)?;
        self.generate(fitted, &context, length, seed, job)
    }

    /// The columns of `context_columns`, for a caller building a context table.
    pub fn context_columns(&self) -> &[String] {
        &self.config.context_columns
    }

    /// Generates one sequence for each row of `context`, which sets the named context
    /// columns. `length` fixes every sequence's length, or the model decides.
    pub fn sample_from_context(
        &self,
        context: &Table,
        length: Option<usize>,
        seed: u64,
        job: &Job,
    ) -> Result<Table> {
        let fitted = self.fitted()?;
        if length == Some(0) {
            return Err(SynthError::Config(
                "a sequence needs at least 1 row".to_string(),
            ));
        }
        let mut drawn = self.draw_contexts(fitted, context.nrows(), seed, job)?;
        for column in context.columns() {
            if !self.config.context_columns.contains(&column.name)
                && self.meta.sequence_key.as_deref() != Some(&column.name)
            {
                return Err(SynthError::Config(format!(
                    "'{}' isn't a context column of this model",
                    column.name
                )));
            }
            let meta = self
                .meta
                .columns
                .get(&column.name)
                .ok_or_else(|| SynthError::UnknownColumn(column.name.clone()))?;
            let one = Table::new(vec![column.clone()])?;
            let mut single = TableMeta::default();
            single.columns.insert(column.name.clone(), meta.clone());
            drawn.set_column(one.conform(&single)?.column(&column.name)?.clone())?;
        }
        self.generate(fitted, &drawn, length, seed, job)
    }

    /// Draws context rows from the copula, with new keys.
    fn draw_contexts(
        &self,
        fitted: &FittedPar,
        count: usize,
        seed: u64,
        job: &Job,
    ) -> Result<Table> {
        let seed = SynthRng::keyed(seed, "par-context").next_u64();
        let modeled = match &fitted.context_model {
            Some(model) => {
                fitted
                    .context_processor
                    .decode(&model.sample(count, &[], seed, job)?)?
            }
            None => Table::default(),
        };
        fitted.context_processor.finish(&modeled, count, seed)
    }

    fn generate(
        &self,
        fitted: &FittedPar,
        context: &Table,
        length: Option<usize>,
        seed: u64,
        job: &Job,
    ) -> Result<Table> {
        let count = context.nrows();
        let encoded = fitted.context_processor.encode(context, seed)?;
        let inputs = fitted.context_layout.encode(&encoded, count);
        let mut lengths = Vec::with_capacity(count);
        let mut all_rows: Vec<Vec<f32>> = Vec::new();
        for (chunk, start) in (0..count).step_by(SAMPLE_CHUNK).enumerate() {
            job.check()?;
            let size = SAMPLE_CHUNK.min(count - start);
            let drawn = self.draw_chunk(fitted, &inputs, start, size, length, seed, chunk as u64);
            for sequence in drawn {
                lengths.push(sequence.len());
                all_rows.extend(sequence);
            }
            job.progress_of(start + size, count);
        }
        self.assemble(fitted, context, &lengths, &all_rows, seed)
    }

    /// Generates a chunk of sequences together, one step at a time.
    #[allow(clippy::too_many_arguments)]
    fn draw_chunk(
        &self,
        fitted: &FittedPar,
        inputs: &Array2<f32>,
        start: usize,
        size: usize,
        length: Option<usize>,
        seed: u64,
        chunk: u64,
    ) -> Vec<Vec<Vec<f32>>> {
        let layout = &fitted.layout;
        let mut rng = SynthRng::keyed_path(seed, "par-sample", &[chunk]);
        let limit = length.unwrap_or(fitted.longest * MAX_LENGTH_FACTOR);
        let width = layout.input_width + 1 + fitted.context_layout.width;
        let stop_at = layout.output_width;
        let mut sequences: Vec<Vec<Vec<f32>>> = vec![Vec::new(); size];
        let mut active = vec![true; size];
        let mut previous = Array2::<f32>::zeros((size, width));
        for row in 0..size {
            previous[[row, layout.input_width]] = 1.0;
            for column in 0..fitted.context_layout.width {
                previous[[row, layout.input_width + 1 + column]] = inputs[[start + row, column]];
            }
        }
        let mut h = Array2::<f32>::zeros((size, fitted.network.hidden));
        for step in 0..limit {
            let mut tape = Tape::new();
            let bound = fitted.params.bind_frozen(&mut tape);
            let x = tape.constant(previous.clone());
            let state = tape.constant(h);
            let (output, next) = fitted.network.step(&mut tape, &bound, x, state);
            h = tape.value(next).clone();
            let outputs = tape.value(output);
            for row in 0..size {
                previous[[row, layout.input_width]] = 0.0;
                if !active[row] {
                    continue;
                }
                let values = outputs.row(row);
                // Every sequence has at least one row.
                let stop = match length {
                    Some(_) => false,
                    // Drawn, not thresholded at 0.5, which can't give varied lengths (D-053).
                    None => step > 0 && rng.uniform() < sigmoid(f64::from(values[stop_at])),
                };
                if stop {
                    active[row] = false;
                    continue;
                }
                let (mut best, mut best_likelihood) = layout.draw_row(values, &mut rng);
                for _ in 1..self.config.sample_size {
                    let (candidate, likelihood) = layout.draw_row(values, &mut rng);
                    if likelihood > best_likelihood {
                        best = candidate;
                        best_likelihood = likelihood;
                    }
                }
                let mut encoded_row = vec![0.0f32; layout.input_width];
                layout.write_input(ArrayView1::from(&best), &mut encoded_row);
                for (column, value) in encoded_row.iter().enumerate() {
                    previous[[row, column]] = *value;
                }
                sequences[row].push(best);
            }
            if !active.iter().any(|running| *running) {
                break;
            }
        }
        sequences
    }

    /// Puts generated rows back in the shape of the real table.
    fn assemble(
        &self,
        fitted: &FittedPar,
        context: &Table,
        lengths: &[usize],
        rows: &[Vec<f32>],
        seed: u64,
    ) -> Result<Table> {
        let decoded = fitted.layout.decode(rows);
        let modeled = fitted.step_processor.decode(&decoded)?;
        let steps = fitted.step_processor.finish(&modeled, rows.len(), seed)?;
        let repeated: Vec<usize> = lengths
            .iter()
            .enumerate()
            .flat_map(|(sequence, length)| std::iter::repeat_n(sequence, *length))
            .collect();
        let mut columns = Vec::with_capacity(self.meta.columns.len());
        for name in self.meta.columns.keys() {
            if self.meta.sequence_index.as_deref() == Some(name) {
                columns.push(rebuild_index(
                    name,
                    context,
                    &steps,
                    lengths,
                    fitted.smallest_gap,
                )?);
            } else if let Some(column) = context.get(name) {
                columns.push(Column::new(name, column.data.take(&repeated)));
            } else {
                columns.push(steps.column(name)?.clone());
            }
        }
        Table::new(columns)
    }

    /// Saves to a file. Loading can't run code.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let saved = SavedSequential {
            table_name: self.table_name.clone(),
            meta_json: serde_json::to_string(&self.meta)?,
            config: self.config.clone(),
            seed: self.seed,
            fitted: self.fitted.clone(),
        };
        persist::write(path.as_ref(), persist::Kind::Sequential, &saved)
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let saved: SavedSequential = persist::read(path.as_ref(), persist::Kind::Sequential)?;
        Ok(Self {
            table_name: saved.table_name,
            meta: serde_json::from_str(&saved.meta_json)?,
            config: saved.config,
            seed: saved.seed,
            fitted: saved.fitted,
        })
    }
}

/// Cuts sequences into segments for training. With no size, each is one segment.
fn segments(lengths: &[usize], size: Option<usize>) -> Vec<Segment> {
    let mut out = Vec::with_capacity(lengths.len());
    let mut start = 0;
    for (sequence, length) in lengths.iter().enumerate() {
        let piece = size.unwrap_or(*length).max(1);
        let mut offset = 0;
        while offset < *length {
            let len = piece.min(length - offset);
            out.push(Segment {
                start: start + offset,
                len,
                begins: offset == 0,
                ends: offset + len == *length,
                sequence,
            });
            offset += len;
        }
        start += length;
    }
    out
}

/// The loss on a batch of segments, per row: each row's likelihood given the row before
/// it, with the true row as input, and whether the sequence stops there.
fn batch_loss(
    tape: &mut Tape<f32>,
    bound: &Bound,
    network: &Network,
    layout: &StepLayout,
    targets: &Array2<f32>,
    contexts: &Array2<f32>,
    batch: &[Segment],
) -> Var {
    let rows = batch.len();
    let steps = batch
        .iter()
        .map(|segment| segment.len + usize::from(segment.ends))
        .max()
        .unwrap_or(0);
    let context_width = contexts.ncols();
    let width = layout.input_width + 1 + context_width;
    let span_count = layout.spans.len();
    let stop_at = layout.output_width;
    let mut h = tape.constant(Array2::zeros((rows, network.hidden)));
    let mut total = None;
    let mut count = 0usize;
    let mut encoded_row = vec![0.0f32; layout.input_width];
    for step in 0..steps {
        let mut input = Array2::<f32>::zeros((rows, width));
        let mut wanted = Array2::<f32>::zeros((rows, span_count));
        let mut row_mask = Array2::<f32>::zeros((rows, 1));
        let mut stop_mask = Array2::<f32>::zeros((rows, 1));
        let mut stop_target = Array2::<f32>::zeros((rows, 1));
        for (row, segment) in batch.iter().enumerate() {
            for column in 0..context_width {
                input[[row, layout.input_width + 1 + column]] =
                    contexts[[segment.sequence, column]];
            }
            // The row before this step's, which a segment past the start also knows.
            if step == 0 && segment.begins {
                input[[row, layout.input_width]] = 1.0;
            } else if step <= segment.len {
                encoded_row.iter_mut().for_each(|value| *value = 0.0);
                let before = segment.start + step - 1;
                layout.write_input(targets.row(before), &mut encoded_row);
                for (column, value) in encoded_row.iter().enumerate() {
                    input[[row, column]] = *value;
                }
            }
            if step < segment.len {
                row_mask[[row, 0]] = 1.0;
                stop_mask[[row, 0]] = 1.0;
                count += 1;
                for span in 0..span_count {
                    wanted[[row, span]] = targets[[segment.start + step, span]];
                }
            } else if step == segment.len && segment.ends {
                stop_mask[[row, 0]] = 1.0;
                stop_target[[row, 0]] = 1.0;
            }
        }
        let x = tape.constant(input);
        let (output, next) = network.step(tape, bound, x, h);
        h = next;
        let per_row = row_loss(tape, layout, output, &wanted);
        let mask = tape.constant(row_mask);
        let masked = tape.mul(per_row, mask);
        let row_part = tape.sum(masked);
        // Cross-entropy from a logit: softplus(l) − y l.
        let logit = tape.narrow(output, stop_at, 1);
        let soft = tape.softplus(logit);
        let target = tape.constant(stop_target);
        let scaled = tape.mul(target, logit);
        let cross = tape.sub(soft, scaled);
        let stop_mask = tape.constant(stop_mask);
        let stop_masked = tape.mul(cross, stop_mask);
        let stop_part = tape.sum(stop_masked);
        let both = tape.add(row_part, stop_part);
        total = Some(match total {
            Some(existing) => tape.add(existing, both),
            None => both,
        });
    }
    let total = total.unwrap_or_else(|| tape.constant(Array2::zeros((1, 1))));
    tape.scale(total, 1.0 / count.max(1) as f32)
}

/// Rebuilds a sequence index from each sequence's first value and its gaps. Gaps stay above
/// the smallest real one, so the index always rises.
fn rebuild_index(
    name: &str,
    context: &Table,
    steps: &Table,
    lengths: &[usize],
    smallest_gap: f64,
) -> Result<Column> {
    let first = &context.column(FIRST_INDEX)?.data;
    let starts = first.as_numbers().ok_or_else(|| {
        SynthError::Data(format!(
            "the sequence index '{name}' must be numbers or dates"
        ))
    })?;
    let gaps = steps
        .column(INDEX_GAP)?
        .data
        .as_numbers()
        .ok_or_else(|| SynthError::Data("index gaps must be numbers".to_string()))?;
    let mut values = Vec::with_capacity(gaps.len());
    let mut at = 0;
    for (sequence, length) in lengths.iter().enumerate() {
        let mut current = starts[sequence].unwrap_or(0.0);
        for position in 0..*length {
            if position > 0 {
                current += gaps[at].unwrap_or(smallest_gap).max(smallest_gap);
            }
            values.push(current);
            at += 1;
        }
    }
    Ok(match first {
        ColumnData::Time(_) => Column::new(
            name,
            ColumnData::Time(
                values
                    .into_iter()
                    .map(|seconds| Some((seconds * 1e6).round() as i64))
                    .collect(),
            ),
        ),
        _ => Column::num(name, values.into_iter().map(Some).collect()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    use synthroute_nn::check::gradient_error_with;

    fn numeric(name: &str, values: Vec<f64>) -> EncodedColumn {
        EncodedColumn {
            name: name.to_string(),
            kind: EncodedKind::Continuous,
            values,
        }
    }

    fn sample_encoded() -> Encoded {
        Encoded {
            columns: vec![
                numeric("x", vec![1.5, 2.5, 3.5, 4.5]),
                numeric("count", vec![2.0, 5.0, 3.0, 7.0]),
                EncodedColumn {
                    name: "c".to_string(),
                    kind: EncodedKind::Discrete {
                        shares: vec![0.5, 0.25, 0.25],
                        ordered: false,
                    },
                    values: vec![0.0, 1.0, 2.0, 0.0],
                },
            ],
            rows: 4,
        }
    }

    #[test]
    fn columns_get_the_right_kind_of_output() {
        let layout = StepLayout::fit(&sample_encoded());
        assert!(matches!(layout.spans[0], StepSpan::Continuous { .. }));
        assert!(matches!(layout.spans[1], StepSpan::Count { .. }));
        assert!(matches!(layout.spans[2], StepSpan::Categorical { .. }));
        assert_eq!(layout.input_width, 1 + 1 + 3);
        assert_eq!(layout.output_width, 2 + 2 + 3);
        // A constant number and a very wide whole number aren't counts.
        let other = Encoded {
            columns: vec![
                numeric("flat", vec![3.0, 3.0]),
                numeric("wide", vec![0.0, 1e6]),
            ],
            rows: 2,
        };
        let layout = StepLayout::fit(&other);
        assert!(matches!(layout.spans[0], StepSpan::Continuous { .. }));
        assert!(matches!(layout.spans[1], StepSpan::Continuous { .. }));
    }

    #[test]
    fn targets_and_decoding_are_inverses() {
        let encoded = sample_encoded();
        let layout = StepLayout::fit(&encoded);
        let targets = layout.targets(&encoded);
        let rows: Vec<Vec<f32>> = targets
            .rows()
            .into_iter()
            .map(|row| row.iter().copied().collect())
            .collect();
        let decoded = layout.decode(&rows);
        for (real, back) in encoded.columns.iter().zip(&decoded.columns) {
            for (a, b) in real.values.iter().zip(&back.values) {
                assert!((a - b).abs() < 1e-5, "{}: {a} became {b}", real.name);
            }
        }
    }

    #[test]
    fn input_encodes_each_kind_of_column() {
        let encoded = sample_encoded();
        let layout = StepLayout::fit(&encoded);
        let targets = layout.targets(&encoded);
        let mut out = vec![0.0; layout.input_width];
        layout.write_input(targets.row(1), &mut out);
        // Count 5 is 3 above the minimum of 2, over a range of 5.
        assert!((out[1] - 0.6).abs() < 1e-6);
        // Category 1 of 3.
        assert_eq!(&out[2..], &[0.0, 1.0, 0.0]);
    }

    /// One row's loss, worked from the formulas in f64.
    #[test]
    fn the_row_loss_matches_hand_worked_likelihoods() {
        let encoded = sample_encoded();
        let layout = StepLayout::fit(&encoded);
        let mut tape = Tape::<f32>::new();
        // Outputs: x mean, x raw spread, count raw shape, count logit, three logits.
        let output = tape.constant(array![[0.5, 0.2, 1.0, -0.5, 0.1, 0.2, 0.3]]);
        let targets = array![[1.0, 3.0, 2.0]];
        let loss = row_loss(&mut tape, &layout, output, &targets);
        let actual = f64::from(tape.value(loss)[[0, 0]]);

        let spread = spread_of(0.2);
        let gaussian = 0.5 * ((1.0 - 0.5) / spread).powi(2) + spread.ln();
        let shape = spread_of(1.0);
        let chance = sigmoid(-0.5);
        let count = 3.0;
        // The Negative Binomial's log likelihood, without the term in the count alone.
        let binomial = -(ln_gamma(count + shape) - ln_gamma(shape)
            + shape * (1.0 - chance).ln()
            + count * chance.ln());
        let logits = [0.1f64, 0.2, 0.3];
        let total: f64 = logits.iter().map(|l| l.exp()).sum();
        let cross = total.ln() - logits[2];
        let expected = gaussian + binomial + cross;
        assert!(
            (actual - expected).abs() < 1e-4,
            "{actual} against {expected}"
        );
    }

    #[test]
    fn drawn_likelihoods_agree_with_the_training_loss() {
        // Keeping the most likely candidate only works if both use the same formula. The
        // count's term in itself is the one difference, and it's constant in training.
        let encoded = sample_encoded();
        let layout = StepLayout::fit(&encoded);
        let raw = array![0.5f32, 0.2, 1.0, -0.5, 0.1, 0.2, 0.3];
        let mut rng = SynthRng::new(3);
        let (values, likelihood) = layout.draw_row(raw.view(), &mut rng);
        let targets = Array2::from_shape_fn((1, 3), |(_, column)| values[column]);
        let mut tape = Tape::<f32>::new();
        let output = tape.constant(raw.clone().insert_axis(ndarray::Axis(0)));
        let loss = row_loss(&mut tape, &layout, output, &targets);
        let from_loss = -f64::from(tape.value(loss)[[0, 0]]);
        let count_term = ln_gamma(f64::from(values[1]) + 1.0);
        assert!(
            (likelihood - (from_loss - count_term)).abs() < 1e-3,
            "{likelihood} against {}",
            from_loss - count_term
        );
    }

    #[test]
    fn the_negative_binomial_loss_gradient_matches_finite_differences() {
        let targets = array![[2.0], [0.0], [5.0], [1.0]];
        let raw = array![[0.7, -0.2], [0.1, 0.4], [1.5, 0.9], [-0.3, -1.1]];
        let error = gradient_error_with(&[raw], |tape, v| {
            let raw_shape = tape.narrow(v[0], 0, 1);
            let soft = tape.softplus(raw_shape);
            let floor = tape.constant(Array2::from_elem((1, 1), 1e-3));
            let shape = tape.add(soft, floor);
            let logit = tape.narrow(v[0], 1, 1);
            let flipped = tape.scale(logit, -1.0);
            let log_chance = tape.softplus(flipped);
            let log_miss = tape.softplus(logit);
            let count = tape.constant(targets.clone());
            let sum = tape.add(count, shape);
            let top = tape.ln_gamma(sum);
            let bottom = tape.ln_gamma(shape);
            let gamma_part = tape.sub(bottom, top);
            let miss_part = tape.mul(shape, log_miss);
            let chance_part = tape.mul(count, log_chance);
            let both = tape.add(miss_part, chance_part);
            let total = tape.add(gamma_part, both);
            tape.sum(total)
        });
        assert!(error < 1e-6, "{error:e}");
    }

    #[test]
    fn segments_cover_every_row_and_mark_their_ends() {
        let pieces = segments(&[5, 2], Some(2));
        let summary: Vec<(usize, usize, bool, bool, usize)> = pieces
            .iter()
            .map(|s| (s.start, s.len, s.begins, s.ends, s.sequence))
            .collect();
        assert_eq!(
            summary,
            vec![
                (0, 2, true, false, 0),
                (2, 2, false, false, 0),
                (4, 1, false, true, 0),
                (5, 2, true, true, 1),
            ]
        );
        assert_eq!(segments(&[5, 2], None).len(), 2);
    }

    #[test]
    fn bad_settings_are_rejected() {
        let good = ParConfig::default();
        assert!(check_config(&good).is_ok());
        for bad in [
            ParConfig {
                epochs: 0,
                ..good.clone()
            },
            ParConfig {
                sample_size: 0,
                ..good.clone()
            },
            ParConfig {
                segment_size: Some(0),
                ..good.clone()
            },
            ParConfig {
                hidden_size: 0,
                ..good.clone()
            },
            ParConfig {
                batch_size: 0,
                ..good.clone()
            },
            ParConfig {
                learning_rate: 0.0,
                ..good.clone()
            },
        ] {
            assert!(check_config(&bad).is_err(), "{bad:?}");
        }
    }
}
