//! A trained model plus everything around it: metadata, rules and encoding.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use synthroute_core::table::{parse_bool, parse_datetime, parse_number};
use synthroute_core::{
    Column, ColumnData, Dataset, Job, Metadata, Result, Sdtype, SynthError, SynthRng, Table,
    TableMeta, Value,
};

use crate::constraints::{Constraint, ConstraintSet, CustomConstraint, CustomRegistry};
use crate::persist;
use crate::processor::{
    Encoded, EncodedCondition, ProcessorOptions, TableProcessor, value_as_number,
};
use crate::single::config::{CommonOptions, ModelConfig};
use crate::single::copula::{CopulaModel, LearnedDistribution};
use crate::single::copula_gan::CopulaGanModel;
use crate::single::ctgan::CtganModel;
use crate::single::tvae::TvaeModel;
use crate::transforms::FormatOptions;

/// How to draw rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SampleOptions {
    /// The same seed and model give the same rows.
    pub seed: u64,
    /// Rows drawn per batch. All at once if `None`.
    pub batch_size: Option<usize>,
    /// How many attempts a batch gets to reach its row count.
    pub max_tries_per_batch: usize,
}

impl Default for SampleOptions {
    fn default() -> Self {
        Self {
            seed: 0,
            batch_size: None,
            max_tries_per_batch: 100,
        }
    }
}

/// One line of a model's training history.
#[derive(Debug, Clone, PartialEq)]
pub struct LossSeries {
    pub name: &'static str,
    /// The average loss at each epoch.
    pub values: Vec<f64>,
}

/// A request for rows with some column values fixed.
#[derive(Debug, Clone, PartialEq)]
pub struct Condition {
    pub rows: usize,
    pub values: BTreeMap<String, Value>,
}

/// How close a generated number must be to a requested one, as a share of the
/// column's range, when a rule stops the model fixing the column directly.
const CONDITION_TOLERANCE: f64 = 0.01;

/// Candidate rows drawn per needed row are capped, so a rare condition can't use
/// unlimited memory in one attempt.
const MAX_OVERDRAW: f64 = 20.0;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
enum FittedModel {
    Copula(CopulaModel),
    Tvae(TvaeModel),
    Ctgan(CtganModel),
    CopulaGan(CopulaGanModel),
}

impl FittedModel {
    fn sample(
        &self,
        rows: usize,
        conditions: &[(String, EncodedCondition)],
        seed: u64,
        job: &Job,
    ) -> Result<Encoded> {
        match self {
            FittedModel::Copula(model) => model.sample(rows, conditions, seed, job),
            // This model can't fix a value directly, so conditions are met by keeping
            // the rows that happen to match.
            FittedModel::Tvae(model) => model.sample(rows, seed, job),
            FittedModel::Ctgan(model) => model.sample(rows, conditions, seed, job),
            FittedModel::CopulaGan(model) => model.sample(rows, conditions, seed, job),
        }
    }
}

/// What fitting produced.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Fitted {
    constraints: ConstraintSet,
    processor: TableProcessor,
    model: FittedModel,
    /// Each numeric column's range, used for condition tolerance.
    ranges: BTreeMap<String, (f64, f64)>,
    /// The fingerprint of the training data.
    data_fingerprint: String,
    rows: usize,
}

/// A single-table synthesizer.
#[derive(Clone)]
pub struct Synthesizer {
    table_name: String,
    meta: TableMeta,
    config: ModelConfig,
    rules: Vec<Constraint>,
    seed: u64,
    custom: CustomRegistry,
    fitted: Option<Fitted>,
}

impl std::fmt::Debug for Synthesizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Synthesizer")
            .field("table_name", &self.table_name)
            .field("model", &self.config.name())
            .field("rules", &self.rules.len())
            .field("fitted", &self.fitted.is_some())
            .finish()
    }
}

/// The part of a synthesizer that's saved to a file. Custom rules are code, so
/// they're registered again after loading.
#[derive(Serialize, Deserialize)]
pub(crate) struct SavedSynthesizer {
    table_name: String,
    /// JSON, because metadata has free-form properties that postcard can't hold.
    meta_json: String,
    config: ModelConfig,
    rules: Vec<Constraint>,
    seed: u64,
    fitted: Option<Fitted>,
}

impl Synthesizer {
    /// Creates a synthesizer for the only table in `metadata`.
    pub fn new(metadata: &Metadata, config: ModelConfig) -> Result<Self> {
        metadata.validate()?;
        let (name, meta) = metadata.only_table()?;
        Ok(Self {
            table_name: name.to_string(),
            meta: meta.clone(),
            config,
            rules: Vec::new(),
            seed: 0,
            custom: CustomRegistry::new(),
            fitted: None,
        })
    }

    /// Sets the seed used for fitting. The same data, settings and seed give the same model.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Adds a rule. Takes effect at the next fit.
    pub fn add_constraint(&mut self, rule: Constraint) {
        self.rules.push(rule);
        self.fitted = None;
    }

    /// Replaces all rules. Takes effect at the next fit.
    pub fn set_constraints(&mut self, rules: Vec<Constraint>) {
        self.rules = rules;
        self.fitted = None;
    }

    pub fn constraints(&self) -> &[Constraint] {
        &self.rules
    }

    /// Registers code for a custom rule. Custom rules aren't saved in model files,
    /// so call this again after loading a model that uses one.
    pub fn register_custom(&mut self, name: impl Into<String>, rule: Arc<dyn CustomConstraint>) {
        self.custom.insert(name.into(), rule);
    }

    /// The seed used for fitting.
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// A copy of the settings.
    pub fn parameters(&self) -> ModelConfig {
        self.config.clone()
    }

    /// A copy of the metadata.
    pub fn metadata(&self) -> Metadata {
        Metadata::single(self.table_name.clone(), self.meta.clone())
    }

    pub fn table_name(&self) -> &str {
        &self.table_name
    }

    pub fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }

    /// The fingerprint of the data this model trained on.
    pub fn data_fingerprint(&self) -> Option<&str> {
        self.fitted
            .as_ref()
            .map(|fitted| fitted.data_fingerprint.as_str())
    }

    /// The number of rows this model trained on.
    pub fn trained_rows(&self) -> Option<usize> {
        self.fitted.as_ref().map(|fitted| fitted.rows)
    }

    fn fitted(&self) -> Result<&Fitted> {
        self.fitted.as_ref().ok_or(SynthError::NotFitted)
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

        job.stage("Applying rules");
        let options = Self::processor_options(self.config.common());
        let (constraints, transformed, transformed_meta) = ConstraintSet::fit_with(
            &self.rules,
            &table,
            &self.meta,
            &self.custom,
            options.format,
        )?;

        job.stage("Encoding columns");
        let processor = TableProcessor::fit(&transformed, &transformed_meta, &options, self.seed)?;
        let encoded = processor.encode(&transformed, self.seed)?;

        let model = match &self.config {
            ModelConfig::GaussianCopula(config) => {
                FittedModel::Copula(CopulaModel::fit(&encoded, config, self.seed, job)?)
            }
            ModelConfig::Tvae(config) => {
                FittedModel::Tvae(TvaeModel::fit(&encoded, config, self.seed, job)?)
            }
            ModelConfig::Ctgan(config) => {
                FittedModel::Ctgan(CtganModel::fit(&encoded, config, self.seed, job)?)
            }
            ModelConfig::CopulaGan(config) => {
                FittedModel::CopulaGan(CopulaGanModel::fit(&encoded, config, self.seed, job)?)
            }
        };
        job.progress(1.0);
        self.fitted = Some(Fitted {
            constraints,
            processor,
            model,
            ranges: numeric_ranges(&table),
            data_fingerprint: table.fingerprint(),
            rows: table.nrows(),
        });
        Ok(())
    }

    /// Generates rows.
    pub fn sample(&self, rows: usize, options: &SampleOptions, job: &Job) -> Result<Table> {
        self.sample_conditions(
            &[Condition {
                rows,
                values: BTreeMap::new(),
            }],
            options,
            job,
        )
    }

    /// Generates rows for each condition, in order. Unspecified columns follow
    /// the learned patterns given the fixed values.
    pub fn sample_conditions(
        &self,
        conditions: &[Condition],
        options: &SampleOptions,
        job: &Job,
    ) -> Result<Table> {
        let fitted = self.fitted()?;
        for name in fitted.constraints.custom_names() {
            if !self.custom.contains_key(&name) {
                return Err(SynthError::Constraint(format!(
                    "custom rule '{name}' isn't registered. Register it again after loading a model."
                )));
            }
        }
        // Zero rows still need typed, empty columns, so this starts from an empty draw.
        let empty = fitted.model.sample(0, &[], options.seed, job)?;
        let mut collected = fitted
            .constraints
            .reverse(fitted.processor.decode(&empty)?, &self.custom)?;
        let total: usize = conditions.iter().map(|c| c.rows).sum();
        let mut produced = 0;
        for (index, condition) in conditions.iter().enumerate() {
            let rows = self.rows_for(
                fitted,
                condition,
                options,
                index as u64,
                produced,
                total,
                job,
            )?;
            produced += rows.nrows();
            collected.append(&rows)?;
        }
        self.assemble(fitted, &collected, total, options.seed)
    }

    /// Draws one condition's modeled columns, retrying until its rows are filled.
    #[allow(clippy::too_many_arguments)]
    fn rows_for(
        &self,
        fitted: &Fitted,
        condition: &Condition,
        options: &SampleOptions,
        condition_index: u64,
        already: usize,
        total: usize,
        job: &Job,
    ) -> Result<Table> {
        let mut direct = Vec::new();
        for (column, value) in &condition.values {
            if let Some(conditions) = fitted.processor.conditions_for(column, value)? {
                direct.extend(conditions);
            }
        }
        let batch_size = options.batch_size.unwrap_or(condition.rows).max(1);
        let mut collected = Table::default();
        let mut batch_number = 0u64;
        let mut draw_number = 0u64;
        while collected.nrows() < condition.rows {
            let target = batch_size.min(condition.rows - collected.nrows());
            let mut batch = Table::default();
            let mut acceptance: f64 = 1.0;
            let mut attempts = 0;
            while batch.nrows() < target {
                job.check()?;
                if attempts >= options.max_tries_per_batch.max(1) {
                    return Err(SynthError::Sampling(format!(
                        "generated only {} of {} rows after {attempts} tries. The requested values may be too rare, or the rules may conflict with them. Try more tries, a larger batch, or fewer conditions.",
                        collected.nrows() + batch.nrows(),
                        condition.rows,
                    )));
                }
                attempts += 1;
                let needed = target - batch.nrows();
                let draws =
                    ((needed as f64 / acceptance.max(1.0 / MAX_OVERDRAW)).ceil() as usize).max(1);
                let seed = SynthRng::keyed_path(
                    options.seed,
                    "batch",
                    &[condition_index, batch_number, draw_number],
                )
                .next_u64();
                draw_number += 1;
                let encoded = fitted.model.sample(draws, &direct, seed, job)?;
                let modeled = fitted.processor.decode(&encoded)?;
                let reversed = fitted.constraints.reverse(modeled, &self.custom)?;
                let kept = self.keep_valid(fitted, reversed, &condition.values)?;
                acceptance = (kept.nrows() as f64 / draws as f64).max(1e-3);
                let room = needed.min(kept.nrows());
                batch.append(&kept.take(&(0..room).collect::<Vec<_>>()))?;
            }
            collected.append(&batch)?;
            batch_number += 1;
            job.progress_of(already + collected.nrows(), total);
        }
        Ok(collected)
    }

    /// Applies requested values, then keeps rows that follow every rule.
    fn keep_valid(
        &self,
        fitted: &Fitted,
        table: Table,
        values: &BTreeMap<String, Value>,
    ) -> Result<Table> {
        let mut keep = vec![true; table.nrows()];
        let mut table = table;
        for (column, value) in values {
            let Some(existing) = table.get(column) else {
                continue;
            };
            let matches = condition_matches(&existing.data, value, fitted.ranges.get(column));
            for (slot, matched) in keep.iter_mut().zip(matches) {
                *slot &= matched;
            }
            let filled = constant_column(&existing.data, value, table.nrows());
            table.set_column(Column::new(column, filled))?;
        }
        for (slot, ok) in keep
            .iter_mut()
            .zip(fitted.constraints.is_valid(&table, &self.custom)?)
        {
            *slot &= ok;
        }
        let rows: Vec<usize> = keep
            .iter()
            .enumerate()
            .filter(|(_, ok)| **ok)
            .map(|(row, _)| row)
            .collect();
        Ok(table.take(&rows))
    }

    /// Adds generated columns and restores the metadata's column order.
    fn assemble(&self, fitted: &Fitted, modeled: &Table, rows: usize, seed: u64) -> Result<Table> {
        let generated = fitted.processor.generated_columns(rows, seed)?;
        let mut columns = Vec::with_capacity(self.meta.columns.len());
        for name in self.meta.columns.keys() {
            let column = match modeled.get(name) {
                Some(column) => column.clone(),
                None => generated
                    .iter()
                    .find(|column| column.name == *name)
                    .cloned()
                    .ok_or_else(|| SynthError::UnknownColumn(name.clone()))?,
            };
            columns.push(column);
        }
        Table::new(columns)
    }

    /// Reads text into the value type a column expects, for conditions typed by a
    /// user. Empty text means missing.
    pub fn parse_condition_value(&self, column: &str, text: &str) -> Result<Value> {
        let meta = self
            .meta
            .columns
            .get(column)
            .ok_or_else(|| SynthError::UnknownColumn(column.to_string()))?;
        if text.is_empty() {
            return Ok(Value::Null);
        }
        let bad = |wanted: &str| {
            SynthError::Config(format!(
                "'{text}' isn't a valid {wanted} for column '{column}'"
            ))
        };
        Ok(match &meta.sdtype {
            Sdtype::Numerical => Value::Num(parse_number(text).ok_or_else(|| bad("number"))?),
            Sdtype::Boolean => Value::Bool(parse_bool(text).ok_or_else(|| bad("boolean"))?),
            Sdtype::Datetime => {
                let format = meta.datetime_format.as_deref().unwrap_or_default();
                Value::Time(
                    parse_datetime(text, format)
                        .ok_or_else(|| bad(&format!("datetime in format {format}")))?,
                )
            }
            _ => Value::Str(text.to_string()),
        })
    }

    /// What each continuous column learned, when the model has such a thing.
    pub fn learned_distributions(&self) -> Result<BTreeMap<String, LearnedDistribution>> {
        match &self.fitted()?.model {
            FittedModel::Copula(model) => Ok(model.learned_distributions()),
            _ => Ok(BTreeMap::new()),
        }
    }

    /// The fitted correlation between two columns, for a copula model.
    pub fn learned_correlation(&self, a: &str, b: &str) -> Option<f64> {
        match &self.fitted.as_ref()?.model {
            FittedModel::Copula(model) => model.correlation_between(a, b),
            _ => None,
        }
    }

    /// The training losses by epoch. Empty for a model that doesn't train in epochs.
    pub fn loss_history(&self) -> Vec<LossSeries> {
        let series = |name: &'static str, values: &[f64]| LossSeries {
            name,
            values: values.to_vec(),
        };
        let gan = |model: &CtganModel| {
            vec![
                series("Generator", model.generator_losses()),
                series("Discriminator", model.discriminator_losses()),
            ]
        };
        match self.fitted.as_ref().map(|fitted| &fitted.model) {
            Some(FittedModel::Tvae(model)) => vec![series("Loss", model.losses())],
            Some(FittedModel::Ctgan(model)) => gan(model),
            Some(FittedModel::CopulaGan(model)) => gan(model.inner()),
            _ => Vec::new(),
        }
    }

    /// Saves to a file. Custom rule code isn't saved: register it again after loading.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let saved = SavedSynthesizer {
            table_name: self.table_name.clone(),
            meta_json: serde_json::to_string(&self.meta)?,
            config: self.config.clone(),
            rules: self.rules.clone(),
            seed: self.seed,
            fitted: self.fitted.clone(),
        };
        persist::write(path.as_ref(), persist::Kind::SingleTable, &saved)
    }

    /// Loads from a file written by [`Synthesizer::save`]. Loading can't run code.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let saved: SavedSynthesizer = persist::read(path.as_ref(), persist::Kind::SingleTable)?;
        Ok(Self {
            table_name: saved.table_name,
            meta: serde_json::from_str(&saved.meta_json)?,
            config: saved.config,
            rules: saved.rules,
            seed: saved.seed,
            custom: CustomRegistry::new(),
            fitted: saved.fitted,
        })
    }
}

fn numeric_ranges(table: &Table) -> BTreeMap<String, (f64, f64)> {
    let mut ranges = BTreeMap::new();
    for column in table.columns() {
        if matches!(column.data, ColumnData::Str(_)) {
            continue;
        }
        let numbers: Vec<f64> = column
            .data
            .as_numbers()
            .unwrap_or_default()
            .into_iter()
            .flatten()
            .collect();
        if let (Some(low), Some(high)) = (
            numbers.iter().copied().reduce(f64::min),
            numbers.iter().copied().reduce(f64::max),
        ) {
            ranges.insert(column.name.clone(), (low, high));
        }
    }
    ranges
}

/// Which rows already have a requested value. Numbers allow a small tolerance.
fn condition_matches(data: &ColumnData, value: &Value, range: Option<&(f64, f64)>) -> Vec<bool> {
    match value {
        Value::Null => (0..data.len()).map(|row| data.is_null(row)).collect(),
        Value::Str(text) => data
            .as_labels()
            .iter()
            .map(|label| label.as_deref() == Some(text))
            .collect(),
        other => {
            let target = value_as_number(other).unwrap_or(f64::NAN);
            let tolerance = range.map_or(0.0, |(low, high)| (high - low) * CONDITION_TOLERANCE);
            match data.as_numbers() {
                Some(numbers) => numbers
                    .iter()
                    .map(|number| number.is_some_and(|n| (n - target).abs() <= tolerance))
                    .collect(),
                None => vec![false; data.len()],
            }
        }
    }
}

/// A column of one requested value, in the column's own type.
fn constant_column(existing: &ColumnData, value: &Value, rows: usize) -> ColumnData {
    match (existing, value) {
        (ColumnData::Num(_), Value::Num(v)) => ColumnData::Num(vec![Some(*v); rows]),
        (ColumnData::Time(_), Value::Time(v)) => ColumnData::Time(vec![Some(*v); rows]),
        (ColumnData::Bool(_), Value::Bool(v)) => ColumnData::Bool(vec![Some(*v); rows]),
        (ColumnData::Str(_), Value::Str(v)) => ColumnData::Str(vec![Some(v.clone()); rows]),
        (ColumnData::Num(_), Value::Null) => ColumnData::Num(vec![None; rows]),
        (ColumnData::Time(_), Value::Null) => ColumnData::Time(vec![None; rows]),
        (ColumnData::Bool(_), Value::Null) => ColumnData::Bool(vec![None; rows]),
        (ColumnData::Str(_), Value::Null) => ColumnData::Str(vec![None; rows]),
        _ => existing.clone(),
    }
}
