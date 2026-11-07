//! Hierarchical multi-table modeling, from Conditional Parameter Aggregation in the
//! 2016 thesis, chapters 4 and 5.
//!
//! Tables are processed children first. For each parent row, its child rows are
//! summarized as a small model, and that model's parameters become extra columns on
//! the parent row. A copula on the extended parent table then captures how each
//! parent's children depend on the parent. Sampling reverses this: a sampled parent
//! row holds the parameters of a model that generates its own children.
//!
//! Our additions, in `docs/clean-room/DECISIONS.md`:
//! - Parents with few children are pooled toward the shared within-parent covariance
//!   (D-020), because a covariance from fewer children than columns is singular.
//! - Parameters are unconstrained, so any sampled values give a valid model (D-021).
//! - A budget on derived columns stops the parameter count exploding (D-022).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use synthroute_core::{
    Column, ColumnData, Dataset, Job, Metadata, Result, SynthError, SynthRng, Table,
};
use synthroute_stats::{DistributionKind, Square, repair_correlation};

use crate::constraints::{Constraint, ConstraintSet, CustomConstraint, CustomRegistry};
use crate::persist;
use crate::processor::{Encoded, EncodedColumn, EncodedKind, ProcessorOptions, TableProcessor};
use crate::single::config::GaussianCopulaConfig;
use crate::single::copula::{CopulaModel, LearnedDistribution};
use crate::transforms::FormatOptions;

/// Attempts to replace a row that breaks a rule before it's dropped.
const MAX_ROW_RETRIES: usize = 30;
/// A column's spread never goes below this, so a constant can't produce a zero scale.
const MIN_SCALE: f64 = 1e-3;

/// Settings for multi-table modeling.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HmaConfig {
    /// Copula settings per table. Tables not listed use the defaults. Kernel density
    /// isn't available here, as the docs describe.
    pub tables: BTreeMap<String, GaussianCopulaConfig>,
    /// How many children's worth of weight the shared covariance gets when pooling
    /// each parent's covariance (decision D-020).
    pub pooling_weight: f64,
    /// The most columns a table may have once its children's parameters are added.
    pub max_extended_columns: usize,
    /// Use one correlation for all of a table's children instead of one per parent.
    /// This needs far fewer columns, and gives up how correlations vary by parent.
    pub share_child_correlation: bool,
}

impl Default for HmaConfig {
    fn default() -> Self {
        Self {
            tables: BTreeMap::new(),
            pooling_weight: 1.0,
            max_extended_columns: 2000,
            share_child_correlation: false,
        }
    }
}

/// Where a child relationship's parameters are, on the parent's extended columns.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct ChildLink {
    child: String,
    foreign_key: String,
    /// True if this relationship generates the child's rows. A child's other parents
    /// are assigned by count (decision D-023).
    primary: bool,
    count_column: String,
    /// The child count at each position of the count column, ascending.
    count_values: Vec<u64>,
    mean_columns: Vec<String>,
    scale_columns: Vec<String>,
    factor_columns: Vec<String>,
    /// Cholesky factor of the shared correlation, when not stored per parent.
    shared_factor: Option<Square>,
}

/// One table after fitting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct FittedTable {
    constraints: ConstraintSet,
    processor: TableProcessor,
    model: CopulaModel,
    links: Vec<ChildLink>,
    /// Row count in the real data.
    real_rows: usize,
    /// Share of rows with no parent, by foreign key.
    null_foreign_keys: BTreeMap<String, f64>,
}

/// A table being fitted: its parts, plus normal scores that its parents summarize.
struct FitStep {
    fitted: FittedTable,
    scores: Vec<Vec<f64>>,
}

/// Saved form. Custom rules are code, so they're registered again after loading.
#[derive(Serialize, Deserialize)]
struct SavedMulti {
    /// JSON, because metadata has free-form properties that postcard can't hold.
    metadata_json: String,
    config: HmaConfig,
    rules: BTreeMap<String, Vec<Constraint>>,
    seed: u64,
    fitted: Option<BTreeMap<String, FittedTable>>,
    fingerprints: BTreeMap<String, String>,
}

/// A multi-table synthesizer.
#[derive(Clone)]
pub struct MultiSynthesizer {
    metadata: Metadata,
    config: HmaConfig,
    rules: BTreeMap<String, Vec<Constraint>>,
    seed: u64,
    custom: CustomRegistry,
    fitted: Option<BTreeMap<String, FittedTable>>,
    fingerprints: BTreeMap<String, String>,
}

impl std::fmt::Debug for MultiSynthesizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MultiSynthesizer")
            .field("tables", &self.metadata.tables.len())
            .field("fitted", &self.fitted.is_some())
            .finish()
    }
}

/// Text form of each key value in a column.
fn key_labels(table: &Table, column: &str) -> Result<Vec<Option<String>>> {
    Ok(table.column(column)?.data.as_labels())
}

fn derived_name(child: &str, foreign_key: &str, part: &str) -> String {
    format!("{child}:{foreign_key}({part})")
}

/// Sum of outer products of `rows` around their mean, plus the mean.
fn scatter(rows: &[Vec<f64>], width: usize) -> (Vec<f64>, Vec<f64>) {
    let mean = scatter_mean(rows, width);
    let mut sum = vec![0.0; width * width];
    for row in rows {
        for i in 0..width {
            let a = row[i] - mean[i];
            for j in 0..=i {
                sum[i * width + j] += a * (row[j] - mean[j]);
            }
        }
    }
    (mean, sum)
}

/// A symmetric matrix's lower triangle, mirrored into a square.
fn symmetric(values: &[f64], width: usize) -> Square {
    let mut matrix = Square::zeros(width);
    for i in 0..width {
        for j in 0..=i {
            let value = values[i * width + j];
            matrix.set(i, j, value);
            matrix.set(j, i, value);
        }
    }
    matrix
}

/// Standard deviations and a valid correlation matrix from a covariance.
fn scale_and_correlation(covariance: &Square) -> (Vec<f64>, Square) {
    let width = covariance.size();
    let scales: Vec<f64> = (0..width)
        .map(|i| covariance.get(i, i).max(0.0).sqrt().max(MIN_SCALE))
        .collect();
    let mut correlation = Square::identity(width);
    for i in 0..width {
        for j in 0..i {
            let value = (covariance.get(i, j) / (scales[i] * scales[j])).clamp(-1.0, 1.0);
            correlation.set(i, j, value);
            correlation.set(j, i, value);
        }
    }
    (scales, repair_correlation(&correlation))
}

/// Parameters shared by every parent of a relationship.
struct LinkPrior {
    /// The covariance of children around their own parent's mean.
    within: Square,
    weight: f64,
    share_correlation: bool,
}

/// Most of a parent's own columns used to predict its children's levels.
const MAX_PREDICTORS: usize = 64;
/// Keeps the prediction solvable when predictors repeat each other.
const RIDGE: f64 = 1e-3;

/// Estimates each parent's level for each child column, as a hierarchical linear
/// model does (decision D-020). A level is predicted from the parent's own columns,
/// then pulled toward the parent's children's mean by how much they can be trusted:
/// `n τ² / (n τ² + w²)`, where `τ²` is what the prediction leaves unexplained between
/// parents, and `w²` is the variance within a parent.
///
/// Parents with no children get their prediction. Simply shrinking toward zero would
/// break the link between a parent's attributes and its children's levels, since it's
/// the small parents that get pulled hardest.
fn parent_levels(
    predictors: &[&[f64]],
    children: &[Vec<Vec<f64>>],
    within: &Square,
) -> Vec<Vec<f64>> {
    let width = within.size();
    let parents = children.len();
    let counts: Vec<f64> = children.iter().map(|rows| rows.len() as f64).collect();
    let total: f64 = counts.iter().sum();
    let group_means: Vec<Vec<f64>> = children
        .par_iter()
        .map(|rows| scatter_mean(rows, width))
        .collect();
    let predictors = &predictors[..predictors.len().min(MAX_PREDICTORS)];
    let standardized = standardize(predictors, &counts, total);
    let columns = standardized.len() + 1;
    let feature = |row: usize, column: usize| -> f64 {
        if column == 0 {
            1.0
        } else {
            standardized[column - 1][row]
        }
    };
    let mut design = Square::zeros(columns);
    for i in 0..columns {
        for j in 0..=i {
            let value: f64 = (0..parents)
                .map(|row| counts[row] * feature(row, i) * feature(row, j))
                .sum();
            let value = value + if i == j { RIDGE * total.max(1.0) } else { 0.0 };
            design.set(i, j, value);
            design.set(j, i, value);
        }
    }
    let Some(factor) = design.cholesky() else {
        return vec![vec![0.0; width]; parents];
    };
    let filled = counts.iter().filter(|count| **count > 0.0).count() as f64;
    let mut levels = vec![vec![0.0; width]; parents];
    for target in 0..width {
        let moment: Vec<f64> = (0..columns)
            .map(|column| {
                (0..parents)
                    .map(|row| counts[row] * feature(row, column) * group_means[row][target])
                    .sum()
            })
            .collect();
        let weights = factor.solve_lower_transpose(&factor.solve_lower(&moment));
        let predicted: Vec<f64> = (0..parents)
            .map(|row| {
                (0..columns)
                    .map(|column| weights[column] * feature(row, column))
                    .sum()
            })
            .collect();
        let residual: f64 = (0..parents)
            .map(|row| counts[row] * (group_means[row][target] - predicted[row]).powi(2))
            .sum();
        let within_variance = within.get(target, target);
        // Each parent's mean carries `w² / n` of noise, which is taken back out here.
        let between = ((residual - within_variance * filled) / total.max(1.0)).max(1e-6);
        for row in 0..parents {
            let trust = counts[row] * between / (counts[row] * between + within_variance.max(1e-9));
            levels[row][target] =
                predicted[row] + trust * (group_means[row][target] - predicted[row]);
        }
    }
    levels
}

/// The mean of each column across rows. Zero with no rows.
fn scatter_mean(rows: &[Vec<f64>], width: usize) -> Vec<f64> {
    let mut mean = vec![0.0; width];
    for row in rows {
        for (slot, value) in mean.iter_mut().zip(row) {
            *slot += value;
        }
    }
    let count = rows.len().max(1) as f64;
    for slot in &mut mean {
        *slot /= count;
    }
    mean
}

/// Rescales predictors to mean 0 and spread 1, weighted by child count. Predictors
/// that don't vary are dropped.
fn standardize(predictors: &[&[f64]], counts: &[f64], total: f64) -> Vec<Vec<f64>> {
    predictors
        .iter()
        .filter_map(|values| {
            let mean = values.iter().zip(counts).map(|(v, n)| v * n).sum::<f64>() / total.max(1.0);
            let variance = values
                .iter()
                .zip(counts)
                .map(|(v, n)| n * (v - mean).powi(2))
                .sum::<f64>()
                / total.max(1.0);
            (variance > 1e-12).then(|| {
                let scale = variance.sqrt();
                values.iter().map(|v| (v - mean) / scale).collect()
            })
        })
        .collect()
}

/// One parent's parameters: the level, log scale and correlation factors of its
/// children. Spread and correlation are pooled with the shared pattern. Any real
/// values decode to a valid model. Correlation is stored as each Cholesky row's entries
/// over its diagonal (Pinheiro and Bates 1996), which is unconstrained and needs no
/// renormalizing.
fn parent_parameters(rows: &[Vec<f64>], level: &[f64], prior: &LinkPrior) -> Vec<f64> {
    let width = prior.within.size();
    let count = rows.len() as f64;
    let (_, sum) = scatter(rows, width);
    let denominator = count + prior.weight;
    let mut pooled = vec![0.0; width * width];
    for i in 0..width {
        for j in 0..=i {
            pooled[i * width + j] =
                (sum[i * width + j] + prior.weight * prior.within.get(i, j)) / denominator;
        }
    }
    let (scales, correlation) = scale_and_correlation(&symmetric(&pooled, width));
    let mut parameters = Vec::with_capacity(2 * width + width * width.saturating_sub(1) / 2);
    parameters.extend_from_slice(level);
    parameters.extend(scales.iter().map(|scale| scale.ln()));
    if !prior.share_correlation {
        let factor = correlation
            .cholesky()
            .unwrap_or_else(|| Square::identity(width));
        for i in 0..width {
            let diagonal = factor.get(i, i);
            for j in 0..i {
                parameters.push(factor.get(i, j) / diagonal);
            }
        }
    }
    parameters
}

/// A sampled parent's model of its children, ready to draw from.
struct ChildModel {
    means: Vec<f64>,
    scales: Vec<f64>,
    /// Lower triangular, row by row, with each row at unit length.
    factor: Vec<f64>,
    width: usize,
}

impl ChildModel {
    /// Rebuilds a parent's model from sampled parameters. `ratios` come from the
    /// parameters, or `None` with a factor shared across parents.
    fn new(
        means: Vec<f64>,
        log_scales: &[f64],
        ratios: Option<&[f64]>,
        shared: Option<&Square>,
    ) -> Self {
        let width = means.len();
        let scales = log_scales.iter().map(|value| value.exp()).collect();
        let mut factor = vec![0.0; width * width];
        match shared {
            Some(shared) => {
                for i in 0..width {
                    for j in 0..=i {
                        factor[i * width + j] = shared.get(i, j);
                    }
                }
            }
            None => {
                let mut next = 0;
                for i in 0..width {
                    let row_start = i * width;
                    for j in 0..i {
                        factor[row_start + j] =
                            ratios.map_or(0.0, |values| values.get(next).copied().unwrap_or(0.0));
                        next += 1;
                    }
                    factor[row_start + i] = 1.0;
                    // Unit-length rows are what make this a correlation's factor.
                    let norm = factor[row_start..=row_start + i]
                        .iter()
                        .map(|value| value * value)
                        .sum::<f64>()
                        .sqrt();
                    for value in &mut factor[row_start..=row_start + i] {
                        *value /= norm;
                    }
                }
            }
        }
        Self {
            means,
            scales,
            factor,
            width,
        }
    }

    /// Draws one row of normal scores.
    fn draw(&self, rng: &mut SynthRng, noise: &mut Vec<f64>) -> Vec<f64> {
        noise.clear();
        noise.extend((0..self.width).map(|_| rng.normal()));
        (0..self.width)
            .map(|i| {
                let correlated: f64 = (0..=i)
                    .map(|j| self.factor[i * self.width + j] * noise[j])
                    .sum();
                self.means[i] + self.scales[i] * correlated
            })
            .collect()
    }
}

/// Where a generated child row comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Source {
    /// A row of the parent table.
    Parent(usize),
    /// No parent: the row has a missing foreign key.
    Unlinked,
}

/// A table's generated rows, on the way to the output.
struct SampledTable {
    table: Table,
    encoded: Encoded,
}

impl MultiSynthesizer {
    /// Creates a synthesizer for all tables in `metadata`.
    pub fn new(metadata: &Metadata, config: HmaConfig) -> Result<Self> {
        metadata.validate()?;
        for (name, settings) in &config.tables {
            metadata.table(name)?;
            check_parametric(name, settings)?;
        }
        for relationship in &metadata.relationships {
            let child = metadata.table(&relationship.child_table_name)?;
            if child.primary_key.as_deref() == Some(relationship.child_foreign_key.as_str()) {
                return Err(SynthError::Unsupported(format!(
                    "'{}.{}' is both a primary key and a foreign key, which isn't supported. Give the table its own key.",
                    relationship.child_table_name, relationship.child_foreign_key
                )));
            }
        }
        Ok(Self {
            metadata: metadata.clone(),
            config,
            rules: BTreeMap::new(),
            seed: 0,
            custom: CustomRegistry::new(),
            fitted: None,
            fingerprints: BTreeMap::new(),
        })
    }

    /// Sets the seed used for fitting.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Sets one table's copula settings. Takes effect at the next fit.
    pub fn set_table_parameters(
        &mut self,
        table: &str,
        settings: GaussianCopulaConfig,
    ) -> Result<()> {
        self.metadata.table(table)?;
        check_parametric(table, &settings)?;
        self.config.tables.insert(table.to_string(), settings);
        self.fitted = None;
        Ok(())
    }

    /// A copy of one table's copula settings.
    pub fn table_parameters(&self, table: &str) -> GaussianCopulaConfig {
        self.config.tables.get(table).cloned().unwrap_or_default()
    }

    /// A copy of all settings.
    pub fn parameters(&self) -> HmaConfig {
        self.config.clone()
    }

    /// The seed used for fitting.
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Every table's rules.
    pub fn constraints(&self) -> &BTreeMap<String, Vec<Constraint>> {
        &self.rules
    }

    /// Replaces one table's rules. Takes effect at the next fit.
    pub fn set_constraints(&mut self, table: &str, rules: Vec<Constraint>) -> Result<()> {
        self.metadata.table(table)?;
        self.rules.insert(table.to_string(), rules);
        self.fitted = None;
        Ok(())
    }

    /// Registers code for a custom rule. Call this again after loading a saved model.
    pub fn register_custom(&mut self, name: impl Into<String>, rule: Arc<dyn CustomConstraint>) {
        self.custom.insert(name.into(), rule);
    }

    /// A copy of the metadata.
    pub fn metadata(&self) -> Metadata {
        self.metadata.clone()
    }

    pub fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }

    /// The fingerprint of each table this model trained on.
    pub fn data_fingerprints(&self) -> &BTreeMap<String, String> {
        &self.fingerprints
    }

    /// Rows per table in the data this model trained on.
    pub fn trained_rows(&self) -> BTreeMap<String, usize> {
        self.fitted
            .iter()
            .flatten()
            .map(|(name, table)| (name.clone(), table.real_rows))
            .collect()
    }

    /// What each continuous column of a table learned. Derived columns are left out.
    pub fn learned_distributions(
        &self,
        table: &str,
    ) -> Result<BTreeMap<String, LearnedDistribution>> {
        let fitted = self.fitted.as_ref().ok_or(SynthError::NotFitted)?;
        let meta = self.metadata.table(table)?;
        let model = fitted
            .get(table)
            .ok_or_else(|| SynthError::UnknownTable(table.to_string()))?;
        Ok(model
            .model
            .learned_distributions()
            .into_iter()
            .filter(|(name, _)| meta.columns.contains_key(name))
            .collect())
    }

    /// Trains on all tables. Fitting again discards the previous model.
    pub fn fit(&mut self, data: &Dataset, job: &Job) -> Result<()> {
        self.fitted = None;
        job.check()?;
        job.stage("Checking the data");
        self.metadata.validate_data(data)?;
        let mut conformed = Dataset::new();
        for (name, meta) in &self.metadata.tables {
            let table = data
                .get(name)
                .ok_or_else(|| SynthError::UnknownTable(name.clone()))?;
            conformed.insert(name.clone(), table.conform(meta)?);
        }
        let mut order = self.metadata.parents_first_order()?;
        order.reverse();
        let mut steps: BTreeMap<String, FitStep> = BTreeMap::new();
        for (index, name) in order.iter().enumerate() {
            job.check()?;
            job.stage(format!("Learning {name}"));
            let step = self.fit_table(name, &conformed, &steps, job)?;
            steps.insert(name.clone(), step);
            job.progress_of(index + 1, order.len());
        }
        self.fingerprints = conformed
            .iter()
            .map(|(name, table)| (name.clone(), table.fingerprint()))
            .collect();
        self.fitted = Some(
            steps
                .into_iter()
                .map(|(name, step)| (name, step.fitted))
                .collect(),
        );
        Ok(())
    }

    /// The first parent relationship is the one that generates a child's rows.
    fn is_primary(&self, child: &str, foreign_key: &str) -> bool {
        self.metadata
            .parents_of(child)
            .first()
            .is_some_and(|relationship| relationship.child_foreign_key == foreign_key)
    }

    fn fit_table(
        &self,
        name: &str,
        data: &Dataset,
        steps: &BTreeMap<String, FitStep>,
        job: &Job,
    ) -> Result<FitStep> {
        let meta = self.metadata.table(name)?;
        let table = &data[name];
        let settings = self.table_parameters(name);
        let format = FormatOptions {
            enforce_min_max: settings.common.enforce_min_max_values,
            enforce_rounding: settings.common.enforce_rounding,
        };
        let rules = self.rules.get(name).map_or(&[][..], Vec::as_slice);
        let (constraints, transformed, transformed_meta) =
            ConstraintSet::fit_with(rules, table, meta, &self.custom, format)?;

        let foreign: BTreeSet<String> = self
            .metadata
            .parents_of(name)
            .iter()
            .map(|relationship| relationship.child_foreign_key.clone())
            .collect();
        let options = ProcessorOptions {
            format,
            locales: settings.common.locales.clone(),
            pseudo_anonymized: settings.common.pseudo_anonymized_columns.clone(),
            external: foreign.clone(),
        };
        let processor = TableProcessor::fit(&transformed, &transformed_meta, &options, self.seed)?;
        let mut encoded = processor.encode(&transformed, self.seed)?;

        let own_columns = encoded.columns.len();
        let mut model_settings = settings.clone();
        let mut links = Vec::new();
        for relationship in self.metadata.children_of(name) {
            let link = self.link_child(
                name,
                &relationship.child_table_name,
                &relationship.child_foreign_key,
                &relationship.parent_primary_key,
                data,
                steps,
                &mut encoded,
                own_columns,
                &mut model_settings,
            )?;
            links.push(link);
        }
        if encoded.columns.len() > self.config.max_extended_columns {
            return Err(SynthError::Config(format!(
                "table '{name}' would need {} columns with its children's parameters, above the limit of {}. Remove columns from its child tables, turn on the shared child correlation, or raise the limit.",
                encoded.columns.len(),
                self.config.max_extended_columns
            )));
        }
        let model = CopulaModel::fit_with_own_columns(
            &encoded,
            &model_settings,
            self.seed,
            job,
            own_columns,
        )?;
        let scores = model.normal_scores(&encoded, self.seed)?;
        let null_foreign_keys = foreign
            .iter()
            .map(|key| {
                let missing = table.column(key)?.data.null_count() as f64;
                Ok((key.clone(), missing / table.nrows().max(1) as f64))
            })
            .collect::<Result<BTreeMap<_, _>>>()?;
        Ok(FitStep {
            fitted: FittedTable {
                constraints,
                processor,
                model,
                links,
                real_rows: table.nrows(),
                null_foreign_keys,
            },
            scores,
        })
    }

    /// Conditional Parameter Aggregation for one parent-child link: adds the child
    /// count, and for the primary link each parent's parameters, as derived columns.
    #[allow(clippy::too_many_arguments)]
    fn link_child(
        &self,
        parent: &str,
        child: &str,
        foreign_key: &str,
        parent_key: &str,
        data: &Dataset,
        steps: &BTreeMap<String, FitStep>,
        encoded: &mut Encoded,
        own_columns: usize,
        settings: &mut GaussianCopulaConfig,
    ) -> Result<ChildLink> {
        let parent_labels = key_labels(&data[parent], parent_key)?;
        let foreign_labels = key_labels(&data[child], foreign_key)?;
        let mut row_of_parent: BTreeMap<&str, usize> = BTreeMap::new();
        for (row, label) in parent_labels.iter().enumerate() {
            if let Some(label) = label {
                row_of_parent.insert(label, row);
            }
        }
        let mut children_of: Vec<Vec<usize>> = vec![Vec::new(); parent_labels.len()];
        for (child_row, label) in foreign_labels.iter().enumerate() {
            if let Some(&parent_row) = label.as_deref().and_then(|l| row_of_parent.get(l)) {
                children_of[parent_row].push(child_row);
            }
        }

        // The child count is modeled by its exact distribution, with positions in
        // ascending order, so that sampled counts are always counts that really occur.
        let counts: Vec<u64> = children_of.iter().map(|rows| rows.len() as u64).collect();
        let distinct: BTreeSet<u64> = counts.iter().copied().collect();
        let count_values: Vec<u64> = distinct.into_iter().collect();
        let position: BTreeMap<u64, usize> = count_values
            .iter()
            .enumerate()
            .map(|(index, value)| (*value, index))
            .collect();
        let rows = counts.len().max(1) as f64;
        let shares = count_values
            .iter()
            .map(|value| counts.iter().filter(|count| *count == value).count() as f64 / rows)
            .collect();
        let count_column = derived_name(child, foreign_key, "count");
        encoded.columns.push(EncodedColumn {
            name: count_column.clone(),
            kind: EncodedKind::Discrete {
                shares,
                ordered: true,
            },
            values: counts.iter().map(|count| position[count] as f64).collect(),
        });

        let primary = self.is_primary(child, foreign_key);
        let mut link = ChildLink {
            child: child.to_string(),
            foreign_key: foreign_key.to_string(),
            primary,
            count_column,
            count_values,
            mean_columns: Vec::new(),
            scale_columns: Vec::new(),
            factor_columns: Vec::new(),
            shared_factor: None,
        };
        if !primary {
            return Ok(link);
        }

        let child_scores = &steps
            .get(child)
            .ok_or_else(|| SynthError::UnknownTable(child.to_string()))?
            .scores;
        let width = child_scores.len();
        let share_correlation = self.config.share_child_correlation;
        let derived = 2 * width
            + if share_correlation {
                0
            } else {
                width * width.saturating_sub(1) / 2
            };
        // Stops before the expensive part, since this is where columns can explode.
        if encoded.columns.len() + derived > self.config.max_extended_columns {
            return Err(SynthError::Config(format!(
                "table '{parent}' would need {} columns to describe its '{child}' rows, above the limit of {}. Remove columns from '{child}', turn on the shared child correlation, or raise the limit.",
                encoded.columns.len() + derived,
                self.config.max_extended_columns
            )));
        }

        // Each parent's child rows, as normal scores.
        let parent_rows: Vec<Vec<Vec<f64>>> = children_of
            .par_iter()
            .map(|rows| {
                rows.iter()
                    .map(|&row| child_scores.iter().map(|column| column[row]).collect())
                    .collect()
            })
            .collect();
        // The shared covariance: children around their own parent's mean.
        let within_sums: Vec<Vec<f64>> = parent_rows
            .par_iter()
            .map(|rows| scatter(rows, width).1)
            .collect();
        let mut within_total = vec![0.0; width * width];
        for sums in &within_sums {
            for (slot, value) in within_total.iter_mut().zip(sums) {
                *slot += value;
            }
        }
        let child_rows: usize = parent_rows.iter().map(Vec::len).sum();
        let filled_parents = parent_rows.iter().filter(|rows| !rows.is_empty()).count();
        let degrees = child_rows.saturating_sub(filled_parents).max(1) as f64;
        for slot in &mut within_total {
            *slot /= degrees;
        }
        let (within_scales, within_correlation) =
            scale_and_correlation(&symmetric(&within_total, width));
        let mut within = Square::zeros(width);
        for i in 0..width {
            for j in 0..width {
                within.set(
                    i,
                    j,
                    within_scales[i] * within_correlation.get(i, j) * within_scales[j],
                );
            }
        }
        let prior = LinkPrior {
            within,
            weight: self.config.pooling_weight.max(1e-6),
            share_correlation,
        };
        if share_correlation {
            link.shared_factor = Some(within_correlation.cholesky().ok_or_else(|| {
                SynthError::Numeric(format!("couldn't factor the correlation of '{child}'"))
            })?);
        }

        let predictors: Vec<&[f64]> = encoded.columns[..own_columns]
            .iter()
            .map(|column| column.values.as_slice())
            .collect();
        let levels = parent_levels(&predictors, &parent_rows, &prior.within);
        let parameters: Vec<Vec<f64>> = parent_rows
            .par_iter()
            .zip(levels.par_iter())
            .map(|(rows, level)| parent_parameters(rows, level, &prior))
            .collect();
        let mut names = Vec::with_capacity(derived);
        for column in 0..width {
            let name = derived_name(child, foreign_key, &format!("mean {column}"));
            link.mean_columns.push(name.clone());
            names.push(name);
        }
        for column in 0..width {
            let name = derived_name(child, foreign_key, &format!("scale {column}"));
            link.scale_columns.push(name.clone());
            names.push(name);
        }
        if !share_correlation {
            for i in 0..width {
                for j in 0..i {
                    let name = derived_name(child, foreign_key, &format!("factor {i} {j}"));
                    link.factor_columns.push(name.clone());
                    names.push(name);
                }
            }
        }
        for (index, name) in names.into_iter().enumerate() {
            encoded.columns.push(EncodedColumn {
                name: name.clone(),
                kind: EncodedKind::Continuous,
                values: parameters.iter().map(|row| row[index]).collect(),
            });
            // Bounded by what was seen, so sampled parameters stay realistic.
            settings
                .numerical_distributions
                .insert(name, DistributionKind::TruncNorm);
        }
        Ok(link)
    }

    /// Generates every table. `scale` multiplies the row count of tables with no parent,
    /// and child rows follow from their parents.
    pub fn sample_scale(&self, scale: f64, seed: u64, job: &Job) -> Result<Dataset> {
        if !(scale.is_finite() && scale > 0.0) {
            return Err(SynthError::Config("the scale must be above 0".to_string()));
        }
        let fitted = self.fitted.as_ref().ok_or(SynthError::NotFitted)?;
        self.check_custom_rules(fitted)?;
        let order = self.metadata.parents_first_order()?;
        let mut sampled: BTreeMap<String, SampledTable> = BTreeMap::new();
        for (index, name) in order.iter().enumerate() {
            job.check()?;
            job.stage(format!("Generating {name}"));
            let table =
                self.sample_table(name, index as u64, scale, seed, fitted, &sampled, job)?;
            sampled.insert(name.clone(), table);
            job.progress_of(index + 1, order.len());
        }
        // Back in the metadata's table order.
        self.metadata
            .tables
            .keys()
            .map(|name| {
                let table = sampled
                    .remove(name)
                    .ok_or_else(|| SynthError::UnknownTable(name.clone()))?;
                Ok((name.clone(), table.table))
            })
            .collect()
    }

    fn check_custom_rules(&self, fitted: &BTreeMap<String, FittedTable>) -> Result<()> {
        for table in fitted.values() {
            for name in table.constraints.custom_names() {
                if !self.custom.contains_key(&name) {
                    return Err(SynthError::Constraint(format!(
                        "custom rule '{name}' isn't registered. Register it again after loading a model."
                    )));
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn sample_table(
        &self,
        name: &str,
        table_index: u64,
        scale: f64,
        seed: u64,
        fitted: &BTreeMap<String, FittedTable>,
        sampled: &BTreeMap<String, SampledTable>,
        job: &Job,
    ) -> Result<SampledTable> {
        let model = fitted
            .get(name)
            .ok_or_else(|| SynthError::UnknownTable(name.to_string()))?;
        let parents = self.metadata.parents_of(name);
        let primary = parents.first();

        // Which parent each new row belongs to.
        let sources: Vec<Source> = match primary {
            None => {
                let rows = ((model.real_rows as f64 * scale).round() as usize).max(1);
                vec![Source::Unlinked; rows]
            }
            Some(relationship) => {
                let parent_name = &relationship.parent_table_name;
                let link = find_link(fitted, parent_name, name, &relationship.child_foreign_key)?;
                let parent = sampled
                    .get(parent_name)
                    .ok_or_else(|| SynthError::UnknownTable(parent_name.clone()))?;
                let counts = sampled_counts(parent, link)?;
                let mut sources: Vec<Source> = counts
                    .iter()
                    .enumerate()
                    .flat_map(|(row, count)| {
                        std::iter::repeat_n(Source::Parent(row), *count as usize)
                    })
                    .collect();
                let share = model
                    .null_foreign_keys
                    .get(&relationship.child_foreign_key)
                    .copied()
                    .unwrap_or(0.0);
                if share > 0.0 {
                    // Linked rows are the rest, so the missing share holds in the output.
                    let unlinked =
                        (sources.len() as f64 * share / (1.0 - share).max(1e-9)).round() as usize;
                    sources.extend(std::iter::repeat_n(Source::Unlinked, unlinked));
                }
                sources
            }
        };

        let link_parent = primary
            .map(|relationship| {
                let link = find_link(
                    fitted,
                    &relationship.parent_table_name,
                    name,
                    &relationship.child_foreign_key,
                )?;
                let parent = sampled
                    .get(&relationship.parent_table_name)
                    .ok_or_else(|| {
                        SynthError::UnknownTable(relationship.parent_table_name.clone())
                    })?;
                Ok::<_, SynthError>((link, parent))
            })
            .transpose()?;

        let table_seed = |attempt: u64| {
            SynthRng::keyed_path(seed, "hma-table", &[table_index, attempt]).next_u64()
        };

        // Draws rows, then replaces any that break a rule.
        let mut sources = sources;
        let mut encoded = draw_rows(model, &sources, link_parent, table_seed(0), job)?;
        let mut modeled = model
            .constraints
            .reverse(model.processor.decode(&encoded)?, &self.custom)?;
        for attempt in 1..=MAX_ROW_RETRIES {
            let invalid = invalid_rows(model, &modeled, &self.custom, sources.len())?;
            if invalid.is_empty() {
                break;
            }
            job.check()?;
            let retry_sources: Vec<Source> = invalid.iter().map(|&row| sources[row]).collect();
            let redrawn = draw_rows(
                model,
                &retry_sources,
                link_parent,
                table_seed(attempt as u64),
                job,
            )?;
            replace_rows(&mut encoded, &invalid, &redrawn);
            modeled = model
                .constraints
                .reverse(model.processor.decode(&encoded)?, &self.custom)?;
        }
        let invalid = invalid_rows(model, &modeled, &self.custom, sources.len())?;
        if !invalid.is_empty() {
            job.note(format!(
                "Dropped {} '{name}' rows that couldn't meet its rules.",
                invalid.len()
            ));
            let bad: BTreeSet<usize> = invalid.into_iter().collect();
            let keep: Vec<usize> = (0..sources.len())
                .filter(|row| !bad.contains(row))
                .collect();
            if modeled.ncols() > 0 {
                modeled = modeled.take(&keep);
            }
            encoded = take_rows(&encoded, &keep);
            sources = keep.iter().map(|&row| sources[row]).collect();
        }

        let rows = sources.len();
        let generated = model.processor.generated_columns(
            rows,
            SynthRng::keyed_path(seed, "hma-generated", &[table_index]).next_u64(),
        )?;
        let meta = self.metadata.table(name)?;
        let mut columns = Vec::with_capacity(meta.columns.len());
        for column_name in meta.columns.keys() {
            let column = match modeled.get(column_name) {
                Some(column) => column.clone(),
                None => generated
                    .iter()
                    .find(|column| column.name == *column_name)
                    .cloned()
                    .ok_or_else(|| SynthError::UnknownColumn(column_name.clone()))?,
            };
            columns.push(column);
        }
        let mut table = Table::new(columns)?;

        // Links rows to their parents' new keys.
        if let Some(relationship) = primary {
            let parent = sampled
                .get(&relationship.parent_table_name)
                .ok_or_else(|| SynthError::UnknownTable(relationship.parent_table_name.clone()))?;
            let keys = key_labels(&parent.table, &relationship.parent_primary_key)?;
            let values = sources
                .iter()
                .map(|source| match source {
                    Source::Parent(row) => keys[*row].clone(),
                    Source::Unlinked => None,
                })
                .collect();
            table.set_column(Column::new(
                &relationship.child_foreign_key,
                ColumnData::Str(values),
            ))?;
        }
        for (position, relationship) in parents.iter().enumerate().skip(1) {
            let parent = sampled
                .get(&relationship.parent_table_name)
                .ok_or_else(|| SynthError::UnknownTable(relationship.parent_table_name.clone()))?;
            let link = find_link(
                fitted,
                &relationship.parent_table_name,
                name,
                &relationship.child_foreign_key,
            )?;
            let share = model
                .null_foreign_keys
                .get(&relationship.child_foreign_key)
                .copied()
                .unwrap_or(0.0);
            let mut rng =
                SynthRng::keyed_path(seed, "hma-secondary", &[table_index, position as u64]);
            let values = assign_secondary(
                rows,
                &sampled_counts(parent, link)?,
                &key_labels(&parent.table, &relationship.parent_primary_key)?,
                share,
                &mut rng,
            );
            table.set_column(Column::new(
                &relationship.child_foreign_key,
                ColumnData::Str(values),
            ))?;
        }
        Ok(SampledTable { table, encoded })
    }

    /// Saves to a file. Custom rule code isn't saved: register it again after loading.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let saved = SavedMulti {
            metadata_json: self.metadata.to_json()?,
            config: self.config.clone(),
            rules: self.rules.clone(),
            seed: self.seed,
            fitted: self.fitted.clone(),
            fingerprints: self.fingerprints.clone(),
        };
        persist::write(path.as_ref(), persist::Kind::MultiTable, &saved)
    }

    /// Loads from a file written by [`MultiSynthesizer::save`]. Loading can't run code.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let saved: SavedMulti = persist::read(path.as_ref(), persist::Kind::MultiTable)?;
        Ok(Self {
            metadata: Metadata::from_json(&saved.metadata_json)?,
            config: saved.config,
            rules: saved.rules,
            seed: saved.seed,
            custom: CustomRegistry::new(),
            fitted: saved.fitted,
            fingerprints: saved.fingerprints,
        })
    }
}

fn check_parametric(table: &str, settings: &GaussianCopulaConfig) -> Result<()> {
    let kde = settings.default_distribution == DistributionKind::GaussianKde
        || settings
            .numerical_distributions
            .values()
            .any(|kind| *kind == DistributionKind::GaussianKde);
    if kde {
        return Err(SynthError::Config(format!(
            "table '{table}' uses gaussian_kde, which isn't available for multi-table models. Choose beta, truncnorm, norm, uniform or gamma."
        )));
    }
    Ok(())
}

fn find_link<'a>(
    fitted: &'a BTreeMap<String, FittedTable>,
    parent: &str,
    child: &str,
    foreign_key: &str,
) -> Result<&'a ChildLink> {
    fitted
        .get(parent)
        .and_then(|table| {
            table
                .links
                .iter()
                .find(|link| link.child == child && link.foreign_key == foreign_key)
        })
        .ok_or_else(|| {
            SynthError::Metadata(format!(
                "there's no fitted link from '{parent}' to '{child}.{foreign_key}'"
            ))
        })
}

/// How many children each sampled parent row asks for.
fn sampled_counts(parent: &SampledTable, link: &ChildLink) -> Result<Vec<u64>> {
    let column = encoded_column(&parent.encoded, &link.count_column)?;
    Ok(column
        .iter()
        .map(|position| {
            let index =
                (position.round().max(0.0) as usize).min(link.count_values.len().saturating_sub(1));
            link.count_values.get(index).copied().unwrap_or(0)
        })
        .collect())
}

fn encoded_column<'a>(encoded: &'a Encoded, name: &str) -> Result<&'a [f64]> {
    encoded
        .columns
        .iter()
        .find(|column| column.name == name)
        .map(|column| column.values.as_slice())
        .ok_or_else(|| SynthError::UnknownColumn(name.to_string()))
}

/// Rows per unit of parallel work. Fixed, so random streams don't depend on threads.
const PARENT_CHUNK: usize = 512;

/// Draws one encoded row per source, in order.
fn draw_rows(
    model: &FittedTable,
    sources: &[Source],
    link_parent: Option<(&ChildLink, &SampledTable)>,
    seed: u64,
    job: &Job,
) -> Result<Encoded> {
    let width = model.model.width();
    let unlinked: Vec<usize> = (0..sources.len())
        .filter(|row| sources[*row] == Source::Unlinked)
        .collect();
    let free = model.model.sample(unlinked.len(), &[], seed, job)?;

    let mut scores: Vec<Vec<f64>> = vec![vec![0.0; sources.len()]; width];
    if let Some((link, parent)) = link_parent {
        let linked: Vec<(usize, usize)> = sources
            .iter()
            .enumerate()
            .filter_map(|(row, source)| match source {
                Source::Parent(parent_row) => Some((row, *parent_row)),
                Source::Unlinked => None,
            })
            .collect();
        let means: Vec<&[f64]> = link
            .mean_columns
            .iter()
            .map(|name| encoded_column(&parent.encoded, name))
            .collect::<Result<_>>()?;
        let log_scales: Vec<&[f64]> = link
            .scale_columns
            .iter()
            .map(|name| encoded_column(&parent.encoded, name))
            .collect::<Result<_>>()?;
        let factors: Vec<&[f64]> = link
            .factor_columns
            .iter()
            .map(|name| encoded_column(&parent.encoded, name))
            .collect::<Result<_>>()?;
        let chunks: Vec<&[(usize, usize)]> = linked.chunks(PARENT_CHUNK).collect();
        let drawn: Vec<Vec<(usize, Vec<f64>)>> = chunks
            .par_iter()
            .enumerate()
            .map(|(chunk_index, chunk)| {
                let mut rng = SynthRng::keyed_path(seed, "hma-children", &[chunk_index as u64]);
                let mut noise = Vec::with_capacity(width);
                let mut current: Option<(usize, ChildModel)> = None;
                chunk
                    .iter()
                    .map(|&(row, parent_row)| {
                        if current.as_ref().is_none_or(|(p, _)| *p != parent_row) {
                            let at = |columns: &[&[f64]]| -> Vec<f64> {
                                columns.iter().map(|column| column[parent_row]).collect()
                            };
                            let ratios = at(&factors);
                            let child_model = ChildModel::new(
                                at(&means),
                                &at(&log_scales),
                                (!ratios.is_empty()).then_some(ratios.as_slice()),
                                link.shared_factor.as_ref(),
                            );
                            current = Some((parent_row, child_model));
                        }
                        let (_, child_model) = current.as_ref().expect("set just above");
                        (row, child_model.draw(&mut rng, &mut noise))
                    })
                    .collect()
            })
            .collect();
        for chunk in drawn {
            for (row, values) in chunk {
                for (column, value) in scores.iter_mut().zip(values) {
                    column[row] = value;
                }
            }
        }
    }
    let mut encoded = model.model.decode_normal_scores(&scores, sources.len());
    // Rows with no parent come from the table's own model.
    for (slot, column) in encoded.columns.iter_mut().zip(&free.columns) {
        for (position, row) in unlinked.iter().enumerate() {
            slot.values[*row] = column.values[position];
        }
    }
    Ok(encoded)
}

/// The rows that break a rule. With no modeled columns, no rule can apply.
fn invalid_rows(
    model: &FittedTable,
    modeled: &Table,
    custom: &CustomRegistry,
    rows: usize,
) -> Result<Vec<usize>> {
    if modeled.ncols() == 0 {
        return Ok(Vec::new());
    }
    let valid = model.constraints.is_valid(modeled, custom)?;
    Ok((0..rows).filter(|row| !valid[*row]).collect())
}

fn replace_rows(encoded: &mut Encoded, rows: &[usize], replacements: &Encoded) {
    for (column, replacement) in encoded.columns.iter_mut().zip(&replacements.columns) {
        for (position, row) in rows.iter().enumerate() {
            column.values[*row] = replacement.values[position];
        }
    }
}

fn take_rows(encoded: &Encoded, rows: &[usize]) -> Encoded {
    Encoded {
        columns: encoded
            .columns
            .iter()
            .map(|column| EncodedColumn {
                name: column.name.clone(),
                kind: column.kind.clone(),
                values: rows.iter().map(|row| column.values[*row]).collect(),
            })
            .collect(),
        rows: rows.len(),
    }
}

/// Assigns a child's other parents so each parent gets about the children it asked
/// for (decision D-023). Spare rows go to parents in proportion to their counts.
fn assign_secondary(
    rows: usize,
    counts: &[u64],
    keys: &[Option<String>],
    missing_share: f64,
    rng: &mut SynthRng,
) -> Vec<Option<String>> {
    let linked = rows - (rows as f64 * missing_share).round() as usize;
    let weights: Vec<f64> = counts.iter().map(|count| *count as f64).collect();
    let mut pool: Vec<usize> = counts
        .iter()
        .enumerate()
        .flat_map(|(row, count)| std::iter::repeat_n(row, *count as usize))
        .collect();
    rng.shuffle(&mut pool);
    pool.truncate(linked);
    while pool.len() < linked && !keys.is_empty() {
        pool.push(rng.weighted_index(&weights));
    }
    let mut assigned: Vec<Option<String>> = pool.into_iter().map(|row| keys[row].clone()).collect();
    assigned.resize(rows, None);
    rng.shuffle(&mut assigned);
    assigned
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{actual} != {expected} (tolerance {tolerance})"
        );
    }

    fn prior(within: &[Vec<f64>], weight: f64) -> LinkPrior {
        LinkPrior {
            within: Square::from_rows(within),
            weight,
            share_correlation: false,
        }
    }

    #[test]
    fn parents_with_many_children_keep_their_own_parameters() {
        let mut rng = SynthRng::new(1);
        let rows: Vec<Vec<f64>> = (0..5000)
            .map(|_| {
                let (a, b) = (rng.normal(), rng.normal());
                vec![1.0 + 2.0 * a, -1.0 + 0.5 * (0.6 * a + 0.8 * b)]
            })
            .collect();
        let within = [vec![1.0, 0.0], vec![0.0, 1.0]];
        let parameters = parent_parameters(&rows, &[1.0, -1.0], &prior(&within, 1.0));
        close(parameters[0], 1.0, 1e-12);
        close(parameters[1], -1.0, 1e-12);
        close(parameters[2].exp(), 2.0, 0.1);
        close(parameters[3].exp(), 0.5, 0.05);
        // Correlation .6: its factor's ratio is .6 / .8 = .75.
        close(parameters[4], 0.75, 0.05);
    }

    #[test]
    fn a_parent_with_no_children_gets_the_shared_spread() {
        let within = [vec![4.0, 0.0], vec![0.0, 1.0]];
        let parameters = parent_parameters(&[], &[0.5, -0.5], &prior(&within, 1.0));
        close(parameters[0], 0.5, 1e-12);
        close(parameters[2].exp(), 2.0, 1e-9);
        close(parameters[3].exp(), 1.0, 1e-9);
    }

    #[test]
    fn a_single_child_gives_a_valid_model_rather_than_a_singular_one() {
        let within = [vec![1.0, 0.5], vec![0.5, 1.0]];
        let parameters = parent_parameters(&[vec![3.0, 3.0]], &[1.5, 1.5], &prior(&within, 1.0));
        // No scatter from one row, so the spread is half the prior's variance.
        close(parameters[2].exp(), 0.5f64.sqrt(), 1e-9);
        assert!(parameters.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn a_parent_with_fewer_children_than_columns_stays_finite() {
        let width = 6;
        let mut within = vec![vec![0.0; width]; width];
        for (i, row) in within.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        let rows = vec![vec![1.0; width], vec![-1.0; width]];
        let parameters = parent_parameters(&rows, &vec![0.0; width], &prior(&within, 1.0));
        assert_eq!(parameters.len(), 2 * width + width * (width - 1) / 2);
        assert!(parameters.iter().all(|value| value.is_finite()));
    }

    /// Children of parents whose level is `slope × attribute + effect`.
    fn hierarchical_fixture(
        parents: usize,
        children_each: usize,
        slope: f64,
        effect_std: f64,
        seed: u64,
    ) -> (Vec<f64>, Vec<f64>, Vec<Vec<Vec<f64>>>) {
        let mut rng = SynthRng::new(seed);
        let mut attributes = Vec::new();
        let mut true_levels = Vec::new();
        let mut children = Vec::new();
        for _ in 0..parents {
            let attribute = rng.normal();
            let level = slope * attribute + effect_std * rng.normal();
            attributes.push(attribute);
            true_levels.push(level);
            children.push(
                (0..children_each)
                    .map(|_| vec![level + rng.normal()])
                    .collect(),
            );
        }
        (attributes, true_levels, children)
    }

    #[test]
    fn levels_are_closer_to_the_truth_than_raw_child_means() {
        let (attributes, truth, children) = hierarchical_fixture(2000, 3, 1.0, 0.3, 2);
        let within = Square::from_rows(&[vec![1.0]]);
        let levels = parent_levels(&[&attributes], &children, &within);
        let error = |estimate: &dyn Fn(usize) -> f64| -> f64 {
            (0..truth.len())
                .map(|p| (estimate(p) - truth[p]).powi(2))
                .sum::<f64>()
                / truth.len() as f64
        };
        let raw_means: Vec<f64> = children
            .iter()
            .map(|rows| scatter_mean(rows, 1)[0])
            .collect();
        let hierarchical = error(&|p| levels[p][0]);
        let raw = error(&|p| raw_means[p]);
        // Raw means carry 1/3 of noise. Pooling with a good prediction removes most of it.
        close(raw, 1.0 / 3.0, 0.03);
        assert!(hierarchical < raw * 0.5, "{hierarchical} vs {raw}");
    }

    #[test]
    fn a_childless_parent_gets_what_its_attributes_predict() {
        let (mut attributes, _, mut children) = hierarchical_fixture(2000, 5, 2.0, 0.1, 3);
        attributes.push(1.5);
        children.push(Vec::new());
        let within = Square::from_rows(&[vec![1.0]]);
        let levels = parent_levels(&[&attributes], &children, &within);
        close(levels[2000][0], 3.0, 0.15);
    }

    #[test]
    fn with_no_predictors_levels_still_pool_toward_the_overall_mean() {
        let children = vec![vec![vec![4.0]], vec![vec![-4.0]], Vec::new()];
        let within = Square::from_rows(&[vec![1.0]]);
        let levels = parent_levels(&[], &children, &within);
        close(levels[2][0], 0.0, 0.05);
        // One child can't fully be trusted, but real spread between parents means it counts.
        assert!(levels[0][0] > 1.0 && levels[0][0] < 4.0, "{}", levels[0][0]);
    }

    #[test]
    fn constant_or_repeated_predictors_do_not_break_the_prediction() {
        let (attributes, _, children) = hierarchical_fixture(200, 3, 1.0, 0.1, 4);
        let flat = vec![7.0; 200];
        let within = Square::from_rows(&[vec![1.0]]);
        let levels = parent_levels(&[&flat, &attributes, &attributes], &children, &within);
        assert!(levels.iter().flatten().all(|value| value.is_finite()));
    }

    #[test]
    fn parameters_round_trip_through_a_child_model() {
        // Correlation .6 has factor rows [1] and [.6, .8], with ratio .75.
        let model = ChildModel::new(
            vec![1.0, -1.0],
            &[2f64.ln(), 0.5f64.ln()],
            Some(&[0.75]),
            None,
        );
        close(model.factor[0], 1.0, 1e-12);
        close(model.factor[2], 0.6, 1e-12);
        close(model.factor[3], 0.8, 1e-12);
        let mut rng = SynthRng::new(2);
        let mut noise = Vec::new();
        let rows: Vec<Vec<f64>> = (0..100_000)
            .map(|_| model.draw(&mut rng, &mut noise))
            .collect();
        let (mean, sum) = scatter(&rows, 2);
        close(mean[0], 1.0, 0.03);
        close(mean[1], -1.0, 0.01);
        let n = rows.len() as f64;
        close((sum[0] / n).sqrt(), 2.0, 0.03);
        close((sum[3] / n).sqrt(), 0.5, 0.01);
        close(sum[2] / n / (2.0 * 0.5), 0.6, 0.02);
    }

    #[test]
    fn any_real_parameters_give_a_valid_child_model() {
        // Wild values, as a sampled parameter might have.
        let model = ChildModel::new(
            vec![1e3, -1e3, 0.0],
            &[-5.0, 5.0, 0.0],
            Some(&[1e6, -1e6, 1e-6]),
            None,
        );
        let mut rng = SynthRng::new(3);
        let mut noise = Vec::new();
        for _ in 0..100 {
            assert!(
                model
                    .draw(&mut rng, &mut noise)
                    .iter()
                    .all(|value| value.is_finite())
            );
        }
        // Rows stay at unit length, which is what makes this a valid correlation.
        for i in 0..3 {
            let norm: f64 = (0..=i).map(|j| model.factor[i * 3 + j].powi(2)).sum();
            close(norm, 1.0, 1e-9);
        }
    }

    #[test]
    fn a_shared_factor_is_used_when_parameters_have_no_correlation() {
        let shared = Square::from_rows(&[vec![1.0, 0.0], vec![0.6, 0.8]]);
        let model = ChildModel::new(vec![0.0, 0.0], &[0.0, 0.0], None, Some(&shared));
        close(model.factor[2], 0.6, 1e-12);
    }

    #[test]
    fn secondary_parents_are_assigned_by_their_counts() {
        let keys: Vec<Option<String>> = (0..3).map(|i| Some(format!("p{i}"))).collect();
        let mut rng = SynthRng::new(4);
        let assigned = assign_secondary(6, &[1, 2, 3], &keys, 0.0, &mut rng);
        let count_of = |key: &str| {
            assigned
                .iter()
                .filter(|a| a.as_deref() == Some(key))
                .count()
        };
        assert_eq!(count_of("p0"), 1);
        assert_eq!(count_of("p1"), 2);
        assert_eq!(count_of("p2"), 3);
    }

    #[test]
    fn secondary_assignment_handles_shortfalls_and_missing_shares() {
        let keys: Vec<Option<String>> = (0..2).map(|i| Some(format!("p{i}"))).collect();
        let mut rng = SynthRng::new(5);
        let assigned = assign_secondary(10, &[1, 1], &keys, 0.0, &mut rng);
        assert_eq!(assigned.iter().flatten().count(), 10);
        let assigned = assign_secondary(10, &[5, 5], &keys, 0.3, &mut rng);
        assert_eq!(assigned.iter().filter(|a| a.is_none()).count(), 3);
        // No parents at all: every value is missing rather than a crash.
        let assigned = assign_secondary(3, &[], &[], 0.0, &mut rng);
        assert_eq!(assigned.iter().filter(|a| a.is_none()).count(), 3);
    }
}
