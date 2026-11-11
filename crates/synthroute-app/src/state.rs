//! What the app knows about the open project, and how it's saved between sessions.
//!
//! Projects keep paths to data, not copies of it. Reopening a project reads its files
//! again, and tells the user if one has moved or changed.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Arc;

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use synthroute::arena::ArenaReport;
use synthroute::{
    CategoryEncoding, CommonOptions, Constraint, CopulaGanConfig, CtganConfig, Dataset,
    DistributionKind, GaussianCopulaConfig, HmaConfig, Metadata, ModelConfig, MultiSynthesizer,
    ParConfig, RuleSuggestion, SequentialSynthesizer, Synthesizer, Table, TvaeConfig,
};
use synthroute_core::pii_radar::PiiFinding;
use synthroute_eval::{
    ColumnComparison, DiagnosticReport, Hint, PairGrid, PrivacyAudit, QualityReport,
    SequentialReport,
};

/// The steps of the route, in order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Screen {
    Home,
    Data,
    Schema,
    Rules,
    Train,
    Generate,
    Evaluate,
    Arena,
    History,
    Settings,
}

impl Screen {
    /// The route's stations.
    pub const ROUTE: [Screen; 6] = [
        Screen::Data,
        Screen::Schema,
        Screen::Rules,
        Screen::Train,
        Screen::Generate,
        Screen::Evaluate,
    ];

    pub fn title(self) -> &'static str {
        match self {
            Screen::Home => "Projects",
            Screen::Data => "Data",
            Screen::Schema => "Schema",
            Screen::Rules => "Rules",
            Screen::Train => "Train",
            Screen::Generate => "Generate",
            Screen::Evaluate => "Evaluate",
            Screen::Arena => "Arena",
            Screen::History => "History",
            Screen::Settings => "Settings",
        }
    }
}

/// How often a column's values are missing or repeated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColumnProfile {
    pub name: String,
    pub missing: usize,
    pub distinct: usize,
}

/// A table loaded from a file.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedTable {
    pub path: PathBuf,
    pub table: Table,
    pub fingerprint: String,
    pub profile: Vec<ColumnProfile>,
}

/// Measures each column of a table.
pub fn profile(table: &Table) -> Vec<ColumnProfile> {
    table
        .columns()
        .iter()
        .map(|column| {
            let labels = column.data.as_labels();
            ColumnProfile {
                name: column.name.clone(),
                missing: labels.iter().filter(|label| label.is_none()).count(),
                distinct: labels.iter().flatten().collect::<BTreeSet<_>>().len(),
            }
        })
        .collect()
}

/// A rule suggestion, the table it's for, and whether the user has ticked it.
#[derive(Debug, Clone, PartialEq)]
pub struct SuggestionRow {
    pub table: String,
    pub suggestion: RuleSuggestion,
    pub selected: bool,
}

/// Which model to train.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ModelChoice {
    GaussianCopula,
    MultiTable,
    Tvae,
    Ctgan,
    CopulaGan,
    Par,
}

impl ModelChoice {
    /// The models that fit a project with this many tables. A table of sequences needs
    /// the sequential model, since the others would treat its rows as unrelated.
    pub fn available(tables: usize, sequential: bool) -> &'static [ModelChoice] {
        if tables > 1 {
            &[ModelChoice::MultiTable]
        } else if sequential {
            &[ModelChoice::Par]
        } else {
            &[
                ModelChoice::GaussianCopula,
                ModelChoice::Tvae,
                ModelChoice::Ctgan,
                ModelChoice::CopulaGan,
            ]
        }
    }

    /// True for the models that follow a table's rules. Linked tables and sequences
    /// don't use them.
    pub fn uses_rules(self) -> bool {
        matches!(
            self,
            ModelChoice::GaussianCopula
                | ModelChoice::Tvae
                | ModelChoice::Ctgan
                | ModelChoice::CopulaGan
        )
    }

    pub fn title(self) -> &'static str {
        match self {
            ModelChoice::GaussianCopula => "Gaussian copula",
            ModelChoice::MultiTable => "Linked tables (HMA)",
            ModelChoice::Tvae => "TVAE",
            ModelChoice::Ctgan => "CTGAN",
            ModelChoice::CopulaGan => "CopulaGAN (experimental)",
            ModelChoice::Par => "PAR",
        }
    }

    /// The name this model has in arena results.
    pub fn arena_name(self) -> &'static str {
        match self {
            ModelChoice::CopulaGan => "CopulaGAN",
            other => other.title(),
        }
    }

    /// What the model is good for, in plain words.
    pub fn description(self) -> &'static str {
        match self {
            ModelChoice::GaussianCopula => {
                "A fast statistical model, and the best place to start. It learns each column's shape and how columns move together. It trains in seconds."
            }
            ModelChoice::MultiTable => {
                "Learns each table, and how each parent row shapes its child rows: how many there are, and what they look like. Works best with a few tables and one or two levels of links."
            }
            ModelChoice::Tvae => {
                "A neural network. It can learn patterns a straight line can't, such as a category with its own peak in a number, and it takes longer to train: seconds for small tables, many minutes for large ones."
            }
            ModelChoice::Ctgan => {
                "Two neural networks that compete: one makes rows and the other spots fakes. It's good with rare categories and many-peaked numbers, and it's usually the slowest to train."
            }
            ModelChoice::CopulaGan => {
                "CTGAN, after first reshaping each number through its own learned distribution. Experimental, so compare it against CTGAN before relying on it."
            }
            ModelChoice::Par => {
                "A neural network for ordered rows. It learns each row from the one before it, how long sequences run, and how each sequence's fixed details shape it."
            }
        }
    }

    /// Whether this model can hold back rows to test for memorization.
    pub fn supports_holdout(self) -> bool {
        !matches!(self, ModelChoice::MultiTable | ModelChoice::Par)
    }

    /// Whether rules apply to this model.
    pub fn supports_rules(self) -> bool {
        self != ModelChoice::Par
    }

    /// Whether this model learns a kernel density shape.
    pub fn allows_kernel_density(self) -> bool {
        self != ModelChoice::MultiTable
    }

    /// Whether this model learns a distribution for each number.
    pub fn uses_column_shapes(self) -> bool {
        matches!(
            self,
            ModelChoice::GaussianCopula | ModelChoice::MultiTable | ModelChoice::CopulaGan
        )
    }

    /// Whether this model offers a choice of how to encode categories.
    pub fn uses_category_encodings(self) -> bool {
        matches!(self, ModelChoice::GaussianCopula | ModelChoice::MultiTable)
    }
}

/// TVAE's settings on the Train screen.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TvaeSettings {
    pub epochs: usize,
    pub batch_size: usize,
    pub latent_size: usize,
    /// Layer sizes, as typed: numbers separated by commas.
    pub encoder_layers: String,
    pub decoder_layers: String,
    pub learning_rate: f64,
    pub l2scale: f64,
    pub loss_factor: f64,
    /// Kept apart from the shared setting, since this model's documented default differs.
    pub enforce_rounding: bool,
}

impl Default for TvaeSettings {
    fn default() -> Self {
        let defaults = TvaeConfig::default();
        Self {
            epochs: defaults.epochs,
            batch_size: defaults.batch_size,
            latent_size: defaults.latent_size,
            encoder_layers: layers_text(&defaults.encoder_layers),
            decoder_layers: layers_text(&defaults.decoder_layers),
            learning_rate: defaults.learning_rate,
            l2scale: defaults.l2scale,
            loss_factor: defaults.loss_factor,
            enforce_rounding: defaults.common.enforce_rounding,
        }
    }
}

/// What the Arena screen sets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ArenaSettings {
    pub models: BTreeSet<ModelChoice>,
    /// For the neural models.
    pub epochs: usize,
    /// 0 for no limit.
    pub budget_minutes: u64,
    pub holdout_share: f64,
}

impl Default for ArenaSettings {
    fn default() -> Self {
        Self {
            models: [
                ModelChoice::GaussianCopula,
                ModelChoice::Tvae,
                ModelChoice::Ctgan,
            ]
            .into_iter()
            .collect(),
            epochs: 100,
            budget_minutes: 0,
            holdout_share: 0.2,
        }
    }
}

/// PAR's settings on the Train screen.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ParSettings {
    pub epochs: usize,
    pub sample_size: usize,
    /// 0 trains on whole sequences.
    pub segment_size: usize,
    pub hidden_size: usize,
    pub learning_rate: f64,
    pub batch_size: usize,
    /// Columns that stay the same through a sequence, by table.
    pub context: BTreeMap<String, BTreeSet<String>>,
}

impl Default for ParSettings {
    fn default() -> Self {
        let defaults = ParConfig::default();
        Self {
            epochs: defaults.epochs,
            sample_size: defaults.sample_size,
            segment_size: 0,
            hidden_size: defaults.hidden_size,
            learning_rate: defaults.learning_rate,
            batch_size: defaults.batch_size,
            context: BTreeMap::new(),
        }
    }
}

/// CTGAN's settings on the Train screen, which CopulaGAN shares.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CtganSettings {
    pub epochs: usize,
    pub batch_size: usize,
    pub pac: usize,
    pub embedding_dim: usize,
    /// Layer sizes, as typed: numbers separated by commas.
    pub generator_layers: String,
    pub discriminator_layers: String,
    pub generator_learning_rate: f64,
    pub discriminator_learning_rate: f64,
    pub generator_decay: f64,
    pub discriminator_decay: f64,
    pub discriminator_steps: usize,
    pub log_frequency: bool,
}

/// Layer sizes as text, for a settings field.
fn layers_text(sizes: &[usize]) -> String {
    sizes
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}

impl Default for CtganSettings {
    fn default() -> Self {
        let defaults = CtganConfig::default();
        Self {
            epochs: defaults.epochs,
            batch_size: defaults.batch_size,
            pac: defaults.pac,
            embedding_dim: defaults.embedding_dim,
            generator_layers: layers_text(&defaults.generator_layers),
            discriminator_layers: layers_text(&defaults.discriminator_layers),
            generator_learning_rate: defaults.generator_learning_rate,
            discriminator_learning_rate: defaults.discriminator_learning_rate,
            generator_decay: defaults.generator_decay,
            discriminator_decay: defaults.discriminator_decay,
            discriminator_steps: defaults.discriminator_steps,
            log_frequency: defaults.log_frequency,
        }
    }
}

/// Reads layer sizes typed as numbers separated by commas.
pub fn parse_layers(text: &str) -> Option<Vec<usize>> {
    let sizes: Option<Vec<usize>> = text
        .split(',')
        .map(|part| part.trim().parse().ok().filter(|size| *size > 0))
        .collect();
    sizes.filter(|sizes| !sizes.is_empty())
}

/// Everything the Train screen sets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainSettings {
    pub model: ModelChoice,
    pub default_distribution: DistributionKind,
    /// Column shapes, by table and then by column.
    pub numerical_distributions: BTreeMap<String, BTreeMap<String, DistributionKind>>,
    /// Category encodings, by table and then by column.
    pub category_encodings: BTreeMap<String, BTreeMap<String, CategoryEncoding>>,
    pub enforce_min_max: bool,
    pub enforce_rounding: bool,
    pub locales: String,
    /// Columns that keep repeats with fake values, by table.
    pub pseudo_anonymized: BTreeMap<String, BTreeSet<String>>,
    /// Share of rows held back to test for memorization. 0 holds back nothing.
    pub holdout_share: f64,
    pub seed: u64,
    /// Use one correlation for all of a table's children, which needs fewer columns.
    pub share_child_correlation: bool,
    pub max_extended_columns: usize,
    pub tvae: TvaeSettings,
    pub ctgan: CtganSettings,
    pub par: ParSettings,
}

impl Default for TrainSettings {
    fn default() -> Self {
        Self {
            model: ModelChoice::GaussianCopula,
            default_distribution: DistributionKind::Beta,
            numerical_distributions: BTreeMap::new(),
            category_encodings: BTreeMap::new(),
            enforce_min_max: true,
            enforce_rounding: true,
            locales: "en_US".to_string(),
            pseudo_anonymized: BTreeMap::new(),
            holdout_share: 0.2,
            seed: 0,
            share_child_correlation: false,
            max_extended_columns: HmaConfig::default().max_extended_columns,
            tvae: TvaeSettings::default(),
            ctgan: CtganSettings::default(),
            par: ParSettings::default(),
        }
    }
}

impl TrainSettings {
    /// What stops these settings from training, if anything.
    pub fn problem(&self) -> Option<String> {
        let layers = match self.model {
            ModelChoice::Tvae => vec![
                ("Encoder layers", &self.tvae.encoder_layers),
                ("Decoder layers", &self.tvae.decoder_layers),
            ],
            ModelChoice::Ctgan | ModelChoice::CopulaGan => vec![
                ("Generator layers", &self.ctgan.generator_layers),
                ("Discriminator layers", &self.ctgan.discriminator_layers),
            ],
            _ => return None,
        };
        for (name, text) in layers {
            if parse_layers(text).is_none() {
                return Some(format!(
                    "{name} must be whole numbers above 0, separated by commas, like 128, 128."
                ));
            }
        }
        if self.model != ModelChoice::Tvae {
            let (batch, pack) = (self.ctgan.batch_size, self.ctgan.pac.max(1));
            if batch == 0 || !batch.is_multiple_of(2) || !batch.is_multiple_of(pack) {
                return Some(format!(
                    "The batch size must be even and divisible by the pack size, {pack}."
                ));
            }
        }
        None
    }

    /// The library settings for a sequential model.
    pub fn par_config(&self, table: &str) -> ParConfig {
        let par = &self.par;
        ParConfig {
            common: self.common_options(table, self.enforce_rounding),
            context_columns: par
                .context
                .get(table)
                .map(|columns| columns.iter().cloned().collect())
                .unwrap_or_default(),
            epochs: par.epochs,
            sample_size: par.sample_size,
            segment_size: (par.segment_size > 0).then_some(par.segment_size),
            hidden_size: par.hidden_size,
            learning_rate: par.learning_rate,
            batch_size: par.batch_size,
        }
    }

    fn ctgan_config(&self, table: &str) -> CtganConfig {
        let ctgan = &self.ctgan;
        let defaults = CtganConfig::default();
        CtganConfig {
            common: self.common_options(table, self.enforce_rounding),
            epochs: ctgan.epochs,
            batch_size: ctgan.batch_size,
            pac: ctgan.pac,
            embedding_dim: ctgan.embedding_dim,
            generator_layers: parse_layers(&ctgan.generator_layers)
                .unwrap_or(defaults.generator_layers),
            discriminator_layers: parse_layers(&ctgan.discriminator_layers)
                .unwrap_or(defaults.discriminator_layers),
            generator_learning_rate: ctgan.generator_learning_rate,
            discriminator_learning_rate: ctgan.discriminator_learning_rate,
            generator_decay: ctgan.generator_decay,
            discriminator_decay: ctgan.discriminator_decay,
            discriminator_steps: ctgan.discriminator_steps,
            log_frequency: ctgan.log_frequency,
        }
    }

    fn common_options(&self, table: &str, enforce_rounding: bool) -> CommonOptions {
        CommonOptions {
            enforce_min_max_values: self.enforce_min_max,
            enforce_rounding,
            locales: self
                .locales
                .split(',')
                .map(|locale| locale.trim().to_string())
                .filter(|locale| !locale.is_empty())
                .collect(),
            pseudo_anonymized_columns: self
                .pseudo_anonymized
                .get(table)
                .cloned()
                .unwrap_or_default(),
        }
    }

    fn tvae_config(&self, table: &str) -> TvaeConfig {
        let tvae = &self.tvae;
        let defaults = TvaeConfig::default();
        TvaeConfig {
            common: self.common_options(table, tvae.enforce_rounding),
            epochs: tvae.epochs,
            batch_size: tvae.batch_size,
            latent_size: tvae.latent_size,
            encoder_layers: parse_layers(&tvae.encoder_layers).unwrap_or(defaults.encoder_layers),
            decoder_layers: parse_layers(&tvae.decoder_layers).unwrap_or(defaults.decoder_layers),
            learning_rate: tvae.learning_rate,
            l2scale: tvae.l2scale,
            loss_factor: tvae.loss_factor,
        }
    }

    fn table_config(&self, table: &str) -> GaussianCopulaConfig {
        GaussianCopulaConfig {
            common: self.common_options(table, self.enforce_rounding),
            default_distribution: self.default_distribution,
            numerical_distributions: self
                .numerical_distributions
                .get(table)
                .cloned()
                .unwrap_or_default(),
            category_encodings: self
                .category_encodings
                .get(table)
                .cloned()
                .unwrap_or_default(),
        }
    }

    /// The library settings for a single-table model.
    pub fn model_config(&self, table: &str) -> ModelConfig {
        self.config_for(self.model, table)
    }

    /// The library settings for a given single-table model.
    pub fn config_for(&self, choice: ModelChoice, table: &str) -> ModelConfig {
        match choice {
            ModelChoice::Tvae => ModelConfig::Tvae(self.tvae_config(table)),
            ModelChoice::Ctgan => ModelConfig::Ctgan(self.ctgan_config(table)),
            ModelChoice::CopulaGan => ModelConfig::CopulaGan(CopulaGanConfig {
                ctgan: self.ctgan_config(table),
                default_distribution: self.default_distribution,
                numerical_distributions: self
                    .numerical_distributions
                    .get(table)
                    .cloned()
                    .unwrap_or_default(),
            }),
            _ => ModelConfig::GaussianCopula(self.table_config(table)),
        }
    }

    /// The library settings for a multi-table model.
    pub fn hma_config(&self, tables: &[String]) -> HmaConfig {
        HmaConfig {
            tables: tables
                .iter()
                .map(|table| (table.clone(), self.table_config(table)))
                .collect(),
            share_child_correlation: self.share_child_correlation,
            max_extended_columns: self.max_extended_columns,
            ..HmaConfig::default()
        }
    }
}

/// A condition being edited: a column and the text of its value.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConditionRow {
    pub column: String,
    pub value: String,
}

/// A category column and the shares to generate of it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RebalanceSettings {
    pub column: String,
    /// Each category's share, from 0 to 1. They're scaled to add up to 1.
    pub shares: BTreeMap<String, f64>,
}

/// Everything the Generate screen sets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GenerateSettings {
    pub rows: usize,
    /// For linked tables: multiplies the rows of tables with no parent.
    pub scale: f64,
    pub seed: u64,
    pub batch_size: usize,
    pub max_tries: usize,
    pub conditions: Vec<ConditionRow>,
    /// Category shares to generate, which replace `conditions` when set.
    pub rebalance: Option<RebalanceSettings>,
    /// For sequences: how many. 0 makes as many as the real data.
    pub sequences: usize,
    /// For sequences: a fixed length. 0 lets the model decide.
    pub sequence_length: usize,
}

impl Default for GenerateSettings {
    fn default() -> Self {
        Self {
            rows: 1000,
            scale: 1.0,
            seed: 0,
            batch_size: 0,
            max_tries: 100,
            conditions: Vec::new(),
            rebalance: None,
            sequences: 0,
            sequence_length: 0,
        }
    }
}

/// A trained model of either kind.
#[derive(Clone)]
pub enum ModelHandle {
    Single(Arc<Synthesizer>),
    Multi(Arc<MultiSynthesizer>),
    Sequential(Arc<SequentialSynthesizer>),
}

impl ModelHandle {
    pub fn name(&self) -> &'static str {
        match self {
            ModelHandle::Single(model) => model.parameters().name(),
            ModelHandle::Multi(_) => "Linked tables (HMA)",
            ModelHandle::Sequential(_) => "PAR",
        }
    }

    pub fn metadata(&self) -> Metadata {
        match self {
            ModelHandle::Single(model) => model.metadata(),
            ModelHandle::Multi(model) => model.metadata(),
            ModelHandle::Sequential(model) => model.metadata(),
        }
    }
}

/// A trained model and the real rows around it.
#[derive(Clone)]
pub struct TrainedModel {
    pub handle: ModelHandle,
    pub path: PathBuf,
    pub train: Dataset,
    pub holdout: Option<Dataset>,
    /// The share of rows held back when this model trained, for a recipe to repeat.
    pub holdout_share: f64,
}

impl TrainedModel {
    pub fn train_rows(&self) -> usize {
        self.train.values().map(Table::nrows).sum()
    }

    pub fn holdout_rows(&self) -> usize {
        self.holdout
            .iter()
            .flat_map(|data| data.values())
            .map(Table::nrows)
            .sum()
    }
}

/// All scores for one generated dataset.
#[derive(Debug, Clone, PartialEq)]
pub struct Scores {
    pub quality: QualityReport,
    pub diagnostic: DiagnosticReport,
    /// One audit per table with modeled columns.
    pub audits: Vec<(String, PrivacyAudit)>,
    pub hints: Vec<Hint>,
    /// Chart data, by table.
    pub comparisons: BTreeMap<String, Vec<ColumnComparison>>,
    pub pairs: BTreeMap<String, PairGrid>,
    /// Sequence lengths and per-sequence statistics, for a sequential model.
    pub sequential: Option<SequentialReport>,
}

/// One entry in a saved project's list of tables.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SavedTable {
    pub name: String,
    pub path: PathBuf,
    pub fingerprint: String,
}

/// What a project saves between sessions.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SavedProject {
    pub tables: Vec<SavedTable>,
    pub metadata: Option<Metadata>,
    pub rules: BTreeMap<String, Vec<Constraint>>,
    pub train: TrainSettings,
    pub generate: GenerateSettings,
    pub arena: ArenaSettings,
    pub model_path: Option<PathBuf>,
    pub synthetic_paths: BTreeMap<String, PathBuf>,
}

/// The open project.
pub struct Project {
    pub id: i64,
    pub name: String,
    pub tables: IndexMap<String, LoadedTable>,
    pub active_table: Option<String>,
    pub metadata: Metadata,
    pub findings: BTreeMap<String, Vec<PiiFinding>>,
    pub rules: BTreeMap<String, Vec<Constraint>>,
    pub suggestions: Vec<SuggestionRow>,
    pub train: TrainSettings,
    pub model: Option<TrainedModel>,
    /// True when the schema or rules changed after training.
    pub model_is_stale: bool,
    pub generate: GenerateSettings,
    pub arena: ArenaSettings,
    /// The last comparison's results.
    pub arena_report: Option<ArenaReport>,
    pub synthetic: Option<Dataset>,
    pub synthetic_paths: BTreeMap<String, PathBuf>,
    pub scores: Option<Scores>,
    pub chart_column: Option<String>,
    pub draft_rule: crate::screens::rules::DraftRule,
    /// Why the current schema can't be used, if so.
    pub schema_problem: Option<String>,
    /// Non-fatal problems from reopening the project, such as a moved file.
    pub open_notes: Vec<String>,
}

impl Project {
    pub fn empty(id: i64, name: String) -> Self {
        Self {
            id,
            name,
            tables: IndexMap::new(),
            active_table: None,
            metadata: Metadata::new(),
            findings: BTreeMap::new(),
            rules: BTreeMap::new(),
            suggestions: Vec::new(),
            train: TrainSettings::default(),
            model: None,
            model_is_stale: false,
            generate: GenerateSettings::default(),
            arena: ArenaSettings::default(),
            arena_report: None,
            synthetic: None,
            synthetic_paths: BTreeMap::new(),
            scores: None,
            chart_column: None,
            draft_rule: crate::screens::rules::DraftRule::default(),
            schema_problem: None,
            open_notes: Vec::new(),
        }
    }

    /// What's written to the database for this project.
    pub fn saved(&self) -> SavedProject {
        SavedProject {
            tables: self
                .tables
                .iter()
                .map(|(name, loaded)| SavedTable {
                    name: name.clone(),
                    path: loaded.path.clone(),
                    fingerprint: loaded.fingerprint.clone(),
                })
                .collect(),
            metadata: (!self.metadata.tables.is_empty()).then(|| self.metadata.clone()),
            rules: self.rules.clone(),
            train: self.train.clone(),
            generate: self.generate.clone(),
            arena: self.arena.clone(),
            model_path: self.model.as_ref().map(|model| model.path.clone()),
            synthetic_paths: self.synthetic_paths.clone(),
        }
    }

    /// The table with focus, or the first one.
    pub fn active_table_name(&self) -> Option<String> {
        self.active_table
            .clone()
            .filter(|name| self.tables.contains_key(name))
            .or_else(|| self.tables.keys().next().cloned())
    }

    /// All tables, as a dataset.
    pub fn dataset(&self) -> Dataset {
        self.tables
            .iter()
            .map(|(name, loaded)| (name.clone(), loaded.table.clone()))
            .collect()
    }

    /// Checks the schema against the data, and remembers any problem.
    pub fn check_schema(&mut self) {
        self.schema_problem = if self.metadata.tables.is_empty() {
            None
        } else {
            self.metadata
                .validate_data(&self.dataset())
                .err()
                .map(|error| error.to_string())
        };
    }

    /// Records that the schema or rules changed, so any model no longer matches.
    pub fn mark_changed(&mut self) {
        if self.model.is_some() {
            self.model_is_stale = true;
        }
    }

    pub fn has_data(&self) -> bool {
        !self.tables.is_empty()
    }

    /// Rules across all tables.
    pub fn rule_count(&self) -> usize {
        self.rules.values().map(Vec::len).sum()
    }

    /// The models that fit this project's tables and schema.
    pub fn available_models(&self) -> &'static [ModelChoice] {
        let sequential = self
            .metadata
            .tables
            .values()
            .any(|meta| meta.sequence_key.is_some());
        ModelChoice::available(self.tables.len(), sequential)
    }

    /// Uses the arena's epoch count for the neural model just picked from its results.
    pub fn apply_arena_epochs(&mut self) {
        let epochs = self.arena.epochs;
        match self.train.model {
            ModelChoice::Tvae => self.train.tvae.epochs = epochs,
            ModelChoice::Ctgan | ModelChoice::CopulaGan => self.train.ctgan.epochs = epochs,
            _ => {}
        }
    }

    /// True when the models this project can train follow rules: one table, without
    /// sequences.
    pub fn rules_apply(&self) -> bool {
        self.available_models()
            .iter()
            .any(|model| model.uses_rules())
    }

    /// Keeps the chosen model in step with the number of tables.
    pub fn settle_model_choice(&mut self) {
        let available = self.available_models();
        if !available.contains(&self.train.model) {
            self.train.model = available[0];
        }
    }

    /// Rows generated, across all tables.
    pub fn synthetic_rows(&self) -> usize {
        self.synthetic
            .iter()
            .flat_map(|data| data.values())
            .map(Table::nrows)
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use synthroute::Column;

    #[test]
    fn profile_counts_missing_and_distinct_values() {
        let table = Table::new(vec![Column::string(
            "a",
            vec![Some("x".into()), None, Some("x".into()), Some("y".into())],
        )])
        .unwrap();
        assert_eq!(
            profile(&table),
            vec![ColumnProfile {
                name: "a".to_string(),
                missing: 1,
                distinct: 2,
            }]
        );
    }

    #[test]
    fn saved_projects_round_trip_through_json() {
        let mut project = Project::empty(1, "P".to_string());
        project.train.seed = 42;
        project.train.holdout_share = 0.1;
        project.generate.rows = 77;
        project
            .rules
            .entry("t".to_string())
            .or_default()
            .push(Constraint::Inequality {
                low: "a".to_string(),
                high: "b".to_string(),
                strict: true,
            });
        let text = serde_json::to_string(&project.saved()).unwrap();
        let back: SavedProject = serde_json::from_str(&text).unwrap();
        assert_eq!(back, project.saved());
    }

    #[test]
    fn an_empty_saved_project_reads_with_defaults() {
        let saved: SavedProject = serde_json::from_str("{}").unwrap();
        assert_eq!(saved.train, TrainSettings::default());
        assert_eq!(saved.generate, GenerateSettings::default());
    }

    #[test]
    fn locale_text_is_split_and_trimmed() {
        let settings = TrainSettings {
            locales: " en_US, fr_CA ,".to_string(),
            ..TrainSettings::default()
        };
        assert_eq!(
            settings.model_config("t").common().locales,
            vec!["en_US", "fr_CA"]
        );
    }

    #[test]
    fn per_table_settings_reach_only_their_table() {
        let mut settings = TrainSettings::default();
        settings
            .numerical_distributions
            .entry("a".to_string())
            .or_default()
            .insert("x".to_string(), DistributionKind::Gamma);
        let config = settings.hma_config(&["a".to_string(), "b".to_string()]);
        assert_eq!(
            config.tables["a"].numerical_distributions["x"],
            DistributionKind::Gamma
        );
        assert!(config.tables["b"].numerical_distributions.is_empty());
    }

    #[test]
    fn the_model_choice_follows_the_table_count() {
        let mut project = Project::empty(1, "P".to_string());
        project.settle_model_choice();
        assert_eq!(project.train.model, ModelChoice::GaussianCopula);
        for name in ["a", "b"] {
            project.tables.insert(
                name.to_string(),
                LoadedTable {
                    path: PathBuf::new(),
                    table: Table::default(),
                    fingerprint: String::new(),
                    profile: Vec::new(),
                },
            );
        }
        project.settle_model_choice();
        assert_eq!(project.train.model, ModelChoice::MultiTable);
        project.tables.shift_remove("b");
        project.settle_model_choice();
        assert_eq!(project.train.model, ModelChoice::GaussianCopula);
    }

    #[test]
    fn route_stations_are_in_order() {
        assert_eq!(Screen::ROUTE[0], Screen::Data);
        assert_eq!(Screen::ROUTE[5], Screen::Evaluate);
    }
}
