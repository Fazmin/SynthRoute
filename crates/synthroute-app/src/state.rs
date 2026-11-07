//! What the app knows about the open project, and how it's saved between sessions.
//!
//! Projects keep paths to data, not copies of it. Reopening a project reads its files
//! again, and tells the user if one has moved or changed.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Arc;

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use synthroute::{
    CategoryEncoding, CommonOptions, Constraint, DistributionKind, GaussianCopulaConfig, Metadata,
    ModelConfig, RuleSuggestion, Synthesizer, Table,
};
use synthroute_core::pii_radar::PiiFinding;
use synthroute_eval::{
    ColumnComparison, DiagnosticReport, Hint, PairGrid, PrivacyAudit, QualityReport,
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

/// A rule suggestion and whether the user has ticked it.
#[derive(Debug, Clone, PartialEq)]
pub struct SuggestionRow {
    pub suggestion: RuleSuggestion,
    pub selected: bool,
}

/// Which model to train.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelChoice {
    GaussianCopula,
}

impl ModelChoice {
    pub const ALL: [ModelChoice; 1] = [ModelChoice::GaussianCopula];

    pub fn title(self) -> &'static str {
        match self {
            ModelChoice::GaussianCopula => "Gaussian copula",
        }
    }

    /// What the model is good for, in plain words.
    pub fn description(self) -> &'static str {
        match self {
            ModelChoice::GaussianCopula => {
                "A fast statistical model, and the best place to start. It learns each column's shape and how columns move together. It trains in seconds."
            }
        }
    }
}

/// Everything the Train screen sets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainSettings {
    pub model: ModelChoice,
    pub default_distribution: DistributionKind,
    pub numerical_distributions: BTreeMap<String, DistributionKind>,
    pub category_encodings: BTreeMap<String, CategoryEncoding>,
    pub enforce_min_max: bool,
    pub enforce_rounding: bool,
    pub locales: String,
    pub pseudo_anonymized: BTreeSet<String>,
    /// Share of rows held back to test for memorization. 0 holds back nothing.
    pub holdout_share: f64,
    pub seed: u64,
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
            pseudo_anonymized: BTreeSet::new(),
            holdout_share: 0.2,
            seed: 0,
        }
    }
}

impl TrainSettings {
    /// The library settings these choices stand for.
    pub fn model_config(&self) -> ModelConfig {
        let common = CommonOptions {
            enforce_min_max_values: self.enforce_min_max,
            enforce_rounding: self.enforce_rounding,
            locales: self
                .locales
                .split(',')
                .map(|locale| locale.trim().to_string())
                .filter(|locale| !locale.is_empty())
                .collect(),
            pseudo_anonymized_columns: self.pseudo_anonymized.clone(),
        };
        match self.model {
            ModelChoice::GaussianCopula => ModelConfig::GaussianCopula(GaussianCopulaConfig {
                common,
                default_distribution: self.default_distribution,
                numerical_distributions: self.numerical_distributions.clone(),
                category_encodings: self.category_encodings.clone(),
            }),
        }
    }
}

/// A condition being edited: a column and the text of its value.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConditionRow {
    pub column: String,
    pub value: String,
}

/// Everything the Generate screen sets.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct GenerateSettings {
    pub rows: usize,
    pub seed: u64,
    pub batch_size: usize,
    pub max_tries: usize,
    pub conditions: Vec<ConditionRow>,
}

impl Default for GenerateSettings {
    fn default() -> Self {
        Self {
            rows: 1000,
            seed: 0,
            batch_size: 0,
            max_tries: 100,
            conditions: Vec::new(),
        }
    }
}

/// A trained model and the real rows around it.
#[derive(Clone)]
pub struct TrainedModel {
    pub synthesizer: Arc<Synthesizer>,
    pub path: PathBuf,
    pub train: Table,
    pub holdout: Option<Table>,
}

/// All scores for one generated dataset.
#[derive(Debug, Clone, PartialEq)]
pub struct Scores {
    pub quality: QualityReport,
    pub diagnostic: DiagnosticReport,
    pub audit: Option<PrivacyAudit>,
    pub hints: Vec<Hint>,
    pub comparisons: Vec<ColumnComparison>,
    pub pairs: Option<PairGrid>,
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
    pub rules: Vec<Constraint>,
    pub train: TrainSettings,
    pub generate: GenerateSettings,
    pub model_path: Option<PathBuf>,
    pub model_table: Option<String>,
    pub synthetic_path: Option<PathBuf>,
}

/// The open project.
pub struct Project {
    pub id: i64,
    pub name: String,
    pub tables: IndexMap<String, LoadedTable>,
    pub active_table: Option<String>,
    pub metadata: Metadata,
    pub findings: BTreeMap<String, Vec<PiiFinding>>,
    pub rules: Vec<Constraint>,
    pub suggestions: Vec<SuggestionRow>,
    pub train: TrainSettings,
    pub model: Option<TrainedModel>,
    /// True when the schema or rules changed after training.
    pub model_is_stale: bool,
    pub generate: GenerateSettings,
    pub synthetic: Option<Table>,
    pub synthetic_path: Option<PathBuf>,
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
            rules: Vec::new(),
            suggestions: Vec::new(),
            train: TrainSettings::default(),
            model: None,
            model_is_stale: false,
            generate: GenerateSettings::default(),
            synthetic: None,
            synthetic_path: None,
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
            model_path: self.model.as_ref().map(|model| model.path.clone()),
            model_table: self
                .model
                .as_ref()
                .map(|model| model.synthesizer.table_name().to_string()),
            synthetic_path: self.synthetic_path.clone(),
        }
    }

    /// The table with focus, or the first one.
    pub fn active_table_name(&self) -> Option<String> {
        self.active_table
            .clone()
            .filter(|name| self.tables.contains_key(name))
            .or_else(|| self.tables.keys().next().cloned())
    }

    /// Checks the schema against the data, and remembers any problem.
    pub fn check_schema(&mut self) {
        self.schema_problem = if self.metadata.tables.is_empty() {
            None
        } else {
            let data: synthroute::Dataset = self
                .tables
                .iter()
                .map(|(name, loaded)| (name.clone(), loaded.table.clone()))
                .collect();
            self.metadata
                .validate_data(&data)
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

    /// True when there's one table and the model types for single tables apply.
    pub fn is_single_table(&self) -> bool {
        self.tables.len() == 1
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
        project.rules.push(Constraint::Inequality {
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
            settings.model_config().common().locales,
            vec!["en_US", "fr_CA"]
        );
    }

    #[test]
    fn route_stations_are_in_order() {
        assert_eq!(Screen::ROUTE[0], Screen::Data);
        assert_eq!(Screen::ROUTE[5], Screen::Evaluate);
    }
}
