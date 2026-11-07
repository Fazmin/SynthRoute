//! Settings for single-table models. Defaults follow the public docs, and any
//! default the docs leave open is listed in `docs/clean-room/DECISIONS.md`.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use synthroute_stats::DistributionKind;

use crate::single::copula::CategoryEncoding;

/// Settings shared by every single-table model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CommonOptions {
    /// Keep numeric output inside the real data's range.
    pub enforce_min_max_values: bool,
    /// Round numeric output to the real data's number of decimal places.
    pub enforce_rounding: bool,
    /// Locales for fake values, such as `en_US` or `fr_CA`.
    pub locales: Vec<String>,
    /// Sensitive columns to replace with a stable one-to-one mapping of fake values.
    pub pseudo_anonymized_columns: BTreeSet<String>,
}

impl Default for CommonOptions {
    fn default() -> Self {
        Self {
            enforce_min_max_values: true,
            enforce_rounding: true,
            locales: vec!["en_US".to_string()],
            pseudo_anonymized_columns: BTreeSet::new(),
        }
    }
}

/// Settings for the Gaussian copula.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GaussianCopulaConfig {
    pub common: CommonOptions,
    pub default_distribution: DistributionKind,
    /// Overrides `default_distribution` for named columns.
    pub numerical_distributions: BTreeMap<String, DistributionKind>,
    /// How named category columns become numbers. Uniform otherwise.
    pub category_encodings: BTreeMap<String, CategoryEncoding>,
}

impl Default for GaussianCopulaConfig {
    fn default() -> Self {
        Self {
            common: CommonOptions::default(),
            default_distribution: DistributionKind::Beta,
            numerical_distributions: BTreeMap::new(),
            category_encodings: BTreeMap::new(),
        }
    }
}

/// Which model to train, with its settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelConfig {
    GaussianCopula(GaussianCopulaConfig),
}

impl ModelConfig {
    /// The model's name, for display.
    pub fn name(&self) -> &'static str {
        match self {
            ModelConfig::GaussianCopula(_) => "Gaussian copula",
        }
    }

    pub fn common(&self) -> &CommonOptions {
        match self {
            ModelConfig::GaussianCopula(config) => &config.common,
        }
    }
}

impl Default for ModelConfig {
    fn default() -> Self {
        ModelConfig::GaussianCopula(GaussianCopulaConfig::default())
    }
}
