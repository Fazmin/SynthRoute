//! Recipes and lineage: one JSON file that records a run, from its data's fingerprints to
//! the hash of what it generated, so that the run can be repeated and checked.
//!
//! The data isn't in the file, only where it was and what it hashed to. A recipe is
//! read as data: nothing in it can run code.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use synthroute_core::table::stable_hash;
use synthroute_core::{Dataset, Job, Metadata, Result, SynthError, Table, TableMeta, Value};

use crate::constraints::Constraint;
use crate::multi::{HmaConfig, MultiSynthesizer};
use crate::sequential::{ParConfig, SequentialSynthesizer};
use crate::single::config::ModelConfig;
use crate::single::synthesizer::{Condition, SampleOptions, Synthesizer};
use crate::split::train_holdout;

/// The newest recipe format this version can read.
pub const RECIPE_FORMAT: u32 = 1;

/// One input table: where it was, and what it hashed to.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecipeInput {
    pub table: String,
    /// A CSV file. A relative path is read from the recipe's folder.
    pub path: PathBuf,
    pub fingerprint: String,
}

/// Which model to train.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecipeModel {
    Single {
        config: ModelConfig,
        /// The share of rows held back from training.
        holdout_share: f64,
    },
    Multi {
        config: HmaConfig,
    },
    Sequential {
        config: ParConfig,
    },
}

/// What to generate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecipeGenerate {
    Rows {
        rows: usize,
        /// Columns held at a value.
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        conditions: BTreeMap<String, Value>,
        /// A column and its category shares.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        rebalance: Option<RecipeRebalance>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        batch_size: Option<usize>,
        #[serde(default = "default_tries")]
        max_tries: usize,
    },
    Scale {
        scale: f64,
    },
    Sequences {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        count: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        length: Option<usize>,
        /// Context columns held at a value.
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        context: BTreeMap<String, String>,
    },
}

fn default_tries() -> usize {
    SampleOptions::default().max_tries_per_batch
}

/// A column and its category shares.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecipeRebalance {
    pub column: String,
    pub targets: BTreeMap<String, f64>,
}

/// A record of one run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Recipe {
    pub format: u32,
    /// The version that wrote this.
    pub tool_version: String,
    pub inputs: Vec<RecipeInput>,
    pub metadata: Metadata,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub rules: BTreeMap<String, Vec<Constraint>>,
    pub model: RecipeModel,
    pub training_seed: u64,
    pub generate: RecipeGenerate,
    pub generate_seed: u64,
    /// The hash of what this run generated, once known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_hash: Option<String>,
}

/// What repeating a recipe produced.
#[derive(Debug, Clone, PartialEq)]
pub struct RecipeRun {
    pub data: Dataset,
    pub output_hash: String,
    /// Whether it matched the recipe's recorded hash, if it had one.
    pub matches: Option<bool>,
}

/// The hash of a generated dataset.
pub fn dataset_hash(data: &Dataset) -> String {
    let mut parts: Vec<String> = data
        .iter()
        .map(|(name, table)| format!("{name}:{}", table.fingerprint()))
        .collect();
    parts.sort();
    stable_hash(&parts.join("\n"))
}

impl Recipe {
    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    pub fn from_json(text: &str) -> Result<Self> {
        // The format comes first, so a newer file gets a clear error, not a parse error.
        let raw: serde_json::Value = serde_json::from_str(text)?;
        let format = raw.get("format").and_then(serde_json::Value::as_u64);
        match format {
            Some(number) if number <= u64::from(RECIPE_FORMAT) => {}
            Some(number) => {
                return Err(SynthError::Config(format!(
                    "this recipe uses format {number}, and this version reads up to format {RECIPE_FORMAT}"
                )));
            }
            None => {
                return Err(SynthError::Config(
                    "this file isn't a SynthRoute recipe".to_string(),
                ));
            }
        }
        Ok(serde_json::from_value(raw)?)
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        std::fs::write(path, self.to_json()?)
            .map_err(|error| SynthError::io(path.display().to_string(), error))
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)
            .map_err(|error| SynthError::io(path.display().to_string(), error))?;
        Self::from_json(&text)
    }

    /// Repeats the run. Relative input paths are read from `base`. Inputs that changed
    /// are an error, since the result couldn't be the same.
    pub fn run(&self, base: &Path, job: &Job) -> Result<RecipeRun> {
        self.run_with(base, &|path, _| Table::read_csv(path), job)
    }

    /// Like [`Recipe::run`], with a caller's way to read an input, given its path and
    /// table name. This is how a build with SQLite reads tables from a database.
    pub fn run_with(
        &self,
        base: &Path,
        read: &dyn Fn(&Path, &str) -> Result<Table>,
        job: &Job,
    ) -> Result<RecipeRun> {
        job.check()?;
        job.stage("Checking the input data");
        let inputs = self.read_inputs(base, read)?;
        let data = self.train_and_generate(&inputs, job)?;
        let output_hash = dataset_hash(&data);
        let matches = self
            .output_hash
            .as_ref()
            .map(|recorded| *recorded == output_hash);
        Ok(RecipeRun {
            data,
            output_hash,
            matches,
        })
    }

    fn table_meta(&self, name: &str) -> Result<&TableMeta> {
        self.metadata.table(name)
    }

    fn read_inputs(
        &self,
        base: &Path,
        read: &dyn Fn(&Path, &str) -> Result<Table>,
    ) -> Result<Dataset> {
        let mut inputs = Dataset::new();
        for input in &self.inputs {
            let path = if input.path.is_absolute() {
                input.path.clone()
            } else {
                base.join(&input.path)
            };
            let table = read(&path, &input.table)?.conform(self.table_meta(&input.table)?)?;
            let found = table.fingerprint();
            if found != input.fingerprint {
                return Err(SynthError::Data(format!(
                    "the data for '{}' at {} has changed since this recipe was written, so the run can't be repeated",
                    input.table,
                    path.display()
                )));
            }
            inputs.insert(input.table.clone(), table);
        }
        Ok(inputs)
    }

    fn train_and_generate(&self, inputs: &Dataset, job: &Job) -> Result<Dataset> {
        match &self.model {
            RecipeModel::Single {
                config,
                holdout_share,
            } => {
                let (name, meta) = self.metadata.only_table()?;
                let table = inputs
                    .get(name)
                    .ok_or_else(|| SynthError::UnknownTable(name.to_string()))?;
                let train = if *holdout_share > 0.0 {
                    train_holdout(table, *holdout_share, self.training_seed).0
                } else {
                    table.clone()
                };
                let single = Metadata::single(name, meta.clone());
                let mut model =
                    Synthesizer::new(&single, config.clone())?.with_seed(self.training_seed);
                model.set_constraints(self.rules.get(name).cloned().unwrap_or_default());
                model.fit(&train, job)?;
                let RecipeGenerate::Rows {
                    rows,
                    conditions,
                    rebalance,
                    batch_size,
                    max_tries,
                } = &self.generate
                else {
                    return Err(mismatch());
                };
                let options = SampleOptions {
                    seed: self.generate_seed,
                    batch_size: *batch_size,
                    max_tries_per_batch: *max_tries,
                };
                let output = match rebalance {
                    Some(rebalance) => model.sample_rebalanced(
                        *rows,
                        &rebalance.column,
                        &rebalance.targets,
                        &options,
                        job,
                    )?,
                    None => model.sample_conditions(
                        &[Condition {
                            rows: *rows,
                            values: conditions.clone(),
                        }],
                        &options,
                        job,
                    )?,
                };
                Ok([(name.to_string(), output)].into_iter().collect())
            }
            RecipeModel::Multi { config } => {
                let mut model = MultiSynthesizer::new(&self.metadata, config.clone())?
                    .with_seed(self.training_seed);
                for (table, rules) in &self.rules {
                    model.set_constraints(table, rules.clone())?;
                }
                model.fit(inputs, job)?;
                let RecipeGenerate::Scale { scale } = &self.generate else {
                    return Err(mismatch());
                };
                model.sample_scale(*scale, self.generate_seed, job)
            }
            RecipeModel::Sequential { config } => {
                let (name, meta) = self.metadata.only_table()?;
                let table = inputs
                    .get(name)
                    .ok_or_else(|| SynthError::UnknownTable(name.to_string()))?;
                let single = Metadata::single(name, meta.clone());
                let mut model = SequentialSynthesizer::new(&single, config.clone())?
                    .with_seed(self.training_seed);
                model.fit(table, job)?;
                let RecipeGenerate::Sequences {
                    count,
                    length,
                    context,
                } = &self.generate
                else {
                    return Err(mismatch());
                };
                let output = if context.is_empty() {
                    model.sample_with_length(*count, *length, self.generate_seed, job)?
                } else {
                    let rows = count
                        .or(model.trained_sequences())
                        .ok_or(SynthError::NotFitted)?;
                    let columns = context
                        .iter()
                        .map(|(column, value)| {
                            synthroute_core::Column::string(column, vec![Some(value.clone()); rows])
                        })
                        .collect();
                    model.sample_from_context(
                        &Table::new(columns)?,
                        *length,
                        self.generate_seed,
                        job,
                    )?
                };
                Ok([(name.to_string(), output)].into_iter().collect())
            }
        }
    }
}

fn mismatch() -> SynthError {
    SynthError::Config("this recipe's generate step doesn't suit its model".to_string())
}

/// The version recorded in new recipes.
pub fn tool_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::single::config::GaussianCopulaConfig;
    use synthroute_core::Column;

    fn recipe() -> Recipe {
        Recipe {
            format: RECIPE_FORMAT,
            tool_version: tool_version(),
            inputs: Vec::new(),
            metadata: Metadata::new(),
            rules: BTreeMap::new(),
            model: RecipeModel::Single {
                config: ModelConfig::GaussianCopula(GaussianCopulaConfig::default()),
                holdout_share: 0.0,
            },
            training_seed: 1,
            generate: RecipeGenerate::Rows {
                rows: 5,
                conditions: BTreeMap::new(),
                rebalance: None,
                batch_size: None,
                max_tries: 100,
            },
            generate_seed: 2,
            output_hash: None,
        }
    }

    #[test]
    fn recipes_survive_json() {
        let original = recipe();
        let back = Recipe::from_json(&original.to_json().unwrap()).unwrap();
        assert_eq!(original, back);
    }

    #[test]
    fn a_newer_format_and_other_files_get_clear_errors() {
        let mut newer = recipe();
        newer.format = RECIPE_FORMAT + 1;
        let message = Recipe::from_json(&newer.to_json().unwrap())
            .unwrap_err()
            .to_string();
        assert!(message.contains("reads up to format"), "{message}");
        let message = Recipe::from_json("{\"hello\": 1}").unwrap_err().to_string();
        assert!(message.contains("isn't a SynthRoute recipe"), "{message}");
        assert!(Recipe::from_json("not json").is_err());
    }

    #[test]
    fn the_output_hash_depends_on_contents_and_not_on_order() {
        let table = |values: Vec<f64>| {
            Table::new(vec![Column::num(
                "x",
                values.into_iter().map(Some).collect(),
            )])
            .unwrap()
        };
        let mut one = Dataset::new();
        one.insert("a".to_string(), table(vec![1.0]));
        one.insert("b".to_string(), table(vec![2.0]));
        let mut two = Dataset::new();
        two.insert("b".to_string(), table(vec![2.0]));
        two.insert("a".to_string(), table(vec![1.0]));
        assert_eq!(dataset_hash(&one), dataset_hash(&two));
        two.insert("a".to_string(), table(vec![1.5]));
        assert_ne!(dataset_hash(&one), dataset_hash(&two));
    }
}
