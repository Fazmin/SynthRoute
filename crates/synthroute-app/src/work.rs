//! The steps background jobs run. None of this touches the interface, so it can be
//! tested directly.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use synthroute::arena::ArenaOptions;
use synthroute::recipe::{
    RECIPE_FORMAT, Recipe, RecipeGenerate, RecipeInput, RecipeModel, RecipeRebalance, dataset_hash,
    tool_version,
};
use synthroute::split::train_holdout;
use synthroute::{
    Column, ColumnMeta, Condition, Constraint, Dataset, Job, Metadata, ModelConfig, ModelKind,
    MultiSynthesizer, Result, RuleFinderOptions, SampleOptions, SequentialSynthesizer, SynthError,
    Synthesizer, Table, TableMeta, Value, find_rules, model_kind,
};
use synthroute_core::pii_radar::{PiiFinding, ScanOptions, scan_against_metadata};
use synthroute_eval::{
    AuditOptions, HintLevel, ModelFamily, column_comparison, diagnostic, diagnostic_hints,
    pair_grid, privacy_audit, quality, quality_hints_for, sequential_report,
};
use synthroute_store::sqlite_io::{read_database, read_database_table};

use crate::jobs::{JobOutput, LoadedFiles};
use crate::state::{
    ConditionRow, GenerateSettings, LoadedTable, ModelChoice, ModelHandle, Project, Scores,
    TrainSettings, TrainedModel, profile,
};

/// A file's name without its extension, as a table name.
pub fn table_name_for(path: &Path) -> String {
    path.file_stem().map_or_else(
        || "table".to_string(),
        |stem| stem.to_string_lossy().into_owned(),
    )
}

/// Whether a path looks like a SQLite database, not a CSV file.
pub fn is_database(path: &Path) -> bool {
    path.extension().is_some_and(|extension| {
        let extension = extension.to_string_lossy().to_ascii_lowercase();
        matches!(extension.as_str(), "sqlite" | "sqlite3" | "db")
    })
}

/// Reads a table from wherever a project keeps it: a CSV, or a table in a database.
pub fn read_table(path: &Path, table: &str) -> Result<Table> {
    if is_database(path) {
        read_database_table(path, table)
    } else {
        Table::read_csv(path)
    }
}

/// Reads CSV files, profiles them, and detects their metadata. Existing tables and
/// metadata are kept: new tables are added alongside them.
pub fn load_files(
    paths: &[PathBuf],
    existing: Option<&Metadata>,
    job: &Job,
) -> Result<LoadedFiles> {
    job.stage("Reading files");
    let mut tables = Vec::with_capacity(paths.len());
    let mut imported = Vec::new();
    let mut notes = Vec::new();
    for (index, path) in paths.iter().enumerate() {
        job.check()?;
        if is_database(path) {
            let database = read_database(path)?;
            for (name, table) in &database.data {
                tables.push((
                    name.clone(),
                    LoadedTable {
                        path: path.clone(),
                        fingerprint: table.fingerprint(),
                        profile: profile(table),
                        table: table.clone(),
                    },
                ));
            }
            notes.extend(database.notes.iter().cloned());
            imported.push(database.metadata);
        } else {
            let table = Table::read_csv(path)?;
            tables.push((
                table_name_for(path),
                LoadedTable {
                    path: path.clone(),
                    fingerprint: table.fingerprint(),
                    profile: profile(&table),
                    table,
                },
            ));
        }
        job.progress_of(index + 1, paths.len());
    }
    job.stage("Detecting column types");
    let dataset: Dataset = tables
        .iter()
        .map(|(name, loaded)| (name.clone(), loaded.table.clone()))
        .collect();
    let mut metadata = Metadata::detect(&dataset)?;
    // What a database's schema states beats what detection guessed.
    for database in imported {
        for (name, table) in database.tables {
            metadata.tables.insert(name, table);
        }
        metadata.relationships.retain(|link| {
            !database
                .relationships
                .iter()
                .any(|known| known.child_table_name == link.child_table_name)
        });
        metadata.relationships.extend(database.relationships);
    }
    if let Some(existing) = existing {
        for (name, table) in &existing.tables {
            metadata
                .tables
                .entry(name.clone())
                .or_insert_with(|| table.clone());
        }
        for relationship in &existing.relationships {
            if !metadata.relationships.contains(relationship) {
                metadata.relationships.push(relationship.clone());
            }
        }
    }
    job.stage("Scanning for personal data");
    let mut findings = BTreeMap::new();
    for (name, loaded) in &tables {
        findings.insert(
            name.clone(),
            scan_for_review(&loaded.table, metadata.table(name)?),
        );
    }
    Ok(LoadedFiles {
        tables,
        metadata,
        findings,
        notes,
    })
}

/// PII Radar findings a user still needs to review. Key columns are left out, since
/// their real values are replaced anyway.
pub fn scan_for_review(table: &Table, meta: &TableMeta) -> Vec<PiiFinding> {
    scan_against_metadata(table, meta, &ScanOptions::default())
        .into_iter()
        .filter(|finding| !meta.is_key(&finding.column))
        .collect()
}

/// Marks a column as a kind of personal data, so it gets fake values.
pub fn apply_finding(metadata: &mut Metadata, table: &str, finding: &PiiFinding) -> Result<()> {
    metadata.update_column(
        table,
        &finding.column,
        ColumnMeta::semantic(finding.suggested_sdtype.clone()),
    )
}

/// Finds rules on one table.
pub fn suggest_rules(
    table: &Table,
    meta: &TableMeta,
    seed: u64,
    job: &Job,
) -> Result<Vec<synthroute::RuleSuggestion>> {
    job.stage("Looking for rules");
    let conformed = table.conform(meta)?;
    find_rules(
        &conformed,
        meta,
        &RuleFinderOptions {
            seed,
            ..RuleFinderOptions::default()
        },
    )
}

/// Adds the rules Rule Finder suggests for a table, skipping any it already has and any
/// in `declined`, and returns how many were added.
pub fn add_suggested_rules(
    rules: &mut BTreeMap<String, Vec<Constraint>>,
    table_name: &str,
    data: &Dataset,
    metadata: &Metadata,
    declined: &[Constraint],
    seed: u64,
    job: &Job,
) -> Result<usize> {
    let table = data
        .get(table_name)
        .ok_or_else(|| SynthError::UnknownTable(table_name.to_string()))?;
    let found = suggest_rules(table, metadata.table(table_name)?, seed, job)?;
    let existing = rules.entry(table_name.to_string()).or_default();
    let before = existing.len();
    for suggestion in found {
        if !existing.contains(&suggestion.rule) && !declined.contains(&suggestion.rule) {
            existing.push(suggestion.rule);
        }
    }
    let added = existing.len() - before;
    if existing.is_empty() {
        rules.remove(table_name);
    }
    Ok(added)
}

fn make_parent_folder(path: &Path) -> Result<()> {
    if let Some(folder) = path.parent() {
        std::fs::create_dir_all(folder)
            .map_err(|e| SynthError::io(folder.display().to_string(), e))?;
    }
    Ok(())
}

/// Trains the model the settings choose, and saves it. Single-table models hold rows
/// back as settings ask. Linked tables can't be split without breaking their links.
pub fn train_model(
    active_table: &str,
    data: &Dataset,
    metadata: &Metadata,
    rules: &BTreeMap<String, Vec<Constraint>>,
    settings: &TrainSettings,
    model_path: &Path,
    job: &Job,
) -> Result<TrainedModel> {
    make_parent_folder(model_path)?;
    match settings.model {
        ModelChoice::GaussianCopula
        | ModelChoice::Tvae
        | ModelChoice::Ctgan
        | ModelChoice::CopulaGan => {
            let table = data
                .get(active_table)
                .ok_or_else(|| SynthError::UnknownTable(active_table.to_string()))?;
            let single = Metadata::single(active_table, metadata.table(active_table)?.clone());
            let (train, holdout) = if settings.holdout_share > 0.0 {
                let (train, holdout) = train_holdout(table, settings.holdout_share, settings.seed);
                (train, (holdout.nrows() > 0).then_some(holdout))
            } else {
                (table.clone(), None)
            };
            let mut synthesizer = Synthesizer::new(&single, settings.model_config(active_table))?
                .with_seed(settings.seed);
            synthesizer.set_constraints(rules.get(active_table).cloned().unwrap_or_default());
            synthesizer.fit(&train, job)?;
            job.stage("Saving the model");
            synthesizer.save(model_path)?;
            let one = |rows: Table| -> Dataset {
                [(active_table.to_string(), rows)].into_iter().collect()
            };
            Ok(TrainedModel {
                handle: ModelHandle::Single(Arc::new(synthesizer)),
                path: model_path.to_path_buf(),
                train: one(train),
                holdout: holdout.map(one),
                holdout_share: settings.holdout_share,
            })
        }
        ModelChoice::Par => {
            let table = data
                .get(active_table)
                .ok_or_else(|| SynthError::UnknownTable(active_table.to_string()))?;
            let single = Metadata::single(active_table, metadata.table(active_table)?.clone());
            let mut synthesizer =
                SequentialSynthesizer::new(&single, settings.par_config(active_table))?
                    .with_seed(settings.seed);
            synthesizer.fit(table, job)?;
            job.stage("Saving the model");
            synthesizer.save(model_path)?;
            Ok(TrainedModel {
                handle: ModelHandle::Sequential(Arc::new(synthesizer)),
                path: model_path.to_path_buf(),
                train: [(active_table.to_string(), table.clone())]
                    .into_iter()
                    .collect(),
                holdout: None,
                holdout_share: 0.0,
            })
        }
        ModelChoice::MultiTable => {
            let tables: Vec<String> = metadata.tables.keys().cloned().collect();
            let mut synthesizer = MultiSynthesizer::new(metadata, settings.hma_config(&tables))?
                .with_seed(settings.seed);
            for (table, table_rules) in rules {
                if metadata.tables.contains_key(table) {
                    synthesizer.set_constraints(table, table_rules.clone())?;
                }
            }
            synthesizer.fit(data, job)?;
            job.stage("Saving the model");
            synthesizer.save(model_path)?;
            Ok(TrainedModel {
                handle: ModelHandle::Multi(Arc::new(synthesizer)),
                path: model_path.to_path_buf(),
                train: data.clone(),
                holdout: None,
                holdout_share: 0.0,
            })
        }
    }
}

/// Loads a saved model of any kind.
pub fn load_model(path: &Path) -> Result<ModelHandle> {
    Ok(match model_kind(path)? {
        ModelKind::Sequential => {
            ModelHandle::Sequential(Arc::new(SequentialSynthesizer::load(path)?))
        }
        ModelKind::MultiTable => ModelHandle::Multi(Arc::new(MultiSynthesizer::load(path)?)),
        _ => ModelHandle::Single(Arc::new(Synthesizer::load(path)?)),
    })
}

/// Saves a model of any kind.
pub fn save_model(handle: &ModelHandle, path: &Path) -> Result<()> {
    match handle {
        ModelHandle::Single(model) => model.save(path),
        ModelHandle::Multi(model) => model.save(path),
        ModelHandle::Sequential(model) => model.save(path),
    }
}

/// True if a saved model trained on exactly these rows.
pub fn model_matches_data(handle: &ModelHandle, train: &Dataset) -> bool {
    let metadata = handle.metadata();
    let fingerprint = |name: &str, table: &Table| -> Option<String> {
        table
            .conform(metadata.table(name).ok()?)
            .ok()
            .map(|rows| rows.fingerprint())
    };
    match handle {
        ModelHandle::Single(model) => {
            let Ok((name, _)) = metadata.only_table() else {
                return false;
            };
            train
                .get(name)
                .and_then(|table| fingerprint(name, table))
                .as_deref()
                == model.data_fingerprint()
        }
        ModelHandle::Sequential(model) => {
            let Ok((name, _)) = metadata.only_table() else {
                return false;
            };
            train
                .get(name)
                .and_then(|table| fingerprint(name, table))
                .as_deref()
                == model.data_fingerprint()
        }
        ModelHandle::Multi(model) => model.data_fingerprints().iter().all(|(name, expected)| {
            train
                .get(name)
                .and_then(|table| fingerprint(name, table))
                .as_ref()
                == Some(expected)
        }),
    }
}

/// Reads what the Generate screen's conditions ask for. Blank rows are skipped.
pub fn parse_conditions(
    synthesizer: &Synthesizer,
    settings: &GenerateSettings,
) -> Result<BTreeMap<String, Value>> {
    let mut values = BTreeMap::new();
    for row in &settings.conditions {
        if !row.column.is_empty() {
            values.insert(
                row.column.clone(),
                synthesizer.parse_condition_value(&row.column, &row.value)?,
            );
        }
    }
    Ok(values)
}

/// Generates rows.
pub fn generate_rows(
    handle: &ModelHandle,
    settings: &GenerateSettings,
    job: &Job,
) -> Result<Dataset> {
    job.stage("Generating rows");
    match handle {
        ModelHandle::Single(synthesizer) => {
            let values = parse_conditions(synthesizer, settings)?;
            let options = SampleOptions {
                seed: settings.seed,
                batch_size: (settings.batch_size > 0).then_some(settings.batch_size),
                max_tries_per_batch: settings.max_tries.max(1),
            };
            if let Some(rebalance) = &settings.rebalance {
                let table = synthesizer.sample_rebalanced(
                    settings.rows,
                    &rebalance.column,
                    &rebalance.shares,
                    &options,
                    job,
                )?;
                return Ok([(synthesizer.table_name().to_string(), table)]
                    .into_iter()
                    .collect());
            }
            let table = synthesizer.sample_conditions(
                &[Condition {
                    rows: settings.rows,
                    values,
                }],
                &options,
                job,
            )?;
            Ok([(synthesizer.table_name().to_string(), table)]
                .into_iter()
                .collect())
        }
        ModelHandle::Multi(synthesizer) => {
            synthesizer.sample_scale(settings.scale, settings.seed, job)
        }
        ModelHandle::Sequential(synthesizer) => {
            let table = generate_sequences(synthesizer, settings, job)?;
            Ok([(synthesizer.table_name().to_string(), table)]
                .into_iter()
                .collect())
        }
    }
}

/// The Arena screen's settings, as the library takes them.
pub fn arena_options(project: &Project, table: &str) -> ArenaOptions {
    let settings = &project.arena;
    let mut train = project.train.clone();
    train.tvae.epochs = settings.epochs;
    train.ctgan.epochs = settings.epochs;
    ArenaOptions {
        models: settings
            .models
            .iter()
            .map(|choice| train.config_for(*choice, table))
            .collect(),
        holdout_share: settings.holdout_share,
        time_budget: (settings.budget_minutes > 0)
            .then(|| std::time::Duration::from_secs(settings.budget_minutes * 60)),
        seed: train.seed,
        rules: project.rules.get(table).cloned().unwrap_or_default(),
        ..ArenaOptions::default()
    }
}

/// Describes the current run as a recipe, with the hash of the rows it made.
pub fn recipe_for(project: &Project) -> Result<Recipe> {
    let trained = project.model.as_ref().ok_or(SynthError::NotFitted)?;
    let synthetic = project
        .synthetic
        .as_ref()
        .ok_or_else(|| SynthError::Sampling("nothing has been generated yet".to_string()))?;
    let metadata = trained.handle.metadata();
    let settings = &project.generate;
    let mut inputs = Vec::new();
    for name in metadata.tables.keys() {
        let loaded = project
            .tables
            .get(name)
            .ok_or_else(|| SynthError::UnknownTable(name.clone()))?;
        inputs.push(RecipeInput {
            table: name.clone(),
            path: loaded.path.clone(),
            fingerprint: loaded.table.conform(metadata.table(name)?)?.fingerprint(),
        });
    }
    let (model, rules, training_seed, generate) = match &trained.handle {
        ModelHandle::Single(synthesizer) => (
            RecipeModel::Single {
                config: synthesizer.parameters(),
                holdout_share: trained.holdout_share,
            },
            [(
                synthesizer.table_name().to_string(),
                synthesizer.constraints().to_vec(),
            )]
            .into_iter()
            .filter(|(_, rules)| !rules.is_empty())
            .collect(),
            synthesizer.seed(),
            RecipeGenerate::Rows {
                rows: settings.rows,
                conditions: parse_conditions(synthesizer, settings)?,
                rebalance: settings
                    .rebalance
                    .as_ref()
                    .map(|rebalance| RecipeRebalance {
                        column: rebalance.column.clone(),
                        targets: rebalance.shares.clone(),
                    }),
                batch_size: (settings.batch_size > 0).then_some(settings.batch_size),
                max_tries: settings.max_tries.max(1),
            },
        ),
        ModelHandle::Multi(synthesizer) => (
            RecipeModel::Multi {
                config: synthesizer.parameters(),
            },
            synthesizer.constraints().clone(),
            synthesizer.seed(),
            RecipeGenerate::Scale {
                scale: settings.scale,
            },
        ),
        ModelHandle::Sequential(synthesizer) => (
            RecipeModel::Sequential {
                config: synthesizer.parameters(),
            },
            BTreeMap::new(),
            synthesizer.seed(),
            RecipeGenerate::Sequences {
                count: (settings.sequences > 0).then_some(settings.sequences),
                length: (settings.sequence_length > 0).then_some(settings.sequence_length),
                context: settings
                    .conditions
                    .iter()
                    .filter(|row| !row.column.is_empty())
                    .map(|row| (row.column.clone(), row.value.clone()))
                    .collect(),
            },
        ),
    };
    Ok(Recipe {
        format: RECIPE_FORMAT,
        tool_version: tool_version(),
        inputs,
        metadata,
        rules,
        model,
        training_seed,
        generate,
        generate_seed: settings.seed,
        output_hash: Some(dataset_hash(synthetic)),
    })
}

/// Runs a recipe again, reading its tables wherever they are.
pub fn rerun_recipe(recipe: &Recipe, job: &Job) -> Result<JobOutput> {
    let run = recipe.run_with(Path::new("/"), &|path, table| read_table(path, table), job)?;
    Ok(JobOutput::Reran {
        hash: run.output_hash,
        matches: run.matches,
    })
}

/// Generates sequences, holding any context values the Generate screen fixes.
fn generate_sequences(
    synthesizer: &SequentialSynthesizer,
    settings: &GenerateSettings,
    job: &Job,
) -> Result<Table> {
    let count = (settings.sequences > 0).then_some(settings.sequences);
    let length = (settings.sequence_length > 0).then_some(settings.sequence_length);
    let fixed: Vec<&ConditionRow> = settings
        .conditions
        .iter()
        .filter(|row| !row.column.is_empty())
        .collect();
    if fixed.is_empty() {
        return synthesizer.sample_with_length(count, length, settings.seed, job);
    }
    let rows = count
        .or(synthesizer.trained_sequences())
        .ok_or(SynthError::NotFitted)?;
    let columns = fixed
        .iter()
        .map(|row| Column::string(&row.column, vec![Some(row.value.clone()); rows]))
        .collect();
    synthesizer.sample_from_context(&Table::new(columns)?, length, settings.seed, job)
}

/// Scores generated data against the real rows, for quality, validity and privacy.
pub fn score(model: &TrainedModel, synthetic: &Dataset, job: &Job) -> Result<Scores> {
    let metadata = model.handle.metadata();
    job.stage("Scoring quality");
    let quality_report = quality(&model.train, synthetic, &metadata)?;
    job.check()?;
    job.stage("Checking validity");
    let diagnostic_report = diagnostic(&model.train, synthetic, &metadata)?;
    job.check()?;
    job.stage("Checking privacy");
    let mut audits = Vec::new();
    let mut comparisons = BTreeMap::new();
    let mut pairs = BTreeMap::new();
    for (name, meta) in &metadata.tables {
        let real = model
            .train
            .get(name)
            .ok_or_else(|| SynthError::UnknownTable(name.clone()))?;
        let generated = synthetic
            .get(name)
            .ok_or_else(|| SynthError::UnknownTable(name.clone()))?;
        let holdout = model.holdout.as_ref().and_then(|data| data.get(name));
        // A table of only keys and fake columns has nothing an audit can compare.
        if let Ok(audit) = privacy_audit(real, holdout, generated, meta, &AuditOptions::default()) {
            audits.push((name.clone(), audit));
        }
        let mut charts = Vec::new();
        for column in meta.columns.keys() {
            if !is_foreign_key(&metadata, name, column)
                && let Some(chart) = column_comparison(real, generated, meta, column)?
            {
                charts.push(chart);
            }
        }
        comparisons.insert(name.clone(), charts);
        pairs.insert(name.clone(), pair_grid(real, generated, meta)?);
        job.check()?;
    }
    let (mut quality_report, mut diagnostic_report) = (quality_report, diagnostic_report);
    if metadata.tables.len() == 1 {
        // With one table, its name on every line only adds noise.
        for score in quality_report
            .column_shapes
            .iter_mut()
            .chain(&mut diagnostic_report.data_validity)
        {
            score.table.clear();
        }
        for pair in &mut quality_report.pair_trends {
            pair.table.clear();
        }
    }
    let sequential_scores = match &model.handle {
        ModelHandle::Sequential(_) => {
            let (name, meta) = metadata.only_table()?;
            let real = model
                .train
                .get(name)
                .ok_or_else(|| SynthError::UnknownTable(name.to_string()))?;
            let generated = synthetic
                .get(name)
                .ok_or_else(|| SynthError::UnknownTable(name.to_string()))?;
            Some(sequential_report(real, generated, meta)?)
        }
        _ => None,
    };
    let mut hints = diagnostic_hints(&diagnostic_report);
    hints.extend(quality_hints_for(
        &quality_report,
        model_family(&model.handle),
    ));
    hints.sort_by_key(|hint| hint.level);
    // "All passed" and "no weak spots" only matter when they're the whole story.
    if hints.iter().any(|hint| hint.level != HintLevel::Good) {
        hints.retain(|hint| hint.level != HintLevel::Good);
    }
    Ok(Scores {
        quality: quality_report,
        diagnostic: diagnostic_report,
        audits,
        hints,
        comparisons,
        pairs,
        sequential: sequential_scores,
    })
}

/// What kind of advice suits this model.
fn model_family(handle: &ModelHandle) -> ModelFamily {
    match handle {
        ModelHandle::Sequential(_) => ModelFamily::Neural,
        ModelHandle::Multi(_) => ModelFamily::Statistical,
        ModelHandle::Single(model) => match model.parameters() {
            ModelConfig::GaussianCopula(_) => ModelFamily::Statistical,
            _ => ModelFamily::Neural,
        },
    }
}

fn is_foreign_key(metadata: &Metadata, table: &str, column: &str) -> bool {
    metadata
        .parents_of(table)
        .iter()
        .any(|relationship| relationship.child_foreign_key == column)
}

/// Writes generated tables as CSV files in a folder, named after each table.
pub fn write_tables(
    data: &Dataset,
    metadata: &Metadata,
    folder: &Path,
    suffix: &str,
) -> Result<BTreeMap<String, PathBuf>> {
    std::fs::create_dir_all(folder).map_err(|e| SynthError::io(folder.display().to_string(), e))?;
    let mut paths = BTreeMap::new();
    for (name, table) in data {
        let path = folder.join(format!("{name}{suffix}.csv"));
        table.write_csv(&path, Some(metadata.table(name)?))?;
        paths.insert(name.clone(), path);
    }
    Ok(paths)
}

/// Writes the fictional linked sample tables to files.
pub fn write_linked_sample_data(folder: &Path, stations: usize) -> Result<Vec<PathBuf>> {
    let (data, metadata) = synthroute::demo::station_rentals(stations, 7);
    Ok(write_tables(&data, &metadata, folder, "")?
        .into_values()
        .collect())
}

/// Writes the fictional sequential sample to a file, so it behaves like any other data.
pub fn write_sequence_sample_data(folder: &Path, machines: usize) -> Result<PathBuf> {
    let (table, metadata) = synthroute::demo::machine_readings(machines, 7);
    std::fs::create_dir_all(folder).map_err(|e| SynthError::io(folder.display().to_string(), e))?;
    let path = folder.join(format!("{}.csv", synthroute::demo::MACHINE_READINGS));
    let (_, meta) = metadata.only_table()?;
    table.write_csv(&path, Some(meta))?;
    Ok(path)
}

/// Writes the fictional sample dataset to a file, so it behaves like any other data.
pub fn write_sample_data(folder: &Path, rows: usize) -> Result<PathBuf> {
    let (table, metadata) = synthroute::demo::bike_rentals(rows, 7);
    std::fs::create_dir_all(folder).map_err(|e| SynthError::io(folder.display().to_string(), e))?;
    let path = folder.join(format!("{}.csv", synthroute::demo::BIKE_RENTALS));
    let (_, meta) = metadata.only_table()?;
    table.write_csv(&path, Some(meta))?;
    Ok(path)
}

/// A folder for a project's generated files.
pub fn project_folder(data_folder: &Path, project_id: i64) -> PathBuf {
    data_folder.join("projects").join(project_id.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::ConditionRow;
    use synthroute::{ColumnData, DistributionKind};

    struct TempFolder(PathBuf);

    impl TempFolder {
        fn new(name: &str) -> Self {
            let path =
                std::env::temp_dir().join(format!("synthroute-work-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TempFolder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn loaded_sample(folder: &TempFolder) -> LoadedFiles {
        let path = write_sample_data(&folder.0, 1000).unwrap();
        load_files(&[path], None, &Job::silent()).unwrap()
    }

    fn dataset_of(files: &LoadedFiles) -> Dataset {
        files
            .tables
            .iter()
            .map(|(name, loaded)| (name.clone(), loaded.table.clone()))
            .collect()
    }

    #[test]
    fn loading_detects_types_and_flags_personal_data() {
        let folder = TempFolder::new("load");
        let loaded = loaded_sample(&folder);
        assert_eq!(loaded.tables.len(), 1);
        let (name, table) = &loaded.tables[0];
        assert_eq!(name, "bike_rentals");
        assert_eq!(table.table.nrows(), 1000);
        assert_eq!(table.profile.len(), 10);
        let meta = loaded.metadata.table(name).unwrap();
        assert_eq!(meta.primary_key.as_deref(), Some("rental_id"));
        assert_eq!(
            meta.columns["started_at"].sdtype,
            synthroute::Sdtype::Datetime
        );
        let findings = &loaded.findings[name];
        assert!(
            findings
                .iter()
                .any(|f| f.column == "rider_email" && f.suggested_sdtype == "email"),
            "{findings:?}"
        );
    }

    #[test]
    fn findings_can_be_applied_to_the_schema() {
        let folder = TempFolder::new("apply");
        let loaded = loaded_sample(&folder);
        let name = loaded.tables[0].0.clone();
        let mut metadata = loaded.metadata.clone();
        let finding = loaded.findings[&name]
            .iter()
            .find(|f| f.column == "rider_email")
            .unwrap();
        apply_finding(&mut metadata, &name, finding).unwrap();
        assert_eq!(
            metadata.table(&name).unwrap().columns["rider_email"],
            ColumnMeta::semantic("email")
        );
    }

    #[test]
    fn adding_files_keeps_what_was_there() {
        let folder = TempFolder::new("add");
        let first = loaded_sample(&folder);
        let other = folder.0.join("other.csv");
        std::fs::write(&other, "a,b\n1,2\n").unwrap();
        let second = load_files(&[other], Some(&first.metadata), &Job::silent()).unwrap();
        assert!(second.metadata.tables.contains_key("bike_rentals"));
        assert!(second.metadata.tables.contains_key("other"));
    }

    #[test]
    fn a_missing_file_is_a_clear_error() {
        let error = load_files(&[PathBuf::from("/no/such/file.csv")], None, &Job::silent())
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("/no/such/file.csv"), "{error}");
    }

    fn sample_model(folder: &TempFolder, holdout_share: f64) -> (TrainedModel, LoadedFiles) {
        let mut loaded = loaded_sample(folder);
        let name = loaded.tables[0].0.clone();
        let finding = loaded.findings[&name]
            .iter()
            .find(|f| f.column == "rider_email")
            .unwrap()
            .clone();
        apply_finding(&mut loaded.metadata, &name, &finding).unwrap();
        let settings = TrainSettings {
            holdout_share,
            seed: 3,
            ..TrainSettings::default()
        };
        let rules = [(name.clone(), synthroute::demo::bike_rental_rules())]
            .into_iter()
            .collect();
        let model = train_model(
            &name,
            &dataset_of(&loaded),
            &loaded.metadata,
            &rules,
            &settings,
            &folder.0.join("nested").join("model.srm"),
            &Job::silent(),
        )
        .unwrap();
        (model, loaded)
    }

    #[test]
    fn training_holds_back_rows_and_saves_the_model() {
        let folder = TempFolder::new("train");
        let (model, _) = sample_model(&folder, 0.2);
        assert_eq!(model.train_rows(), 800);
        assert_eq!(model.holdout_rows(), 200);
        assert!(model.path.exists());
        assert!(load_model(&model.path).is_ok());
        assert!(model_matches_data(&model.handle, &model.train));
    }

    #[test]
    fn holding_back_nothing_trains_on_every_row() {
        let folder = TempFolder::new("no-holdout");
        let (model, _) = sample_model(&folder, 0.0);
        assert_eq!(model.train_rows(), 1000);
        assert!(model.holdout.is_none());
    }

    #[test]
    fn generating_and_scoring_work_end_to_end_with_no_copied_personal_data() {
        let folder = TempFolder::new("score");
        let (model, _) = sample_model(&folder, 0.2);
        let settings = GenerateSettings {
            rows: 800,
            seed: 4,
            ..GenerateSettings::default()
        };
        let synthetic = generate_rows(&model.handle, &settings, &Job::silent()).unwrap();
        let table = &synthetic["bike_rentals"];
        assert_eq!(table.nrows(), 800);
        assert!(
            !table
                .column("rider_email")
                .unwrap()
                .data
                .as_labels()
                .iter()
                .flatten()
                .any(|email| email.ends_with("@bikes.example"))
        );
        let scores = score(&model, &synthetic, &Job::silent()).unwrap();
        assert!(scores.quality.overall > 0.7, "{}", scores.quality.overall);
        assert!(
            scores.diagnostic.overall > 0.95,
            "{}",
            scores.diagnostic.overall
        );
        assert!(scores.audits[0].1.holdout_distance.is_some());
        assert!(!scores.hints.is_empty());
        // Keys and fake columns have no chart.
        let charts = &scores.comparisons["bike_rentals"];
        assert!(!charts.is_empty());
        assert!(
            charts
                .iter()
                .all(|c| c.column != "rental_id" && c.column != "rider_email")
        );
    }

    #[test]
    fn conditions_are_read_by_column_type_and_blank_rows_skipped() {
        let folder = TempFolder::new("conditions");
        let (model, _) = sample_model(&folder, 0.2);
        let settings = GenerateSettings {
            rows: 50,
            conditions: vec![
                ConditionRow {
                    column: "plan".to_string(),
                    value: "member".to_string(),
                },
                ConditionRow::default(),
            ],
            ..GenerateSettings::default()
        };
        let synthetic = generate_rows(&model.handle, &settings, &Job::silent()).unwrap();
        let ColumnData::Str(plans) = &synthetic["bike_rentals"].column("plan").unwrap().data else {
            panic!("plan should be text");
        };
        assert!(plans.iter().flatten().all(|plan| plan == "member"));

        let bad = GenerateSettings {
            conditions: vec![ConditionRow {
                column: "minutes".to_string(),
                value: "many".to_string(),
            }],
            ..GenerateSettings::default()
        };
        assert!(generate_rows(&model.handle, &bad, &Job::silent()).is_err());
    }

    #[test]
    fn suggesting_rules_finds_the_planted_ordering() {
        let folder = TempFolder::new("rules");
        let loaded = loaded_sample(&folder);
        let (name, table) = &loaded.tables[0];
        let suggestions = suggest_rules(
            &table.table,
            loaded.metadata.table(name).unwrap(),
            0,
            &Job::silent(),
        )
        .unwrap();
        assert!(
            suggestions
                .iter()
                .any(|s| s.rule.columns().contains(&"started_at")
                    && s.rule.columns().contains(&"ended_at")),
            "{suggestions:?}"
        );
    }

    #[test]
    fn settings_reach_the_model() {
        let folder = TempFolder::new("settings");
        let loaded = loaded_sample(&folder);
        let name = &loaded.tables[0].0;
        let settings = TrainSettings {
            default_distribution: DistributionKind::Norm,
            ..TrainSettings::default()
        };
        let model = train_model(
            name,
            &dataset_of(&loaded),
            &loaded.metadata,
            &BTreeMap::new(),
            &settings,
            &folder.0.join("m.srm"),
            &Job::silent(),
        )
        .unwrap();
        let ModelHandle::Single(synthesizer) = &model.handle else {
            panic!("expected a single-table model");
        };
        assert_eq!(
            synthesizer.learned_distributions().unwrap()["price"].distribution,
            "norm"
        );
    }

    #[test]
    fn linked_tables_train_generate_and_score() {
        let folder = TempFolder::new("linked");
        let paths = write_linked_sample_data(&folder.0, 200).unwrap();
        let loaded = load_files(&paths, None, &Job::silent()).unwrap();
        assert_eq!(
            loaded.metadata.relationships.len(),
            1,
            "{:?}",
            loaded.metadata
        );
        let settings = TrainSettings {
            model: ModelChoice::MultiTable,
            ..TrainSettings::default()
        };
        let model = train_model(
            "stations",
            &dataset_of(&loaded),
            &loaded.metadata,
            &BTreeMap::new(),
            &settings,
            &folder.0.join("m.srm"),
            &Job::silent(),
        )
        .unwrap();
        assert!(model.holdout.is_none());
        assert!(matches!(
            load_model(&model.path).unwrap(),
            ModelHandle::Multi(_)
        ));
        assert!(model_matches_data(&model.handle, &model.train));

        let generate = GenerateSettings {
            scale: 0.5,
            seed: 2,
            ..GenerateSettings::default()
        };
        let synthetic = generate_rows(&model.handle, &generate, &Job::silent()).unwrap();
        assert_eq!(synthetic["stations"].nrows(), 100);
        let scores = score(&model, &synthetic, &Job::silent()).unwrap();
        assert!(
            scores
                .quality
                .properties
                .iter()
                .any(|p| p.name == "Cardinality")
        );
        assert_eq!(scores.audits.len(), 2);
        // Foreign keys aren't scored or charted as columns.
        assert!(
            scores.comparisons["rentals"]
                .iter()
                .all(|chart| chart.column != "station_id")
        );
        let paths = write_tables(
            &synthetic,
            &model.handle.metadata(),
            &folder.0.join("out"),
            "",
        )
        .unwrap();
        assert!(paths["stations"].exists() && paths["rentals"].exists());
    }

    #[test]
    fn changed_data_no_longer_matches_a_saved_model() {
        let folder = TempFolder::new("stale");
        let (model, _) = sample_model(&folder, 0.0);
        let mut other = model.train.clone();
        let table = other.get_mut("bike_rentals").unwrap();
        let shorter = table.take(&[0, 1, 2]);
        *table = shorter;
        assert!(!model_matches_data(&model.handle, &other));
    }
}
