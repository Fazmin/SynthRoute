//! The steps background jobs run. None of this touches the interface, so it can be
//! tested directly.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use synthroute::split::train_holdout;
use synthroute::{
    ColumnMeta, Condition, Constraint, Dataset, Job, Metadata, Result, RuleFinderOptions,
    SampleOptions, SynthError, Synthesizer, Table, TableMeta, Value, find_rules,
};
use synthroute_core::pii_radar::{PiiFinding, ScanOptions, scan_against_metadata};
use synthroute_eval::{
    AuditOptions, column_comparison, diagnostic_hints, diagnostic_single, pair_grid, privacy_audit,
    quality_hints, quality_single,
};

use crate::jobs::LoadedFiles;
use crate::state::{GenerateSettings, LoadedTable, Scores, TrainSettings, TrainedModel, profile};

/// A file's name without its extension, as a table name.
pub fn table_name_for(path: &Path) -> String {
    path.file_stem().map_or_else(
        || "table".to_string(),
        |stem| stem.to_string_lossy().into_owned(),
    )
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
    for (index, path) in paths.iter().enumerate() {
        job.check()?;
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
        job.progress_of(index + 1, paths.len());
    }
    job.stage("Detecting column types");
    let dataset: Dataset = tables
        .iter()
        .map(|(name, loaded)| (name.clone(), loaded.table.clone()))
        .collect();
    let mut metadata = Metadata::detect(&dataset)?;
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

/// Metadata for just one table of a project.
fn single_table_metadata(metadata: &Metadata, name: &str) -> Result<Metadata> {
    Ok(Metadata::single(name, metadata.table(name)?.clone()))
}

/// Trains on one table, holding rows back as settings ask, and saves the model.
pub fn train_model(
    table_name: &str,
    table: &Table,
    metadata: &Metadata,
    rules: &[Constraint],
    settings: &TrainSettings,
    model_path: &Path,
    job: &Job,
) -> Result<TrainedModel> {
    let metadata = single_table_metadata(metadata, table_name)?;
    let (train, holdout) = if settings.holdout_share > 0.0 {
        let (train, holdout) = train_holdout(table, settings.holdout_share, settings.seed);
        (train, (holdout.nrows() > 0).then_some(holdout))
    } else {
        (table.clone(), None)
    };
    let mut synthesizer =
        Synthesizer::new(&metadata, settings.model_config())?.with_seed(settings.seed);
    synthesizer.set_constraints(rules.to_vec());
    synthesizer.fit(&train, job)?;
    job.stage("Saving the model");
    if let Some(folder) = model_path.parent() {
        std::fs::create_dir_all(folder)
            .map_err(|e| SynthError::io(folder.display().to_string(), e))?;
    }
    synthesizer.save(model_path)?;
    Ok(TrainedModel {
        synthesizer: Arc::new(synthesizer),
        path: model_path.to_path_buf(),
        train,
        holdout,
    })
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
    synthesizer: &Synthesizer,
    settings: &GenerateSettings,
    job: &Job,
) -> Result<Table> {
    job.stage("Generating rows");
    let values = parse_conditions(synthesizer, settings)?;
    let options = SampleOptions {
        seed: settings.seed,
        batch_size: (settings.batch_size > 0).then_some(settings.batch_size),
        max_tries_per_batch: settings.max_tries.max(1),
    };
    synthesizer.sample_conditions(
        &[Condition {
            rows: settings.rows,
            values,
        }],
        &options,
        job,
    )
}

/// Scores generated data against the real rows, for quality, validity and privacy.
pub fn score(model: &TrainedModel, synthetic: &Table, job: &Job) -> Result<Scores> {
    let metadata = model.synthesizer.metadata();
    let (_, meta) = metadata.only_table()?;
    job.stage("Scoring quality");
    let quality = quality_single(&model.train, synthetic, meta)?;
    job.check()?;
    job.stage("Checking validity");
    let diagnostic = diagnostic_single(&model.train, synthetic, meta)?;
    job.check()?;
    job.stage("Checking privacy");
    // A table with only keys and fake columns has nothing an audit can compare.
    let audit = privacy_audit(
        &model.train,
        model.holdout.as_ref(),
        synthetic,
        meta,
        &AuditOptions::default(),
    )
    .ok();
    job.stage("Preparing charts");
    let mut comparisons = Vec::new();
    for name in meta.columns.keys() {
        if let Some(comparison) = column_comparison(&model.train, synthetic, meta, name)? {
            comparisons.push(comparison);
        }
    }
    let pairs = Some(pair_grid(&model.train, synthetic, meta)?);
    let mut hints = diagnostic_hints(&diagnostic);
    hints.extend(quality_hints(&quality));
    hints.sort_by_key(|hint| hint.level);
    // "All passed" and "no weak spots" only matter when they're the whole story.
    if hints
        .iter()
        .any(|hint| hint.level != synthroute_eval::HintLevel::Good)
    {
        hints.retain(|hint| hint.level != synthroute_eval::HintLevel::Good);
    }
    Ok(Scores {
        quality,
        diagnostic,
        audit,
        hints,
        comparisons,
        pairs,
    })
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
        let model = train_model(
            &name,
            &loaded.tables[0].1.table,
            &loaded.metadata,
            &synthroute::demo::bike_rental_rules(),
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
        assert_eq!(model.train.nrows(), 800);
        assert_eq!(model.holdout.as_ref().unwrap().nrows(), 200);
        assert!(model.path.exists());
        assert!(Synthesizer::load(&model.path).is_ok());
    }

    #[test]
    fn holding_back_nothing_trains_on_every_row() {
        let folder = TempFolder::new("no-holdout");
        let (model, _) = sample_model(&folder, 0.0);
        assert_eq!(model.train.nrows(), 1000);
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
        let synthetic = generate_rows(&model.synthesizer, &settings, &Job::silent()).unwrap();
        assert_eq!(synthetic.nrows(), 800);
        assert!(
            !synthetic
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
        let audit = scores.audit.as_ref().unwrap();
        assert!(audit.holdout_distance.is_some());
        assert!(!scores.comparisons.is_empty());
        assert!(!scores.hints.is_empty());
        // Keys and fake columns have no chart.
        assert!(
            scores
                .comparisons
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
                crate::state::ConditionRow {
                    column: "plan".to_string(),
                    value: "member".to_string(),
                },
                crate::state::ConditionRow::default(),
            ],
            ..GenerateSettings::default()
        };
        let synthetic = generate_rows(&model.synthesizer, &settings, &Job::silent()).unwrap();
        let ColumnData::Str(plans) = &synthetic.column("plan").unwrap().data else {
            panic!("plan should be text");
        };
        assert!(plans.iter().flatten().all(|plan| plan == "member"));

        let bad = GenerateSettings {
            conditions: vec![crate::state::ConditionRow {
                column: "minutes".to_string(),
                value: "many".to_string(),
            }],
            ..GenerateSettings::default()
        };
        assert!(generate_rows(&model.synthesizer, &bad, &Job::silent()).is_err());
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
        let (name, table) = &loaded.tables[0];
        let settings = TrainSettings {
            default_distribution: DistributionKind::Norm,
            ..TrainSettings::default()
        };
        let model = train_model(
            name,
            &table.table,
            &loaded.metadata,
            &[],
            &settings,
            &folder.0.join("m.srm"),
            &Job::silent(),
        )
        .unwrap();
        assert_eq!(
            model.synthesizer.learned_distributions().unwrap()["price"].distribution,
            "norm"
        );
    }
}
