//! The `synthroute` command line tool.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use serde::Serialize;
use synthroute::{
    ColumnMeta, Condition, Constraint, CopulaGanConfig, CtganConfig, DistributionKind,
    GaussianCopulaConfig, HmaConfig, Job, Metadata, ModelConfig, ModelKind, MultiSynthesizer,
    ParConfig, RuleFinderOptions, SampleOptions, SequentialSynthesizer, SynthError, Synthesizer,
    Table, TvaeConfig, find_rules, model_kind,
};
use synthroute_core::pii_radar::{ScanOptions, scan_against_metadata, scan_table};
use synthroute_core::{Dataset, JobEvent};
use synthroute_eval::{
    AuditOptions, diagnostic, diagnostic_hints, diagnostic_single, privacy_audit, quality,
    quality_hints, quality_single, score_band, sequential_report,
};

type CliResult<T> = Result<T, SynthError>;

#[derive(Parser)]
#[command(
    name = "synthroute",
    version,
    about = "Learn from real tables and generate realistic synthetic ones."
)]
struct Cli {
    /// Print only results, without progress.
    #[arg(long, global = true)]
    quiet: bool,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Detect metadata from CSV files.
    Detect {
        /// CSV files. Each file's name becomes its table's name.
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        /// Where to write the metadata JSON.
        #[arg(long, short)]
        output: PathBuf,
        /// Mark columns that PII Radar flags as that kind of personal data, so they get
        /// fake values. Without this, findings are only printed.
        #[arg(long)]
        apply_pii: bool,
    },
    /// Check metadata, and optionally data against it.
    Validate {
        #[arg(long, short)]
        metadata: PathBuf,
        /// CSV files to check.
        inputs: Vec<PathBuf>,
    },
    /// Scan CSV files for columns that look like personal data. Suggests only.
    ScanPii {
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        /// Print JSON.
        #[arg(long)]
        json: bool,
    },
    /// Find rules that seem to hold in the data, for you to review.
    FindRules {
        input: PathBuf,
        #[arg(long, short)]
        metadata: PathBuf,
        /// Write suggestions as a rules file for `fit --rules`.
        #[arg(long, short)]
        output: Option<PathBuf>,
        /// Print JSON.
        #[arg(long)]
        json: bool,
    },
    /// Train a model. One CSV trains a single-table model, and several linked CSVs
    /// train a multi-table model.
    Fit {
        /// CSV files. Each file's name must match its table in the metadata.
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        #[arg(long, short)]
        metadata: PathBuf,
        /// Where to save the model.
        #[arg(long, short)]
        output: PathBuf,
        /// Full model settings as JSON. Takes priority over the options below.
        #[arg(long)]
        config: Option<PathBuf>,
        /// The single-table model: gaussian_copula, tvae, ctgan, copula_gan, or par for
        /// a table with a sequence key.
        #[arg(long, default_value = "gaussian_copula")]
        model: String,
        /// Default distribution for the Gaussian copula.
        #[arg(long, default_value = "beta")]
        distribution: String,
        /// Passes through the data, for a neural model.
        #[arg(long)]
        epochs: Option<usize>,
        /// For par: a column that stays the same through a sequence. Can be repeated.
        #[arg(long = "context")]
        context: Vec<String>,
        /// Rules as JSON. For one table, a list of rules, as written by
        /// `find-rules --output`. For several, an object of lists, by table.
        #[arg(long)]
        rules: Option<PathBuf>,
        #[arg(long, default_value_t = 0)]
        seed: u64,
    },
    /// Generate rows from a saved model.
    Sample {
        /// The saved model.
        model: PathBuf,
        /// Rows to generate, for a single-table model.
        #[arg(long, short)]
        rows: Option<usize>,
        /// Sequences to generate, for a sequential model. As many as the real data if
        /// not given.
        #[arg(long)]
        sequences: Option<usize>,
        /// Multiplies the row count of top-level tables, for a multi-table model.
        #[arg(long, default_value_t = 1.0)]
        scale: f64,
        /// Where to write: a CSV for one table, or a folder for several.
        #[arg(long, short)]
        output: PathBuf,
        /// Fix a column to a value, as column=value. Can be repeated.
        #[arg(long = "condition", short = 'c')]
        conditions: Vec<String>,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        #[arg(long)]
        batch_size: Option<usize>,
        #[arg(long, default_value_t = 100)]
        max_tries: usize,
    },
    /// Score synthetic data against real data, for quality and validity.
    Evaluate {
        /// Real data: a CSV file, or a folder of them for multi-table data.
        #[arg(long)]
        real: PathBuf,
        /// Synthetic data: a CSV file, or a folder of them.
        #[arg(long)]
        synthetic: PathBuf,
        #[arg(long, short)]
        metadata: PathBuf,
        /// Print JSON.
        #[arg(long)]
        json: bool,
    },
    /// Check for copied rows and other privacy problems. This is an empirical check of
    /// one dataset, not a privacy guarantee.
    Audit {
        /// The data the model trained on.
        #[arg(long)]
        train: PathBuf,
        /// Real rows the model never saw. Strongly recommended.
        #[arg(long)]
        holdout: Option<PathBuf>,
        #[arg(long)]
        synthetic: PathBuf,
        #[arg(long, short)]
        metadata: PathBuf,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Print JSON.
        #[arg(long)]
        json: bool,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let job = job_for(cli.quiet);
    match run(cli.command, &job) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

/// A job that prints stages to stderr, so results on stdout can be piped.
fn job_for(quiet: bool) -> Job {
    if quiet {
        return Job::silent();
    }
    Job::with_sink(|event| match event {
        JobEvent::Stage(name) => eprintln!("{name}..."),
        JobEvent::Note(note) => eprintln!("note: {note}"),
        JobEvent::Metric { name, step, value } if step % 50 == 0 => {
            eprintln!("  step {step}: {name} {value:.3}");
        }
        JobEvent::Progress(_) | JobEvent::Metric { .. } => {}
    })
}

fn table_name(path: &Path) -> String {
    path.file_stem().map_or_else(
        || "table".to_string(),
        |stem| stem.to_string_lossy().into_owned(),
    )
}

fn print_json<T: Serialize>(value: &T) -> CliResult<()> {
    println!("{}", serde_json::to_string_pretty(value)?);
    Ok(())
}

/// Reads one CSV, or every CSV in a folder, as a dataset.
fn read_dataset(path: &Path) -> CliResult<Dataset> {
    let mut data = Dataset::new();
    if path.is_dir() {
        let display = path.display().to_string();
        let mut files: Vec<PathBuf> = std::fs::read_dir(path)
            .map_err(|e| SynthError::io(&display, e))?
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .filter(|file| {
                file.extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("csv"))
            })
            .collect();
        files.sort();
        for file in files {
            data.insert(table_name(&file), Table::read_csv(&file)?);
        }
    } else {
        data.insert(table_name(path), Table::read_csv(path)?);
    }
    Ok(data)
}

fn run(command: Command, job: &Job) -> CliResult<()> {
    match command {
        Command::Detect {
            inputs,
            output,
            apply_pii,
        } => detect(&inputs, &output, apply_pii),
        Command::Validate { metadata, inputs } => validate(&metadata, &inputs),
        Command::ScanPii { inputs, json } => scan_pii(&inputs, json),
        Command::FindRules {
            input,
            metadata,
            output,
            json,
        } => find_rules_command(&input, &metadata, output.as_deref(), json),
        Command::Fit {
            inputs,
            metadata,
            output,
            config,
            model,
            distribution,
            epochs,
            context,
            rules,
            seed,
        } => fit(
            &inputs,
            &metadata,
            &output,
            &ModelOptions {
                config,
                model,
                distribution,
                epochs,
                context,
            },
            rules.as_deref(),
            seed,
            job,
        ),
        Command::Sample {
            model,
            rows,
            sequences,
            scale,
            output,
            conditions,
            seed,
            batch_size,
            max_tries,
        } => match model_kind(&model)? {
            ModelKind::MultiTable => sample_multi(&model, scale, &output, seed, job),
            ModelKind::Sequential => sample_sequences(&model, sequences, &output, seed, job),
            _ => sample(
                &model,
                rows.ok_or_else(|| {
                    SynthError::Config("say how many rows with --rows".to_string())
                })?,
                &output,
                &conditions,
                SampleOptions {
                    seed,
                    batch_size,
                    max_tries_per_batch: max_tries,
                },
                job,
            ),
        },
        Command::Evaluate {
            real,
            synthetic,
            metadata,
            json,
        } => evaluate(&real, &synthetic, &metadata, json),
        Command::Audit {
            train,
            holdout,
            synthetic,
            metadata,
            seed,
            json,
        } => audit(
            &train,
            holdout.as_deref(),
            &synthetic,
            &metadata,
            seed,
            json,
        ),
    }
}

fn detect(inputs: &[PathBuf], output: &Path, apply_pii: bool) -> CliResult<()> {
    let mut data = Dataset::new();
    for input in inputs {
        data.insert(table_name(input), Table::read_csv(input)?);
    }
    let mut metadata = Metadata::detect(&data)?;
    for (name, table) in &data {
        let findings = scan_against_metadata(table, metadata.table(name)?, &ScanOptions::default());
        for finding in findings {
            // A key column stays a key: its generator already replaces real values.
            let is_key = metadata.table(name)?.is_key(&finding.column);
            let applied = apply_pii && !is_key;
            if applied {
                metadata.update_column(
                    name,
                    &finding.column,
                    ColumnMeta::semantic(finding.suggested_sdtype.clone()),
                )?;
            }
            println!(
                "{name}.{}: looks like {} ({:.0}% confidence). {}. {}",
                finding.column,
                finding.suggested_sdtype,
                finding.confidence * 100.0,
                finding.evidence,
                if applied {
                    "Marked as personal data."
                } else if is_key {
                    "It's a key, so its values are replaced anyway."
                } else {
                    "Not changed: use --apply-pii, or edit the metadata."
                }
            );
        }
    }
    metadata.save(output)?;
    println!(
        "Wrote metadata for {} table(s) and {} relationship(s) to {}. Review it before training.",
        metadata.tables.len(),
        metadata.relationships.len(),
        output.display()
    );
    Ok(())
}

fn validate(metadata_path: &Path, inputs: &[PathBuf]) -> CliResult<()> {
    let metadata = Metadata::load(metadata_path)?;
    if inputs.is_empty() {
        metadata.validate()?;
        println!("The metadata is valid.");
        return Ok(());
    }
    let mut data = Dataset::new();
    for input in inputs {
        data.insert(table_name(input), Table::read_csv(input)?);
    }
    metadata.validate_data(&data)?;
    println!("The metadata is valid, and the data matches it.");
    Ok(())
}

fn scan_pii(inputs: &[PathBuf], json: bool) -> CliResult<()> {
    let mut all = BTreeMap::new();
    for input in inputs {
        let table = Table::read_csv(input)?;
        all.insert(
            table_name(input),
            scan_table(&table, &ScanOptions::default()),
        );
    }
    if json {
        return print_json(&all);
    }
    for (table, findings) in &all {
        if findings.is_empty() {
            println!("{table}: no likely personal data found");
        }
        for finding in findings {
            println!(
                "{table}.{}: likely {} ({:.0}% confidence). {}",
                finding.column,
                finding.suggested_sdtype,
                finding.confidence * 100.0,
                finding.evidence
            );
        }
    }
    Ok(())
}

fn find_rules_command(
    input: &Path,
    metadata_path: &Path,
    output: Option<&Path>,
    json: bool,
) -> CliResult<()> {
    let metadata = Metadata::load(metadata_path)?;
    let (_, meta) = metadata.only_table()?;
    let table = Table::read_csv(input)?.conform(meta)?;
    let suggestions = find_rules(&table, meta, &RuleFinderOptions::default())?;
    if let Some(path) = output {
        let rules: Vec<&Constraint> = suggestions.iter().map(|s| &s.rule).collect();
        let text = serde_json::to_string_pretty(&rules)?;
        std::fs::write(path, text).map_err(|e| SynthError::io(path.display().to_string(), e))?;
    }
    if json {
        return print_json(&suggestions);
    }
    if suggestions.is_empty() {
        println!("No rules found.");
    }
    for suggestion in &suggestions {
        println!("{}\n  {}", suggestion.rule.describe(), suggestion.evidence);
    }
    Ok(())
}

fn read_text(path: &Path) -> CliResult<String> {
    std::fs::read_to_string(path).map_err(|e| SynthError::io(path.display().to_string(), e))
}

#[allow(clippy::too_many_arguments)]
fn fit_sequential(
    inputs: &[PathBuf],
    metadata: &Metadata,
    output: &Path,
    choice: &ModelOptions,
    seed: u64,
    job: &Job,
) -> CliResult<()> {
    let [input] = inputs else {
        return Err(SynthError::Config(format!(
            "a sequential model trains on one table, but {} files were given",
            inputs.len()
        )));
    };
    let config = match &choice.config {
        Some(path) => serde_json::from_str::<ParConfig>(&read_text(path)?)?,
        None => {
            let defaults = ParConfig::default();
            ParConfig {
                epochs: choice.epochs.unwrap_or(defaults.epochs),
                context_columns: choice.context.clone(),
                ..defaults
            }
        }
    };
    let mut synthesizer = SequentialSynthesizer::new(metadata, config)?.with_seed(seed);
    let table = Table::read_csv(input)?;
    synthesizer.fit(&table, job)?;
    synthesizer.save(output)?;
    println!(
        "Trained on {} sequences, {} rows. Saved the model to {}.",
        synthesizer.trained_sequences().unwrap_or(0),
        table.nrows(),
        output.display()
    );
    Ok(())
}

/// The model options on `fit`.
struct ModelOptions {
    /// Full settings as JSON, which take priority over the others.
    config: Option<PathBuf>,
    model: String,
    distribution: String,
    epochs: Option<usize>,
    context: Vec<String>,
}

impl ModelOptions {
    fn ctgan_config(&self) -> CtganConfig {
        let defaults = CtganConfig::default();
        CtganConfig {
            epochs: self.epochs.unwrap_or(defaults.epochs),
            ..defaults
        }
    }

    fn config(&self) -> CliResult<ModelConfig> {
        match self.model.as_str() {
            "gaussian_copula" => {
                if self.epochs.is_some() {
                    return Err(SynthError::Config(
                        "--epochs is for neural models, and the Gaussian copula doesn't train in epochs"
                            .to_string(),
                    ));
                }
                Ok(ModelConfig::GaussianCopula(GaussianCopulaConfig {
                    default_distribution: DistributionKind::parse(&self.distribution)?,
                    ..GaussianCopulaConfig::default()
                }))
            }
            "tvae" => {
                let defaults = TvaeConfig::default();
                Ok(ModelConfig::Tvae(TvaeConfig {
                    epochs: self.epochs.unwrap_or(defaults.epochs),
                    ..defaults
                }))
            }
            "ctgan" => Ok(ModelConfig::Ctgan(self.ctgan_config())),
            "copula_gan" => Ok(ModelConfig::CopulaGan(CopulaGanConfig {
                ctgan: self.ctgan_config(),
                default_distribution: DistributionKind::parse(&self.distribution)?,
                ..CopulaGanConfig::default()
            })),
            other => Err(SynthError::Config(format!(
                "unknown model '{other}'. Use gaussian_copula, tvae, ctgan, copula_gan or par."
            ))),
        }
    }
}

fn fit(
    inputs: &[PathBuf],
    metadata_path: &Path,
    output: &Path,
    choice: &ModelOptions,
    rules_path: Option<&Path>,
    seed: u64,
    job: &Job,
) -> CliResult<()> {
    let metadata = Metadata::load(metadata_path)?;
    let config_path = choice.config.as_deref();
    if metadata.tables.len() > 1 {
        if choice.model != "gaussian_copula" || choice.epochs.is_some() {
            return Err(SynthError::Config(
                "linked tables train with their own model, so --model and --epochs don't apply"
                    .to_string(),
            ));
        }
        return fit_multi(
            inputs,
            &metadata,
            output,
            config_path,
            rules_path,
            seed,
            job,
        );
    }
    if choice.model == "par" {
        return fit_sequential(inputs, &metadata, output, choice, seed, job);
    }
    let [input] = inputs else {
        return Err(SynthError::Config(format!(
            "the metadata has one table, but {} files were given",
            inputs.len()
        )));
    };
    let config = match config_path {
        Some(path) => serde_json::from_str::<ModelConfig>(&read_text(path)?)?,
        None => choice.config()?,
    };
    let mut synthesizer = Synthesizer::new(&metadata, config)?.with_seed(seed);
    if let Some(path) = rules_path {
        synthesizer.set_constraints(serde_json::from_str(&read_text(path)?)?);
    }
    let table = Table::read_csv(input)?;
    synthesizer.fit(&table, job)?;
    synthesizer.save(output)?;
    println!(
        "Trained on {} rows. Saved the model to {}.",
        table.nrows(),
        output.display()
    );
    println!("{MODEL_FILE_NOTE}");
    Ok(())
}

/// Printed after training, so nobody treats a model file as harmless.
const MODEL_FILE_NOTE: &str = "Model files can contain values from your data, such as categories and ranges, and aren't encrypted.";

fn fit_multi(
    inputs: &[PathBuf],
    metadata: &Metadata,
    output: &Path,
    config_path: Option<&Path>,
    rules_path: Option<&Path>,
    seed: u64,
    job: &Job,
) -> CliResult<()> {
    let config = match config_path {
        Some(path) => serde_json::from_str::<HmaConfig>(&read_text(path)?)?,
        None => HmaConfig::default(),
    };
    let mut data = Dataset::new();
    for input in inputs {
        data.insert(table_name(input), Table::read_csv(input)?);
    }
    let mut synthesizer = MultiSynthesizer::new(metadata, config)?.with_seed(seed);
    if let Some(path) = rules_path {
        let rules: BTreeMap<String, Vec<Constraint>> = serde_json::from_str(&read_text(path)?)?;
        for (table, table_rules) in rules {
            synthesizer.set_constraints(&table, table_rules)?;
        }
    }
    synthesizer.fit(&data, job)?;
    synthesizer.save(output)?;
    let rows: usize = data.values().map(Table::nrows).sum();
    println!(
        "Trained on {} tables and {rows} rows. Saved the model to {}.",
        data.len(),
        output.display()
    );
    println!("{MODEL_FILE_NOTE}");
    Ok(())
}

fn sample_sequences(
    model: &Path,
    sequences: Option<usize>,
    output: &Path,
    seed: u64,
    job: &Job,
) -> CliResult<()> {
    let synthesizer = SequentialSynthesizer::load(model)?;
    let table = synthesizer.sample(sequences, seed, job)?;
    let metadata = synthesizer.metadata();
    let (_, meta) = metadata.only_table()?;
    table.write_csv(output, Some(meta))?;
    println!("Wrote {} rows to {}.", table.nrows(), output.display());
    Ok(())
}

fn sample_multi(model: &Path, scale: f64, output: &Path, seed: u64, job: &Job) -> CliResult<()> {
    let synthesizer = MultiSynthesizer::load(model)?;
    let data = synthesizer.sample_scale(scale, seed, job)?;
    std::fs::create_dir_all(output).map_err(|e| SynthError::io(output.display().to_string(), e))?;
    let metadata = synthesizer.metadata();
    for (name, table) in &data {
        table.write_csv(
            output.join(format!("{name}.csv")),
            Some(metadata.table(name)?),
        )?;
        println!("Wrote {} rows to {name}.csv.", table.nrows());
    }
    Ok(())
}

fn sample(
    model: &Path,
    rows: usize,
    output: &Path,
    conditions: &[String],
    options: SampleOptions,
    job: &Job,
) -> CliResult<()> {
    let synthesizer = Synthesizer::load(model)?;
    let mut values = BTreeMap::new();
    for condition in conditions {
        let (column, text) = condition.split_once('=').ok_or_else(|| {
            SynthError::Config(format!("'{condition}' isn't in the form column=value"))
        })?;
        values.insert(
            column.to_string(),
            synthesizer.parse_condition_value(column, text)?,
        );
    }
    let table = synthesizer.sample_conditions(&[Condition { rows, values }], &options, job)?;
    let metadata = synthesizer.metadata();
    let (_, meta) = metadata.only_table()?;
    table.write_csv(output, Some(meta))?;
    println!("Wrote {} rows to {}.", table.nrows(), output.display());
    Ok(())
}

#[derive(Serialize)]
struct EvaluationOutput<'a> {
    quality: &'a synthroute_eval::QualityReport,
    diagnostic: &'a synthroute_eval::DiagnosticReport,
    #[serde(skip_serializing_if = "Option::is_none")]
    sequences: Option<&'a synthroute_eval::SequentialReport>,
}

fn evaluate(
    real_path: &Path,
    synthetic_path: &Path,
    metadata_path: &Path,
    json: bool,
) -> CliResult<()> {
    let metadata = Metadata::load(metadata_path)?;
    let real = read_dataset(real_path)?;
    let synthetic = read_dataset(synthetic_path)?;
    let (quality_report, diagnostic_report) = if metadata.tables.len() == 1 {
        let (_, meta) = metadata.only_table()?;
        let first = |data: &Dataset| {
            data.values()
                .next()
                .cloned()
                .ok_or_else(|| SynthError::Data("no CSV data was found".to_string()))
        };
        let (real_table, synthetic_table) = (first(&real)?, first(&synthetic)?);
        (
            quality_single(&real_table, &synthetic_table, meta)?,
            diagnostic_single(&real_table, &synthetic_table, meta)?,
        )
    } else {
        (
            quality(&real, &synthetic, &metadata)?,
            diagnostic(&real, &synthetic, &metadata)?,
        )
    };
    let sequences = match metadata.only_table() {
        Ok((_, meta)) if meta.sequence_key.is_some() => {
            let first = |data: &Dataset| {
                data.values()
                    .next()
                    .cloned()
                    .ok_or_else(|| SynthError::Data("no CSV data was found".to_string()))
            };
            Some(sequential_report(
                &first(&real)?,
                &first(&synthetic)?,
                meta,
            )?)
        }
        _ => None,
    };
    if json {
        return print_json(&EvaluationOutput {
            quality: &quality_report,
            diagnostic: &diagnostic_report,
            sequences: sequences.as_ref(),
        });
    }
    if let Some(report) = &sequences {
        println!("Sequences: {:.1}%", report.overall * 100.0);
        if let Some(lengths) = report.sequence_length {
            println!("  Lengths: {:.1}%", lengths * 100.0);
        }
    }
    println!(
        "Quality: {:.1}% ({})",
        quality_report.overall * 100.0,
        score_band(quality_report.overall)
    );
    for property in &quality_report.properties {
        match property.score {
            Some(score) => println!("  {}: {:.1}%", property.name, score * 100.0),
            None => println!("  {}: nothing to score", property.name),
        }
    }
    println!("Validity: {:.1}%", diagnostic_report.overall * 100.0);
    for property in &diagnostic_report.properties {
        if let Some(score) = property.score {
            println!("  {}: {:.1}%", property.name, score * 100.0);
        }
    }
    println!("Next steps:");
    for hint in diagnostic_hints(&diagnostic_report)
        .iter()
        .chain(&quality_hints(&quality_report))
    {
        println!("  - {}", hint.message);
    }
    Ok(())
}

fn audit(
    train: &Path,
    holdout: Option<&Path>,
    synthetic: &Path,
    metadata_path: &Path,
    seed: u64,
    json: bool,
) -> CliResult<()> {
    let metadata = Metadata::load(metadata_path)?;
    let (_, meta) = metadata.only_table()?;
    let train_table = Table::read_csv(train)?;
    let synthetic_table = Table::read_csv(synthetic)?;
    let holdout_table = holdout.map(Table::read_csv).transpose()?;
    let options = AuditOptions {
        seed,
        ..AuditOptions::default()
    };
    let report = privacy_audit(
        &train_table,
        holdout_table.as_ref(),
        &synthetic_table,
        meta,
        &options,
    )?;
    if json {
        return print_json(&report);
    }
    println!("Risk: {:?}", report.risk);
    println!(
        "Exact copies of training rows: {:.2}%",
        report.exact_copy_rate * 100.0
    );
    if let Some(distance) = &report.holdout_distance {
        println!(
            "Rows closer to training than to unseen data: {:.1}% (about 50% is expected)",
            distance.closer_to_train_share * 100.0
        );
    }
    for finding in &report.findings {
        println!("- {finding}");
    }
    Ok(())
}
