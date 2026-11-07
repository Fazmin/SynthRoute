//! Scores every single-table model against bounds that say what its numbers mean, with
//! no reference to any other library.
//!
//! - Column floor: each column drawn uniformly over its range or categories.
//! - Pair floor: real columns shuffled independently, so shapes are perfect and every link
//!   between columns is gone.
//! - Ceiling and copy control: the training rows themselves, scored against rows held back.
//!   This is as close as real data gets to other real data, so no model should beat it by
//!   much. It's also what copying would score, so the privacy columns must catch it.
//!
//! Prints a Markdown report.
//!
//!     cargo run --release -p synthroute --example benchmark -- demo
//!     cargo run --release -p synthroute --example benchmark -- data.csv [epochs]

use std::time::Instant;

use synthroute::split::train_holdout;
use synthroute::{
    Column, ColumnData, CopulaGanConfig, CtganConfig, GaussianCopulaConfig, Job, Metadata,
    ModelConfig, SampleOptions, Synthesizer, Table, TableMeta, TvaeConfig,
};
use synthroute_core::SynthRng;
use synthroute_eval::{
    AuditOptions, QualityReport, diagnostic_single, privacy_audit, quality_single,
};

const HOLDOUT_SHARE: f64 = 0.2;
const SEED: u64 = 1;

fn property(report: &QualityReport, name: &str) -> f64 {
    report
        .properties
        .iter()
        .find(|property| property.name == name)
        .and_then(|property| property.score)
        .unwrap_or(f64::NAN)
}

fn percent(value: f64) -> String {
    if value.is_nan() {
        "n/a".to_string()
    } else {
        format!("{:.1}%", value * 100.0)
    }
}

/// Each column drawn uniformly over its range or its categories.
fn uniform_floor(table: &Table, rows: usize) -> Table {
    let mut rng = SynthRng::keyed(SEED, "benchmark-uniform");
    let columns = table
        .columns()
        .iter()
        .map(|column| {
            let numbers = match &column.data {
                ColumnData::Num(_) => column.data.as_numbers(),
                _ => None,
            };
            match numbers {
                Some(values) => {
                    let present: Vec<f64> = values.into_iter().flatten().collect();
                    let low = present.iter().copied().fold(f64::INFINITY, f64::min);
                    let high = present.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    Column::num(
                        &column.name,
                        (0..rows)
                            .map(|_| Some(rng.uniform_range(low, high)))
                            .collect(),
                    )
                }
                None => {
                    let labels: std::collections::BTreeSet<String> =
                        column.data.as_labels().into_iter().flatten().collect();
                    let labels: Vec<String> = labels.into_iter().collect();
                    Column::string(
                        &column.name,
                        (0..rows)
                            .map(|_| labels.get(rng.below(labels.len().max(1))).cloned())
                            .collect(),
                    )
                }
            }
        })
        .collect();
    Table::new(columns).expect("every column has the same length")
}

/// Real columns, each shuffled on its own.
fn shuffled_floor(table: &Table) -> Table {
    let columns = table
        .columns()
        .iter()
        .enumerate()
        .map(|(index, column)| {
            let mut order: Vec<usize> = (0..table.nrows()).collect();
            SynthRng::keyed_path(SEED, "benchmark-shuffle", &[index as u64]).shuffle(&mut order);
            Column::new(&column.name, column.data.take(&order))
        })
        .collect();
    Table::new(columns).expect("every column has the same length")
}

fn row(
    name: &str,
    generated: &Table,
    train: &Table,
    holdout: &Table,
    meta: &TableMeta,
    seconds: Option<f64>,
) {
    let quality = quality_single(holdout, generated, meta).expect("the columns match");
    let validity = diagnostic_single(train, generated, meta).expect("the columns match");
    let audit = privacy_audit(
        train,
        Some(holdout),
        generated,
        meta,
        &AuditOptions::default(),
    )
    .expect("the columns match");
    let closer = audit
        .holdout_distance
        .as_ref()
        .map_or(f64::NAN, |distance| distance.closer_to_train_share);
    println!(
        "| {name} | {} | {} | {} | {} | {} | {} | {:?} | {} |",
        percent(quality.overall),
        percent(property(&quality, "Column Shapes")),
        percent(property(&quality, "Column Pair Trends")),
        percent(validity.overall),
        percent(audit.exact_copy_rate),
        percent(closer),
        audit.risk,
        seconds.map_or("-".to_string(), |seconds| format!("{seconds:.0}s")),
    );
    if audit.risk != synthroute_eval::Risk::Low {
        eprintln!("{name}: {:?}", audit.findings);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let source = args.get(1).map_or("demo", String::as_str);
    let epochs: usize = args
        .get(2)
        .and_then(|text| text.parse().ok())
        .unwrap_or(300);
    let (name, table, metadata) = if source == "demo" {
        let (table, metadata) = synthroute::demo::bike_rentals(20_000, 7);
        ("bike_rentals (fictional)".to_string(), table, metadata)
    } else {
        let table = Table::read_csv(source).expect("the file should be a CSV");
        let name = std::path::Path::new(source)
            .file_stem()
            .map_or("table".to_string(), |stem| {
                stem.to_string_lossy().into_owned()
            });
        let metadata = Metadata::detect_single(&name, &table).expect("columns can be detected");
        (name, table, metadata)
    };
    let (_, meta) = metadata.only_table().expect("one table");
    let table = table.conform(meta).expect("the table matches its metadata");
    let (train, holdout) = train_holdout(&table, HOLDOUT_SHARE, SEED);

    println!("### {name}\n");
    println!(
        "{} training rows, {} held back, {} columns, {epochs} epochs for neural models. Quality is scored against the held-back rows.\n",
        train.nrows(),
        holdout.nrows(),
        table.ncols()
    );
    println!(
        "| | Quality | Column shapes | Pair trends | Validity | Exact copies | Closer to train | Risk | Time |"
    );
    println!("|---|---|---|---|---|---|---|---|---|");
    row(
        "Column floor: uniform",
        &uniform_floor(&train, train.nrows()),
        &train,
        &holdout,
        meta,
        None,
    );
    row(
        "Pair floor: shuffled columns",
        &shuffled_floor(&train),
        &train,
        &holdout,
        meta,
        None,
    );
    row(
        "Ceiling and copy control: the training rows",
        &train,
        &train,
        &holdout,
        meta,
        None,
    );

    let common_tvae = TvaeConfig::default();
    let common_ctgan = CtganConfig::default();
    let models = [
        ModelConfig::GaussianCopula(GaussianCopulaConfig::default()),
        ModelConfig::Tvae(TvaeConfig {
            epochs,
            ..common_tvae
        }),
        ModelConfig::Ctgan(CtganConfig {
            epochs,
            ..common_ctgan.clone()
        }),
        ModelConfig::CopulaGan(CopulaGanConfig {
            ctgan: CtganConfig {
                epochs,
                ..common_ctgan
            },
            ..CopulaGanConfig::default()
        }),
    ];
    for config in models {
        let label = config.name();
        let mut model = Synthesizer::new(&metadata, config)
            .expect("the settings are valid")
            .with_seed(SEED);
        let started = Instant::now();
        model
            .fit(&train, &Job::silent())
            .expect("training should finish");
        let generated = model
            .sample(
                train.nrows(),
                &SampleOptions {
                    seed: SEED,
                    ..SampleOptions::default()
                },
                &Job::silent(),
            )
            .expect("generating should finish");
        let seconds = started.elapsed().as_secs_f64();
        row(label, &generated, &train, &holdout, meta, Some(seconds));
    }
    println!();
}
