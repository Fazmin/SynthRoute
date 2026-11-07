//! End-to-end tests of CTGAN and CopulaGAN on planted data with known answers. Scores come
//! from `synthroute-eval`, which shares no encoding code with the models.

use std::sync::OnceLock;

use synthroute::job_event::JobEvent;
use synthroute::{
    Column, ColumnMeta, Condition, CopulaGanConfig, CtganConfig, GaussianCopulaConfig, Job,
    Metadata, ModelConfig, SampleOptions, SynthError, Synthesizer, Table, TableMeta, Value,
};
use synthroute_core::SynthRng;
use synthroute_eval::metrics::ks_complement_values;
use synthroute_eval::quality_single;

const ROWS: usize = 5000;
/// The documented default.
const EPOCHS: usize = 300;

/// `segment` has a 2% category with its own far-off `amount`. `gappy` is missing 15% of
/// the time.
fn planted() -> (Table, Metadata) {
    let mut rng = SynthRng::new(70);
    let (mut segments, mut amounts, mut gappy) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..ROWS {
        let pick = rng.uniform();
        let (segment, center, spread) = if pick < 0.02 {
            ("rare", 100.0, 3.0)
        } else if pick < 0.51 {
            ("north", 10.0, 2.0)
        } else {
            ("south", 30.0, 4.0)
        };
        segments.push(Some(segment.to_string()));
        amounts.push(Some(center + spread * rng.normal()));
        gappy.push((!rng.bernoulli(0.15)).then(|| rng.normal()));
    }
    let table = Table::new(vec![
        Column::string("segment", segments),
        Column::num("amount", amounts),
        Column::num("gappy", gappy),
    ])
    .unwrap();
    let metadata = Metadata::single(
        "planted",
        TableMeta {
            columns: [
                ("segment".to_string(), ColumnMeta::categorical()),
                ("amount".to_string(), ColumnMeta::numerical()),
                ("gappy".to_string(), ColumnMeta::numerical()),
            ]
            .into_iter()
            .collect(),
            ..TableMeta::default()
        },
    );
    (table, metadata)
}

fn ctgan(epochs: usize) -> ModelConfig {
    ModelConfig::Ctgan(CtganConfig {
        epochs,
        ..CtganConfig::default()
    })
}

fn train(config: ModelConfig, seed: u64) -> (Synthesizer, Table, Metadata) {
    let (table, metadata) = planted();
    let mut synthesizer = Synthesizer::new(&metadata, config).unwrap().with_seed(seed);
    synthesizer.fit(&table, &Job::silent()).unwrap();
    (synthesizer, table, metadata)
}

/// One model shared by the tests that only read from it, since training takes a while.
fn shared() -> &'static (Synthesizer, Table, Metadata) {
    static MODEL: OnceLock<(Synthesizer, Table, Metadata)> = OnceLock::new();
    MODEL.get_or_init(|| train(ctgan(EPOCHS), 1))
}

fn sample(synthesizer: &Synthesizer, rows: usize, seed: u64) -> Table {
    synthesizer
        .sample(
            rows,
            &SampleOptions {
                seed,
                ..SampleOptions::default()
            },
            &Job::silent(),
        )
        .unwrap()
}

fn within(table: &Table, number: &str, category: &str, label: &str) -> Vec<f64> {
    let numbers = table.column(number).unwrap().data.as_numbers().unwrap();
    let labels = table.column(category).unwrap().data.as_labels();
    numbers
        .iter()
        .zip(&labels)
        .filter(|(_, l)| l.as_deref() == Some(label))
        .filter_map(|(n, _)| *n)
        .collect()
}

fn share(table: &Table, column: &str, label: &str) -> f64 {
    let labels = table.column(column).unwrap().data.as_labels();
    labels
        .iter()
        .filter(|l| l.as_deref() == Some(label))
        .count() as f64
        / labels.len() as f64
}

#[test]
fn milestone_gate_each_category_keeps_its_own_distribution() {
    let (synthesizer, table, _) = shared();
    let synthetic = sample(synthesizer, ROWS * 2, 2);
    let rare = share(&synthetic, "segment", "rare");
    assert!((0.01..=0.04).contains(&rare), "rare share {rare}");
    for label in ["rare", "north", "south"] {
        let real = within(table, "amount", "segment", label);
        let generated = within(&synthetic, "amount", "segment", label);
        let score = ks_complement_values(&real, &generated).unwrap();
        assert!(score > 0.75, "{label}: KS complement {score}");
    }
}

#[test]
fn milestone_gate_gradient_norms_stay_near_one_on_interpolated_rows() {
    let (table, metadata) = planted();
    let norms = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = std::sync::Arc::clone(&norms);
    let job = Job::with_sink(move |event| {
        if let JobEvent::Metric { name, value, .. } = event
            && name == "gradient norm"
        {
            sink.lock().unwrap().push(value);
        }
    });
    let mut synthesizer = Synthesizer::new(&metadata, ctgan(EPOCHS / 3)).unwrap();
    synthesizer.fit(&table, &job).unwrap();
    let norms = norms.lock().unwrap();
    assert_eq!(norms.len(), EPOCHS / 3);
    // The penalty needs some epochs to take hold, so this reads the later ones.
    let settled = &norms[norms.len() / 2..];
    let mean = settled.iter().sum::<f64>() / settled.len() as f64;
    let (low, high) = settled
        .iter()
        .fold((f64::MAX, f64::MIN), |(low, high), norm| {
            (low.min(*norm), high.max(*norm))
        });
    assert!((mean - 1.0).abs() < 0.15, "mean norm {mean}");
    assert!(low > 0.7 && high < 1.3, "norms from {low} to {high}");
}

#[test]
fn overall_quality_is_high() {
    let (synthesizer, table, metadata) = shared();
    let synthetic = sample(synthesizer, ROWS, 3);
    let meta = metadata.only_table().unwrap().1;
    let report = quality_single(table, &synthetic, meta).unwrap();
    assert!(report.overall > 0.85, "{report:#?}");
}

#[test]
fn missing_values_keep_their_rate() {
    let (synthesizer, _, _) = shared();
    let synthetic = sample(synthesizer, ROWS, 4);
    let data = &synthetic.column("gappy").unwrap().data;
    let rate = data.null_count() as f64 / data.len() as f64;
    assert!((rate - 0.15).abs() < 0.04, "missing rate {rate}");
}

#[test]
fn a_rare_category_is_generated_directly_and_brings_its_numbers() {
    let (synthesizer, _, _) = shared();
    let rows = synthesizer
        .sample_conditions(
            &[Condition {
                rows: 100,
                values: [("segment".to_string(), Value::Str("rare".to_string()))]
                    .into_iter()
                    .collect(),
            }],
            &SampleOptions::default(),
            &Job::silent(),
        )
        .unwrap();
    assert_eq!(rows.nrows(), 100);
    assert!((share(&rows, "segment", "rare") - 1.0).abs() < 1e-12);
    let amounts = within(&rows, "amount", "segment", "rare");
    let mean = amounts.iter().sum::<f64>() / amounts.len() as f64;
    assert!((mean - 100.0).abs() < 15.0, "mean {mean}");
}

#[test]
fn both_losses_are_reported_per_epoch() {
    let (table, metadata) = planted();
    let table = table.take(&(0..1000).collect::<Vec<_>>());
    let reported = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = std::sync::Arc::clone(&reported);
    let job = Job::with_sink(move |event| {
        if let JobEvent::Metric { name, .. } = event {
            sink.lock().unwrap().push(name);
        }
    });
    let mut synthesizer = Synthesizer::new(&metadata, ctgan(4)).unwrap();
    synthesizer.fit(&table, &job).unwrap();
    let history = synthesizer.loss_history();
    assert_eq!(history.len(), 2);
    assert_eq!(history[0].name, "Generator");
    assert_eq!(history[1].name, "Discriminator");
    assert!(history.iter().all(|series| series.values.len() == 4));
    assert!(
        history
            .iter()
            .all(|series| series.values.iter().all(|value| value.is_finite()))
    );
    let reported = reported.lock().unwrap();
    assert_eq!(
        reported.iter().filter(|n| *n == "generator loss").count(),
        4
    );
    assert_eq!(
        reported
            .iter()
            .filter(|n| *n == "discriminator loss")
            .count(),
        4
    );
}

#[test]
fn seeds_reproduce_exactly_across_thread_counts() {
    let run = |threads: usize, seed: u64| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let (table, metadata) = planted();
                let table = table.take(&(0..1000).collect::<Vec<_>>());
                let mut synthesizer = Synthesizer::new(&metadata, ctgan(2))
                    .unwrap()
                    .with_seed(seed);
                synthesizer.fit(&table, &Job::silent()).unwrap();
                let rows = sample(&synthesizer, 500, 9);
                (synthesizer.loss_history(), rows)
            })
    };
    let (losses, rows) = run(1, 8);
    let (other_losses, other_rows) = run(6, 8);
    assert_eq!(losses, other_losses);
    assert_eq!(rows.fingerprint(), other_rows.fingerprint());
    let (changed, _) = run(1, 80);
    assert_ne!(losses, changed);
}

#[test]
fn saved_models_load_and_sample_identically() {
    let (synthesizer, _, _) = shared();
    let folder = std::env::temp_dir().join(format!("synthroute-ctgan-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let path = folder.join("model.srm");
    synthesizer.save(&path).unwrap();
    let loaded = Synthesizer::load(&path).unwrap();
    assert_eq!(
        sample(synthesizer, 300, 6).fingerprint(),
        sample(&loaded, 300, 6).fingerprint()
    );
    assert_eq!(loaded.parameters().name(), "CTGAN");
    std::fs::remove_dir_all(&folder).unwrap();
}

#[test]
fn cancelling_stops_training_and_leaves_no_model() {
    let (table, metadata) = planted();
    let job = Job::silent();
    let canceller = job.clone();
    let mut synthesizer = Synthesizer::new(&metadata, ctgan(100_000)).unwrap();
    let handle = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(100));
        canceller.cancel();
    });
    assert!(matches!(
        synthesizer.fit(&table, &job),
        Err(SynthError::Cancelled)
    ));
    handle.join().unwrap();
    assert!(!synthesizer.is_fitted());
}

#[test]
fn a_batch_size_the_pack_cannot_divide_is_refused() {
    let (table, metadata) = planted();
    for (batch_size, pac) in [(505, 10), (501, 3), (0, 10)] {
        let config = ModelConfig::Ctgan(CtganConfig {
            batch_size,
            pac,
            epochs: 1,
            ..CtganConfig::default()
        });
        let mut synthesizer = Synthesizer::new(&metadata, config).unwrap();
        let message = synthesizer
            .fit(&table, &Job::silent())
            .unwrap_err()
            .to_string();
        assert!(message.contains("even and divisible"), "{message}");
    }
}

#[test]
fn a_table_with_no_categories_trains() {
    let mut rng = SynthRng::new(72);
    let values: Vec<Option<f64>> = (0..600).map(|_| Some(rng.normal())).collect();
    let table = Table::new(vec![Column::num("only", values)]).unwrap();
    let metadata = Metadata::single(
        "numbers",
        TableMeta {
            columns: [("only".to_string(), ColumnMeta::numerical())]
                .into_iter()
                .collect(),
            ..TableMeta::default()
        },
    );
    let mut synthesizer = Synthesizer::new(&metadata, ctgan(3)).unwrap();
    synthesizer.fit(&table, &Job::silent()).unwrap();
    assert_eq!(sample(&synthesizer, 25, 1).nrows(), 25);
}

#[test]
fn a_table_smaller_than_a_batch_trains() {
    let (table, metadata) = planted();
    let small = table.take(&(0..40).collect::<Vec<_>>());
    let mut synthesizer = Synthesizer::new(&metadata, ctgan(3)).unwrap();
    synthesizer.fit(&small, &Job::silent()).unwrap();
    assert_eq!(sample(&synthesizer, 25, 1).nrows(), 25);
}

#[test]
fn one_row_at_a_time_works() {
    // Batch statistics couldn't do this, which is why generating uses running ones.
    let (synthesizer, _, _) = shared();
    assert_eq!(sample(synthesizer, 1, 7).nrows(), 1);
}

#[test]
fn copula_gan_trains_generates_and_reports_its_columns_in_range() {
    let config = ModelConfig::CopulaGan(CopulaGanConfig {
        ctgan: CtganConfig {
            epochs: EPOCHS / 3,
            ..CtganConfig::default()
        },
        ..CopulaGanConfig::default()
    });
    let (synthesizer, table, metadata) = train(config, 3);
    assert_eq!(synthesizer.parameters().name(), "CopulaGAN");
    assert_eq!(synthesizer.loss_history().len(), 2);
    let synthetic = sample(&synthesizer, ROWS, 5);
    let meta = metadata.only_table().unwrap().1;
    let report = quality_single(&table, &synthetic, meta).unwrap();
    assert!(report.overall > 0.7, "{report:#?}");
}

#[test]
fn it_beats_the_copula_on_a_many_peaked_link() {
    let rows = 4000;
    let mut rng = SynthRng::new(71);
    let (mut rooms, mut rates) = (Vec::new(), Vec::new());
    for _ in 0..rows {
        let (room, center) = match rng.below(3) {
            0 => ("single", 60.0),
            1 => ("suite", 300.0),
            _ => ("double", 120.0),
        };
        rooms.push(Some(room.to_string()));
        rates.push(Some(center + 5.0 * rng.normal()));
    }
    let table = Table::new(vec![
        Column::string("room", rooms),
        Column::num("rate", rates),
    ])
    .unwrap();
    let meta = TableMeta {
        columns: [
            ("room".to_string(), ColumnMeta::categorical()),
            ("rate".to_string(), ColumnMeta::numerical()),
        ]
        .into_iter()
        .collect(),
        ..TableMeta::default()
    };
    let metadata = Metadata::single("rooms", meta.clone());
    let score = |model: ModelConfig| {
        let mut synthesizer = Synthesizer::new(&metadata, model).unwrap();
        synthesizer.fit(&table, &Job::silent()).unwrap();
        let synthetic = sample(&synthesizer, rows, 1);
        quality_single(&table, &synthetic, &meta)
            .unwrap()
            .pair_trends[0]
            .score
    };
    let copula = score(ModelConfig::GaussianCopula(GaussianCopulaConfig::default()));
    let gan = score(ctgan(EPOCHS / 3));
    assert!(gan > 0.85, "CTGAN {gan}");
    assert!(gan > copula, "CTGAN {gan}, copula {copula}");
}
