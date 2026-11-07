//! End-to-end tests of TVAE on planted data with known answers. Scores come from
//! `synthroute-eval`, which shares no encoding code with the model.

use std::sync::{Arc, Mutex, OnceLock};

use synthroute::job_event::JobEvent;
use synthroute::{
    Column, ColumnMeta, Condition, GaussianCopulaConfig, Job, Metadata, ModelConfig, SampleOptions,
    Synthesizer, Table, TableMeta, TvaeConfig, Value,
};
use synthroute_core::SynthRng;
use synthroute_eval::metrics::ks_complement_values;
use synthroute_eval::{diagnostic_single, quality_single};

const ROWS: usize = 5000;
/// The documented default.
const EPOCHS: usize = 300;

/// `segment` has a 2% category with its own far-off `amount`. `linked` follows `amount`
/// at a correlation of about 0.8 within each segment. `gappy` is missing 15% of the time.
fn planted() -> (Table, Metadata) {
    let mut rng = SynthRng::new(70);
    let mut segments = Vec::with_capacity(ROWS);
    let mut amounts = Vec::with_capacity(ROWS);
    let mut linked = Vec::with_capacity(ROWS);
    let mut gappy = Vec::with_capacity(ROWS);
    for _ in 0..ROWS {
        let pick = rng.uniform();
        let (segment, center, spread) = if pick < 0.02 {
            ("rare", 100.0, 3.0)
        } else if pick < 0.51 {
            ("north", 10.0, 2.0)
        } else {
            ("south", 30.0, 4.0)
        };
        let z = rng.normal();
        segments.push(Some(segment.to_string()));
        amounts.push(Some(center + spread * z));
        linked.push(Some(0.8 * z + 0.6 * rng.normal()));
        gappy.push((!rng.bernoulli(0.15)).then(|| rng.normal()));
    }
    let table = Table::new(vec![
        Column::string("segment", segments),
        Column::num("amount", amounts),
        Column::num("linked", linked),
        Column::num("gappy", gappy),
    ])
    .unwrap();
    let metadata = Metadata::single(
        "planted",
        TableMeta {
            columns: [
                ("segment".to_string(), ColumnMeta::categorical()),
                ("amount".to_string(), ColumnMeta::numerical()),
                ("linked".to_string(), ColumnMeta::numerical()),
                ("gappy".to_string(), ColumnMeta::numerical()),
            ]
            .into_iter()
            .collect(),
            ..TableMeta::default()
        },
    );
    (table, metadata)
}

fn config(epochs: usize) -> ModelConfig {
    ModelConfig::Tvae(TvaeConfig {
        epochs,
        ..TvaeConfig::default()
    })
}

fn train(epochs: usize, seed: u64) -> (Synthesizer, Table, Metadata) {
    let (table, metadata) = planted();
    let mut synthesizer = Synthesizer::new(&metadata, config(epochs))
        .unwrap()
        .with_seed(seed);
    synthesizer.fit(&table, &Job::silent()).unwrap();
    (synthesizer, table, metadata)
}

/// One model shared by the tests that only read from it, since training takes a while.
fn shared() -> &'static (Synthesizer, Table, Metadata) {
    static MODEL: OnceLock<(Synthesizer, Table, Metadata)> = OnceLock::new();
    MODEL.get_or_init(|| train(EPOCHS, 1))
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

/// A number column's values within one category.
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

fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let ab: f64 = a.iter().zip(b).map(|(x, y)| (x - ma) * (y - mb)).sum();
    let aa: f64 = a.iter().map(|x| (x - ma).powi(2)).sum();
    let bb: f64 = b.iter().map(|y| (y - mb).powi(2)).sum();
    ab / (aa * bb).sqrt()
}

#[test]
fn milestone_gate_a_rare_category_keeps_its_own_distribution() {
    let (synthesizer, table, _) = shared();
    let synthetic = sample(synthesizer, ROWS * 2, 2);
    let rare_share = share(&synthetic, "segment", "rare");
    assert!((0.01..=0.035).contains(&rare_share), "share {rare_share}");
    for label in ["rare", "north", "south"] {
        let real = within(table, "amount", "segment", label);
        let generated = within(&synthetic, "amount", "segment", label);
        let score = ks_complement_values(&real, &generated).unwrap();
        assert!(score > 0.75, "{label}: KS complement {score}");
    }
}

#[test]
fn overall_quality_and_validity_are_high() {
    let (synthesizer, table, metadata) = shared();
    let synthetic = sample(synthesizer, ROWS, 3);
    let meta = metadata.only_table().unwrap().1;
    let report = quality_single(table, &synthetic, meta).unwrap();
    assert!(report.overall > 0.85, "{report:#?}");
    let diagnostic = diagnostic_single(table, &synthetic, meta).unwrap();
    assert!(diagnostic.overall > 0.95, "{diagnostic:#?}");
}

#[test]
fn a_correlation_within_a_segment_is_partly_recovered() {
    // A known limit, recorded in decision D-039: at the default training length, TVAE
    // reaches about half of a correlation this fine (0.38 against 0.79 when measured).
    // This bar is a floor against regressions, not a claim of accuracy.
    let (synthesizer, table, _) = shared();
    let synthetic = sample(synthesizer, ROWS * 2, 4);
    let correlation_in = |data: &Table| {
        let amount = data.column("amount").unwrap().data.as_numbers().unwrap();
        let linked = data.column("linked").unwrap().data.as_numbers().unwrap();
        let labels = data.column("segment").unwrap().data.as_labels();
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for row in 0..labels.len() {
            if labels[row].as_deref() == Some("north")
                && let (Some(x), Some(y)) = (amount[row], linked[row])
            {
                a.push(x);
                b.push(y);
            }
        }
        pearson(&a, &b)
    };
    let (real, generated) = (correlation_in(table), correlation_in(&synthetic));
    assert!((real - 0.8).abs() < 0.05);
    assert!(generated > 0.2, "real {real}, generated {generated}");
}

#[test]
fn missing_values_keep_their_rate() {
    let (synthesizer, _, _) = shared();
    let synthetic = sample(synthesizer, ROWS, 5);
    let data = &synthetic.column("gappy").unwrap().data;
    let rate = data.null_count() as f64 / data.len() as f64;
    assert!((rate - 0.15).abs() < 0.03, "missing rate {rate}");
}

#[test]
fn the_loss_falls_and_is_reported_per_epoch() {
    let (table, metadata) = planted();
    let metrics = Arc::new(Mutex::new(Vec::new()));
    let progress = Arc::new(Mutex::new(Vec::new()));
    let (metric_sink, progress_sink) = (Arc::clone(&metrics), Arc::clone(&progress));
    let job = Job::with_sink(move |event| match event {
        JobEvent::Metric { name, step, value } if name == "loss" => {
            metric_sink.lock().unwrap().push((step, value));
        }
        JobEvent::Progress(fraction) => progress_sink.lock().unwrap().push(fraction),
        _ => {}
    });
    let mut synthesizer = Synthesizer::new(&metadata, config(20)).unwrap();
    synthesizer.fit(&table, &job).unwrap();
    let history = synthesizer.loss_history().remove(0).values;
    assert_eq!(history.len(), 20);
    assert!(history[19] < history[0] - 1.0, "{history:?}");
    let reported = metrics.lock().unwrap();
    assert_eq!(reported.len(), 20);
    assert_eq!(reported[3], (3, history[3]));
    assert!(progress.lock().unwrap().contains(&1.0));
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
                let mut synthesizer = Synthesizer::new(&metadata, config(3))
                    .unwrap()
                    .with_seed(seed);
                synthesizer.fit(&table, &Job::silent()).unwrap();
                let rows = sample(&synthesizer, 500, 9);
                (synthesizer.loss_history().to_vec(), rows)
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
    let folder = std::env::temp_dir().join(format!("synthroute-tvae-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let path = folder.join("model.srm");
    synthesizer.save(&path).unwrap();
    let loaded = Synthesizer::load(&path).unwrap();
    assert_eq!(
        sample(synthesizer, 300, 6).fingerprint(),
        sample(&loaded, 300, 6).fingerprint()
    );
    assert_eq!(synthesizer.loss_history(), loaded.loss_history());
    assert_eq!(loaded.parameters().name(), "TVAE");
    std::fs::remove_dir_all(&folder).unwrap();
}

#[test]
fn cancelling_stops_training_and_leaves_no_model() {
    let (table, metadata) = planted();
    let job = Job::silent();
    let canceller = job.clone();
    let mut synthesizer = Synthesizer::new(&metadata, config(100_000)).unwrap();
    let handle = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(100));
        canceller.cancel();
    });
    assert!(synthesizer.fit(&table, &job).is_err());
    handle.join().unwrap();
    assert!(!synthesizer.is_fitted());
}

#[test]
fn conditions_are_met_by_keeping_matching_rows() {
    let (synthesizer, _, _) = shared();
    let rows = synthesizer
        .sample_conditions(
            &[Condition {
                rows: 40,
                values: [("segment".to_string(), Value::Str("rare".to_string()))]
                    .into_iter()
                    .collect(),
            }],
            &SampleOptions::default(),
            &Job::silent(),
        )
        .unwrap();
    assert_eq!(rows.nrows(), 40);
    assert!((share(&rows, "segment", "rare") - 1.0).abs() < 1e-12);
    // Its numbers come with it: this category's amount is around 100.
    let amounts = within(&rows, "amount", "segment", "rare");
    let mean = amounts.iter().sum::<f64>() / amounts.len() as f64;
    assert!((mean - 100.0).abs() < 15.0, "mean {mean}");
}

#[test]
fn a_table_smaller_than_a_batch_trains() {
    let (table, metadata) = planted();
    let small = table.take(&(0..40).collect::<Vec<_>>());
    let mut synthesizer = Synthesizer::new(&metadata, config(5)).unwrap();
    synthesizer.fit(&small, &Job::silent()).unwrap();
    assert_eq!(sample(&synthesizer, 25, 1).nrows(), 25);
}

#[test]
fn zero_rows_still_have_typed_columns() {
    let (synthesizer, _, _) = shared();
    let rows = sample(synthesizer, 0, 1);
    assert_eq!(rows.nrows(), 0);
    assert_eq!(rows.ncols(), 4);
}

#[test]
fn a_minority_nothing_predicts_keeps_its_share_even_after_brief_training() {
    // Nothing else predicts these columns, so a model that takes the most likely
    // category would drop the minority, and most of the levels, without calibration.
    let rows = 3000;
    let mut rng = SynthRng::new(72);
    let flag: Vec<Option<String>> = (0..rows)
        .map(|_| Some(if rng.bernoulli(0.1) { "minor" } else { "major" }.to_string()))
        .collect();
    let number: Vec<Option<f64>> = (0..rows).map(|_| Some(rng.normal())).collect();
    let many: Vec<Option<String>> = (0..rows)
        .map(|_| Some(format!("c{}", rng.below(12))))
        .collect();
    let table = Table::new(vec![
        Column::string("flag", flag),
        Column::num("number", number),
        Column::string("many", many),
    ])
    .unwrap();
    let metadata = Metadata::single(
        "independent",
        TableMeta {
            columns: [
                ("flag".to_string(), ColumnMeta::categorical()),
                ("number".to_string(), ColumnMeta::numerical()),
                ("many".to_string(), ColumnMeta::categorical()),
            ]
            .into_iter()
            .collect(),
            ..TableMeta::default()
        },
    );
    for epochs in [20, 100] {
        let mut synthesizer = Synthesizer::new(&metadata, config(epochs)).unwrap();
        synthesizer.fit(&table, &Job::silent()).unwrap();
        let synthetic = sample(&synthesizer, 5000, 1);
        let minor = share(&synthetic, "flag", "minor");
        assert!(
            (minor - 0.1).abs() < 0.03,
            "{epochs} epochs: minority {minor}"
        );
        for level in 0..12 {
            let got = share(&synthetic, "many", &format!("c{level}"));
            assert!(
                (got - 1.0 / 12.0).abs() < 0.04,
                "{epochs} epochs: c{level} at {got}"
            );
        }
    }
}

#[test]
fn rounding_stays_off_by_default_as_the_docs_say() {
    assert!(!TvaeConfig::default().common.enforce_rounding);
    assert!(GaussianCopulaConfig::default().common.enforce_rounding);
}

#[test]
fn it_beats_the_copula_on_a_many_peaked_link() {
    // Each category owns one of three peaks, in an order a straight line can't capture.
    // This is what the copula can't express, and what these models are for.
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
    let tvae = score(config(EPOCHS));
    assert!(tvae > 0.85, "TVAE {tvae}");
    assert!(tvae > copula, "TVAE {tvae}, copula {copula}");
}
