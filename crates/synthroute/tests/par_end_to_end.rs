//! End-to-end tests of PAR on planted sequences with known answers. Scores come from
//! `synthroute-eval`, which shares no encoding code with the model.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use synthroute::{
    Column, ColumnMeta, Job, Metadata, ParConfig, SequentialSynthesizer, SynthError, Table,
    TableMeta,
};
use synthroute_core::SynthRng;
use synthroute_eval::sequential_report;

/// Machines at two sites, with sequences of 5 to 25 readings. `x` follows an autoregression
/// at 0.9 around a level set by the site, `events` is a count, and `status` is sticky.
fn planted(sequences: usize, seed: u64) -> (Table, Metadata) {
    let mut rng = SynthRng::new(seed);
    let (mut ids, mut ats, mut sites, mut xs, mut events, mut statuses) = (
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    );
    for sequence in 0..sequences {
        let length = 5 + rng.below(21);
        let (site, level) = if rng.bernoulli(0.5) {
            ("A", 10.0)
        } else {
            ("B", -10.0)
        };
        let mut wander = rng.normal() * (1.0f64 / (1.0 - 0.81)).sqrt();
        let mut on = rng.bernoulli(0.5);
        let mut at = (rng.uniform() * 1000.0).round();
        for _ in 0..length {
            ids.push(Some(format!("M{sequence:04}")));
            ats.push(Some(at));
            sites.push(Some(site.to_string()));
            xs.push(Some(level + wander));
            events.push(Some(rng.poisson(3.0) as f64));
            statuses.push(Some(if on { "on" } else { "off" }.to_string()));
            wander = 0.9 * wander + rng.normal();
            if rng.bernoulli(0.1) {
                on = !on;
            }
            at += 60.0;
        }
    }
    let table = Table::new(vec![
        Column::string("machine", ids),
        Column::num("at", ats),
        Column::string("site", sites),
        Column::num("x", xs),
        Column::num("events", events),
        Column::string("status", statuses),
    ])
    .unwrap();
    let metadata = Metadata::single(
        "machines",
        TableMeta {
            sequence_key: Some("machine".to_string()),
            sequence_index: Some("at".to_string()),
            columns: [
                ("machine".to_string(), ColumnMeta::id()),
                ("at".to_string(), ColumnMeta::numerical()),
                ("site".to_string(), ColumnMeta::categorical()),
                ("x".to_string(), ColumnMeta::numerical()),
                ("events".to_string(), ColumnMeta::numerical()),
                ("status".to_string(), ColumnMeta::categorical()),
            ]
            .into_iter()
            .collect(),
            ..TableMeta::default()
        },
    );
    (table, metadata)
}

fn config() -> ParConfig {
    ParConfig {
        context_columns: vec!["site".to_string()],
        ..ParConfig::default()
    }
}

/// One model shared by the tests that only read from it.
fn shared() -> &'static (SequentialSynthesizer, Table, Metadata) {
    static MODEL: OnceLock<(SequentialSynthesizer, Table, Metadata)> = OnceLock::new();
    MODEL.get_or_init(|| {
        let (table, metadata) = planted(400, 80);
        let mut model = SequentialSynthesizer::new(&metadata, config())
            .unwrap()
            .with_seed(1);
        model.fit(&table, &Job::silent()).unwrap();
        (model, table, metadata)
    })
}

fn groups(table: &Table) -> BTreeMap<String, Vec<usize>> {
    let mut groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let labels = table.column("machine").unwrap().data.as_labels();
    for (row, label) in labels.into_iter().enumerate() {
        groups.entry(label.unwrap()).or_default().push(row);
    }
    groups
}

/// The lag-1 correlation of `x` within sequences, around each one's own mean.
fn lag_one(table: &Table) -> f64 {
    let x = table.column("x").unwrap().data.as_numbers().unwrap();
    let (mut top, mut bottom) = (0.0, 0.0);
    for rows in groups(table).values() {
        let values: Vec<f64> = rows.iter().map(|row| x[*row].unwrap()).collect();
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        for pair in values.windows(2) {
            top += (pair[0] - mean) * (pair[1] - mean);
        }
        for value in &values {
            bottom += (value - mean) * (value - mean);
        }
    }
    top / bottom
}

fn mean_length(table: &Table) -> f64 {
    let groups = groups(table);
    groups.values().map(|rows| rows.len() as f64).sum::<f64>() / groups.len() as f64
}

#[test]
fn milestone_gate_autoregression_is_recovered() {
    let (model, table, _) = shared();
    let synthetic = model.sample(Some(800), 2, &Job::silent()).unwrap();
    let (real, generated) = (lag_one(table), lag_one(&synthetic));
    assert!(
        (generated - real).abs() < 0.1,
        "real {real}, generated {generated}"
    );
    // A model that ignores the previous row would be near zero, or below it.
    assert!(generated > 0.5, "{generated}");
}

#[test]
fn milestone_gate_sequence_lengths_are_recovered() {
    let (model, table, metadata) = shared();
    let synthetic = model.sample(Some(800), 3, &Job::silent()).unwrap();
    let meta = metadata.only_table().unwrap().1;
    let report = sequential_report(table, &synthetic, meta).unwrap();
    let score = report.sequence_length.unwrap();
    assert!(score > 0.8, "length score {score}");
    assert!((mean_length(&synthetic) - mean_length(table)).abs() < 2.0);
    // Every sequence has at least one row, and none runs far past the real ones.
    assert!(
        groups(&synthetic)
            .values()
            .all(|rows| !rows.is_empty() && rows.len() <= 50)
    );
}

#[test]
fn milestone_gate_msas_scores_are_high() {
    let (model, table, metadata) = shared();
    let synthetic = model.sample(Some(800), 4, &Job::silent()).unwrap();
    let meta = metadata.only_table().unwrap().1;
    let report = sequential_report(table, &synthetic, meta).unwrap();
    assert!(report.overall > 0.8, "{report:#?}");
    let x = report.columns.iter().find(|c| c.column == "x").unwrap();
    assert!(x.inter_row.unwrap() > 0.7, "{x:?}");
}

#[test]
fn context_sets_the_level_and_stays_constant_within_a_sequence() {
    let (model, _, _) = shared();
    let synthetic = model.sample(Some(800), 5, &Job::silent()).unwrap();
    let sites = synthetic.column("site").unwrap().data.as_labels();
    let x = synthetic.column("x").unwrap().data.as_numbers().unwrap();
    for rows in groups(&synthetic).values() {
        assert!(rows.iter().all(|row| sites[*row] == sites[rows[0]]));
    }
    let mean_at = |site: &str| {
        let values: Vec<f64> = x
            .iter()
            .zip(&sites)
            .filter(|(_, s)| s.as_deref() == Some(site))
            .filter_map(|(v, _)| *v)
            .collect();
        values.iter().sum::<f64>() / values.len() as f64
    };
    assert!((mean_at("A") - 10.0).abs() < 3.5, "{}", mean_at("A"));
    assert!((mean_at("B") + 10.0).abs() < 3.5, "{}", mean_at("B"));
}

#[test]
fn counts_and_sticky_categories_are_recovered() {
    let (model, _, _) = shared();
    let synthetic = model.sample(Some(800), 6, &Job::silent()).unwrap();
    let events = synthetic
        .column("events")
        .unwrap()
        .data
        .as_numbers()
        .unwrap();
    let present: Vec<f64> = events.into_iter().flatten().collect();
    let mean = present.iter().sum::<f64>() / present.len() as f64;
    assert!((mean - 3.0).abs() < 0.5, "mean {mean}");
    assert!(
        present
            .iter()
            .all(|value| value.fract() == 0.0 && *value >= 0.0)
    );
    // The planted chain stays put 90% of the time, against 50% for independent rows.
    let status = synthetic.column("status").unwrap().data.as_labels();
    let (mut same, mut pairs) = (0.0f64, 0.0f64);
    for rows in groups(&synthetic).values() {
        for pair in rows.windows(2) {
            pairs += 1.0;
            if status[pair[0]] == status[pair[1]] {
                same += 1.0;
            }
        }
    }
    let stay = same / pairs;
    assert!((stay - 0.9).abs() < 0.07, "stay rate {stay}");
}

#[test]
fn the_index_always_rises_within_a_sequence() {
    let (model, _, _) = shared();
    let synthetic = model.sample(Some(200), 7, &Job::silent()).unwrap();
    let at = synthetic.column("at").unwrap().data.as_numbers().unwrap();
    for rows in groups(&synthetic).values() {
        for pair in rows.windows(2) {
            assert!(at[pair[1]].unwrap() > at[pair[0]].unwrap());
        }
    }
}

#[test]
fn the_default_sequence_count_matches_the_real_data_and_keys_are_new() {
    let (model, table, _) = shared();
    let synthetic = model.sample(None, 8, &Job::silent()).unwrap();
    assert_eq!(groups(&synthetic).len(), groups(table).len());
    assert_eq!(model.trained_sequences(), Some(400));
    let columns: Vec<&str> = synthetic
        .columns()
        .iter()
        .map(|c| c.name.as_str())
        .collect();
    assert_eq!(columns, ["machine", "at", "site", "x", "events", "status"]);
}

#[test]
fn given_context_is_honored_and_a_length_can_be_fixed() {
    let (model, _, _) = shared();
    let context = Table::new(vec![Column::string(
        "site",
        vec![Some("A".to_string()); 20],
    )])
    .unwrap();
    let rows = model
        .sample_from_context(&context, Some(10), 9, &Job::silent())
        .unwrap();
    assert_eq!(rows.nrows(), 200);
    let found = groups(&rows);
    assert_eq!(found.len(), 20);
    assert!(found.values().all(|group| group.len() == 10));
    let sites = rows.column("site").unwrap().data.as_labels();
    assert!(sites.iter().all(|site| site.as_deref() == Some("A")));
    // The network saw that context: this site's level is around 10.
    let x = rows.column("x").unwrap().data.as_numbers().unwrap();
    let mean = x.iter().flatten().sum::<f64>() / x.len() as f64;
    assert!((mean - 10.0).abs() < 4.0, "mean {mean}");
    // A column that isn't context is refused.
    let wrong = Table::new(vec![Column::num("x", vec![Some(1.0)])]).unwrap();
    assert!(
        model
            .sample_from_context(&wrong, None, 9, &Job::silent())
            .is_err()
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
                let (table, metadata) = planted(40, 81);
                let mut model = SequentialSynthesizer::new(
                    &metadata,
                    ParConfig {
                        epochs: 3,
                        ..config()
                    },
                )
                .unwrap()
                .with_seed(seed);
                model.fit(&table, &Job::silent()).unwrap();
                let rows = model.sample(Some(30), 9, &Job::silent()).unwrap();
                (model.loss_history().to_vec(), rows.fingerprint())
            })
    };
    assert_eq!(run(1, 8), run(6, 8));
    assert_ne!(run(1, 8).0, run(1, 80).0);
}

#[test]
fn the_loss_falls_and_segments_train() {
    let (table, metadata) = planted(40, 82);
    let mut whole = SequentialSynthesizer::new(
        &metadata,
        ParConfig {
            epochs: 20,
            ..config()
        },
    )
    .unwrap();
    whole.fit(&table, &Job::silent()).unwrap();
    let history = whole.loss_history();
    assert_eq!(history.len(), 20);
    assert!(history[19] < history[0], "{history:?}");

    let mut cut = SequentialSynthesizer::new(
        &metadata,
        ParConfig {
            epochs: 3,
            segment_size: Some(5),
            ..config()
        },
    )
    .unwrap();
    cut.fit(&table, &Job::silent()).unwrap();
    assert!(cut.sample(Some(5), 1, &Job::silent()).unwrap().nrows() >= 5);
}

#[test]
fn keeping_the_most_likely_of_several_draws_narrows_the_output() {
    // Choosing the likeliest of many candidates pulls numbers toward their means.
    let (table, metadata) = planted(100, 83);
    let spread = |sample_size: usize| {
        let mut model = SequentialSynthesizer::new(
            &metadata,
            ParConfig {
                epochs: 30,
                sample_size,
                ..config()
            },
        )
        .unwrap()
        .with_seed(4);
        model.fit(&table, &Job::silent()).unwrap();
        let rows = model.sample(Some(100), 2, &Job::silent()).unwrap();
        let events = rows.column("events").unwrap().data.as_numbers().unwrap();
        let values: Vec<f64> = events.into_iter().flatten().collect();
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / values.len() as f64
    };
    assert!(spread(10) < spread(1));
}

#[test]
fn saved_models_load_and_sample_identically() {
    let (model, _, _) = shared();
    let folder = std::env::temp_dir().join(format!("synthroute-par-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let path = folder.join("model.srm");
    model.save(&path).unwrap();
    assert_eq!(
        synthroute::model_kind(&path).unwrap(),
        synthroute::ModelKind::Sequential
    );
    let loaded = SequentialSynthesizer::load(&path).unwrap();
    assert_eq!(
        model
            .sample(Some(30), 6, &Job::silent())
            .unwrap()
            .fingerprint(),
        loaded
            .sample(Some(30), 6, &Job::silent())
            .unwrap()
            .fingerprint()
    );
    assert_eq!(model.loss_history(), loaded.loss_history());
    std::fs::remove_dir_all(&folder).unwrap();
}

#[test]
fn cancelling_stops_training_and_leaves_no_model() {
    let (table, metadata) = planted(100, 84);
    let job = Job::silent();
    let canceller = job.clone();
    let mut model = SequentialSynthesizer::new(
        &metadata,
        ParConfig {
            epochs: 100_000,
            ..config()
        },
    )
    .unwrap();
    let handle = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(100));
        canceller.cancel();
    });
    assert!(matches!(
        model.fit(&table, &job),
        Err(SynthError::Cancelled)
    ));
    handle.join().unwrap();
    assert!(!model.is_fitted());
}

#[test]
fn a_table_with_no_sequence_key_gets_a_clear_error() {
    let (_, metadata) = planted(2, 85);
    let mut plain = metadata.clone();
    plain.tables.get_mut("machines").unwrap().sequence_key = None;
    plain.tables.get_mut("machines").unwrap().sequence_index = None;
    let message = SequentialSynthesizer::new(&plain, config())
        .unwrap_err()
        .to_string();
    assert!(message.contains("sequence key"), "{message}");
}

#[test]
fn a_context_column_that_changes_within_a_sequence_is_refused() {
    let (table, metadata) = planted(10, 86);
    let mut model = SequentialSynthesizer::new(
        &metadata,
        ParConfig {
            context_columns: vec!["status".to_string()],
            ..ParConfig::default()
        },
    )
    .unwrap();
    let message = model.fit(&table, &Job::silent()).unwrap_err().to_string();
    assert!(
        message.contains("'status'") && message.contains("stay the same"),
        "{message}"
    );
}

#[test]
fn a_table_with_no_context_or_index_still_trains() {
    let (table, metadata) = planted(30, 87);
    let mut plain = metadata.clone();
    plain.tables.get_mut("machines").unwrap().sequence_index = None;
    let mut model = SequentialSynthesizer::new(
        &plain,
        ParConfig {
            epochs: 2,
            ..ParConfig::default()
        },
    )
    .unwrap();
    model.fit(&table, &Job::silent()).unwrap();
    assert!(model.sample(Some(5), 1, &Job::silent()).unwrap().nrows() >= 5);
}
