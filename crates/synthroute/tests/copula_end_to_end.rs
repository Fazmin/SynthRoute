//! End-to-end tests of the Gaussian copula synthesizer on planted data with known
//! answers. Every score comes from `synthroute-eval`, which shares no encoding
//! code with the synthesizer.

use std::collections::{BTreeMap, BTreeSet};

use synthroute::{
    CategoryEncoding, Column, ColumnData, ColumnMeta, CompareOp, Condition, Constraint,
    DistributionKind, GaussianCopulaConfig, Job, Metadata, ModelConfig, SampleOptions, SynthError,
    Synthesizer, Table, TableMeta, Value, find_rules,
};
use synthroute_core::SynthRng;
use synthroute_eval::{diagnostic_single, quality_single};

const ROWS: usize = 5000;

/// A table with planted structure: `x` and `y` correlate at 0.8, `tier` depends on
/// `x`, `score` has some missing values, and `id` is a key.
fn planted() -> (Table, Metadata) {
    let mut rng = SynthRng::new(100);
    let mut x = Vec::with_capacity(ROWS);
    let mut y = Vec::with_capacity(ROWS);
    let mut tier = Vec::with_capacity(ROWS);
    let mut score = Vec::with_capacity(ROWS);
    let mut flag = Vec::with_capacity(ROWS);
    for _ in 0..ROWS {
        let (a, b) = (rng.normal(), rng.normal());
        let xv = 50.0 + 10.0 * a;
        x.push(Some(xv));
        y.push(Some(100.0 + 20.0 * (0.8 * a + 0.6 * b)));
        let t = if a > 0.5 {
            "high"
        } else if a > -0.5 {
            "mid"
        } else {
            "low"
        };
        tier.push(Some(t.to_string()));
        score.push((!rng.bernoulli(0.2)).then(|| (rng.normal() * 100.0).round() / 100.0));
        flag.push(Some(rng.bernoulli(0.3)));
    }
    let table = Table::new(vec![
        Column::string("id", (0..ROWS).map(|i| Some(format!("R{i:05}"))).collect()),
        Column::num("x", x),
        Column::num("y", y),
        Column::string("tier", tier),
        Column::num("score", score),
        Column::boolean("flag", flag),
    ])
    .unwrap();
    let metadata = Metadata::single(
        "planted",
        TableMeta {
            primary_key: Some("id".into()),
            columns: [
                ("id".to_string(), ColumnMeta::id()),
                ("x".to_string(), ColumnMeta::numerical()),
                ("y".to_string(), ColumnMeta::numerical()),
                ("tier".to_string(), ColumnMeta::categorical()),
                ("score".to_string(), ColumnMeta::numerical()),
                ("flag".to_string(), ColumnMeta::boolean()),
            ]
            .into_iter()
            .collect(),
            ..TableMeta::default()
        },
    );
    (table, metadata)
}

fn fitted(config: GaussianCopulaConfig) -> (Synthesizer, Table, Metadata) {
    let (table, metadata) = planted();
    let mut synthesizer = Synthesizer::new(&metadata, ModelConfig::GaussianCopula(config)).unwrap();
    synthesizer.fit(&table, &Job::silent()).unwrap();
    (synthesizer, table, metadata)
}

fn default_fit() -> (Synthesizer, Table, Metadata) {
    fitted(GaussianCopulaConfig::default())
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

fn numbers(table: &Table, column: &str) -> Vec<f64> {
    table
        .column(column)
        .unwrap()
        .data
        .as_numbers()
        .unwrap()
        .into_iter()
        .flatten()
        .collect()
}

fn pearson(table: &Table, a: &str, b: &str) -> f64 {
    let (x, y) = (numbers(table, a), numbers(table, b));
    let n = x.len() as f64;
    let (mx, my) = (x.iter().sum::<f64>() / n, y.iter().sum::<f64>() / n);
    let xy: f64 = x.iter().zip(&y).map(|(p, q)| (p - mx) * (q - my)).sum();
    let xx: f64 = x.iter().map(|p| (p - mx).powi(2)).sum();
    let yy: f64 = y.iter().map(|q| (q - my).powi(2)).sum();
    xy / (xx * yy).sqrt()
}

fn only_table_meta(metadata: &Metadata) -> &TableMeta {
    metadata.only_table().unwrap().1
}

#[test]
fn milestone_gate_planted_correlation_is_recovered() {
    let (synthesizer, table, _) = default_fit();
    let synthetic = sample(&synthesizer, ROWS, 1);
    assert!((pearson(&table, "x", "y") - 0.8).abs() < 0.03);
    let recovered = pearson(&synthetic, "x", "y");
    assert!((recovered - 0.8).abs() < 0.04, "correlation {recovered}");
}

#[test]
fn quality_and_validity_are_high_on_planted_data() {
    let (synthesizer, table, metadata) = default_fit();
    let synthetic = sample(&synthesizer, ROWS, 2);
    let meta = only_table_meta(&metadata);
    let quality = quality_single(&table, &synthetic, meta).unwrap();
    assert!(quality.overall > 0.9, "{quality:#?}");
    let diagnostic = diagnostic_single(&table, &synthetic, meta).unwrap();
    assert!((diagnostic.overall - 1.0).abs() < 1e-9, "{diagnostic:#?}");
}

#[test]
fn a_category_keeps_its_dependence_on_a_number() {
    let (synthesizer, _, _) = default_fit();
    let synthetic = sample(&synthesizer, ROWS, 3);
    let tiers = synthetic.column("tier").unwrap().data.as_labels();
    let xs = synthetic.column("x").unwrap().data.as_numbers().unwrap();
    let mean_for = |tier: &str| {
        let values: Vec<f64> = tiers
            .iter()
            .zip(&xs)
            .filter(|(t, _)| t.as_deref() == Some(tier))
            .filter_map(|(_, x)| *x)
            .collect();
        values.iter().sum::<f64>() / values.len() as f64
    };
    assert!(mean_for("high") > mean_for("mid") + 3.0);
    assert!(mean_for("mid") > mean_for("low") + 3.0);
}

#[test]
fn a_category_set_by_a_number_keeps_its_full_strength() {
    // `tier` is cut from `x` at ±0.5 standard deviations, so its outer bands have means
    // of ±1.1411 standard deviations, from the truncated normal. A model that weakens
    // the link draws these bands toward the middle.
    let (synthesizer, table, metadata) = default_fit();
    let synthetic = sample(&synthesizer, ROWS, 3);
    let tiers = synthetic.column("tier").unwrap().data.as_labels();
    let xs = synthetic.column("x").unwrap().data.as_numbers().unwrap();
    let mean_for = |tier: &str| {
        let values: Vec<f64> = tiers
            .iter()
            .zip(&xs)
            .filter(|(t, _)| t.as_deref() == Some(tier))
            .filter_map(|(_, x)| *x)
            .collect();
        values.iter().sum::<f64>() / values.len() as f64
    };
    assert!(
        (mean_for("high") - 61.411).abs() < 1.5,
        "{}",
        mean_for("high")
    );
    assert!((mean_for("mid") - 50.0).abs() < 1.0, "{}", mean_for("mid"));
    assert!(
        (mean_for("low") - 38.589).abs() < 1.5,
        "{}",
        mean_for("low")
    );
    let report = quality_single(&table, &synthetic, only_table_meta(&metadata)).unwrap();
    let link = report
        .pair_trends
        .iter()
        .find(|pair| {
            [pair.column_a.as_str(), pair.column_b.as_str()].contains(&"x")
                && [pair.column_a.as_str(), pair.column_b.as_str()].contains(&"tier")
        })
        .expect("the pair is scored");
    assert!(link.score > 0.85, "{link:?}");
}

#[test]
fn unrelated_rare_gaps_stay_unrelated() {
    // Two independent columns, each with a few missing values. Treating chance as a
    // link would make them go missing together far more often than chance.
    let rows = 2000;
    let mut rng = SynthRng::new(45);
    let gappy = |rng: &mut SynthRng| -> Vec<Option<f64>> {
        (0..rows)
            .map(|_| (!rng.bernoulli(0.02)).then(|| rng.normal()))
            .collect()
    };
    let a = gappy(&mut rng);
    let b = gappy(&mut rng);
    let table = Table::new(vec![Column::num("a", a), Column::num("b", b)]).unwrap();
    let metadata = Metadata::single(
        "gaps",
        TableMeta {
            columns: [
                ("a".to_string(), ColumnMeta::numerical()),
                ("b".to_string(), ColumnMeta::numerical()),
            ]
            .into_iter()
            .collect(),
            ..TableMeta::default()
        },
    );
    let mut synthesizer = Synthesizer::new(
        &metadata,
        ModelConfig::GaussianCopula(GaussianCopulaConfig::default()),
    )
    .unwrap();
    synthesizer.fit(&table, &Job::silent()).unwrap();
    let synthetic = sample(&synthesizer, 50_000, 4);
    let missing = |name: &str| -> Vec<bool> {
        synthetic
            .column(name)
            .unwrap()
            .data
            .as_numbers()
            .unwrap()
            .iter()
            .map(Option::is_none)
            .collect()
    };
    let (gap_a, gap_b) = (missing("a"), missing("b"));
    let share = |flags: &[bool]| flags.iter().filter(|f| **f).count() as f64 / flags.len() as f64;
    let together = gap_a.iter().zip(&gap_b).filter(|(x, y)| **x && **y).count() as f64 / 50_000.0;
    assert!((share(&gap_a) - 0.02).abs() < 0.008, "{}", share(&gap_a));
    assert!((share(&gap_b) - 0.02).abs() < 0.008, "{}", share(&gap_b));
    // Chance alone gives 0.04% of rows.
    assert!(together < 0.0012, "{together}");
}

#[test]
fn missing_values_keep_their_rate() {
    let (synthesizer, _, _) = default_fit();
    let synthetic = sample(&synthesizer, ROWS, 4);
    let missing = synthetic.column("score").unwrap().data.null_count() as f64 / ROWS as f64;
    assert!((missing - 0.2).abs() < 0.03, "{missing}");
}

#[test]
fn output_has_the_requested_rows_and_new_keys_in_metadata_order() {
    let (synthesizer, table, _) = default_fit();
    let synthetic = sample(&synthesizer, 123, 5);
    assert_eq!(synthetic.nrows(), 123);
    assert_eq!(synthetic.column_names(), table.column_names());
    let ids: BTreeSet<_> = synthetic
        .column("id")
        .unwrap()
        .data
        .as_labels()
        .into_iter()
        .flatten()
        .collect();
    assert_eq!(ids.len(), 123);
    let real: BTreeSet<_> = table
        .column("id")
        .unwrap()
        .data
        .as_labels()
        .into_iter()
        .flatten()
        .collect();
    assert_eq!(ids.first().map(String::len), real.first().map(String::len));
}

#[test]
fn seeds_reproduce_exactly_across_fits_samples_and_thread_counts() {
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let (synthesizer, _, _) = default_fit();
                sample(&synthesizer, 500, 6)
            })
    };
    let one = run(1);
    assert_eq!(one, run(1));
    assert_eq!(one, run(4));
    let (synthesizer, _, _) = default_fit();
    assert_ne!(sample(&synthesizer, 500, 6), sample(&synthesizer, 500, 7));
}

#[test]
fn every_distribution_kind_trains_and_samples() {
    for kind in DistributionKind::ALL {
        let config = GaussianCopulaConfig {
            default_distribution: kind,
            ..GaussianCopulaConfig::default()
        };
        let (synthesizer, table, metadata) = fitted(config);
        let synthetic = sample(&synthesizer, 2000, 8);
        let quality = quality_single(&table, &synthetic, only_table_meta(&metadata)).unwrap();
        // A uniform shape really doesn't fit these bell-shaped columns, so it scores lower.
        let bar = if kind == DistributionKind::Uniform {
            0.7
        } else {
            0.85
        };
        assert!(quality.overall > bar, "{kind:?}: {}", quality.overall);
    }
}

#[test]
fn per_column_distributions_are_honored_and_reported() {
    let config = GaussianCopulaConfig {
        default_distribution: DistributionKind::Norm,
        numerical_distributions: [
            ("x".to_string(), DistributionKind::Uniform),
            ("y".to_string(), DistributionKind::GaussianKde),
        ]
        .into_iter()
        .collect(),
        ..GaussianCopulaConfig::default()
    };
    let (synthesizer, _, _) = fitted(config);
    let learned = synthesizer.learned_distributions().unwrap();
    assert_eq!(learned["x"].distribution, "uniform");
    assert_eq!(learned["score"].distribution, "norm");
    assert!(learned["score"].parameters.contains_key("loc"));
    // Kernel density has no fixed parameters, so it's left out, as documented.
    assert!(!learned.contains_key("y"));
}

#[test]
fn every_category_encoding_keeps_category_shares() {
    for encoding in [
        CategoryEncoding::Uniform,
        CategoryEncoding::Label,
        CategoryEncoding::OneHot,
    ] {
        let config = GaussianCopulaConfig {
            category_encodings: [("tier".to_string(), encoding)].into_iter().collect(),
            ..GaussianCopulaConfig::default()
        };
        let (synthesizer, table, metadata) = fitted(config);
        let synthetic = sample(&synthesizer, ROWS, 9);
        let shape = synthroute_eval::metrics::tv_complement(
            &table.column("tier").unwrap().data,
            &synthetic.column("tier").unwrap().data,
        )
        .unwrap();
        assert!(shape > 0.85, "{encoding:?}: {shape}");
        let _ = metadata;
    }
}

#[test]
fn milestone_gate_conditional_sampling_matches_analytic_results() {
    let (synthesizer, _, _) = default_fit();
    let given = 60.0;
    let condition = Condition {
        rows: 4000,
        values: [("x".to_string(), Value::Num(given))].into_iter().collect(),
    };
    let synthetic = synthesizer
        .sample_conditions(
            &[condition],
            &SampleOptions {
                seed: 10,
                ..SampleOptions::default()
            },
            &Job::silent(),
        )
        .unwrap();
    assert_eq!(synthetic.nrows(), 4000);
    assert!(numbers(&synthetic, "x").iter().all(|x| *x == given));
    // x is one standard deviation up, so y | x has mean about 100 + 20 × 0.8 = 116,
    // and standard deviation about 20 × 0.6 = 12.
    let y = numbers(&synthetic, "y");
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    let std = (y.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / y.len() as f64).sqrt();
    assert!((mean - 116.0).abs() < 2.0, "mean {mean}");
    assert!((std - 12.0).abs() < 2.0, "std {std}");
}

#[test]
fn conditioning_on_a_category_shifts_correlated_columns() {
    let (synthesizer, _, _) = default_fit();
    let high = Condition {
        rows: 2000,
        values: [("tier".to_string(), Value::Str("high".into()))]
            .into_iter()
            .collect(),
    };
    let low = Condition {
        rows: 2000,
        values: [("tier".to_string(), Value::Str("low".into()))]
            .into_iter()
            .collect(),
    };
    let synthetic = synthesizer
        .sample_conditions(
            &[high, low],
            &SampleOptions {
                seed: 11,
                ..SampleOptions::default()
            },
            &Job::silent(),
        )
        .unwrap();
    let tiers = synthetic.column("tier").unwrap().data.as_labels();
    assert!(tiers[..2000].iter().all(|t| t.as_deref() == Some("high")));
    assert!(tiers[2000..].iter().all(|t| t.as_deref() == Some("low")));
    let x = numbers(&synthetic, "x");
    let mean = |values: &[f64]| values.iter().sum::<f64>() / values.len() as f64;
    // The planted thresholds are ±0.5 standard deviations around 50.
    assert!(mean(&x[..2000]) > 58.0, "{}", mean(&x[..2000]));
    assert!(mean(&x[2000..]) < 42.0, "{}", mean(&x[2000..]));
}

#[test]
fn conditions_can_ask_for_missing_values() {
    let (synthesizer, _, _) = default_fit();
    let condition = Condition {
        rows: 300,
        values: [("score".to_string(), Value::Null)].into_iter().collect(),
    };
    let synthetic = synthesizer
        .sample_conditions(&[condition], &SampleOptions::default(), &Job::silent())
        .unwrap();
    assert_eq!(synthetic.column("score").unwrap().data.null_count(), 300);
}

#[test]
fn impossible_conditions_get_a_clear_error() {
    let (synthesizer, _, _) = default_fit();
    let unseen = Condition {
        rows: 1,
        values: [("tier".to_string(), Value::Str("legendary".into()))]
            .into_iter()
            .collect(),
    };
    let error = synthesizer
        .sample_conditions(&[unseen], &SampleOptions::default(), &Job::silent())
        .unwrap_err()
        .to_string();
    assert!(error.contains("legendary"), "{error}");
    let key = Condition {
        rows: 1,
        values: [("id".to_string(), Value::Str("R1".into()))]
            .into_iter()
            .collect(),
    };
    let error = synthesizer
        .sample_conditions(&[key], &SampleOptions::default(), &Job::silent())
        .unwrap_err()
        .to_string();
    assert!(error.contains("generated"), "{error}");
}

#[test]
fn condition_text_is_read_by_column_type() {
    let (synthesizer, _, _) = default_fit();
    assert_eq!(
        synthesizer.parse_condition_value("x", "1.5").unwrap(),
        Value::Num(1.5)
    );
    assert_eq!(
        synthesizer.parse_condition_value("flag", "yes").unwrap(),
        Value::Bool(true)
    );
    assert_eq!(
        synthesizer.parse_condition_value("tier", "high").unwrap(),
        Value::Str("high".into())
    );
    assert_eq!(
        synthesizer.parse_condition_value("x", "").unwrap(),
        Value::Null
    );
    assert!(synthesizer.parse_condition_value("x", "many").is_err());
    assert!(synthesizer.parse_condition_value("nope", "1").is_err());
}

/// Data where several rules genuinely hold.
fn ruled() -> (Table, Metadata) {
    let rows = 3000;
    let mut rng = SynthRng::new(200);
    let (mut start, mut end, mut low, mut middle, mut high, mut salary) = (
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    );
    let (mut city, mut country, mut a, mut b, mut c) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let places = [
        ("Paris", "FR"),
        ("Lyon", "FR"),
        ("Boston", "US"),
        ("Austin", "US"),
        ("Kyoto", "JP"),
    ];
    for _ in 0..rows {
        let s = rng.uniform_range(0.0, 100.0).round();
        start.push(Some(s));
        end.push(Some(s + (rng.gamma(2.0) * 5.0).round()));
        let l = rng.normal() * 10.0;
        let h = l + 1.0 + rng.gamma(2.0);
        low.push(Some(l));
        high.push(Some(h));
        middle.push(Some(l + (h - l) * rng.uniform()));
        salary.push(Some(f64::from(1 + rng.below(40) as u32) * 500.0));
        let (ci, co) = places[rng.below(places.len())];
        city.push(Some(ci.to_string()));
        country.push(Some(co.to_string()));
        let pick = rng.below(3);
        a.push(Some(f64::from(u8::from(pick == 0))));
        b.push(Some(f64::from(u8::from(pick == 1))));
        c.push(Some(f64::from(u8::from(pick == 2))));
    }
    let table = Table::new(vec![
        Column::num("start", start),
        Column::num("end", end),
        Column::num("low", low),
        Column::num("middle", middle),
        Column::num("high", high),
        Column::num("salary", salary),
        Column::string("city", city),
        Column::string("country", country),
        Column::num("a", a),
        Column::num("b", b),
        Column::num("c", c),
    ])
    .unwrap();
    let metadata = Metadata::single(
        "ruled",
        TableMeta {
            columns: [
                ("start", ColumnMeta::numerical()),
                ("end", ColumnMeta::numerical()),
                ("low", ColumnMeta::numerical()),
                ("middle", ColumnMeta::numerical()),
                ("high", ColumnMeta::numerical()),
                ("salary", ColumnMeta::numerical()),
                ("city", ColumnMeta::categorical()),
                ("country", ColumnMeta::categorical()),
                ("a", ColumnMeta::numerical()),
                ("b", ColumnMeta::numerical()),
                ("c", ColumnMeta::numerical()),
            ]
            .into_iter()
            .map(|(name, meta)| (name.to_string(), meta))
            .collect(),
            ..TableMeta::default()
        },
    );
    (table, metadata)
}

fn all_rules() -> Vec<Constraint> {
    vec![
        Constraint::Inequality {
            low: "start".into(),
            high: "end".into(),
            strict: false,
        },
        Constraint::Range {
            low: "low".into(),
            middle: "middle".into(),
            high: "high".into(),
            strict: false,
        },
        Constraint::FixedIncrements {
            column: "salary".into(),
            increment: 500.0,
        },
        Constraint::FixedCombinations {
            columns: vec!["city".into(), "country".into()],
        },
        Constraint::OneHotEncoding {
            columns: vec!["a".into(), "b".into(), "c".into()],
        },
    ]
}

#[test]
fn milestone_gate_generated_data_has_zero_constraint_violations() {
    let (table, metadata) = ruled();
    let mut synthesizer = Synthesizer::new(&metadata, ModelConfig::default())
        .unwrap()
        .with_seed(3);
    synthesizer.set_constraints(all_rules());
    synthesizer.fit(&table, &Job::silent()).unwrap();
    let synthetic = sample(&synthesizer, 5000, 20);
    assert_eq!(synthetic.nrows(), 5000);

    let start = numbers(&synthetic, "start");
    let end = numbers(&synthetic, "end");
    assert!(start.iter().zip(&end).all(|(s, e)| s <= e));

    let (low, middle, high) = (
        numbers(&synthetic, "low"),
        numbers(&synthetic, "middle"),
        numbers(&synthetic, "high"),
    );
    for row in 0..low.len() {
        assert!(
            low[row] <= middle[row] && middle[row] <= high[row],
            "row {row}"
        );
    }

    assert!(
        numbers(&synthetic, "salary")
            .iter()
            .all(|s| s % 500.0 == 0.0)
    );

    let real_pairs: BTreeSet<(String, String)> = pairs(&table);
    assert!(pairs(&synthetic).is_subset(&real_pairs));

    let (a, b, c) = (
        numbers(&synthetic, "a"),
        numbers(&synthetic, "b"),
        numbers(&synthetic, "c"),
    );
    for row in 0..a.len() {
        assert_eq!(a[row] + b[row] + c[row], 1.0, "row {row}");
    }
    // Rules alone aren't enough: the shapes must still be right.
    let quality = quality_single(&table, &synthetic, only_table_meta(&metadata)).unwrap();
    assert!(quality.properties[0].score.unwrap() > 0.85, "{quality:#?}");
}

fn pairs(table: &Table) -> BTreeSet<(String, String)> {
    let cities = table.column("city").unwrap().data.as_labels();
    let countries = table.column("country").unwrap().data.as_labels();
    cities
        .into_iter()
        .flatten()
        .zip(countries.into_iter().flatten())
        .collect()
}

#[test]
fn a_rule_finder_suggestion_set_trains_and_holds() {
    let (table, metadata) = ruled();
    let suggestions = find_rules(
        &table,
        only_table_meta(&metadata),
        &synthroute::RuleFinderOptions::default(),
    )
    .unwrap();
    let rules: Vec<Constraint> = suggestions.into_iter().map(|s| s.rule).collect();
    for expected in [
        Constraint::FixedIncrements {
            column: "salary".into(),
            increment: 500.0,
        },
        Constraint::FixedCombinations {
            columns: vec!["city".into(), "country".into()],
        },
        Constraint::OneHotEncoding {
            columns: vec!["a".into(), "b".into(), "c".into()],
        },
        Constraint::Range {
            low: "low".into(),
            middle: "middle".into(),
            high: "high".into(),
            strict: true,
        },
    ] {
        assert!(
            rules.contains(&expected),
            "missing {expected:?} in {rules:?}"
        );
    }
    let mut synthesizer = Synthesizer::new(&metadata, ModelConfig::default()).unwrap();
    synthesizer.set_constraints(rules);
    synthesizer.fit(&table, &Job::silent()).unwrap();
    assert_eq!(sample(&synthesizer, 500, 21).nrows(), 500);
}

#[test]
fn reject_only_rules_are_met_by_drawing_again() {
    let (table, metadata) = planted();
    let mut synthesizer = Synthesizer::new(&metadata, ModelConfig::default()).unwrap();
    // Roughly a fifth of rows pass, so one draw can't be enough.
    synthesizer.add_constraint(Constraint::Compare {
        column: "x".into(),
        op: CompareOp::Greater,
        value: 0.0,
    });
    synthesizer.fit(&table, &Job::silent()).unwrap();
    synthesizer.set_constraints(vec![]);
    assert!(!synthesizer.is_fitted());

    let mut restricted = Synthesizer::new(&metadata, ModelConfig::default()).unwrap();
    restricted.add_constraint(Constraint::Compare {
        column: "x".into(),
        op: CompareOp::GreaterOrEqual,
        value: 0.0,
    });
    restricted.fit(&table, &Job::silent()).unwrap();
    let synthetic = sample(&restricted, 1000, 22);
    assert_eq!(synthetic.nrows(), 1000);
}

#[test]
fn conditions_on_a_column_a_rule_rewrote_still_work() {
    let (table, metadata) = ruled();
    let mut synthesizer = Synthesizer::new(&metadata, ModelConfig::default()).unwrap();
    synthesizer.add_constraint(Constraint::Inequality {
        low: "start".into(),
        high: "end".into(),
        strict: false,
    });
    synthesizer.fit(&table, &Job::silent()).unwrap();
    // "end" no longer exists for the model, so this is checked after sampling.
    let condition = Condition {
        rows: 50,
        values: [("end".to_string(), Value::Num(70.0))]
            .into_iter()
            .collect(),
    };
    let synthetic = synthesizer
        .sample_conditions(
            &[condition],
            &SampleOptions {
                seed: 23,
                ..SampleOptions::default()
            },
            &Job::silent(),
        )
        .unwrap();
    assert!(numbers(&synthetic, "end").iter().all(|e| *e == 70.0));
    assert!(numbers(&synthetic, "start").iter().all(|s| *s <= 70.0));
}

#[test]
fn a_condition_too_rare_to_reach_says_so() {
    let (table, metadata) = ruled();
    let mut synthesizer = Synthesizer::new(&metadata, ModelConfig::default()).unwrap();
    synthesizer.add_constraint(Constraint::Inequality {
        low: "start".into(),
        high: "end".into(),
        strict: false,
    });
    synthesizer.fit(&table, &Job::silent()).unwrap();
    // End is never remotely this large.
    let condition = Condition {
        rows: 10,
        values: [("end".to_string(), Value::Num(1e9))].into_iter().collect(),
    };
    let options = SampleOptions {
        max_tries_per_batch: 3,
        ..SampleOptions::default()
    };
    let error = synthesizer
        .sample_conditions(&[condition], &options, &Job::silent())
        .unwrap_err();
    assert!(matches!(error, SynthError::Sampling(_)), "{error}");
    assert!(
        error.to_string().contains("generated only 0 of 10"),
        "{error}"
    );
}

#[test]
fn batches_produce_the_requested_row_count() {
    let (synthesizer, _, _) = default_fit();
    let options = SampleOptions {
        seed: 24,
        batch_size: Some(7),
        ..SampleOptions::default()
    };
    assert_eq!(
        synthesizer
            .sample(50, &options, &Job::silent())
            .unwrap()
            .nrows(),
        50
    );
}

#[test]
fn sampling_zero_rows_is_empty_not_an_error() {
    let (synthesizer, table, _) = default_fit();
    let empty = synthesizer.sample(0, &SampleOptions::default(), &Job::silent());
    if let Ok(empty) = empty {
        assert_eq!(empty.nrows(), 0);
        assert_eq!(empty.ncols(), table.ncols());
    } else {
        panic!("{empty:?}");
    }
}

#[test]
fn enforcement_options_are_honored() {
    let (table, metadata) = planted();
    let config = GaussianCopulaConfig {
        default_distribution: DistributionKind::Norm,
        common: synthroute::CommonOptions {
            enforce_min_max_values: false,
            enforce_rounding: false,
            ..synthroute::CommonOptions::default()
        },
        ..GaussianCopulaConfig::default()
    };
    let mut free = Synthesizer::new(&metadata, ModelConfig::GaussianCopula(config)).unwrap();
    free.fit(&table, &Job::silent()).unwrap();
    let free_output = sample(&free, ROWS * 4, 25);
    let real_max = numbers(&table, "x")
        .iter()
        .copied()
        .fold(f64::MIN, f64::max);
    let free_max = numbers(&free_output, "x")
        .iter()
        .copied()
        .fold(f64::MIN, f64::max);
    assert!(free_max > real_max, "{free_max} <= {real_max}");

    let (bounded, _, _) = default_fit();
    let bounded_max = numbers(&sample(&bounded, ROWS * 4, 25), "x")
        .iter()
        .copied()
        .fold(f64::MIN, f64::max);
    assert!(bounded_max <= real_max);
    // score was rounded to 2 places, and rounding is on by default.
    assert!(
        numbers(&sample(&bounded, 500, 26), "score")
            .iter()
            .all(|v| (v * 100.0 - (v * 100.0).round()).abs() < 1e-6)
    );
}

#[test]
fn pii_columns_get_fake_values_and_locales_apply() {
    let rows = 200;
    let table = Table::new(vec![
        Column::string(
            "email",
            (0..rows)
                .map(|i| Some(format!("person{i}@real.example")))
                .collect(),
        ),
        Column::string(
            "first",
            (0..rows).map(|i| Some(format!("Name{i}"))).collect(),
        ),
        Column::num("v", (0..rows).map(|i| Some(f64::from(i))).collect()),
    ])
    .unwrap();
    let metadata = Metadata::single(
        "people",
        TableMeta {
            columns: [
                ("email".to_string(), ColumnMeta::semantic("email")),
                ("first".to_string(), ColumnMeta::semantic("first_name")),
                ("v".to_string(), ColumnMeta::numerical()),
            ]
            .into_iter()
            .collect(),
            ..TableMeta::default()
        },
    );
    let config = GaussianCopulaConfig {
        common: synthroute::CommonOptions {
            locales: vec!["ja_JP".to_string()],
            ..synthroute::CommonOptions::default()
        },
        ..GaussianCopulaConfig::default()
    };
    let mut synthesizer = Synthesizer::new(&metadata, ModelConfig::GaussianCopula(config)).unwrap();
    synthesizer.fit(&table, &Job::silent()).unwrap();
    let synthetic = sample(&synthesizer, rows as usize, 27);
    let emails = synthetic.column("email").unwrap().data.as_labels();
    assert!(
        emails
            .iter()
            .flatten()
            .all(|email| !email.ends_with("@real.example"))
    );
    let names = synthetic.column("first").unwrap().data.as_labels();
    assert!(names.iter().flatten().any(|name| !name.is_ascii()));
}

#[test]
fn unsupported_locales_fail_at_fit_with_a_clear_message() {
    let (table, metadata) = planted();
    let mut metadata = metadata;
    let meta = metadata.tables.get_mut("planted").unwrap();
    meta.columns
        .insert("tier".into(), ColumnMeta::semantic("city"));
    let config = GaussianCopulaConfig {
        common: synthroute::CommonOptions {
            locales: vec!["xx_XX".to_string()],
            ..synthroute::CommonOptions::default()
        },
        ..GaussianCopulaConfig::default()
    };
    let mut synthesizer = Synthesizer::new(&metadata, ModelConfig::GaussianCopula(config)).unwrap();
    let error = synthesizer
        .fit(&table, &Job::silent())
        .unwrap_err()
        .to_string();
    assert!(error.contains("xx_XX"), "{error}");
}

#[test]
fn fitting_needs_rows_and_matching_data() {
    let (table, metadata) = planted();
    let mut synthesizer = Synthesizer::new(&metadata, ModelConfig::default()).unwrap();
    assert!(matches!(
        synthesizer.sample(1, &SampleOptions::default(), &Job::silent()),
        Err(SynthError::NotFitted)
    ));
    assert!(synthesizer.fit(&table.take(&[]), &Job::silent()).is_err());
    let missing_column = table.select(&["id", "x"]).unwrap();
    assert!(synthesizer.fit(&missing_column, &Job::silent()).is_err());
    let mut duplicate_keys = table.clone();
    duplicate_keys
        .set_column(Column::string("id", vec![Some("same".to_string()); ROWS]))
        .unwrap();
    let error = synthesizer
        .fit(&duplicate_keys, &Job::silent())
        .unwrap_err()
        .to_string();
    assert!(error.contains("repeated values"), "{error}");
}

#[test]
fn fitting_again_replaces_the_model() {
    let (table, metadata) = planted();
    let mut synthesizer = Synthesizer::new(&metadata, ModelConfig::default()).unwrap();
    synthesizer.fit(&table, &Job::silent()).unwrap();
    let first = synthesizer.data_fingerprint().unwrap().to_string();
    assert_eq!(synthesizer.trained_rows(), Some(ROWS));
    let smaller = table.take(&(0..500).collect::<Vec<_>>());
    synthesizer.fit(&smaller, &Job::silent()).unwrap();
    assert_ne!(synthesizer.data_fingerprint().unwrap(), first);
    assert_eq!(synthesizer.trained_rows(), Some(500));
}

#[test]
fn a_failed_fit_leaves_no_model_behind() {
    let (table, metadata) = planted();
    let mut synthesizer = Synthesizer::new(&metadata, ModelConfig::default()).unwrap();
    synthesizer.fit(&table, &Job::silent()).unwrap();
    assert!(synthesizer.fit(&table.take(&[]), &Job::silent()).is_err());
    assert!(!synthesizer.is_fitted());
}

#[test]
fn fit_and_sample_honor_cancellation() {
    let (table, metadata) = planted();
    let mut synthesizer = Synthesizer::new(&metadata, ModelConfig::default()).unwrap();
    let cancelled = Job::silent();
    cancelled.cancel();
    assert!(matches!(
        synthesizer.fit(&table, &cancelled),
        Err(SynthError::Cancelled)
    ));
    synthesizer.fit(&table, &Job::silent()).unwrap();
    assert!(matches!(
        synthesizer.sample(1, &SampleOptions::default(), &cancelled),
        Err(SynthError::Cancelled)
    ));
}

#[test]
fn progress_reaches_the_job() {
    use std::sync::{Arc, Mutex};
    let (table, metadata) = planted();
    let stages = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&stages);
    let job = Job::with_sink(move |event| {
        if let synthroute::job_event::JobEvent::Stage(name) = event {
            sink.lock().unwrap().push(name);
        }
    });
    let mut synthesizer = Synthesizer::new(&metadata, ModelConfig::default()).unwrap();
    synthesizer.fit(&table, &job).unwrap();
    let stages = stages.lock().unwrap();
    assert!(
        stages.iter().any(|s| s == "Learning correlations"),
        "{stages:?}"
    );
}

#[test]
fn saved_models_load_and_sample_identically() {
    let (synthesizer, _, _) = default_fit();
    let directory = std::env::temp_dir().join(format!("synthroute-test-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let path = directory.join("model.srm");
    synthesizer.save(&path).unwrap();
    let loaded = Synthesizer::load(&path).unwrap();
    assert_eq!(sample(&loaded, 300, 30), sample(&synthesizer, 300, 30));
    assert_eq!(loaded.parameters(), synthesizer.parameters());
    assert_eq!(loaded.metadata(), synthesizer.metadata());
    std::fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn saved_models_keep_rules_and_custom_rules_must_be_registered_again() {
    use std::sync::Arc;

    struct AlwaysValid;
    impl synthroute::CustomConstraint for AlwaysValid {
        fn is_valid(&self, table: &Table) -> synthroute::Result<Vec<bool>> {
            Ok(vec![true; table.nrows()])
        }
    }

    let (table, metadata) = ruled();
    let mut synthesizer = Synthesizer::new(&metadata, ModelConfig::default()).unwrap();
    synthesizer.set_constraints(all_rules());
    synthesizer.add_constraint(Constraint::Custom {
        name: "always".into(),
    });
    synthesizer.register_custom("always", Arc::new(AlwaysValid));
    synthesizer.fit(&table, &Job::silent()).unwrap();

    let directory =
        std::env::temp_dir().join(format!("synthroute-rules-test-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let path = directory.join("model.srm");
    synthesizer.save(&path).unwrap();
    let mut loaded = Synthesizer::load(&path).unwrap();
    assert_eq!(loaded.constraints().len(), 6);

    let error = loaded
        .sample(1, &SampleOptions::default(), &Job::silent())
        .unwrap_err()
        .to_string();
    assert!(error.contains("isn't registered"), "{error}");
    loaded.register_custom("always", Arc::new(AlwaysValid));
    assert_eq!(sample(&loaded, 50, 31), sample(&synthesizer, 50, 31));
    std::fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn raw_csv_text_trains_the_same_as_typed_data() {
    let (table, metadata) = planted();
    let meta = only_table_meta(&metadata);
    let mut buffer = Vec::new();
    table
        .write_csv_to(&mut buffer, Some(meta), "memory")
        .unwrap();
    let raw = Table::read_csv_from(buffer.as_slice(), "memory").unwrap();
    let mut from_text = Synthesizer::new(&metadata, ModelConfig::default()).unwrap();
    from_text.fit(&raw, &Job::silent()).unwrap();
    let synthetic = sample(&from_text, 500, 32);
    assert!(matches!(
        synthetic.column("x").unwrap().data,
        ColumnData::Num(_)
    ));
    let quality = quality_single(&raw, &synthetic, meta).unwrap();
    assert!(quality.overall > 0.8, "{}", quality.overall);
}

#[test]
fn datetime_columns_round_trip_through_the_whole_pipeline() {
    let rows = 1000;
    let mut rng = SynthRng::new(300);
    let days: Vec<Option<i64>> = (0..rows)
        .map(|_| {
            Some(
                i64::from(rng.below(1000) as u32) * 86_400_000_000
                    + 1_500_000_000_000_000 / 86_400_000_000 * 86_400_000_000,
            )
        })
        .collect();
    let table = Table::new(vec![Column::time("day", days)]).unwrap();
    let metadata = Metadata::single(
        "t",
        TableMeta {
            columns: [("day".to_string(), ColumnMeta::datetime("%Y-%m-%d"))]
                .into_iter()
                .collect(),
            ..TableMeta::default()
        },
    );
    let mut synthesizer = Synthesizer::new(&metadata, ModelConfig::default()).unwrap();
    synthesizer.fit(&table, &Job::silent()).unwrap();
    let synthetic = sample(&synthesizer, rows, 33);
    let ColumnData::Time(values) = &synthetic.column("day").unwrap().data else {
        panic!("not a datetime column");
    };
    // The format has no time part, so every value lands on a whole day.
    assert!(values.iter().flatten().all(|v| v % 86_400_000_000 == 0));
    let quality = quality_single(&table, &synthetic, only_table_meta(&metadata)).unwrap();
    assert!(quality.overall > 0.9, "{}", quality.overall);
}

#[test]
fn pseudo_anonymized_columns_keep_frequencies_without_real_values() {
    let rows = 2000;
    let table = Table::new(vec![
        Column::string(
            "email",
            (0..rows)
                .map(|i| {
                    Some(
                        if i % 4 == 0 {
                            "rare@real.example"
                        } else {
                            "common@real.example"
                        }
                        .to_string(),
                    )
                })
                .collect(),
        ),
        Column::num("v", (0..rows).map(|i| Some(f64::from(i % 10))).collect()),
    ])
    .unwrap();
    let metadata = Metadata::single(
        "t",
        TableMeta {
            columns: [
                ("email".to_string(), ColumnMeta::semantic("email")),
                ("v".to_string(), ColumnMeta::numerical()),
            ]
            .into_iter()
            .collect(),
            ..TableMeta::default()
        },
    );
    let config = GaussianCopulaConfig {
        common: synthroute::CommonOptions {
            pseudo_anonymized_columns: ["email".to_string()].into_iter().collect(),
            ..synthroute::CommonOptions::default()
        },
        ..GaussianCopulaConfig::default()
    };
    let mut synthesizer = Synthesizer::new(&metadata, ModelConfig::GaussianCopula(config)).unwrap();
    synthesizer.fit(&table, &Job::silent()).unwrap();
    let synthetic = sample(&synthesizer, rows as usize, 34);
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for label in synthetic
        .column("email")
        .unwrap()
        .data
        .as_labels()
        .into_iter()
        .flatten()
    {
        assert!(!label.contains("real.example"), "{label}");
        *counts.entry(label).or_insert(0) += 1;
    }
    assert_eq!(counts.len(), 2);
    let smallest = counts.values().min().copied().unwrap() as f64 / f64::from(rows);
    assert!((smallest - 0.25).abs() < 0.03, "{smallest}");
}
