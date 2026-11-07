//! End-to-end tests of the multi-table synthesizer on planted data with known answers.
//!
//! The main test plants a random effect per parent. A model that draws all children
//! from one shared distribution still passes referential integrity, but fails these,
//! because it loses the between-parent variance.

use std::collections::BTreeMap;

use synthroute::{
    ColumnMeta, Constraint, Dataset, DistributionKind, GaussianCopulaConfig, HmaConfig, Job,
    Metadata, MultiSynthesizer, Relationship, SynthError, Table, TableMeta,
};
use synthroute_core::{Column, SynthRng};
use synthroute_eval::{diagnostic, quality};

const PARENTS: usize = 1500;

fn table_meta(key: &str, columns: Vec<(&str, ColumnMeta)>) -> TableMeta {
    TableMeta {
        primary_key: Some(key.to_string()),
        columns: columns
            .into_iter()
            .map(|(name, meta)| (name.to_string(), meta))
            .collect(),
        ..TableMeta::default()
    }
}

fn link(parent: &str, key: &str, child: &str, foreign_key: &str) -> Relationship {
    Relationship {
        parent_table_name: parent.to_string(),
        parent_primary_key: key.to_string(),
        child_table_name: child.to_string(),
        child_foreign_key: foreign_key.to_string(),
    }
}

/// Stores with an attribute `size`. Each store's sale count grows with `size`, and
/// each store has its own level of `amount`: partly from `size`, partly a random
/// effect that only that store's sales share.
fn planted() -> (Dataset, Metadata) {
    let mut rng = SynthRng::new(10);
    let (mut store_ids, mut sizes) = (Vec::new(), Vec::new());
    let (mut sale_ids, mut sale_stores, mut amounts, mut channels) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for store in 0..PARENTS {
        let size = rng.normal();
        let level = 0.8 * size + 0.9 * rng.normal();
        store_ids.push(Some(format!("S{store:05}")));
        sizes.push(Some(size));
        let count = rng.poisson((1.6 + 0.6 * size).exp());
        for _ in 0..count {
            let amount = 100.0 + 10.0 * level + 3.0 * rng.normal();
            sale_ids.push(Some(format!("T{:06}", sale_ids.len())));
            sale_stores.push(Some(format!("S{store:05}")));
            amounts.push(Some(amount));
            // A category tied to the sale's own amount.
            let channel = if amount + 4.0 * rng.normal() > 100.0 {
                "web"
            } else {
                "shop"
            };
            channels.push(Some(channel.to_string()));
        }
    }
    let mut data = Dataset::new();
    data.insert(
        "stores".to_string(),
        Table::new(vec![
            Column::string("store_id", store_ids),
            Column::num("size", sizes),
        ])
        .unwrap(),
    );
    data.insert(
        "sales".to_string(),
        Table::new(vec![
            Column::string("sale_id", sale_ids),
            Column::string("store_id", sale_stores),
            Column::num("amount", amounts),
            Column::string("channel", channels),
        ])
        .unwrap(),
    );
    let mut metadata = Metadata::new();
    metadata.tables.insert(
        "stores".to_string(),
        table_meta(
            "store_id",
            vec![
                ("store_id", ColumnMeta::id()),
                ("size", ColumnMeta::numerical()),
            ],
        ),
    );
    metadata.tables.insert(
        "sales".to_string(),
        table_meta(
            "sale_id",
            vec![
                ("sale_id", ColumnMeta::id()),
                ("store_id", ColumnMeta::id()),
                ("amount", ColumnMeta::numerical()),
                ("channel", ColumnMeta::categorical()),
            ],
        ),
    );
    metadata
        .relationships
        .push(link("stores", "store_id", "sales", "store_id"));
    (data, metadata)
}

fn fitted(metadata: &Metadata, data: &Dataset) -> MultiSynthesizer {
    let mut synthesizer = MultiSynthesizer::new(metadata, HmaConfig::default())
        .unwrap()
        .with_seed(1);
    synthesizer.fit(data, &Job::silent()).unwrap();
    synthesizer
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

fn correlation(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let ab: f64 = a.iter().zip(b).map(|(x, y)| (x - ma) * (y - mb)).sum();
    let aa: f64 = a.iter().map(|x| (x - ma).powi(2)).sum();
    let bb: f64 = b.iter().map(|y| (y - mb).powi(2)).sum();
    ab / (aa * bb).sqrt()
}

/// One row per parent: the parent's attribute, child count, and mean child amount.
struct ParentView {
    sizes: Vec<f64>,
    counts: Vec<f64>,
    /// `(size, mean amount)`, for parents that have children.
    means: Vec<(f64, f64)>,
    /// Variance of amounts around their own parent's mean.
    within_variance: f64,
}

fn parent_view(data: &Dataset) -> ParentView {
    let stores = &data["stores"];
    let sales = &data["sales"];
    let ids = stores.column("store_id").unwrap().data.as_labels();
    let sizes = numbers(stores, "size");
    let foreign = sales.column("store_id").unwrap().data.as_labels();
    let amounts = sales.column("amount").unwrap().data.as_numbers().unwrap();
    let mut grouped: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for (key, amount) in foreign.iter().zip(&amounts) {
        if let (Some(key), Some(amount)) = (key, amount) {
            grouped.entry(key.clone()).or_default().push(*amount);
        }
    }
    let mut counts = Vec::new();
    let mut means = Vec::new();
    let (mut scatter, mut degrees) = (0.0, 0.0);
    for (id, size) in ids.iter().zip(&sizes) {
        let empty = Vec::new();
        let group = id.as_ref().and_then(|id| grouped.get(id)).unwrap_or(&empty);
        counts.push(group.len() as f64);
        if !group.is_empty() {
            let mean = group.iter().sum::<f64>() / group.len() as f64;
            means.push((*size, mean));
            scatter += group
                .iter()
                .map(|value| (value - mean).powi(2))
                .sum::<f64>();
            degrees += group.len() as f64 - 1.0;
        }
    }
    ParentView {
        sizes,
        counts,
        means,
        within_variance: scatter / f64::max(degrees, 1.0),
    }
}

fn variance(values: &[f64]) -> f64 {
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / values.len() as f64
}

#[test]
fn milestone_gate_between_parent_structure_is_recovered() {
    let (data, metadata) = planted();
    let synthesizer = fitted(&metadata, &data);
    let synthetic = synthesizer.sample_scale(1.0, 2, &Job::silent()).unwrap();

    let real = parent_view(&data);
    let generated = parent_view(&synthetic);

    // The link between a parent's attribute and how many children it has.
    let real_link = correlation(&real.sizes, &real.counts);
    let generated_link = correlation(&generated.sizes, &generated.counts);
    assert!(real_link > 0.5, "planted link is {real_link}");
    assert!(
        (generated_link - real_link).abs() < 0.12,
        "attribute and count: real {real_link}, generated {generated_link}"
    );

    // The link between a parent's attribute and its children's level.
    let split = |pairs: &[(f64, f64)]| -> (Vec<f64>, Vec<f64>) { pairs.iter().copied().unzip() };
    let (real_sizes, real_means) = split(&real.means);
    let (generated_sizes, generated_means) = split(&generated.means);
    let real_level = correlation(&real_sizes, &real_means);
    let generated_level = correlation(&generated_sizes, &generated_means);
    assert!(real_level > 0.5, "planted link is {real_level}");
    assert!(
        (generated_level - real_level).abs() < 0.15,
        "attribute and child level: real {real_level}, generated {generated_level}"
    );

    // Between-parent variance: the part a shared child distribution would lose.
    let real_between = variance(&real_means);
    let generated_between = variance(&generated_means);
    let ratio = generated_between / real_between;
    assert!(
        (0.65..=1.35).contains(&ratio),
        "between-parent variance: real {real_between}, generated {generated_between}"
    );

    // Variance within a parent must not absorb the between-parent part instead.
    let within_ratio = generated.within_variance / real.within_variance;
    assert!(
        (0.5..=1.8).contains(&within_ratio),
        "within-parent variance: real {}, generated {}",
        real.within_variance,
        generated.within_variance
    );
}

#[test]
fn milestone_gate_referential_integrity_is_exact() {
    let (data, metadata) = planted();
    let synthesizer = fitted(&metadata, &data);
    let synthetic = synthesizer.sample_scale(1.0, 3, &Job::silent()).unwrap();
    metadata.validate_data(&synthetic).unwrap();
    let report = diagnostic(&data, &synthetic, &metadata).unwrap();
    let integrity = report
        .relationship_validity
        .iter()
        .find(|score| score.metric == "ReferentialIntegrity")
        .unwrap();
    assert_eq!(integrity.score, 1.0);
    let boundary = report
        .relationship_validity
        .iter()
        .find(|score| score.metric == "CardinalityBoundaryAdherence")
        .unwrap();
    assert_eq!(
        boundary.score, 1.0,
        "counts are drawn from those that really occur"
    );
}

#[test]
fn quality_is_high_on_planted_data() {
    let (data, metadata) = planted();
    let synthesizer = fitted(&metadata, &data);
    let synthetic = synthesizer.sample_scale(1.0, 4, &Job::silent()).unwrap();
    let report = quality(&data, &synthetic, &metadata).unwrap();
    let cardinality = report
        .properties
        .iter()
        .find(|p| p.name == "Cardinality")
        .unwrap();
    assert!(cardinality.score.unwrap() > 0.9, "{report:#?}");
    assert!(report.overall > 0.8, "{report:#?}");
}

#[test]
fn scale_multiplies_root_rows_and_children_follow() {
    let (data, metadata) = planted();
    let synthesizer = fitted(&metadata, &data);
    let half = synthesizer.sample_scale(0.5, 5, &Job::silent()).unwrap();
    assert_eq!(half["stores"].nrows(), PARENTS / 2);
    let ratio = half["sales"].nrows() as f64 / data["sales"].nrows() as f64;
    assert!((ratio - 0.5).abs() < 0.08, "{ratio}");
    let double = synthesizer.sample_scale(2.0, 5, &Job::silent()).unwrap();
    assert_eq!(double["stores"].nrows(), PARENTS * 2);
    assert!(synthesizer.sample_scale(0.0, 5, &Job::silent()).is_err());
    assert!(
        synthesizer
            .sample_scale(f64::NAN, 5, &Job::silent())
            .is_err()
    );
}

#[test]
fn seeds_reproduce_exactly_across_thread_counts() {
    let (data, metadata) = planted();
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                fitted(&metadata, &data)
                    .sample_scale(0.2, 6, &Job::silent())
                    .unwrap()
            })
    };
    let one = run(1);
    assert_eq!(one, run(1));
    assert_eq!(one, run(4));
}

#[test]
fn table_order_matches_the_metadata() {
    let (data, metadata) = planted();
    let synthetic = fitted(&metadata, &data)
        .sample_scale(0.1, 7, &Job::silent())
        .unwrap();
    let names: Vec<&String> = synthetic.keys().collect();
    assert_eq!(names, vec!["stores", "sales"]);
    assert_eq!(
        synthetic["sales"].column_names(),
        vec!["sale_id", "store_id", "amount", "channel"]
    );
}

#[test]
fn parents_with_no_children_are_part_of_the_model() {
    let (data, metadata) = planted();
    let real_empty = parent_view(&data)
        .counts
        .iter()
        .filter(|c| **c == 0.0)
        .count();
    assert!(
        real_empty > 10,
        "the fixture should have childless parents: {real_empty}"
    );
    let synthetic = fitted(&metadata, &data)
        .sample_scale(1.0, 8, &Job::silent())
        .unwrap();
    let generated_empty = parent_view(&synthetic)
        .counts
        .iter()
        .filter(|c| **c == 0.0)
        .count();
    let ratio = generated_empty as f64 / real_empty as f64;
    assert!(
        (0.5..=1.8).contains(&ratio),
        "real {real_empty}, generated {generated_empty}"
    );
}

/// Grandparents, parents and children, to check that models nest.
fn three_levels() -> (Dataset, Metadata) {
    let mut rng = SynthRng::new(20);
    let (mut region_ids, mut wealth) = (Vec::new(), Vec::new());
    let (mut store_ids, mut store_regions, mut sizes) = (Vec::new(), Vec::new(), Vec::new());
    let (mut sale_ids, mut sale_stores, mut amounts) = (Vec::new(), Vec::new(), Vec::new());
    for region in 0..300 {
        let level = rng.normal();
        region_ids.push(Some(format!("R{region}")));
        wealth.push(Some(level));
        for _ in 0..rng.poisson((1.0 + 0.5 * level).exp()) {
            let store = store_ids.len();
            let size = level + 0.5 * rng.normal();
            store_ids.push(Some(format!("S{store}")));
            store_regions.push(Some(format!("R{region}")));
            sizes.push(Some(size));
            for _ in 0..rng.poisson((1.0 + 0.3 * size).exp()) {
                sale_ids.push(Some(format!("T{}", sale_ids.len())));
                sale_stores.push(Some(format!("S{store}")));
                amounts.push(Some(50.0 + 10.0 * size + 2.0 * rng.normal()));
            }
        }
    }
    let mut data = Dataset::new();
    data.insert(
        "regions".to_string(),
        Table::new(vec![
            Column::string("region_id", region_ids),
            Column::num("wealth", wealth),
        ])
        .unwrap(),
    );
    data.insert(
        "stores".to_string(),
        Table::new(vec![
            Column::string("store_id", store_ids),
            Column::string("region_id", store_regions),
            Column::num("size", sizes),
        ])
        .unwrap(),
    );
    data.insert(
        "sales".to_string(),
        Table::new(vec![
            Column::string("sale_id", sale_ids),
            Column::string("store_id", sale_stores),
            Column::num("amount", amounts),
        ])
        .unwrap(),
    );
    let mut metadata = Metadata::new();
    metadata.tables.insert(
        "regions".to_string(),
        table_meta(
            "region_id",
            vec![
                ("region_id", ColumnMeta::id()),
                ("wealth", ColumnMeta::numerical()),
            ],
        ),
    );
    metadata.tables.insert(
        "stores".to_string(),
        table_meta(
            "store_id",
            vec![
                ("store_id", ColumnMeta::id()),
                ("region_id", ColumnMeta::id()),
                ("size", ColumnMeta::numerical()),
            ],
        ),
    );
    metadata.tables.insert(
        "sales".to_string(),
        table_meta(
            "sale_id",
            vec![
                ("sale_id", ColumnMeta::id()),
                ("store_id", ColumnMeta::id()),
                ("amount", ColumnMeta::numerical()),
            ],
        ),
    );
    metadata
        .relationships
        .push(link("regions", "region_id", "stores", "region_id"));
    metadata
        .relationships
        .push(link("stores", "store_id", "sales", "store_id"));
    (data, metadata)
}

#[test]
fn three_levels_keep_structure_from_top_to_bottom() {
    let (data, metadata) = three_levels();
    let synthetic = fitted(&metadata, &data)
        .sample_scale(1.0, 9, &Job::silent())
        .unwrap();
    metadata.validate_data(&synthetic).unwrap();
    // A wealthy region's stores should be larger, two levels of link at once.
    let region_vs_store = |dataset: &Dataset| {
        let regions = &dataset["regions"];
        let wealth: BTreeMap<String, f64> = regions
            .column("region_id")
            .unwrap()
            .data
            .as_labels()
            .into_iter()
            .flatten()
            .zip(numbers(regions, "wealth"))
            .collect();
        let stores = &dataset["stores"];
        let pairs: Vec<(f64, f64)> = stores
            .column("region_id")
            .unwrap()
            .data
            .as_labels()
            .into_iter()
            .zip(numbers(stores, "size"))
            .filter_map(|(region, size)| Some((*wealth.get(&region?)?, size)))
            .collect();
        let (a, b): (Vec<f64>, Vec<f64>) = pairs.into_iter().unzip();
        correlation(&a, &b)
    };
    let real = region_vs_store(&data);
    let generated = region_vs_store(&synthetic);
    assert!(real > 0.7, "{real}");
    assert!(
        (generated - real).abs() < 0.2,
        "real {real}, generated {generated}"
    );
    let report = quality(&data, &synthetic, &metadata).unwrap();
    assert!(report.overall > 0.7, "{report:#?}");
}

/// Sales with two parents, one of them sometimes missing.
fn two_parents() -> (Dataset, Metadata) {
    let mut rng = SynthRng::new(30);
    let customers: Vec<Option<String>> = (0..200).map(|i| Some(format!("C{i}"))).collect();
    let stores: Vec<Option<String>> = (0..40).map(|i| Some(format!("S{i}"))).collect();
    let (mut sale_ids, mut sale_customers, mut sale_stores, mut amounts) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for sale in 0..1500 {
        sale_ids.push(Some(format!("T{sale}")));
        sale_customers.push(Some(format!("C{}", rng.below(200))));
        sale_stores.push((!rng.bernoulli(0.1)).then(|| format!("S{}", rng.below(40))));
        amounts.push(Some(rng.normal()));
    }
    let mut data = Dataset::new();
    data.insert(
        "customers".to_string(),
        Table::new(vec![
            Column::string("customer_id", customers.clone()),
            Column::num(
                "age",
                (0..200).map(|i| Some(f64::from(20 + i % 50))).collect(),
            ),
        ])
        .unwrap(),
    );
    data.insert(
        "stores".to_string(),
        Table::new(vec![
            Column::string("store_id", stores.clone()),
            Column::num("size", (0..40).map(|i| Some(f64::from(i))).collect()),
        ])
        .unwrap(),
    );
    data.insert(
        "sales".to_string(),
        Table::new(vec![
            Column::string("sale_id", sale_ids),
            Column::string("customer_id", sale_customers),
            Column::string("store_id", sale_stores),
            Column::num("amount", amounts),
        ])
        .unwrap(),
    );
    let mut metadata = Metadata::new();
    metadata.tables.insert(
        "customers".to_string(),
        table_meta(
            "customer_id",
            vec![
                ("customer_id", ColumnMeta::id()),
                ("age", ColumnMeta::numerical()),
            ],
        ),
    );
    metadata.tables.insert(
        "stores".to_string(),
        table_meta(
            "store_id",
            vec![
                ("store_id", ColumnMeta::id()),
                ("size", ColumnMeta::numerical()),
            ],
        ),
    );
    metadata.tables.insert(
        "sales".to_string(),
        table_meta(
            "sale_id",
            vec![
                ("sale_id", ColumnMeta::id()),
                ("customer_id", ColumnMeta::id()),
                ("store_id", ColumnMeta::id()),
                ("amount", ColumnMeta::numerical()),
            ],
        ),
    );
    metadata
        .relationships
        .push(link("customers", "customer_id", "sales", "customer_id"));
    metadata
        .relationships
        .push(link("stores", "store_id", "sales", "store_id"));
    (data, metadata)
}

#[test]
fn a_child_with_two_parents_links_to_both_and_keeps_the_missing_share() {
    let (data, metadata) = two_parents();
    let synthetic = fitted(&metadata, &data)
        .sample_scale(1.0, 10, &Job::silent())
        .unwrap();
    metadata.validate_data(&synthetic).unwrap();
    let sales = &synthetic["sales"];
    assert_eq!(sales.column("customer_id").unwrap().data.null_count(), 0);
    let missing = sales.column("store_id").unwrap().data.null_count() as f64 / sales.nrows() as f64;
    assert!((missing - 0.1).abs() < 0.03, "{missing}");
    let report = diagnostic(&data, &synthetic, &metadata).unwrap();
    for score in report
        .relationship_validity
        .iter()
        .filter(|s| s.metric == "ReferentialIntegrity")
    {
        assert_eq!(score.score, 1.0, "{score:?}");
    }
}

#[test]
fn rows_with_no_parent_keep_their_share() {
    let (mut data, metadata) = planted();
    let sales = data.get_mut("sales").unwrap();
    let mut foreign = sales.column("store_id").unwrap().data.as_labels();
    let rows = foreign.len();
    for label in foreign.iter_mut().take(rows / 5) {
        *label = None;
    }
    sales
        .set_column(Column::string("store_id", foreign))
        .unwrap();
    let synthetic = fitted(&metadata, &data)
        .sample_scale(1.0, 11, &Job::silent())
        .unwrap();
    metadata.validate_data(&synthetic).unwrap();
    let column = synthetic["sales"].column("store_id").unwrap();
    let share = column.data.null_count() as f64 / column.data.len() as f64;
    assert!((share - 0.2).abs() < 0.03, "{share}");
}

#[test]
fn kernel_density_is_refused_with_guidance() {
    let (_, metadata) = planted();
    let settings = GaussianCopulaConfig {
        default_distribution: DistributionKind::GaussianKde,
        ..GaussianCopulaConfig::default()
    };
    let mut synthesizer = MultiSynthesizer::new(&metadata, HmaConfig::default()).unwrap();
    let error = synthesizer
        .set_table_parameters("sales", settings.clone())
        .unwrap_err()
        .to_string();
    assert!(error.contains("gaussian_kde"), "{error}");
    let config = HmaConfig {
        tables: [("sales".to_string(), settings)].into_iter().collect(),
        ..HmaConfig::default()
    };
    assert!(MultiSynthesizer::new(&metadata, config).is_err());
}

#[test]
fn table_parameters_apply_and_can_be_read_back() {
    let (data, metadata) = planted();
    let mut synthesizer = MultiSynthesizer::new(&metadata, HmaConfig::default()).unwrap();
    let settings = GaussianCopulaConfig {
        default_distribution: DistributionKind::Norm,
        ..GaussianCopulaConfig::default()
    };
    synthesizer
        .set_table_parameters("sales", settings.clone())
        .unwrap();
    assert_eq!(synthesizer.table_parameters("sales"), settings);
    assert!(synthesizer.set_table_parameters("nope", settings).is_err());
    synthesizer.fit(&data, &Job::silent()).unwrap();
    let learned = synthesizer.learned_distributions("sales").unwrap();
    assert_eq!(learned["amount"].distribution, "norm");
    // Parameters of a table's children aren't its own columns, so they stay hidden.
    let parent = synthesizer.learned_distributions("stores").unwrap();
    assert_eq!(parent.keys().collect::<Vec<_>>(), vec!["size"]);
}

#[test]
fn rules_hold_in_every_table() {
    let (mut data, metadata) = planted();
    // A second amount that's always above the first.
    let sales = data.get_mut("sales").unwrap();
    let amounts = numbers(sales, "amount");
    let mut rng = SynthRng::new(40);
    sales
        .set_column(Column::num(
            "top",
            amounts
                .iter()
                .map(|a| Some(a + 1.0 + rng.gamma(2.0)))
                .collect(),
        ))
        .unwrap();
    let mut metadata = metadata;
    metadata
        .tables
        .get_mut("sales")
        .unwrap()
        .columns
        .insert("top".to_string(), ColumnMeta::numerical());
    let mut synthesizer = MultiSynthesizer::new(&metadata, HmaConfig::default()).unwrap();
    synthesizer
        .set_constraints(
            "sales",
            vec![Constraint::Inequality {
                low: "amount".to_string(),
                high: "top".to_string(),
                strict: false,
            }],
        )
        .unwrap();
    synthesizer.fit(&data, &Job::silent()).unwrap();
    let synthetic = synthesizer.sample_scale(1.0, 12, &Job::silent()).unwrap();
    let (low, high) = (
        numbers(&synthetic["sales"], "amount"),
        numbers(&synthetic["sales"], "top"),
    );
    assert!(!low.is_empty());
    assert!(low.iter().zip(&high).all(|(a, b)| a <= b));
}

#[test]
fn the_column_budget_stops_an_explosion_with_guidance() {
    let (data, metadata) = planted();
    let config = HmaConfig {
        max_extended_columns: 3,
        ..HmaConfig::default()
    };
    let mut synthesizer = MultiSynthesizer::new(&metadata, config).unwrap();
    let error = synthesizer
        .fit(&data, &Job::silent())
        .unwrap_err()
        .to_string();
    assert!(error.contains("above the limit of 3"), "{error}");
    assert!(error.contains("shared child correlation"), "{error}");
    assert!(!synthesizer.is_fitted());
}

#[test]
fn a_shared_correlation_needs_fewer_columns_and_still_models_levels() {
    let (data, metadata) = planted();
    let config = HmaConfig {
        share_child_correlation: true,
        ..HmaConfig::default()
    };
    let mut synthesizer = MultiSynthesizer::new(&metadata, config)
        .unwrap()
        .with_seed(1);
    synthesizer.fit(&data, &Job::silent()).unwrap();
    let synthetic = synthesizer.sample_scale(1.0, 13, &Job::silent()).unwrap();
    metadata.validate_data(&synthetic).unwrap();
    let (sizes, means): (Vec<f64>, Vec<f64>) = parent_view(&synthetic).means.into_iter().unzip();
    assert!(correlation(&sizes, &means) > 0.5);
}

#[test]
fn a_key_that_is_also_a_link_is_refused_with_guidance() {
    let mut metadata = Metadata::new();
    metadata.tables.insert(
        "a".to_string(),
        table_meta("id", vec![("id", ColumnMeta::id())]),
    );
    metadata.tables.insert(
        "b".to_string(),
        table_meta("id", vec![("id", ColumnMeta::id())]),
    );
    metadata.relationships.push(link("a", "id", "b", "id"));
    let error = MultiSynthesizer::new(&metadata, HmaConfig::default())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("both a primary key and a foreign key"),
        "{error}"
    );
}

#[test]
fn bad_data_is_refused_and_leaves_no_model() {
    let (mut data, metadata) = planted();
    let mut synthesizer = MultiSynthesizer::new(&metadata, HmaConfig::default()).unwrap();
    assert!(matches!(
        synthesizer.sample_scale(1.0, 1, &Job::silent()),
        Err(SynthError::NotFitted)
    ));
    let sales = data.get_mut("sales").unwrap();
    let rows = sales.nrows();
    let mut foreign = sales.column("store_id").unwrap().data.as_labels();
    foreign[0] = Some("no such store".to_string());
    sales
        .set_column(Column::string("store_id", foreign))
        .unwrap();
    let error = synthesizer
        .fit(&data, &Job::silent())
        .unwrap_err()
        .to_string();
    assert!(error.contains("no matching row"), "{error} ({rows} rows)");
    assert!(!synthesizer.is_fitted());
}

#[test]
fn fit_and_sample_honor_cancellation() {
    let (data, metadata) = planted();
    let cancelled = Job::silent();
    cancelled.cancel();
    let mut synthesizer = MultiSynthesizer::new(&metadata, HmaConfig::default()).unwrap();
    assert!(matches!(
        synthesizer.fit(&data, &cancelled),
        Err(SynthError::Cancelled)
    ));
    synthesizer.fit(&data, &Job::silent()).unwrap();
    assert!(matches!(
        synthesizer.sample_scale(1.0, 1, &cancelled),
        Err(SynthError::Cancelled)
    ));
}

#[test]
fn saved_models_load_and_sample_identically() {
    let (data, metadata) = planted();
    let synthesizer = fitted(&metadata, &data);
    let folder = std::env::temp_dir().join(format!("synthroute-hma-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let path = folder.join("model.srm");
    synthesizer.save(&path).unwrap();
    let loaded = MultiSynthesizer::load(&path).unwrap();
    assert_eq!(
        loaded.sample_scale(0.2, 14, &Job::silent()).unwrap(),
        synthesizer.sample_scale(0.2, 14, &Job::silent()).unwrap()
    );
    assert_eq!(loaded.metadata(), metadata);
    // A single-table loader must refuse this file by name.
    let error = synthroute::Synthesizer::load(&path)
        .unwrap_err()
        .to_string();
    assert!(error.contains("a multi-table model"), "{error}");
    std::fs::remove_dir_all(&folder).unwrap();
}

/// Stations whose district is set by their dock count, and rentals whose plan is set
/// by their minutes. Labels run out of order on purpose, so that neither link is
/// monotonic until the model orders the categories itself.
fn category_links() -> (Dataset, Metadata) {
    let mut rng = SynthRng::new(40);
    let (mut station_ids, mut docks, mut districts) = (Vec::new(), Vec::new(), Vec::new());
    let (mut rental_ids, mut rental_stations, mut minutes, mut plans) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let band = |value: f64, low: &str, middle: &str, high: &str| -> String {
        if value < -0.5 {
            low.to_string()
        } else if value < 0.5 {
            middle.to_string()
        } else {
            high.to_string()
        }
    };
    for station in 0..1000 {
        let a = rng.normal();
        station_ids.push(Some(format!("S{station:04}")));
        docks.push(Some(20.0 + 5.0 * a));
        districts.push(Some(band(a, "north", "central", "south")));
        for _ in 0..rng.poisson(5.0) {
            let b = rng.normal();
            rental_ids.push(Some(format!("R{:06}", rental_ids.len())));
            rental_stations.push(Some(format!("S{station:04}")));
            minutes.push(Some(30.0 + 10.0 * b));
            plans.push(Some(band(b, "week", "annual", "day")));
        }
    }
    let mut data = Dataset::new();
    data.insert(
        "stations".to_string(),
        Table::new(vec![
            Column::string("station_id", station_ids),
            Column::num("docks", docks),
            Column::string("district", districts),
        ])
        .unwrap(),
    );
    data.insert(
        "rentals".to_string(),
        Table::new(vec![
            Column::string("rental_id", rental_ids),
            Column::string("station_id", rental_stations),
            Column::num("minutes", minutes),
            Column::string("plan", plans),
        ])
        .unwrap(),
    );
    let mut metadata = Metadata::new();
    metadata.tables.insert(
        "stations".to_string(),
        table_meta(
            "station_id",
            vec![
                ("station_id", ColumnMeta::id()),
                ("docks", ColumnMeta::numerical()),
                ("district", ColumnMeta::categorical()),
            ],
        ),
    );
    metadata.tables.insert(
        "rentals".to_string(),
        table_meta(
            "rental_id",
            vec![
                ("rental_id", ColumnMeta::id()),
                ("station_id", ColumnMeta::id()),
                ("minutes", ColumnMeta::numerical()),
                ("plan", ColumnMeta::categorical()),
            ],
        ),
    );
    metadata
        .relationships
        .push(link("stations", "station_id", "rentals", "station_id"));
    (data, metadata)
}

/// The mean of a number within each category.
fn means_by_category(table: &Table, number: &str, category: &str) -> BTreeMap<String, f64> {
    let values = table.column(number).unwrap().data.as_numbers().unwrap();
    let labels = table.column(category).unwrap().data.as_labels();
    let mut groups: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for (value, label) in values.iter().zip(&labels) {
        if let (Some(value), Some(label)) = (value, label) {
            groups.entry(label.clone()).or_default().push(*value);
        }
    }
    groups
        .into_iter()
        .map(|(label, group)| {
            let mean = group.iter().sum::<f64>() / group.len() as f64;
            (label, mean)
        })
        .collect()
}

/// A category cut from a normal at ±0.5 has its outer bands' means at ±1.1411 standard
/// deviations, from the truncated normal.
const OUTER_BAND_MEAN: f64 = 1.1411;

#[test]
fn a_category_set_by_a_number_stays_linked_in_parents_and_children() {
    let (data, metadata) = category_links();
    let synthetic = fitted(&metadata, &data)
        .sample_scale(1.0, 2, &Job::silent())
        .unwrap();

    // Parents: a dock count sets the district.
    let parents = means_by_category(&synthetic["stations"], "docks", "district");
    assert!(
        (parents["south"] - (20.0 + 5.0 * OUTER_BAND_MEAN)).abs() < 1.25,
        "{parents:?}"
    );
    assert!((parents["central"] - 20.0).abs() < 1.0, "{parents:?}");
    assert!(
        (parents["north"] - (20.0 - 5.0 * OUTER_BAND_MEAN)).abs() < 1.25,
        "{parents:?}"
    );
    // Children: minutes set the plan. These correlations reach the parent table as
    // derived columns, which is a separate path from the parents' own.
    let children = means_by_category(&synthetic["rentals"], "minutes", "plan");
    assert!(
        (children["day"] - (30.0 + 10.0 * OUTER_BAND_MEAN)).abs() < 2.5,
        "{children:?}"
    );
    assert!((children["annual"] - 30.0).abs() < 2.0, "{children:?}");
    assert!(
        (children["week"] - (30.0 - 10.0 * OUTER_BAND_MEAN)).abs() < 2.5,
        "{children:?}"
    );
    let report = quality(&data, &synthetic, &metadata).unwrap();
    for pair in &report.pair_trends {
        assert!(pair.score > 0.8, "{pair:?}");
    }
}

#[test]
fn raw_text_columns_train_like_typed_ones() {
    let (data, metadata) = planted();
    let raw: Dataset = data
        .iter()
        .map(|(name, table)| {
            let meta = metadata.table(name).unwrap();
            let mut buffer = Vec::new();
            table
                .write_csv_to(&mut buffer, Some(meta), "memory")
                .unwrap();
            (
                name.clone(),
                Table::read_csv_from(buffer.as_slice(), "memory").unwrap(),
            )
        })
        .collect();
    let synthetic = fitted(&metadata, &raw)
        .sample_scale(0.3, 15, &Job::silent())
        .unwrap();
    metadata.validate_data(&synthetic).unwrap();
}
