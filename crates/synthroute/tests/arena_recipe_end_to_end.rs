//! End-to-end tests of the Model Arena, Rebalance and Recipes on planted data.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Duration;

use synthroute::arena::{ArenaOptions, ArenaOutcome, run_arena};
use synthroute::recipe::{
    RECIPE_FORMAT, Recipe, RecipeGenerate, RecipeInput, RecipeModel, RecipeRebalance, tool_version,
};
use synthroute::{
    Column, ColumnMeta, CtganConfig, GaussianCopulaConfig, Job, Metadata, ModelConfig, ParConfig,
    SampleOptions, SynthError, Synthesizer, Table, TableMeta, TvaeConfig, Value,
};
use synthroute_core::SynthRng;

fn meta(columns: &[(&str, ColumnMeta)]) -> TableMeta {
    TableMeta {
        columns: columns
            .iter()
            .map(|(name, meta)| (name.to_string(), meta.clone()))
            .collect(),
        ..TableMeta::default()
    }
}

/// Each category owns one of three peaks, which a straight line can't capture.
fn many_peaks(rows: usize) -> (Table, Metadata) {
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
    (
        Table::new(vec![
            Column::string("room", rooms),
            Column::num("rate", rates),
        ])
        .unwrap(),
        Metadata::single(
            "rooms",
            meta(&[
                ("room", ColumnMeta::categorical()),
                ("rate", ColumnMeta::numerical()),
            ]),
        ),
    )
}

/// Two correlated bell curves: exactly what a Gaussian copula describes.
fn bell_curves(rows: usize) -> (Table, Metadata) {
    let mut rng = SynthRng::new(72);
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for _ in 0..rows {
        let (x, noise) = (rng.normal(), rng.normal());
        a.push(Some(x));
        b.push(Some(0.8 * x + 0.6 * noise));
    }
    (
        Table::new(vec![Column::num("a", a), Column::num("b", b)]).unwrap(),
        Metadata::single(
            "bells",
            meta(&[
                ("a", ColumnMeta::numerical()),
                ("b", ColumnMeta::numerical()),
            ]),
        ),
    )
}

fn contenders() -> Vec<ModelConfig> {
    vec![
        ModelConfig::GaussianCopula(GaussianCopulaConfig::default()),
        ModelConfig::Tvae(TvaeConfig {
            epochs: 100,
            ..TvaeConfig::default()
        }),
        ModelConfig::Ctgan(CtganConfig {
            epochs: 100,
            ..CtganConfig::default()
        }),
    ]
}

#[test]
fn milestone_gate_the_arena_picks_a_neural_model_where_the_copula_can_t_work() {
    let (table, metadata) = many_peaks(3000);
    let report = run_arena(
        &table,
        &metadata,
        &ArenaOptions {
            models: contenders(),
            ..ArenaOptions::default()
        },
        &Job::silent(),
    )
    .unwrap();
    let winner = report.recommended().unwrap();
    assert_ne!(winner.name, "Gaussian copula", "{report:#?}");
    assert!(
        report.explanation.contains(&winner.name),
        "{}",
        report.explanation
    );
    assert_eq!(report.entries.len(), 3);
}

#[test]
fn milestone_gate_the_arena_picks_the_copula_where_it_is_enough_and_far_faster() {
    let (table, metadata) = bell_curves(3000);
    let report = run_arena(
        &table,
        &metadata,
        &ArenaOptions {
            models: contenders(),
            ..ArenaOptions::default()
        },
        &Job::silent(),
    )
    .unwrap();
    assert_eq!(
        report.recommended().unwrap().name,
        "Gaussian copula",
        "{report:#?}"
    );
}

#[test]
fn the_time_budget_stops_slow_models_and_says_so() {
    let (table, metadata) = bell_curves(3000);
    let report = run_arena(
        &table,
        &metadata,
        &ArenaOptions {
            models: vec![
                ModelConfig::GaussianCopula(GaussianCopulaConfig::default()),
                ModelConfig::Ctgan(CtganConfig {
                    epochs: 100_000,
                    ..CtganConfig::default()
                }),
                ModelConfig::Tvae(TvaeConfig::default()),
            ],
            time_budget: Some(Duration::from_millis(500)),
            ..ArenaOptions::default()
        },
        &Job::silent(),
    )
    .unwrap();
    assert_eq!(report.recommended().unwrap().name, "Gaussian copula");
    let reason = |name: &str| {
        let entry = report.entries.iter().find(|e| e.name == name).unwrap();
        match &entry.outcome {
            ArenaOutcome::Skipped(reason) => reason.clone(),
            other => panic!("{name} should be skipped, not {other:?}"),
        }
    };
    assert!(reason("CTGAN").contains("while this model was training"));
    assert!(reason("TVAE").contains("before this model started"));
}

#[test]
fn the_arena_honors_cancellation_and_refuses_bad_settings() {
    let (table, metadata) = bell_curves(1000);
    let job = Job::silent();
    job.cancel();
    assert!(matches!(
        run_arena(&table, &metadata, &ArenaOptions::default(), &job),
        Err(SynthError::Cancelled)
    ));
    let none = ArenaOptions {
        models: Vec::new(),
        ..ArenaOptions::default()
    };
    assert!(run_arena(&table, &metadata, &none, &Job::silent()).is_err());
    let everything = ArenaOptions {
        holdout_share: 1.0,
        ..ArenaOptions::default()
    };
    assert!(run_arena(&table, &metadata, &everything, &Job::silent()).is_err());
}

#[test]
fn a_failing_model_is_reported_and_the_others_still_run() {
    let (table, metadata) = bell_curves(500);
    let report = run_arena(
        &table,
        &metadata,
        &ArenaOptions {
            models: vec![
                ModelConfig::Ctgan(CtganConfig {
                    batch_size: 501,
                    ..CtganConfig::default()
                }),
                ModelConfig::GaussianCopula(GaussianCopulaConfig::default()),
            ],
            ..ArenaOptions::default()
        },
        &Job::silent(),
    )
    .unwrap();
    assert_eq!(report.recommended().unwrap().name, "Gaussian copula");
    assert!(matches!(report.entries[1].outcome, ArenaOutcome::Failed(_)));
}

/// Three segments, with one much rarer, each with its own level.
fn segmented(rows: usize) -> (Table, Metadata) {
    let mut rng = SynthRng::new(73);
    let (mut segments, mut amounts) = (Vec::new(), Vec::new());
    for _ in 0..rows {
        let pick = rng.uniform();
        let (segment, center) = if pick < 0.05 {
            ("gold", 100.0)
        } else if pick < 0.5 {
            ("silver", 30.0)
        } else {
            ("bronze", 10.0)
        };
        segments.push(Some(segment.to_string()));
        amounts.push(Some(center + rng.normal()));
    }
    (
        Table::new(vec![
            Column::string("segment", segments),
            Column::num("amount", amounts),
        ])
        .unwrap(),
        Metadata::single(
            "customers",
            meta(&[
                ("segment", ColumnMeta::categorical()),
                ("amount", ColumnMeta::numerical()),
            ]),
        ),
    )
}

fn targets(shares: &[(&str, f64)]) -> BTreeMap<String, f64> {
    shares.iter().map(|(n, s)| (n.to_string(), *s)).collect()
}

#[test]
fn rebalancing_hits_the_shares_and_keeps_each_category_s_pattern() {
    let (table, metadata) = segmented(3000);
    let shares = targets(&[("gold", 0.5), ("silver", 0.25), ("bronze", 0.25)]);
    let rebalanced = |config: ModelConfig| {
        let mut model = Synthesizer::new(&metadata, config).unwrap();
        model.fit(&table, &Job::silent()).unwrap();
        let rows = model
            .sample_rebalanced(
                2000,
                "segment",
                &shares,
                &SampleOptions::default(),
                &Job::silent(),
            )
            .unwrap();
        assert_eq!(rows.nrows(), 2000);
        let labels = rows.column("segment").unwrap().data.as_labels();
        let amounts = rows.column("amount").unwrap().data.as_numbers().unwrap();
        let group = |name: &str| -> Vec<f64> {
            labels
                .iter()
                .zip(&amounts)
                .filter(|(l, _)| l.as_deref() == Some(name))
                .filter_map(|(_, a)| *a)
                .collect()
        };
        // Exact counts, for any model.
        assert_eq!(group("gold").len(), 1000);
        assert_eq!(group("silver").len(), 500);
        assert_eq!(group("bronze").len(), 500);
        // Mixed, not in blocks.
        let first_hundred = labels[..100]
            .iter()
            .filter(|l| l.as_deref() == Some("gold"))
            .count();
        assert!((30..=70).contains(&first_hundred), "{first_hundred}");
        let mean = |values: Vec<f64>| values.iter().sum::<f64>() / values.len() as f64;
        (
            mean(group("gold")),
            mean(group("silver")),
            mean(group("bronze")),
        )
    };
    // A copula with one curve per column can't place three separate peaks exactly, but it
    // must still keep the categories in order.
    let (gold, silver, bronze) =
        rebalanced(ModelConfig::GaussianCopula(GaussianCopulaConfig::default()));
    assert!(gold > silver && silver > bronze, "{gold} {silver} {bronze}");
    // A model that can represent those peaks keeps a rare category's own level.
    let (gold, silver, bronze) = rebalanced(ModelConfig::Tvae(TvaeConfig {
        epochs: 150,
        ..TvaeConfig::default()
    }));
    assert!((gold - 100.0).abs() < 10.0, "gold {gold}");
    assert!((silver - 30.0).abs() < 10.0, "silver {silver}");
    assert!((bronze - 10.0).abs() < 10.0, "bronze {bronze}");
}

#[test]
fn rebalancing_refuses_a_category_that_does_not_exist() {
    let (table, metadata) = segmented(500);
    let mut model = Synthesizer::new(
        &metadata,
        ModelConfig::GaussianCopula(GaussianCopulaConfig::default()),
    )
    .unwrap();
    model.fit(&table, &Job::silent()).unwrap();
    let bad = targets(&[("platinum", 1.0)]);
    assert!(
        model
            .sample_rebalanced(
                10,
                "segment",
                &bad,
                &SampleOptions::default(),
                &Job::silent()
            )
            .is_err()
    );
}

/// A temporary folder holding a CSV, and the input entry that describes it.
struct Workspace {
    folder: PathBuf,
}

impl Workspace {
    fn new(name: &str) -> Self {
        let folder =
            std::env::temp_dir().join(format!("synthroute-recipe-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir_all(&folder).unwrap();
        Self { folder }
    }

    fn input(&self, name: &str, table: &Table, meta: &TableMeta) -> RecipeInput {
        let path = self.folder.join(format!("{name}.csv"));
        table.write_csv(&path, Some(meta)).unwrap();
        let fingerprint = Table::read_csv(&path)
            .unwrap()
            .conform(meta)
            .unwrap()
            .fingerprint();
        RecipeInput {
            table: name.to_string(),
            path: PathBuf::from(format!("{name}.csv")),
            fingerprint,
        }
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.folder);
    }
}

fn single_recipe(workspace: &Workspace, config: ModelConfig) -> Recipe {
    let (table, metadata) = segmented(600);
    let (name, meta) = metadata.only_table().unwrap();
    Recipe {
        format: RECIPE_FORMAT,
        tool_version: tool_version(),
        inputs: vec![workspace.input(name, &table, meta)],
        metadata: metadata.clone(),
        rules: BTreeMap::new(),
        model: RecipeModel::Single {
            config,
            holdout_share: 0.2,
        },
        training_seed: 4,
        generate: RecipeGenerate::Rows {
            rows: 200,
            conditions: BTreeMap::new(),
            rebalance: None,
            batch_size: None,
            max_tries: 100,
        },
        generate_seed: 5,
        output_hash: None,
    }
}

#[test]
fn milestone_gate_a_recipe_repeats_to_an_identical_hash_for_every_kind_of_model() {
    let workspace = Workspace::new("repeat");
    for config in [
        ModelConfig::GaussianCopula(GaussianCopulaConfig::default()),
        ModelConfig::Tvae(TvaeConfig {
            epochs: 5,
            ..TvaeConfig::default()
        }),
        ModelConfig::Ctgan(CtganConfig {
            epochs: 3,
            ..CtganConfig::default()
        }),
    ] {
        let name = config.name();
        let mut recipe = single_recipe(&workspace, config);
        let first = recipe.run(&workspace.folder, &Job::silent()).unwrap();
        assert_eq!(first.matches, None);
        recipe.output_hash = Some(first.output_hash.clone());
        // Through a file, as a real rerun would be.
        let path = workspace.folder.join("recipe.json");
        recipe.save(&path).unwrap();
        let loaded = Recipe::load(&path).unwrap();
        let second = loaded.run(&workspace.folder, &Job::silent()).unwrap();
        assert_eq!(second.output_hash, first.output_hash, "{name}");
        assert_eq!(second.matches, Some(true), "{name}");
    }
}

#[test]
fn a_recipe_repeats_linked_tables_and_sequences() {
    let workspace = Workspace::new("kinds");

    let (data, metadata) = synthroute::demo::station_rentals(40, 3);
    let inputs = data
        .iter()
        .map(|(name, table)| workspace.input(name, table, metadata.table(name).unwrap()))
        .collect();
    let mut linked = Recipe {
        format: RECIPE_FORMAT,
        tool_version: tool_version(),
        inputs,
        metadata,
        rules: BTreeMap::new(),
        model: RecipeModel::Multi {
            config: synthroute::HmaConfig::default(),
        },
        training_seed: 1,
        generate: RecipeGenerate::Scale { scale: 0.5 },
        generate_seed: 2,
        output_hash: None,
    };
    let first = linked.run(&workspace.folder, &Job::silent()).unwrap();
    linked.output_hash = Some(first.output_hash);
    assert_eq!(
        linked
            .run(&workspace.folder, &Job::silent())
            .unwrap()
            .matches,
        Some(true)
    );

    let (table, metadata) = synthroute::demo::machine_readings(30, 3);
    let (name, meta) = metadata.only_table().unwrap();
    let mut sequences = Recipe {
        format: RECIPE_FORMAT,
        tool_version: tool_version(),
        inputs: vec![workspace.input(name, &table, meta)],
        metadata: metadata.clone(),
        rules: BTreeMap::new(),
        model: RecipeModel::Sequential {
            config: ParConfig {
                epochs: 3,
                context_columns: vec!["site".to_string()],
                ..ParConfig::default()
            },
        },
        training_seed: 1,
        generate: RecipeGenerate::Sequences {
            count: Some(5),
            length: Some(3),
            context: [("site".to_string(), "bakery".to_string())]
                .into_iter()
                .collect(),
        },
        generate_seed: 2,
        output_hash: None,
    };
    let first = sequences.run(&workspace.folder, &Job::silent()).unwrap();
    assert_eq!(first.data["machine_readings"].nrows(), 15);
    sequences.output_hash = Some(first.output_hash);
    assert_eq!(
        sequences
            .run(&workspace.folder, &Job::silent())
            .unwrap()
            .matches,
        Some(true)
    );
}

#[test]
fn a_recipe_with_conditions_and_rebalancing_repeats() {
    let workspace = Workspace::new("options");
    let mut recipe = single_recipe(
        &workspace,
        ModelConfig::GaussianCopula(GaussianCopulaConfig::default()),
    );
    recipe.generate = RecipeGenerate::Rows {
        rows: 100,
        conditions: BTreeMap::new(),
        rebalance: Some(RecipeRebalance {
            column: "segment".to_string(),
            targets: targets(&[("gold", 0.5), ("bronze", 0.5)]),
        }),
        batch_size: None,
        max_tries: 100,
    };
    let first = recipe.run(&workspace.folder, &Job::silent()).unwrap();
    let labels = first.data["customers"]
        .column("segment")
        .unwrap()
        .data
        .as_labels();
    assert_eq!(
        labels
            .iter()
            .filter(|l| l.as_deref() == Some("gold"))
            .count(),
        50
    );
    recipe.output_hash = Some(first.output_hash.clone());
    assert_eq!(
        recipe
            .run(&workspace.folder, &Job::silent())
            .unwrap()
            .matches,
        Some(true)
    );

    recipe.generate = RecipeGenerate::Rows {
        rows: 20,
        conditions: [("segment".to_string(), Value::Str("silver".to_string()))]
            .into_iter()
            .collect(),
        rebalance: None,
        batch_size: None,
        max_tries: 100,
    };
    let fixed = recipe.run(&workspace.folder, &Job::silent()).unwrap();
    let labels = fixed.data["customers"]
        .column("segment")
        .unwrap()
        .data
        .as_labels();
    assert!(labels.iter().all(|l| l.as_deref() == Some("silver")));
}

#[test]
fn changed_data_stops_the_run_and_a_different_seed_is_noticed() {
    let workspace = Workspace::new("changed");
    let mut recipe = single_recipe(
        &workspace,
        ModelConfig::GaussianCopula(GaussianCopulaConfig::default()),
    );
    let first = recipe.run(&workspace.folder, &Job::silent()).unwrap();
    recipe.output_hash = Some(first.output_hash);

    // Another seed gives other rows, and the run says they differ.
    let mut other = recipe.clone();
    other.generate_seed += 1;
    assert_eq!(
        other
            .run(&workspace.folder, &Job::silent())
            .unwrap()
            .matches,
        Some(false)
    );

    // One changed cell in the input is an error, not a quietly different result.
    let (table, metadata) = segmented(600);
    let (name, meta) = metadata.only_table().unwrap();
    let mut changed = table.column("amount").unwrap().data.as_numbers().unwrap();
    changed[0] = Some(1234.5);
    let mut table = table.clone();
    table.set_column(Column::num("amount", changed)).unwrap();
    table
        .write_csv(workspace.folder.join(format!("{name}.csv")), Some(meta))
        .unwrap();
    let message = recipe
        .run(&workspace.folder, &Job::silent())
        .unwrap_err()
        .to_string();
    assert!(message.contains("has changed"), "{message}");
}
