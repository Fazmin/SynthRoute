//! Drives the app the way a person does, through its accessibility tree, and takes
//! snapshots in both themes. Run with `UPDATE_SNAPSHOTS=1` to accept new images.

use std::path::{Path, PathBuf};
use std::time::Duration;

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use synthroute_app::{Screen, SynthRouteApp, ThemeChoice};
use synthroute_store::Store;

const WINDOW: egui::Vec2 = egui::vec2(1280.0, 860.0);

/// A folder for one test's files, at a fixed path so that snapshots stay comparable.
fn clean_folder(name: &str) -> PathBuf {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("app-flows")
        .join(name);
    let _ = std::fs::remove_dir_all(&folder);
    std::fs::create_dir_all(&folder).unwrap();
    folder
}

fn new_app(folder: &Path) -> SynthRouteApp {
    SynthRouteApp::new(
        Store::open(folder.join("app.sqlite")).unwrap(),
        folder.to_path_buf(),
    )
    .unwrap()
}

fn harness_for(app: SynthRouteApp) -> Harness<'static, SynthRouteApp> {
    Harness::builder()
        .with_size(WINDOW)
        .build_ui_state(|ui, app: &mut SynthRouteApp| app.show(ui), app)
}

/// Lets the interface settle: a few frames, enough for layout and clicks to land.
fn settle(harness: &mut Harness<'static, SynthRouteApp>) {
    for _ in 0..4 {
        harness.step();
    }
}

/// Runs frames until background work is over.
fn wait_for_work(harness: &mut Harness<'static, SynthRouteApp>) {
    for _ in 0..12_000 {
        harness.step();
        if !harness.state().is_busy() {
            settle(harness);
            return;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    panic!("background work didn't finish");
}

fn click(harness: &mut Harness<'static, SynthRouteApp>, label: &str) {
    harness.get_by_label(label).click();
    settle(harness);
}

fn click_station(harness: &mut Harness<'static, SynthRouteApp>, name: &str) {
    harness.get_by_label_contains(&format!("{name}: ")).click();
    settle(harness);
}

fn notice_is_clear(harness: &Harness<'static, SynthRouteApp>) {
    assert_eq!(harness.state().notice, None, "unexpected notice");
}

/// Snapshots the current screen in both themes.
fn snapshot_both_themes(harness: &mut Harness<'static, SynthRouteApp>, name: &str) {
    let original = harness.state().settings.theme;
    for (choice, suffix) in [(ThemeChoice::Light, "light"), (ThemeChoice::Dark, "dark")] {
        harness.state_mut().set_theme(choice);
        settle(harness);
        harness.snapshot(format!("{name}_{suffix}"));
    }
    harness.state_mut().set_theme(original);
    settle(harness);
}

#[test]
fn milestone_gate_the_whole_route_works_in_both_themes() {
    let folder = clean_folder("route");
    let mut harness = harness_for(new_app(&folder));
    settle(&mut harness);
    snapshot_both_themes(&mut harness, "home_empty");

    click(&mut harness, "Try it with sample data");
    wait_for_work(&mut harness);
    notice_is_clear(&harness);
    assert_eq!(harness.state().screen, Screen::Data);
    snapshot_both_themes(&mut harness, "data");
    harness.get_by_label_contains("Looks like email");

    // PII Radar flagged the email column, so accept its suggestion.
    click(&mut harness, "Replace with fake values");
    assert!(
        harness
            .state()
            .project
            .as_ref()
            .unwrap()
            .metadata
            .table("bike_rentals")
            .unwrap()
            .columns["rider_email"]
            .is_sensitive(),
        "the email column should now be fake"
    );

    click(&mut harness, "Next: review the schema");
    assert_eq!(harness.state().screen, Screen::Schema);
    harness.get_by_label("The schema is valid, and the data matches it.");
    snapshot_both_themes(&mut harness, "schema");

    click(&mut harness, "Next: add rules");
    assert_eq!(harness.state().screen, Screen::Rules);
    click(&mut harness, "Find rules");
    wait_for_work(&mut harness);
    notice_is_clear(&harness);
    let found = harness.state().project.as_ref().unwrap().suggestions.len();
    assert!(
        found >= 1,
        "Rule Finder should find the planted date ordering"
    );
    snapshot_both_themes(&mut harness, "rules_found");
    click(&mut harness, "Add ticked rules");
    assert_eq!(
        harness.state().project.as_ref().unwrap().rule_count(),
        found
    );

    click(&mut harness, "Next: train a model");
    assert_eq!(harness.state().screen, Screen::Train);
    snapshot_both_themes(&mut harness, "train_before");
    click(&mut harness, "Train model");
    wait_for_work(&mut harness);
    notice_is_clear(&harness);
    assert!(harness.state().project.as_ref().unwrap().model.is_some());

    click(&mut harness, "Next: generate rows");
    assert_eq!(harness.state().screen, Screen::Generate);
    click(&mut harness, "Generate rows");
    wait_for_work(&mut harness);
    // Generating starts scoring, so a second piece of work may follow the first.
    wait_for_work(&mut harness);
    notice_is_clear(&harness);
    assert_eq!(
        harness.state().project.as_ref().unwrap().synthetic_rows(),
        4000,
        "should match the rows trained on"
    );
    snapshot_both_themes(&mut harness, "generate_done");

    click(&mut harness, "See the scores");
    assert_eq!(harness.state().screen, Screen::Evaluate);
    let scores = harness
        .state()
        .project
        .as_ref()
        .unwrap()
        .scores
        .clone()
        .unwrap();
    assert!(scores.quality.overall > 0.7, "{}", scores.quality.overall);
    assert!(
        (scores.diagnostic.overall - 1.0).abs() < 1e-9,
        "{:?}",
        scores.diagnostic
    );
    harness.get_by_label_contains("percent,");
    snapshot_both_themes(&mut harness, "evaluate");

    click_station(&mut harness, "Data");
    assert_eq!(harness.state().screen, Screen::Data);
}

#[test]
fn quick_start_runs_the_route_and_lands_on_the_scores() {
    let folder = clean_folder("quick");
    let mut harness = harness_for(new_app(&folder));
    settle(&mut harness);
    click(&mut harness, "Try it with sample data");
    wait_for_work(&mut harness);
    click(&mut harness, "Quick start");
    wait_for_work(&mut harness);
    notice_is_clear(&harness);
    let app = harness.state();
    assert_eq!(app.screen, Screen::Evaluate);
    let project = app.project.as_ref().unwrap();
    assert!(project.scores.is_some());
    // Quick start accepted PII Radar's finding, so no real email can reach the output.
    let synthetic = project.synthetic.as_ref().unwrap();
    let emails = synthetic["bike_rentals"]
        .column("rider_email")
        .unwrap()
        .data
        .as_labels();
    assert!(
        emails
            .iter()
            .flatten()
            .all(|email| !email.ends_with("@bikes.example"))
    );
}

#[test]
fn milestone_gate_linked_tables_work_from_start_to_finish() {
    let folder = clean_folder("linked");
    let mut harness = harness_for(new_app(&folder));
    settle(&mut harness);
    click(&mut harness, "Try linked tables");
    wait_for_work(&mut harness);
    notice_is_clear(&harness);
    let project = harness.state().project.as_ref().unwrap();
    assert_eq!(project.tables.len(), 2);
    assert_eq!(
        project.metadata.relationships.len(),
        1,
        "the link should be detected"
    );
    snapshot_both_themes(&mut harness, "linked_data");

    click_station(&mut harness, "Schema");
    harness.get_by_label_contains("Each stations row can have many rentals rows");
    snapshot_both_themes(&mut harness, "linked_schema");

    click_station(&mut harness, "Train");
    harness.get_by_label("Linked tables (HMA)");
    snapshot_both_themes(&mut harness, "linked_train");
    click(&mut harness, "Train model");
    wait_for_work(&mut harness);
    notice_is_clear(&harness);

    click(&mut harness, "Next: generate rows");
    harness.get_by_label("Scale");
    harness.state_mut().project.as_mut().unwrap().generate.scale = 0.5;
    settle(&mut harness);
    click(&mut harness, "Generate rows");
    wait_for_work(&mut harness);
    wait_for_work(&mut harness);
    notice_is_clear(&harness);
    let project = harness.state().project.as_ref().unwrap();
    let data = project.synthetic.as_ref().unwrap();
    assert_eq!(data["stations"].nrows(), 150);
    project.metadata.validate_data(data).unwrap();
    snapshot_both_themes(&mut harness, "linked_generate");

    click(&mut harness, "See the scores");
    let scores = harness
        .state()
        .project
        .as_ref()
        .unwrap()
        .scores
        .clone()
        .unwrap();
    assert!(
        scores
            .quality
            .properties
            .iter()
            .any(|p| p.name == "Cardinality")
    );
    let validity = scores
        .diagnostic
        .relationship_validity
        .iter()
        .find(|score| score.metric == "ReferentialIntegrity")
        .unwrap();
    assert_eq!(validity.score, 1.0);
    harness.get_by_label("Look at a table");
    snapshot_both_themes(&mut harness, "linked_evaluate");
}

#[test]
fn a_linked_project_reopens_with_its_model_and_rows() {
    let folder = clean_folder("linked-reopen");
    let project_id = {
        let mut harness = harness_for(new_app(&folder));
        settle(&mut harness);
        click(&mut harness, "Try linked tables");
        wait_for_work(&mut harness);
        click(&mut harness, "Quick start");
        wait_for_work(&mut harness);
        notice_is_clear(&harness);
        harness.state().project.as_ref().unwrap().id
    };
    let mut harness = harness_for(new_app(&folder));
    settle(&mut harness);
    harness.state_mut().open_project(project_id).unwrap();
    settle(&mut harness);
    let project = harness.state().project.as_ref().unwrap();
    assert!(project.model.is_some());
    assert!(!project.model_is_stale, "the data hasn't changed");
    assert_eq!(project.synthetic.as_ref().unwrap().len(), 2);
}

#[test]
fn milestone_gate_a_neural_model_trains_from_the_app() {
    let folder = clean_folder("tvae");
    let mut harness = harness_for(new_app(&folder));
    settle(&mut harness);
    click(&mut harness, "Try it with sample data");
    wait_for_work(&mut harness);
    notice_is_clear(&harness);

    click_station(&mut harness, "Train");
    click(&mut harness, "TVAE");
    harness
        .state_mut()
        .project
        .as_mut()
        .unwrap()
        .train
        .tvae
        .epochs = 3;
    settle(&mut harness);
    harness.get_by_label_contains("Network settings");

    click(&mut harness, "Train model");
    wait_for_work(&mut harness);
    notice_is_clear(&harness);
    settle(&mut harness);
    let project = harness.state().project.as_ref().unwrap();
    assert_eq!(project.model.as_ref().unwrap().handle.name(), "TVAE");
    harness.get_by_label_contains("Training loss, ending at");
    snapshot_both_themes(&mut harness, "tvae_train");

    click(&mut harness, "Next: generate rows");
    settle(&mut harness);
    click(&mut harness, "Generate rows");
    wait_for_work(&mut harness);
    notice_is_clear(&harness);
    assert!(harness.state().project.as_ref().unwrap().scores.is_some());
    assert_eq!(harness.state().screen, Screen::Generate);

    // The model survives closing and reopening the project.
    let id = harness.state().project.as_ref().unwrap().id;
    harness.state_mut().save_project();
    let mut reopened = harness_for(new_app(&folder));
    settle(&mut reopened);
    reopened.state_mut().open_project(id).unwrap();
    wait_for_work(&mut reopened);
    notice_is_clear(&reopened);
    assert_eq!(
        reopened
            .state()
            .project
            .as_ref()
            .unwrap()
            .model
            .as_ref()
            .unwrap()
            .handle
            .name(),
        "TVAE"
    );
}

#[test]
fn the_loss_chart_appears_during_training_and_cancelling_leaves_no_model() {
    let folder = clean_folder("tvae-live");
    let mut harness = harness_for(new_app(&folder));
    settle(&mut harness);
    click(&mut harness, "Try it with sample data");
    wait_for_work(&mut harness);
    click_station(&mut harness, "Train");
    click(&mut harness, "TVAE");
    harness
        .state_mut()
        .project
        .as_mut()
        .unwrap()
        .train
        .tvae
        .epochs = 100_000;
    settle(&mut harness);
    click(&mut harness, "Train model");

    let reported = |harness: &Harness<'static, SynthRouteApp>| {
        harness
            .state()
            .job
            .as_ref()
            .and_then(|job| job.metrics.get("loss"))
            .map_or(0, Vec::len)
    };
    let started = std::time::Instant::now();
    while reported(&harness) < 3 {
        harness.step();
        assert!(
            started.elapsed() < std::time::Duration::from_secs(120),
            "no loss was reported"
        );
    }
    harness.step();
    harness.get_by_label("Training");
    harness.get_by_label_contains("Training now");

    click(&mut harness, "Cancel");
    wait_for_work(&mut harness);
    settle(&mut harness);
    assert!(harness.state().project.as_ref().unwrap().model.is_none());
    assert!(harness.query_by_label("Training").is_none());
}

#[test]
fn milestone_gate_gan_models_train_from_the_app() {
    for (label, name) in [
        ("CTGAN", "CTGAN"),
        ("CopulaGAN (experimental)", "CopulaGAN"),
    ] {
        let folder = clean_folder(&format!("gan-{name}"));
        let mut harness = harness_for(new_app(&folder));
        settle(&mut harness);
        click(&mut harness, "Try it with sample data");
        wait_for_work(&mut harness);
        notice_is_clear(&harness);

        click_station(&mut harness, "Train");
        click(&mut harness, label);
        harness
            .state_mut()
            .project
            .as_mut()
            .unwrap()
            .train
            .ctgan
            .epochs = 2;
        settle(&mut harness);
        click(&mut harness, "Train model");
        wait_for_work(&mut harness);
        notice_is_clear(&harness);
        settle(&mut harness);
        let project = harness.state().project.as_ref().unwrap();
        assert_eq!(project.model.as_ref().unwrap().handle.name(), name);
        harness.get_by_label_contains("These two networks compete");
        if name == "CTGAN" {
            snapshot_both_themes(&mut harness, "ctgan_train");
        }

        click(&mut harness, "Next: generate rows");
        settle(&mut harness);
        click(&mut harness, "Generate rows");
        wait_for_work(&mut harness);
        notice_is_clear(&harness);
        assert!(harness.state().project.as_ref().unwrap().scores.is_some());
    }
}

#[test]
fn milestone_gate_sequences_work_from_start_to_finish() {
    let folder = clean_folder("sequences");
    let mut harness = harness_for(new_app(&folder));
    settle(&mut harness);
    click(&mut harness, "Try sequences");
    wait_for_work(&mut harness);
    notice_is_clear(&harness);
    settle(&mut harness);

    click_station(&mut harness, "Train");
    harness.get_by_label("PAR");
    // Other models would treat these rows as unrelated, so they aren't offered.
    assert!(harness.query_by_label("CTGAN").is_none());
    harness
        .state_mut()
        .project
        .as_mut()
        .unwrap()
        .train
        .par
        .epochs = 3;
    settle(&mut harness);
    harness.get_by_label_contains("Details that stay the same");
    click(&mut harness, "Train model");
    wait_for_work(&mut harness);
    notice_is_clear(&harness);
    settle(&mut harness);
    assert_eq!(
        harness
            .state()
            .project
            .as_ref()
            .unwrap()
            .model
            .as_ref()
            .unwrap()
            .handle
            .name(),
        "PAR"
    );
    snapshot_both_themes(&mut harness, "par_train");

    click(&mut harness, "Next: generate rows");
    settle(&mut harness);
    harness.get_by_label_contains("Fix a sequence's details");
    {
        let project = harness.state_mut().project.as_mut().unwrap();
        project.generate.sequences = 25;
        project.generate.sequence_length = 4;
        project
            .generate
            .conditions
            .push(synthroute_app::state::ConditionRow {
                column: "site".to_string(),
                value: "bakery".to_string(),
            });
    }
    settle(&mut harness);
    click(&mut harness, "Generate rows");
    wait_for_work(&mut harness);
    notice_is_clear(&harness);
    let project = harness.state().project.as_ref().unwrap();
    let rows = project.synthetic.as_ref().unwrap().values().next().unwrap();
    assert_eq!(rows.nrows(), 100, "25 sequences of 4 rows");
    let sites = rows.column("site").unwrap().data.as_labels();
    assert!(sites.iter().all(|site| site.as_deref() == Some("bakery")));
    assert!(project.scores.as_ref().unwrap().sequential.is_some());

    click(&mut harness, "See the scores");
    settle(&mut harness);
    harness.get_by_label("Sequences");
    harness.get_by_label_contains("Lengths:");
    snapshot_both_themes(&mut harness, "par_evaluate");

    // The model survives closing and reopening the project.
    let id = harness.state().project.as_ref().unwrap().id;
    harness.state_mut().save_project();
    let mut reopened = harness_for(new_app(&folder));
    settle(&mut reopened);
    reopened.state_mut().open_project(id).unwrap();
    wait_for_work(&mut reopened);
    notice_is_clear(&reopened);
    let project = reopened.state().project.as_ref().unwrap();
    assert_eq!(project.model.as_ref().unwrap().handle.name(), "PAR");
    assert_eq!(project.train.model, synthroute_app::ModelChoice::Par);
}

#[test]
fn milestone_gate_the_arena_compares_models_and_its_pick_can_be_used() {
    let folder = clean_folder("arena");
    let mut harness = harness_for(new_app(&folder));
    settle(&mut harness);
    click(&mut harness, "Try it with sample data");
    wait_for_work(&mut harness);
    notice_is_clear(&harness);
    click(&mut harness, "Arena");
    settle(&mut harness);
    harness.state_mut().project.as_mut().unwrap().arena.epochs = 2;
    settle(&mut harness);
    snapshot_both_themes(&mut harness, "arena_before");

    click(&mut harness, "Compare models");
    wait_for_work(&mut harness);
    notice_is_clear(&harness);
    settle(&mut harness);
    let report = harness
        .state()
        .project
        .as_ref()
        .unwrap()
        .arena_report
        .clone()
        .unwrap();
    assert_eq!(report.entries.len(), 3);
    harness.get_by_label_contains("ranks first");
    let winner = report.recommended().unwrap().name.clone();

    // Measured times change on every run, so the image holds fixed ones.
    {
        let shown = harness
            .state_mut()
            .project
            .as_mut()
            .unwrap()
            .arena_report
            .as_mut()
            .unwrap();
        for entry in &mut shown.entries {
            if let synthroute::arena::ArenaOutcome::Scored(scores) = &mut entry.outcome {
                scores.fit_seconds = 1.0;
                scores.sample_seconds = 0.5;
                scores.overall = 0.9;
            }
        }
        shown.explanation = format!("{winner} ranks first, in 1.5 seconds.");
    }
    settle(&mut harness);
    snapshot_both_themes(&mut harness, "arena_results");

    click(&mut harness, &format!("Use {winner}"));
    settle(&mut harness);
    assert_eq!(harness.state().screen, Screen::Train);
    let project = harness.state().project.as_ref().unwrap();
    assert_eq!(project.train.model.arena_name(), winner);
}

#[test]
fn the_arena_says_when_it_can_t_run_on_this_data() {
    let folder = clean_folder("arena-blocked");
    let mut harness = harness_for(new_app(&folder));
    settle(&mut harness);
    click(&mut harness, "Try linked tables");
    wait_for_work(&mut harness);
    click(&mut harness, "Arena");
    settle(&mut harness);
    harness.get_by_label_contains("single-table models");
    assert!(harness.state().arena_blocker().is_some());
}

#[test]
fn rebalancing_changes_the_generated_shares() {
    let folder = clean_folder("rebalance");
    let mut harness = harness_for(new_app(&folder));
    settle(&mut harness);
    click(&mut harness, "Try it with sample data");
    wait_for_work(&mut harness);
    click_station(&mut harness, "Train");
    click(&mut harness, "Train model");
    wait_for_work(&mut harness);
    notice_is_clear(&harness);
    click(&mut harness, "Next: generate rows");
    settle(&mut harness);
    harness.get_by_label("Change category shares");
    {
        let project = harness.state_mut().project.as_mut().unwrap();
        project.generate.rows = 400;
        project.generate.rebalance = Some(synthroute_app::state::RebalanceSettings {
            column: "plan".to_string(),
            shares: [("member".to_string(), 0.75), ("casual".to_string(), 0.25)]
                .into_iter()
                .collect(),
        });
    }
    settle(&mut harness);
    snapshot_both_themes(&mut harness, "rebalance");
    click(&mut harness, "Generate rows");
    wait_for_work(&mut harness);
    notice_is_clear(&harness);
    let project = harness.state().project.as_ref().unwrap();
    let rows = project.synthetic.as_ref().unwrap().values().next().unwrap();
    let labels = rows.column("plan").unwrap().data.as_labels();
    let members = labels
        .iter()
        .filter(|l| l.as_deref() == Some("member"))
        .count();
    assert_eq!(rows.nrows(), 400);
    assert_eq!(members, 300);
}

#[test]
fn milestone_gate_a_run_from_history_repeats_to_the_same_rows() {
    let folder = clean_folder("rerun");
    let mut harness = harness_for(new_app(&folder));
    settle(&mut harness);
    click(&mut harness, "Try it with sample data");
    wait_for_work(&mut harness);
    click_station(&mut harness, "Train");
    click(&mut harness, "Train model");
    wait_for_work(&mut harness);
    notice_is_clear(&harness);
    click(&mut harness, "Next: generate rows");
    settle(&mut harness);
    click(&mut harness, "Generate rows");
    wait_for_work(&mut harness);
    notice_is_clear(&harness);

    click(&mut harness, "History");
    settle(&mut harness);
    // Start times change on every run, so the image holds fixed ones.
    for run in &mut harness.state_mut().runs {
        run.started_at = 1_750_000_000;
    }
    settle(&mut harness);
    snapshot_both_themes(&mut harness, "history_recipes");
    let recipe = harness
        .state()
        .runs
        .iter()
        .find(|run| run.kind == "generate")
        .unwrap()
        .result_json
        .clone();
    let parsed = synthroute::recipe::Recipe::from_json(&recipe).unwrap();
    assert!(parsed.output_hash.is_some());
    harness.state_mut().rerun(&recipe);
    wait_for_work(&mut harness);
    settle(&mut harness);
    let notice = harness
        .state()
        .notice
        .clone()
        .expect("the result is reported");
    assert!(
        notice.text.contains("exactly the same rows"),
        "{}",
        notice.text
    );
    assert!(
        harness
            .state()
            .runs
            .iter()
            .any(|run| run.summary == "Ran again: the same rows")
    );
}

#[test]
fn milestone_gate_a_sqlite_database_loads_with_its_keys_and_exports_with_them() {
    let folder = clean_folder("sqlite");
    let source = folder.join("shop.sqlite");
    let (data, metadata) = synthroute::demo::station_rentals(60, 3);
    synthroute_store::sqlite_io::write_database(&source, &data, &metadata).unwrap();

    let mut harness = harness_for(new_app(&folder));
    settle(&mut harness);
    harness.state_mut().add_files(vec![source.clone()]);
    wait_for_work(&mut harness);
    notice_is_clear(&harness);
    settle(&mut harness);
    let project = harness.state().project.as_ref().unwrap();
    assert_eq!(project.tables.len(), 2);
    assert_eq!(project.metadata.relationships, metadata.relationships);
    assert_eq!(
        project.metadata.table("stations").unwrap().primary_key,
        metadata.table("stations").unwrap().primary_key
    );
    let id = project.id;

    click_station(&mut harness, "Train");
    click(&mut harness, "Train model");
    wait_for_work(&mut harness);
    notice_is_clear(&harness);
    click(&mut harness, "Next: generate rows");
    settle(&mut harness);
    click(&mut harness, "Generate rows");
    wait_for_work(&mut harness);
    notice_is_clear(&harness);

    let target = folder.join("synthetic.sqlite");
    harness.state().export_synthetic_database(&target).unwrap();
    let written = synthroute_store::sqlite_io::read_database(&target).unwrap();
    assert_eq!(written.metadata.relationships, metadata.relationships);
    let project = harness.state().project.as_ref().unwrap();
    for (name, table) in project.synthetic.as_ref().unwrap() {
        assert_eq!(written.data[name].nrows(), table.nrows());
    }

    // A run from a database repeats too, and a saved project finds its tables again.
    let recipe = harness
        .state()
        .runs
        .iter()
        .find(|run| run.kind == "generate")
        .unwrap()
        .result_json
        .clone();
    harness.state_mut().rerun(&recipe);
    wait_for_work(&mut harness);
    let notice = harness
        .state()
        .notice
        .clone()
        .expect("the result is reported");
    assert!(
        notice.text.contains("exactly the same rows"),
        "{}",
        notice.text
    );

    harness.state_mut().save_project();
    let mut reopened = harness_for(new_app(&folder));
    settle(&mut reopened);
    reopened.state_mut().open_project(id).unwrap();
    wait_for_work(&mut reopened);
    notice_is_clear(&reopened);
    let project = reopened.state().project.as_ref().unwrap();
    assert_eq!(project.tables.len(), 2);
    assert!(project.open_notes.is_empty(), "{:?}", project.open_notes);
    assert!(project.model.is_some());
}

#[test]
fn a_batch_the_pack_size_cannot_divide_blocks_training_and_says_why() {
    let folder = clean_folder("gan-bad");
    let mut harness = harness_for(new_app(&folder));
    settle(&mut harness);
    click(&mut harness, "Try it with sample data");
    wait_for_work(&mut harness);
    click_station(&mut harness, "Train");
    click(&mut harness, "CTGAN");
    harness
        .state_mut()
        .project
        .as_mut()
        .unwrap()
        .train
        .ctgan
        .batch_size = 505;
    settle(&mut harness);
    harness.get_by_label_contains("The batch size must be even and divisible");
    assert!(harness.state().training_blocker().is_some());
}

#[test]
fn a_mistyped_network_setting_blocks_training_and_says_why() {
    let folder = clean_folder("tvae-bad");
    let mut harness = harness_for(new_app(&folder));
    settle(&mut harness);
    click(&mut harness, "Try it with sample data");
    wait_for_work(&mut harness);
    click_station(&mut harness, "Train");
    click(&mut harness, "TVAE");
    harness
        .state_mut()
        .project
        .as_mut()
        .unwrap()
        .train
        .tvae
        .encoder_layers = "128, wide".to_string();
    settle(&mut harness);
    harness.get_by_label_contains("Encoder layers must be whole numbers");
    assert!(harness.state().training_blocker().is_some());
}

#[test]
fn history_records_each_step() {
    let folder = clean_folder("history");
    let mut harness = harness_for(new_app(&folder));
    settle(&mut harness);
    click(&mut harness, "Try it with sample data");
    wait_for_work(&mut harness);
    click(&mut harness, "Quick start");
    wait_for_work(&mut harness);
    click(&mut harness, "History");
    let runs = &harness.state().runs;
    assert_eq!(runs.len(), 2);
    assert!(
        runs.iter()
            .all(|run| run.status == synthroute_store::RunStatus::Succeeded)
    );
    harness.get_by_label_contains("Quick start: quality");
}

#[test]
fn a_project_reopens_with_its_schema_rules_model_and_rows() {
    let folder = clean_folder("reopen");
    let (project_id, schema_before) = {
        let mut harness = harness_for(new_app(&folder));
        settle(&mut harness);
        click(&mut harness, "Try it with sample data");
        wait_for_work(&mut harness);
        click(&mut harness, "Quick start");
        wait_for_work(&mut harness);
        let project = harness.state().project.as_ref().unwrap();
        (project.id, project.metadata.clone())
    };
    let mut harness = harness_for(new_app(&folder));
    settle(&mut harness);
    harness.state_mut().open_project(project_id).unwrap();
    settle(&mut harness);
    let app = harness.state();
    let project = app.project.as_ref().unwrap();
    assert_eq!(project.metadata, schema_before);
    assert!(project.model.is_some(), "the saved model should load");
    assert!(
        !project.model_is_stale,
        "the data hasn't changed, so the model is current"
    );
    assert!(project.synthetic.is_some(), "the saved rows should load");
    assert_eq!(app.notice, None);
    // The reopened model still works.
    click_station(&mut harness, "Generate");
    click(&mut harness, "Generate rows");
    wait_for_work(&mut harness);
    wait_for_work(&mut harness);
    notice_is_clear(&harness);
}

#[test]
fn moved_and_changed_files_are_reported_when_a_project_reopens() {
    let folder = clean_folder("moved");
    let csv = folder.join("rows.csv");
    std::fs::write(&csv, "a,b\n1,2\n3,4\n5,6\n").unwrap();
    let project_id = {
        let mut harness = harness_for(new_app(&folder));
        settle(&mut harness);
        harness.state_mut().add_files(vec![csv.clone()]);
        wait_for_work(&mut harness);
        harness.state().project.as_ref().unwrap().id
    };

    // The file changes between sessions.
    std::fs::write(&csv, "a,b\n9,9\n").unwrap();
    {
        let mut harness = harness_for(new_app(&folder));
        settle(&mut harness);
        harness.state_mut().open_project(project_id).unwrap();
        settle(&mut harness);
        let notice = harness.state().notice.clone().unwrap();
        assert!(
            notice.text.contains("changed since it was added"),
            "{}",
            notice.text
        );
    }

    // Then it goes away. The project must still open and say what happened.
    std::fs::remove_file(&csv).unwrap();
    let mut harness = harness_for(new_app(&folder));
    settle(&mut harness);
    harness.state_mut().open_project(project_id).unwrap();
    settle(&mut harness);
    let notice = harness.state().notice.clone().unwrap();
    assert!(notice.text.contains("Can't find"), "{}", notice.text);
    assert!(notice.text.contains("rows.csv"), "{}", notice.text);
    assert!(!harness.state().project.as_ref().unwrap().has_data());
}

#[test]
fn the_theme_choice_is_remembered() {
    let folder = clean_folder("theme");
    {
        let mut harness = harness_for(new_app(&folder));
        settle(&mut harness);
        click(&mut harness, "Settings");
        click(&mut harness, "Dark");
        assert_eq!(harness.state().settings.theme, ThemeChoice::Dark);
        assert_eq!(harness.ctx.theme(), egui::Theme::Dark);
        snapshot_both_themes(&mut harness, "settings");
    }
    let mut harness = harness_for(new_app(&folder));
    settle(&mut harness);
    assert_eq!(harness.state().settings.theme, ThemeChoice::Dark);
    assert_eq!(harness.ctx.theme(), egui::Theme::Dark);
}

#[test]
fn a_bad_file_gives_a_plain_error_and_the_app_keeps_working() {
    let folder = clean_folder("bad");
    let csv = folder.join("bad.csv");
    std::fs::write(&csv, "a,b\n1\n").unwrap();
    let mut harness = harness_for(new_app(&folder));
    settle(&mut harness);
    harness.state_mut().add_files(vec![csv]);
    wait_for_work(&mut harness);
    let notice = harness.state().notice.clone().unwrap();
    assert!(notice.text.contains("bad.csv"), "{}", notice.text);
    click(&mut harness, "Dismiss");
    assert_eq!(harness.state().notice, None);
    click(&mut harness, "Use sample data");
    wait_for_work(&mut harness);
    assert!(harness.state().project.as_ref().unwrap().has_data());
}

#[test]
fn cancelling_stops_the_work_and_says_so() {
    let folder = clean_folder("cancel");
    let mut harness = harness_for(new_app(&folder));
    settle(&mut harness);
    click(&mut harness, "Try it with sample data");
    wait_for_work(&mut harness);
    harness.state_mut().train();
    harness.state_mut().cancel_job();
    wait_for_work(&mut harness);
    let notice = harness.state().notice.clone();
    let project = harness.state().project.as_ref().unwrap();
    // Work that had already passed its last check can still finish, which is fine.
    if project.model.is_none() {
        assert!(notice.unwrap().text.contains("cancelled"));
        assert_eq!(
            harness.state().runs[0].status,
            synthroute_store::RunStatus::Cancelled
        );
    }
}

#[test]
fn schema_changes_mark_the_model_out_of_date() {
    let folder = clean_folder("stale");
    let mut harness = harness_for(new_app(&folder));
    settle(&mut harness);
    click(&mut harness, "Try it with sample data");
    wait_for_work(&mut harness);
    click(&mut harness, "Quick start");
    wait_for_work(&mut harness);
    assert!(!harness.state().project.as_ref().unwrap().model_is_stale);
    harness
        .state_mut()
        .add_rule(synthroute::Constraint::Compare {
            column: "minutes".to_string(),
            op: synthroute::CompareOp::Greater,
            value: 0.0,
        });
    settle(&mut harness);
    assert!(harness.state().project.as_ref().unwrap().model_is_stale);
    harness.get_by_label("Train: Out of date");
    click_station(&mut harness, "Train");
    harness.get_by_label_contains("changed after this model was trained");
}

#[test]
fn projects_can_be_renamed_and_deleted_with_a_confirmation() {
    let folder = clean_folder("manage");
    let mut harness = harness_for(new_app(&folder));
    settle(&mut harness);
    harness.state_mut().create_project("First").unwrap();
    settle(&mut harness);
    harness.state_mut().close_project();
    settle(&mut harness);
    click(&mut harness, "Rename");
    harness.state_mut().rename_buffer =
        Some((harness.state().projects[0].id, "Second".to_string()));
    settle(&mut harness);
    click(&mut harness, "Save name");
    assert_eq!(harness.state().projects[0].name, "Second");
    click(&mut harness, "Delete");
    harness.get_by_label_contains("Delete this project and its history?");
    click(&mut harness, "Keep it");
    assert_eq!(harness.state().projects.len(), 1);
    click(&mut harness, "Delete");
    click(&mut harness, "Delete project");
    assert!(harness.state().projects.is_empty());
}

#[test]
fn every_screen_explains_itself_with_no_project_data() {
    let folder = clean_folder("empty");
    let mut harness = harness_for(new_app(&folder));
    settle(&mut harness);
    harness.state_mut().create_project("Empty").unwrap();
    settle(&mut harness);
    harness.get_by_label("No tables yet");
    for (station, text) in [
        ("Schema", "No tables yet"),
        ("Rules", "No tables yet"),
        ("Train", "No tables yet"),
        ("Generate", "No model yet"),
        ("Evaluate", "Nothing to score yet"),
    ] {
        click_station(&mut harness, station);
        harness.get_by_label(text);
    }
    click(&mut harness, "History");
    harness.get_by_label("Nothing has run yet");
}
