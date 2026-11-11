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
    let app = harness.state();
    assert_eq!(app.screen, Screen::Evaluate);
    let project = app.project.as_ref().unwrap();
    assert!(project.scores.is_some());
    // By default, Quick start adds what Rule Finder suggests, says so, and the new rows
    // follow every rule.
    let rules = project.rules["bike_rentals"].clone();
    assert!(!rules.is_empty(), "the sample has rules to find");
    let notice = app.notice.as_ref().expect("a note about the added rules");
    assert!(
        notice.text.contains(&format!("added {} rule", rules.len())),
        "{}",
        notice.text
    );
    let meta = project.metadata.table("bike_rentals").unwrap();
    let real = project.tables["bike_rentals"].table.conform(meta).unwrap();
    let custom = synthroute::constraints::CustomRegistry::new();
    let (fitted, _, _) =
        synthroute::constraints::ConstraintSet::fit(&rules, &real, meta, &custom).unwrap();
    let synthetic = project.synthetic.as_ref().unwrap();
    let valid = fitted
        .is_valid(&synthetic["bike_rentals"], &custom)
        .unwrap();
    assert!(valid.iter().all(|ok| *ok), "every row follows the rules");
    // Quick start accepted PII Radar's finding, so no real email can reach the output.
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
fn quick_start_can_leave_out_suggested_rules_and_remembers_the_choice() {
    let folder = clean_folder("quick-no-rules");
    {
        let mut harness = harness_for(new_app(&folder));
        settle(&mut harness);
        click(&mut harness, "Try it with sample data");
        wait_for_work(&mut harness);
        assert!(harness.state().settings.quick_start_rules, "on by default");
        click(&mut harness, "Add suggested rules");
        assert!(!harness.state().settings.quick_start_rules);
        click(&mut harness, "Quick start");
        wait_for_work(&mut harness);
        notice_is_clear(&harness);
        let project = harness.state().project.as_ref().unwrap();
        assert!(project.scores.is_some());
        assert_eq!(project.rule_count(), 0);
    }
    assert!(!new_app(&folder).settings.quick_start_rules);
}

#[test]
fn quick_start_adds_each_suggested_rule_once() {
    let folder = clean_folder("quick-rules-once");
    let mut harness = harness_for(new_app(&folder));
    settle(&mut harness);
    click(&mut harness, "Try it with sample data");
    wait_for_work(&mut harness);
    harness.state_mut().find_rules();
    wait_for_work(&mut harness);
    harness.state_mut().add_selected_suggestions();
    let accepted = harness.state().project.as_ref().unwrap().rules.clone();
    assert!(!accepted.is_empty());
    // A second search offers the same rules again. Quick start mustn't add them twice,
    // and clears the offers it covers.
    harness.state_mut().find_rules();
    wait_for_work(&mut harness);
    click(&mut harness, "Quick start");
    wait_for_work(&mut harness);
    notice_is_clear(&harness);
    let project = harness.state().project.as_ref().unwrap();
    assert_eq!(project.rules, accepted);
    assert!(project.suggestions.is_empty(), "{:?}", project.suggestions);
}

#[test]
fn quick_start_skips_suggestions_the_user_unticked() {
    let folder = clean_folder("quick-rules-declined");
    let mut harness = harness_for(new_app(&folder));
    settle(&mut harness);
    click(&mut harness, "Try it with sample data");
    wait_for_work(&mut harness);
    harness.state_mut().find_rules();
    wait_for_work(&mut harness);
    let project = harness.state_mut().project.as_mut().unwrap();
    assert!(!project.suggestions.is_empty());
    for row in &mut project.suggestions {
        row.selected = false;
    }
    let declined = project.suggestions.len();
    click(&mut harness, "Quick start");
    wait_for_work(&mut harness);
    notice_is_clear(&harness);
    let project = harness.state().project.as_ref().unwrap();
    assert_eq!(project.rule_count(), 0);
    assert_eq!(
        project.suggestions.len(),
        declined,
        "still on offer, unticked"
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

/// Runs a project from loaded data to generated rows with the default model.
fn train_and_generate(harness: &mut Harness<'static, SynthRouteApp>) {
    click_station(harness, "Train");
    click(harness, "Train model");
    wait_for_work(harness);
    notice_is_clear(harness);
    click(harness, "Next: generate rows");
    settle(harness);
    click(harness, "Generate rows");
    wait_for_work(harness);
    notice_is_clear(harness);
    settle(harness);
}

fn generated(harness: &Harness<'static, SynthRouteApp>) -> synthroute::Table {
    let project = harness.state().project.as_ref().unwrap();
    project
        .synthetic
        .as_ref()
        .unwrap()
        .values()
        .next()
        .unwrap()
        .clone()
}

#[test]
fn every_kind_of_rule_can_be_added_on_the_rules_screen_and_holds() {
    use synthroute_app::screens::rules::{DraftRule, RuleKind};
    let folder = clean_folder("rules");
    let path = folder.join("parts.csv");
    let mut text = String::from("a,b,low,mid,high,step,x,y,c1,c2,n\n");
    for row in 0..400usize {
        let base = (row % 50) as f64;
        let hot = row % 3 == 0;
        let pair = ["red,small", "blue,large", "green,small"][row % 3];
        text.push_str(&format!(
            "{},{},{},{},{},{},{},{},{pair},{}\n",
            base,
            base + 3.0 + (row % 7) as f64,
            base,
            base + 2.0,
            base + 5.0,
            5 * (row % 20),
            u8::from(hot),
            u8::from(!hot),
            1 + row % 9
        ));
    }
    std::fs::write(&path, text).unwrap();
    let mut harness = harness_for(new_app(&folder));
    settle(&mut harness);
    harness.state_mut().add_files(vec![path]);
    wait_for_work(&mut harness);
    notice_is_clear(&harness);
    {
        let project = harness.state_mut().project.as_mut().unwrap();
        let meta = project.metadata.tables.get_mut("parts").unwrap();
        for name in ["a", "b", "low", "mid", "high", "step", "x", "y", "n"] {
            meta.columns
                .insert(name.to_string(), synthroute::ColumnMeta::numerical());
        }
        for name in ["c1", "c2"] {
            meta.columns
                .insert(name.to_string(), synthroute::ColumnMeta::categorical());
        }
        meta.primary_key = None;
    }
    click_station(&mut harness, "Rules");
    let text = |value: &str| value.to_string();
    for draft in [
        DraftRule {
            kind: RuleKind::Inequality,
            first: text("a"),
            second: text("b"),
            ..DraftRule::default()
        },
        DraftRule {
            kind: RuleKind::Range,
            first: text("low"),
            second: text("mid"),
            third: text("high"),
            ..DraftRule::default()
        },
        DraftRule {
            kind: RuleKind::FixedIncrements,
            first: text("step"),
            number: text("5"),
            ..DraftRule::default()
        },
        DraftRule {
            kind: RuleKind::OneHot,
            group: vec![text("x"), text("y")],
            ..DraftRule::default()
        },
        DraftRule {
            kind: RuleKind::FixedCombinations,
            group: vec![text("c1"), text("c2")],
            ..DraftRule::default()
        },
        DraftRule {
            kind: RuleKind::Compare,
            first: text("n"),
            number: text("0"),
            op_index: 3,
            ..DraftRule::default()
        },
    ] {
        harness.state_mut().project.as_mut().unwrap().draft_rule = draft;
        settle(&mut harness);
        click(&mut harness, "Add rule");
        settle(&mut harness);
    }
    assert_eq!(harness.state().project.as_ref().unwrap().rule_count(), 6);
    notice_is_clear(&harness);

    train_and_generate(&mut harness);
    let rows = generated(&harness);
    let numbers = |name: &str| -> Vec<f64> {
        rows.column(name)
            .unwrap()
            .data
            .as_numbers()
            .unwrap()
            .into_iter()
            .flatten()
            .collect()
    };
    let (a, b) = (numbers("a"), numbers("b"));
    assert!(a.iter().zip(&b).all(|(a, b)| a <= b), "inequality");
    let (low, mid, high) = (numbers("low"), numbers("mid"), numbers("high"));
    for ((low, mid), high) in low.iter().zip(&mid).zip(&high) {
        assert!(low <= mid && mid <= high, "range");
    }
    assert!(
        numbers("step")
            .iter()
            .all(|v| (v / 5.0).fract().abs() < 1e-9),
        "increments"
    );
    let (x, y) = (numbers("x"), numbers("y"));
    assert!(
        x.iter().zip(&y).all(|(x, y)| (x + y - 1.0).abs() < 1e-9),
        "one-hot"
    );
    let pairs: std::collections::BTreeSet<(String, String)> = rows
        .column("c1")
        .unwrap()
        .data
        .as_labels()
        .into_iter()
        .flatten()
        .zip(
            rows.column("c2")
                .unwrap()
                .data
                .as_labels()
                .into_iter()
                .flatten(),
        )
        .collect();
    assert!(pairs.len() <= 3, "combinations: {pairs:?}");
    assert!(numbers("n").iter().all(|n| *n >= 0.0), "compare");
}

#[test]
fn fixed_values_limit_the_generated_rows_and_charts_follow() {
    let folder = clean_folder("conditions");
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
    harness.get_by_label("Fix some values");
    {
        let project = harness.state_mut().project.as_mut().unwrap();
        project.generate.rows = 150;
        project
            .generate
            .conditions
            .push(synthroute_app::state::ConditionRow {
                column: "plan".to_string(),
                value: "member".to_string(),
            });
    }
    settle(&mut harness);
    click(&mut harness, "Generate rows");
    wait_for_work(&mut harness);
    notice_is_clear(&harness);
    settle(&mut harness);
    let rows = generated(&harness);
    assert_eq!(rows.nrows(), 150);
    let plans = rows.column("plan").unwrap().data.as_labels();
    assert!(plans.iter().all(|plan| plan.as_deref() == Some("member")));

    click(&mut harness, "See the scores");
    settle(&mut harness);
    harness.get_by_label("Compare a column");
    harness.get_by_label("How columns link together");
}

#[test]
fn shapes_and_encodings_set_per_column_reach_the_model() {
    let folder = clean_folder("shapes");
    let mut harness = harness_for(new_app(&folder));
    settle(&mut harness);
    click(&mut harness, "Try it with sample data");
    wait_for_work(&mut harness);
    click_station(&mut harness, "Train");
    {
        let project = harness.state_mut().project.as_mut().unwrap();
        project.train.default_distribution = synthroute::DistributionKind::Uniform;
        project
            .train
            .numerical_distributions
            .entry("bike_rentals".to_string())
            .or_default()
            .insert("price".to_string(), synthroute::DistributionKind::Norm);
        project
            .train
            .category_encodings
            .entry("bike_rentals".to_string())
            .or_default()
            .insert("plan".to_string(), synthroute::CategoryEncoding::OneHot);
    }
    settle(&mut harness);
    click(&mut harness, "Train model");
    wait_for_work(&mut harness);
    notice_is_clear(&harness);
    settle(&mut harness);
    harness.get_by_label_contains("What each column of bike_rentals learned");
    let project = harness.state().project.as_ref().unwrap();
    let synthroute_app::state::ModelHandle::Single(model) = &project.model.as_ref().unwrap().handle
    else {
        panic!("expected a single-table model");
    };
    let learned = model.learned_distributions().unwrap();
    assert_eq!(learned["price"].distribution, "norm");
    assert_eq!(learned["minutes"].distribution, "uniform");
}

#[test]
fn metadata_files_and_every_export_write_what_the_screen_shows() {
    let folder = clean_folder("exports");
    let mut harness = harness_for(new_app(&folder));
    settle(&mut harness);
    click(&mut harness, "Try it with sample data");
    wait_for_work(&mut harness);

    click_station(&mut harness, "Schema");
    harness.get_by_label("Save metadata file");
    harness.get_by_label("Load metadata file");
    let metadata_file = folder.join("metadata.json");
    harness.state().export_metadata(&metadata_file).unwrap();
    let saved = synthroute::Metadata::load(&metadata_file).unwrap();
    assert_eq!(saved, harness.state().project.as_ref().unwrap().metadata);
    // A changed file is what loads back.
    let mut changed = saved.clone();
    changed.tables.get_mut("bike_rentals").unwrap().primary_key = None;
    changed.save(&metadata_file).unwrap();
    harness.state_mut().import_metadata(&metadata_file).unwrap();
    assert_eq!(harness.state().project.as_ref().unwrap().metadata, changed);
    harness
        .state_mut()
        .import_metadata(&folder.join("missing.json"))
        .unwrap_err();

    train_and_generate(&mut harness);
    harness.get_by_label("Save as SQLite");
    let rows = generated(&harness);

    let csv = folder.join("out.csv");
    harness
        .state()
        .export_synthetic_table("bike_rentals", &csv)
        .unwrap();
    assert_eq!(
        synthroute::Table::read_csv(&csv).unwrap().nrows(),
        rows.nrows()
    );

    let database = folder.join("out.sqlite");
    harness
        .state()
        .export_synthetic_database(&database)
        .unwrap();
    let read = synthroute_store::sqlite_io::read_database(&database).unwrap();
    assert_eq!(read.data["bike_rentals"].nrows(), rows.nrows());

    let model_file = folder.join("copy.srm");
    harness.state().export_model(&model_file).unwrap();
    assert!(
        synthroute::Synthesizer::load(&model_file)
            .unwrap()
            .is_fitted()
    );

    let report_file = folder.join("report.json");
    harness.state().export_report(&report_file).unwrap();
    let report: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&report_file).unwrap()).unwrap();
    assert!(report.get("quality").is_some(), "{report}");
    assert!(report.get("diagnostic").is_some(), "{report}");
}

#[test]
fn sensitive_columns_get_fake_values_and_can_keep_their_repeats() {
    let folder = clean_folder("pii");
    let path = folder.join("people.csv");
    let mut text = String::from("email,visits\n");
    let emails = [
        "ann@real.example",
        "ben@real.example",
        "cy@real.example",
        "di@real.example",
    ];
    for row in 0..400 {
        text.push_str(&format!("{},{}\n", emails[row % 4], row % 9));
    }
    std::fs::write(&path, text).unwrap();
    let mut harness = harness_for(new_app(&folder));
    settle(&mut harness);
    harness.state_mut().add_files(vec![path]);
    wait_for_work(&mut harness);
    {
        let project = harness.state_mut().project.as_mut().unwrap();
        let meta = project.metadata.tables.get_mut("people").unwrap();
        meta.columns.insert(
            "email".to_string(),
            serde_json::from_value(serde_json::json!({"sdtype": "email", "pii": true})).unwrap(),
        );
        project
            .train
            .pseudo_anonymized
            .entry("people".to_string())
            .or_default()
            .insert("email".to_string());
    }
    click_station(&mut harness, "Train");
    harness.get_by_label_contains("More settings");
    train_and_generate(&mut harness);
    let rows = generated(&harness);
    let labels: Vec<String> = rows
        .column("email")
        .unwrap()
        .data
        .as_labels()
        .into_iter()
        .flatten()
        .collect();
    for real in emails {
        assert!(!labels.iter().any(|label| label == real), "{real} leaked");
    }
    // Four real values map to four stable fakes, so repeats survive.
    let distinct: std::collections::BTreeSet<&String> = labels.iter().collect();
    assert_eq!(distinct.len(), 4, "{distinct:?}");
}

#[test]
fn settings_are_remembered_and_set_a_new_project_s_seed() {
    let folder = clean_folder("settings");
    let mut harness = harness_for(new_app(&folder));
    settle(&mut harness);
    click(&mut harness, "Settings");
    settle(&mut harness);
    harness.get_by_label("Worker threads");
    harness.get_by_label("Starting seed");
    harness.state_mut().settings.threads = 3;
    harness.state_mut().settings.default_seed = 77;
    harness.state_mut().save_settings();

    let mut reopened = harness_for(new_app(&folder));
    settle(&mut reopened);
    assert_eq!(reopened.state().settings.threads, 3);
    assert_eq!(reopened.state().settings.default_seed, 77);
    reopened.state_mut().create_project("seeded").unwrap();
    let project = reopened.state().project.as_ref().unwrap();
    assert_eq!(project.train.seed, 77);
    assert_eq!(project.generate.seed, 77);
}

/// The gate for the last milestone: every row of the feature matrix names a test that
/// exists, and nothing is left pending.
#[test]
fn every_feature_matrix_row_names_a_real_test() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let matrix = std::fs::read_to_string(root.join("docs/feature-matrix.md")).unwrap();
    let tests =
        std::fs::read_to_string(root.join("crates/synthroute-app/tests/app_flows.rs")).unwrap();
    let mut rows = 0;
    for line in matrix.lines().filter(|line| line.starts_with('|')).skip(2) {
        let cells: Vec<&str> = line.trim_matches('|').split('|').map(str::trim).collect();
        assert_eq!(cells.len(), 3, "{line}");
        assert!(!cells[2].to_lowercase().contains("pending"), "{line}");
        let name = cells[2].trim_matches('`');
        assert!(
            tests.contains(&format!("fn {name}()")),
            "no test named {name}: {line}"
        );
        rows += 1;
    }
    assert!(rows >= 30, "only {rows} rows");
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
