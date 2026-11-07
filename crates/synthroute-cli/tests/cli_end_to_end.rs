//! Runs the real binary through a full workflow: this milestone's first end-to-end run.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn binary() -> Command {
    Command::new(env!("CARGO_BIN_EXE_synthroute"))
}

fn run(args: &[&str]) -> Output {
    binary()
        .args(args)
        .output()
        .expect("the binary should start")
}

fn run_ok(args: &[&str]) -> String {
    let output = run(args);
    assert!(
        output.status.success(),
        "{args:?} failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout).into_owned()
}

/// A folder removed when the test ends.
struct TempFolder(PathBuf);

impl TempFolder {
    fn new(name: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("synthroute-cli-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn path(&self, name: &str) -> String {
        self.0.join(name).display().to_string()
    }
}

impl Drop for TempFolder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A small dataset with a clear rule (`checkout` after `checkin`) and an email column.
fn write_bookings(path: &Path, rows: usize) {
    let mut text = String::from("booking_id,guest_email,room,nights,rate,checkin,checkout\n");
    for i in 0..rows {
        let room = ["basic", "deluxe", "suite"][i % 3];
        let nights = 1 + (i * 7) % 9;
        let rate = 80.0 + (i % 3) as f64 * 60.0 + ((i * 13) % 20) as f64;
        let day = 1 + (i * 3) % 20;
        text.push_str(&format!(
            "B{i:05},guest{i}@real.example,{room},{nights},{rate:.2},2024-03-{day:02},2024-03-{:02}\n",
            day + nights
        ));
    }
    std::fs::write(path, text).unwrap();
}

#[test]
fn neural_models_train_and_sample_from_the_command_line() {
    for name in ["tvae", "ctgan", "copula_gan"] {
        let folder = TempFolder::new(&format!("neural-{name}"));
        let data = folder.path("bookings.csv");
        write_bookings(Path::new(&data), 200);
        let metadata = folder.path("metadata.json");
        let model = folder.path("model.srm");
        let out = folder.path("out.csv");
        run_ok(&["--quiet", "detect", &data, "--output", &metadata]);
        let fitted = run_ok(&[
            "--quiet",
            "fit",
            &data,
            "--metadata",
            &metadata,
            "--output",
            &model,
            "--model",
            name,
            "--epochs",
            "2",
        ]);
        assert!(fitted.contains("Trained on 200 rows"), "{name}: {fitted}");
        run_ok(&[
            "--quiet", "sample", &model, "--rows", "50", "--output", &out,
        ]);
        let written = std::fs::read_to_string(&out).unwrap();
        assert_eq!(written.lines().count(), 51, "{name}");
    }
}

#[test]
fn sequences_train_sample_and_score_from_the_command_line() {
    let folder = TempFolder::new("par");
    let data = folder.path("readings.csv");
    let (table, metadata) = synthroute::demo::machine_readings(40, 1);
    let meta_path = folder.path("metadata.json");
    metadata.save(&meta_path).unwrap();
    let (_, meta) = metadata.only_table().unwrap();
    table.write_csv(Path::new(&data), Some(meta)).unwrap();
    let model = folder.path("model.srm");
    let out = folder.path("out.csv");
    let fitted = run_ok(&[
        "--quiet",
        "fit",
        &data,
        "--metadata",
        &meta_path,
        "--output",
        &model,
        "--model",
        "par",
        "--epochs",
        "3",
        "--context",
        "site",
    ]);
    assert!(fitted.contains("Trained on 40 sequences"), "{fitted}");
    run_ok(&[
        "--quiet",
        "sample",
        &model,
        "--sequences",
        "7",
        "--output",
        &out,
    ]);
    let written = std::fs::read_to_string(&out).unwrap();
    let keys: std::collections::BTreeSet<&str> = written
        .lines()
        .skip(1)
        .map(|line| line.split(',').next().unwrap())
        .collect();
    assert_eq!(keys.len(), 7);
    let scored = run_ok(&[
        "--quiet",
        "evaluate",
        "--real",
        &data,
        "--synthetic",
        &out,
        "--metadata",
        &meta_path,
    ]);
    assert!(scored.contains("Sequences:"), "{scored}");
}

#[test]
fn the_arena_ranks_models_from_the_command_line() {
    let folder = TempFolder::new("arena");
    let data = folder.path("bookings.csv");
    write_bookings(Path::new(&data), 300);
    let metadata = folder.path("metadata.json");
    run_ok(&["--quiet", "detect", &data, "--output", &metadata]);
    let printed = run_ok(&[
        "--quiet",
        "arena",
        &data,
        "--metadata",
        &metadata,
        "--model",
        "gaussian_copula",
        "--model",
        "tvae",
        "--epochs",
        "2",
    ]);
    assert!(printed.contains("ranks first"), "{printed}");
    assert!(printed.contains("1. "), "{printed}");
    assert!(printed.contains("TVAE"), "{printed}");
}

#[test]
fn a_recipe_repeats_from_the_command_line_and_changed_data_stops_it() {
    let folder = TempFolder::new("recipe");
    let data = folder.path("bookings.csv");
    write_bookings(Path::new(&data), 200);
    let metadata = folder.path("metadata.json");
    run_ok(&["--quiet", "detect", &data, "--output", &metadata]);
    let recipe = folder.path("recipe.json");
    run_ok(&[
        "--quiet",
        "make-recipe",
        &data,
        "--metadata",
        &metadata,
        "--output",
        &recipe,
        "--rows",
        "50",
        "--seed",
        "3",
        "--sample-seed",
        "4",
    ]);
    let first = folder.path("first.csv");
    let printed = run_ok(&["--quiet", "run", &recipe, "--output", &first, "--record"]);
    assert!(printed.contains("Recorded this hash"), "{printed}");
    let second = folder.path("second.csv");
    let printed = run_ok(&["--quiet", "run", &recipe, "--output", &second]);
    assert!(printed.contains("matches the recorded run"), "{printed}");
    assert_eq!(
        std::fs::read_to_string(&first).unwrap(),
        std::fs::read_to_string(&second).unwrap()
    );

    write_bookings(Path::new(&data), 201);
    let failure = run(&["--quiet", "run", &recipe, "--output", &second]);
    assert!(!failure.status.success());
    let message = String::from_utf8_lossy(&failure.stderr);
    assert!(message.contains("has changed"), "{message}");
}

#[test]
fn rebalancing_works_from_the_command_line() {
    let folder = TempFolder::new("rebalance");
    let data = folder.path("rooms.csv");
    let mut text = String::from("room,rate\n");
    for row in 0..300 {
        let room = ["single", "double", "suite"][row % 3];
        text.push_str(&format!("{room},{}\n", 50 + row % 7));
    }
    std::fs::write(&data, text).unwrap();
    let metadata = folder.path("metadata.json");
    run_ok(&["--quiet", "detect", &data, "--output", &metadata]);
    let model = folder.path("model.srm");
    run_ok(&[
        "--quiet",
        "fit",
        &data,
        "--metadata",
        &metadata,
        "--output",
        &model,
    ]);
    let out = folder.path("out.csv");
    run_ok(&[
        "--quiet",
        "sample",
        &model,
        "--rows",
        "100",
        "--output",
        &out,
        "--rebalance",
        "room=single:0.5,suite:0.5",
    ]);
    let written = std::fs::read_to_string(&out).unwrap();
    assert_eq!(
        written.lines().filter(|l| l.starts_with("single,")).count(),
        50
    );
    assert_eq!(
        written.lines().filter(|l| l.starts_with("suite,")).count(),
        50
    );
    assert_eq!(
        written.lines().filter(|l| l.starts_with("double,")).count(),
        0
    );
}

#[cfg(feature = "sqlite")]
#[test]
fn sqlite_round_trips_from_the_command_line() {
    let folder = TempFolder::new("sqlite");
    let (data, metadata) = synthroute::demo::station_rentals(30, 2);
    let tables = folder.path("tables");
    std::fs::create_dir_all(&tables).unwrap();
    for (name, table) in &data {
        table
            .write_csv(
                format!("{tables}/{name}.csv"),
                Some(metadata.table(name).unwrap()),
            )
            .unwrap();
    }
    let meta_path = folder.path("metadata.json");
    metadata.save(&meta_path).unwrap();
    let database = folder.path("out.sqlite");
    run_ok(&[
        "--quiet",
        "export-sqlite",
        &tables,
        "--metadata",
        &meta_path,
        "--output",
        &database,
    ]);
    let back = folder.path("back");
    let printed = run_ok(&["--quiet", "import-sqlite", &database, "--output", &back]);
    assert!(printed.contains("1 links"), "{printed}");
    let read = synthroute::Metadata::load(format!("{back}/metadata.json")).unwrap();
    assert_eq!(read.relationships, metadata.relationships);
}

#[test]
fn plot_data_is_written_as_json() {
    let folder = TempFolder::new("plots");
    let data = folder.path("bookings.csv");
    write_bookings(Path::new(&data), 200);
    let metadata = folder.path("metadata.json");
    run_ok(&["--quiet", "detect", &data, "--output", &metadata]);
    let plots = folder.path("plots.json");
    run_ok(&[
        "--quiet",
        "evaluate",
        "--real",
        &data,
        "--synthetic",
        &data,
        "--metadata",
        &metadata,
        "--plots",
        &plots,
    ]);
    let parsed: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&plots).unwrap()).unwrap();
    let table = parsed.as_object().unwrap().values().next().unwrap();
    assert!(!table["columns"].as_array().unwrap().is_empty(), "{table}");
    assert!(table.get("pairs").is_some(), "{table}");
}

#[test]
fn model_options_that_cannot_apply_get_a_clear_error() {
    let folder = TempFolder::new("bad-model");
    let data = folder.path("bookings.csv");
    write_bookings(Path::new(&data), 50);
    let metadata = folder.path("metadata.json");
    let model = folder.path("model.srm");
    run_ok(&["--quiet", "detect", &data, "--output", &metadata]);
    let error_of = |extra: &[&str]| {
        let mut args = vec![
            "--quiet",
            "fit",
            &data,
            "--metadata",
            &metadata,
            "--output",
            &model,
        ];
        args.extend_from_slice(extra);
        let failure = run(&args);
        assert!(!failure.status.success());
        String::from_utf8_lossy(&failure.stderr).into_owned()
    };
    let unknown = error_of(&["--model", "magic"]);
    assert!(unknown.contains("unknown model 'magic'"), "{unknown}");
    let epochs = error_of(&["--epochs", "3"]);
    assert!(epochs.contains("doesn't train in epochs"), "{epochs}");
}

#[test]
fn milestone_gate_the_full_workflow_runs_from_csv_to_report() {
    let folder = TempFolder::new("workflow");
    let data = folder.path("bookings.csv");
    let metadata = folder.path("metadata.json");
    let model = folder.path("model.srm");
    let synthetic = folder.path("synthetic.csv");
    write_bookings(Path::new(&data), 800);

    let detected = run_ok(&["detect", &data, "--output", &metadata]);
    assert!(detected.contains("1 table(s)"), "{detected}");

    let validated = run_ok(&["validate", "--metadata", &metadata, &data]);
    assert!(validated.contains("matches"), "{validated}");

    // PII Radar sees the email column, which detection treated as nearly unique text.
    let scan = run_ok(&["scan-pii", &data]);
    assert!(
        scan.contains("bookings.guest_email: likely email"),
        "{scan}"
    );
    assert!(
        !scan.contains("real.example"),
        "the report repeated real data: {scan}"
    );

    // Rule Finder sees the ordering of the two dates.
    let rules = folder.path("rules.json");
    let found = run_ok(&[
        "find-rules",
        &data,
        "--metadata",
        &metadata,
        "--output",
        &rules,
    ]);
    assert!(
        found.contains("checkin") && found.contains("checkout"),
        "{found}"
    );

    let fitted = run_ok(&[
        "--quiet",
        "fit",
        &data,
        "--metadata",
        &metadata,
        "--output",
        &model,
        "--rules",
        &rules,
        "--seed",
        "5",
    ]);
    assert!(fitted.contains("Trained on 800 rows"), "{fitted}");
    assert!(fitted.contains("aren't encrypted"), "{fitted}");

    let sampled = run_ok(&[
        "--quiet", "sample", &model, "--rows", "500", "--output", &synthetic, "--seed", "6",
    ]);
    assert!(sampled.contains("Wrote 500 rows"), "{sampled}");

    let text = std::fs::read_to_string(&synthetic).unwrap();
    assert_eq!(text.lines().count(), 501);
    assert!(
        text.starts_with("booking_id,guest_email,room,nights,rate,checkin,checkout"),
        "{text}"
    );

    let evaluation = run_ok(&[
        "evaluate",
        "--real",
        &data,
        "--synthetic",
        &synthetic,
        "--metadata",
        &metadata,
    ]);
    assert!(evaluation.contains("Quality:"), "{evaluation}");
    assert!(evaluation.contains("Validity:"), "{evaluation}");
    let json = run_ok(&[
        "evaluate",
        "--real",
        &data,
        "--synthetic",
        &synthetic,
        "--metadata",
        &metadata,
        "--json",
    ]);
    let report: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert!(
        report["quality"]["overall"].as_f64().unwrap() > 0.5,
        "{report}"
    );

    let audit = run_ok(&[
        "audit",
        "--train",
        &data,
        "--synthetic",
        &synthetic,
        "--metadata",
        &metadata,
    ]);
    assert!(audit.contains("Risk:"), "{audit}");
    assert!(audit.contains("not a privacy guarantee"), "{audit}");
}

#[test]
fn detection_reports_personal_data_and_can_mark_it() {
    let folder = TempFolder::new("detect-pii");
    let data = folder.path("bookings.csv");
    let metadata = folder.path("m.json");
    write_bookings(Path::new(&data), 200);

    let plain = run_ok(&["detect", &data, "--output", &metadata]);
    assert!(plain.contains("guest_email: looks like email"), "{plain}");
    assert!(plain.contains("Not changed"), "{plain}");
    assert!(!plain.contains("real.example"), "{plain}");
    assert!(
        !std::fs::read_to_string(&metadata)
            .unwrap()
            .contains("\"email\"")
    );

    let applied = run_ok(&["detect", &data, "--output", &metadata, "--apply-pii"]);
    assert!(applied.contains("Marked as personal data"), "{applied}");
    let text = std::fs::read_to_string(&metadata).unwrap();
    assert!(text.contains("\"email\""), "{text}");

    let model = folder.path("m.srm");
    let output = folder.path("o.csv");
    run_ok(&[
        "--quiet",
        "fit",
        &data,
        "--metadata",
        &metadata,
        "--output",
        &model,
    ]);
    run_ok(&[
        "--quiet", "sample", &model, "--rows", "20", "--output", &output,
    ]);
    let synthetic = std::fs::read_to_string(&output).unwrap();
    assert!(synthetic.contains('@'), "{synthetic}");
    assert!(!synthetic.contains("real.example"), "{synthetic}");
}

#[test]
fn the_same_seed_gives_the_same_file() {
    let folder = TempFolder::new("seed");
    let data = folder.path("t.csv");
    let metadata = folder.path("m.json");
    write_bookings(Path::new(&data), 200);
    run_ok(&["detect", &data, "--output", &metadata]);
    let run_once = |name: &str, seed: &str| {
        let model = folder.path(&format!("{name}.srm"));
        let output = folder.path(&format!("{name}.csv"));
        run_ok(&[
            "--quiet",
            "fit",
            &data,
            "--metadata",
            &metadata,
            "--output",
            &model,
            "--seed",
            "1",
        ]);
        run_ok(&[
            "--quiet", "sample", &model, "--rows", "100", "--output", &output, "--seed", seed,
        ]);
        std::fs::read(&output).unwrap()
    };
    let first = run_once("a", "3");
    assert_eq!(first, run_once("b", "3"));
    assert_ne!(first, run_once("c", "4"));
}

#[test]
fn conditions_fix_column_values() {
    let folder = TempFolder::new("conditions");
    let data = folder.path("t.csv");
    let metadata = folder.path("m.json");
    let model = folder.path("m.srm");
    let output = folder.path("o.csv");
    write_bookings(Path::new(&data), 300);
    run_ok(&["detect", &data, "--output", &metadata]);
    run_ok(&[
        "--quiet",
        "fit",
        &data,
        "--metadata",
        &metadata,
        "--output",
        &model,
    ]);
    run_ok(&[
        "--quiet",
        "sample",
        &model,
        "--rows",
        "50",
        "--output",
        &output,
        "-c",
        "room=suite",
    ]);
    let text = std::fs::read_to_string(&output).unwrap();
    assert!(
        text.lines().skip(1).all(|line| line.contains(",suite,")),
        "{text}"
    );
}

#[test]
fn a_model_config_file_selects_settings() {
    let folder = TempFolder::new("config");
    let data = folder.path("t.csv");
    let metadata = folder.path("m.json");
    let model = folder.path("m.srm");
    let config = folder.path("c.json");
    write_bookings(Path::new(&data), 100);
    run_ok(&["detect", &data, "--output", &metadata]);
    std::fs::write(
        &config,
        r#"{"gaussian_copula":{"default_distribution":"norm"}}"#,
    )
    .unwrap();
    run_ok(&[
        "--quiet",
        "fit",
        &data,
        "--metadata",
        &metadata,
        "--output",
        &model,
        "--config",
        &config,
    ]);
}

#[test]
fn linked_tables_train_and_generate_from_the_command_line() {
    let folder = TempFolder::new("linked");
    let real = folder.path("real");
    std::fs::create_dir_all(&real).unwrap();
    let mut parents = String::from("store_id,size\n");
    let mut children = String::from("sale_id,store_id,amount\n");
    let mut sale = 0;
    for store in 0..60 {
        parents.push_str(&format!("S{store:03},{}\n", store % 7));
        for _ in 0..(1 + store % 5) {
            children.push_str(&format!(
                "T{sale:04},S{store:03},{}\n",
                10 + (store % 7) * 3 + sale % 4
            ));
            sale += 1;
        }
    }
    let (stores, sales) = (format!("{real}/stores.csv"), format!("{real}/sales.csv"));
    std::fs::write(&stores, parents).unwrap();
    std::fs::write(&sales, children).unwrap();
    let metadata = folder.path("m.json");
    let detected = run_ok(&["detect", &stores, &sales, "--output", &metadata]);
    assert!(detected.contains("1 relationship(s)"), "{detected}");

    let model = folder.path("m.srm");
    let trained = run_ok(&[
        "--quiet",
        "fit",
        &stores,
        &sales,
        "--metadata",
        &metadata,
        "--output",
        &model,
    ]);
    assert!(trained.contains("Trained on 2 tables"), "{trained}");

    let output = folder.path("synthetic");
    let sampled = run_ok(&[
        "--quiet", "sample", &model, "--scale", "0.5", "--output", &output, "--seed", "3",
    ]);
    assert!(sampled.contains("stores.csv"), "{sampled}");
    let new_stores = std::fs::read_to_string(format!("{output}/stores.csv")).unwrap();
    assert_eq!(new_stores.lines().count(), 31);

    let evaluation = run_ok(&[
        "evaluate",
        "--real",
        &real,
        "--synthetic",
        &output,
        "--metadata",
        &metadata,
    ]);
    assert!(evaluation.contains("Cardinality"), "{evaluation}");
    assert!(
        evaluation.contains("Relationship Validity: 100.0%"),
        "{evaluation}"
    );
}

#[test]
fn a_single_table_model_needs_a_row_count() {
    let folder = TempFolder::new("rows");
    let data = folder.path("t.csv");
    let metadata = folder.path("m.json");
    let model = folder.path("m.srm");
    write_bookings(Path::new(&data), 50);
    run_ok(&["detect", &data, "--output", &metadata]);
    run_ok(&[
        "--quiet",
        "fit",
        &data,
        "--metadata",
        &metadata,
        "--output",
        &model,
    ]);
    let failure = run(&["sample", &model, "--output", &folder.path("o.csv")]);
    assert!(!failure.status.success());
    assert!(String::from_utf8_lossy(&failure.stderr).contains("--rows"));
}

#[test]
fn errors_are_plain_and_exit_non_zero() {
    let folder = TempFolder::new("errors");
    let data = folder.path("t.csv");
    let metadata = folder.path("m.json");
    let model = folder.path("m.srm");
    let output = folder.path("o.csv");
    write_bookings(Path::new(&data), 50);
    run_ok(&["detect", &data, "--output", &metadata]);

    let failure = run(&[
        "fit",
        "missing.csv",
        "--metadata",
        &metadata,
        "--output",
        &model,
    ]);
    assert!(!failure.status.success());
    assert!(String::from_utf8_lossy(&failure.stderr).contains("missing.csv"));

    let failure = run(&[
        "fit",
        &data,
        "--metadata",
        &metadata,
        "--output",
        &model,
        "--distribution",
        "nope",
    ]);
    assert!(!failure.status.success());
    assert!(String::from_utf8_lossy(&failure.stderr).contains("unknown distribution 'nope'"));

    run_ok(&[
        "--quiet",
        "fit",
        &data,
        "--metadata",
        &metadata,
        "--output",
        &model,
    ]);
    let failure = run(&[
        "sample",
        &model,
        "--rows",
        "1",
        "--output",
        &output,
        "-c",
        "no-equals-sign",
    ]);
    assert!(!failure.status.success());
    assert!(String::from_utf8_lossy(&failure.stderr).contains("column=value"));

    std::fs::write(&model, b"junk").unwrap();
    let failure = run(&["sample", &model, "--rows", "1", "--output", &output]);
    assert!(!failure.status.success());
    assert!(String::from_utf8_lossy(&failure.stderr).contains("isn't a SynthRoute model"));
}

#[test]
fn folders_of_csvs_evaluate_as_multi_table_data() {
    let folder = TempFolder::new("multi");
    let real = folder.path("real");
    std::fs::create_dir_all(&real).unwrap();
    std::fs::write(
        format!("{real}/parents.csv"),
        "parent_id,size\np1,1\np2,2\np3,3\n",
    )
    .unwrap();
    std::fs::write(
        format!("{real}/children.csv"),
        "child_id,parent_id,value\nc1,p1,5\nc2,p2,6\nc3,p2,7\n",
    )
    .unwrap();
    let metadata = folder.path("m.json");
    run_ok(&[
        "detect",
        &format!("{real}/parents.csv"),
        &format!("{real}/children.csv"),
        "--output",
        &metadata,
    ]);
    let evaluation = run_ok(&[
        "evaluate",
        "--real",
        &real,
        "--synthetic",
        &real,
        "--metadata",
        &metadata,
    ]);
    assert!(evaluation.contains("Cardinality"), "{evaluation}");
    assert!(evaluation.contains("Quality: 100.0%"), "{evaluation}");
}
