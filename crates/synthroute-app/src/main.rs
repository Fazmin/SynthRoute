#![cfg_attr(not(test), windows_subsystem = "windows")]

use std::path::PathBuf;

use synthroute_app::SynthRouteApp;
use synthroute_store::Store;

/// Where the app keeps its database and generated files. `SYNTHROUTE_DATA_DIR`
/// overrides the default, for keeping separate workspaces or trying things out.
fn data_folder() -> PathBuf {
    if let Some(folder) = std::env::var_os("SYNTHROUTE_DATA_DIR") {
        return PathBuf::from(folder);
    }
    directories::ProjectDirs::from("", "", "SynthRoute").map_or_else(
        || PathBuf::from("synthroute-data"),
        |dirs| dirs.data_dir().to_path_buf(),
    )
}

fn main() -> eframe::Result {
    let folder = data_folder();
    let opened = std::fs::create_dir_all(&folder)
        .map_err(|error| error.to_string())
        .and_then(|()| {
            Store::open(folder.join("synthroute.sqlite")).map_err(|error| error.to_string())
        });
    let store = match opened {
        Ok(store) => store,
        Err(error) => {
            eprintln!(
                "Couldn't open the app's database in {}: {error}",
                folder.display()
            );
            std::process::exit(1);
        }
    };
    let app = match SynthRouteApp::new(store, folder) {
        Ok(app) => app,
        Err(error) => {
            eprintln!("Couldn't start: {error}");
            std::process::exit(1);
        }
    };
    if app.settings.threads > 0 {
        // Only fails if the pool already exists, which can't happen this early.
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(app.settings.threads)
            .build_global();
    }
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("SynthRoute")
            .with_inner_size([1280.0, 820.0])
            .with_min_inner_size([980.0, 620.0])
            .with_drag_and_drop(true),
        ..eframe::NativeOptions::default()
    };
    eframe::run_native("SynthRoute", options, Box::new(|_| Ok(Box::new(app))))
}
