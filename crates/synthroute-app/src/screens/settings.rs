//! App-wide choices.

use egui::Ui;

use crate::app::{SynthRouteApp, ThemeChoice};
use crate::widgets::{labeled, muted, screen_header, section};

pub fn show(app: &mut SynthRouteApp, ui: &mut Ui) {
    screen_header(ui, "Settings", "These apply to every project.");

    section(ui, "Appearance");
    let mut chosen = app.settings.theme;
    ui.horizontal(|ui| {
        for choice in ThemeChoice::ALL {
            ui.radio_value(&mut chosen, choice, choice.label());
        }
    });
    if chosen != app.settings.theme {
        app.set_theme(chosen);
    }

    section(ui, "Speed");
    let mut changed = false;
    ui.horizontal(|ui| {
        changed |= labeled(ui, "Worker threads", |ui| {
            ui.add(egui::DragValue::new(&mut app.settings.threads).range(0..=512))
        })
        .changed();
        muted(
            ui,
            "0 uses every core. Takes effect the next time the app opens.",
        );
    });

    section(ui, "New projects");
    ui.horizontal(|ui| {
        changed |= labeled(ui, "Starting seed", |ui| {
            ui.add(egui::DragValue::new(&mut app.settings.default_seed))
        })
        .changed();
    });
    if changed {
        app.save_settings();
    }

    section(ui, "Where things are kept");
    ui.label(format!("{}", app.data_folder.display()));
    muted(
        ui,
        "Projects list your data files by path, without copying them. Trained models and generated rows are stored here, and they aren't encrypted.",
    );
}
