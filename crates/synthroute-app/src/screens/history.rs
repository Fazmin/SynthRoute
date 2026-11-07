//! Everything that's been run in this project.

use egui::{RichText, Ui};
use synthroute_store::RunStatus;

use crate::app::SynthRouteApp;
use crate::theme::Palette;
use crate::widgets::{Tone, empty_state, muted, screen_header, tag};

pub fn show(app: &mut SynthRouteApp, ui: &mut Ui) {
    screen_header(
        ui,
        "History",
        "Every model trained and dataset generated in this project.",
    );
    let palette = Palette::of(ui.ctx());
    if app.runs.is_empty() {
        empty_state(
            ui,
            "Nothing has run yet",
            "Add data and train a model, and each step will be listed here.",
        );
        return;
    }
    let (mut again, mut save) = (None, None);
    let busy = app.is_busy();
    egui::Grid::new("runs")
        .num_columns(5)
        .striped(true)
        .spacing([18.0, 5.0])
        .show(ui, |ui| {
            ui.label(RichText::new("Started (UTC)").strong());
            ui.label(RichText::new("Step").strong());
            ui.label(RichText::new("Status").strong());
            ui.label(RichText::new("Result").strong());
            ui.label("");
            ui.end_row();
            for run in &app.runs {
                ui.label(super::format_time(run.started_at));
                ui.label(run.kind.replace('_', " "));
                let tone = match run.status {
                    RunStatus::Succeeded => Tone::Good,
                    RunStatus::Failed => Tone::Bad,
                    RunStatus::Cancelled | RunStatus::Running => Tone::Note,
                };
                tag(ui, run.status.label(), tone.color(&palette));
                ui.label(&run.summary);
                // Runs that made rows carry the recipe that repeats them.
                if run.result_json.len() > 2 {
                    ui.horizontal(|ui| {
                        if ui
                            .add_enabled(!busy, egui::Button::new("Run again"))
                            .clicked()
                        {
                            again = Some(run.result_json.clone());
                        }
                        if ui.button("Save recipe").clicked() {
                            save = Some(run.result_json.clone());
                        }
                    });
                } else {
                    ui.label("");
                }
                ui.end_row();
            }
        });
    muted(
        ui,
        "A recipe records the data's fingerprint, the schema, rules, settings and seeds. Running it again checks that it makes exactly the same rows.",
    );
    if let Some(recipe) = again {
        app.rerun(&recipe);
    }
    if let Some(recipe) = save
        && let Some(path) = rfd::FileDialog::new()
            .add_filter("Recipe", &["json"])
            .set_file_name("recipe.json")
            .save_file()
        && let Err(error) = std::fs::write(&path, recipe)
    {
        app.notify(Tone::Bad, format!("Couldn't save the recipe: {error}"));
    }
}
