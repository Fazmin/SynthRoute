//! Everything that's been run in this project.

use egui::{RichText, Ui};
use synthroute_store::RunStatus;

use crate::app::SynthRouteApp;
use crate::theme::Palette;
use crate::widgets::{Tone, empty_state, screen_header, tag};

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
    egui::Grid::new("runs")
        .num_columns(4)
        .striped(true)
        .spacing([18.0, 5.0])
        .show(ui, |ui| {
            ui.label(RichText::new("Started (UTC)").strong());
            ui.label(RichText::new("Step").strong());
            ui.label(RichText::new("Status").strong());
            ui.label(RichText::new("Result").strong());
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
                ui.end_row();
            }
        });
}
