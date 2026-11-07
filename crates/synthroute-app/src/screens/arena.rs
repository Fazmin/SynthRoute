//! Compare models on the same data, and pick one.

use egui::{RichText, Ui};
use synthroute::arena::{ArenaOutcome, describe_duration};
use synthroute_eval::Risk;

use crate::app::SynthRouteApp;
use crate::state::{ModelChoice, Screen};
use crate::theme::Palette;
use crate::widgets::{
    Tone, empty_state, labeled, message, muted, primary_button, screen_header, section, tag,
};

/// The models the arena can compare.
const CONTENDERS: [ModelChoice; 4] = [
    ModelChoice::GaussianCopula,
    ModelChoice::Tvae,
    ModelChoice::Ctgan,
    ModelChoice::CopulaGan,
];

fn risk_tag(ui: &mut Ui, risk: Risk, palette: &Palette) {
    let (word, tone) = match risk {
        Risk::Low => ("No sign", Tone::Good),
        Risk::Medium => ("Some risk", Tone::Warn),
        Risk::High => ("High risk", Tone::Bad),
    };
    tag(ui, word, tone.color(palette));
}

pub fn show(app: &mut SynthRouteApp, ui: &mut Ui) {
    screen_header(
        ui,
        "Arena",
        "Train several models on the same rows, and see which suits this data best.",
    );
    let palette = Palette::of(ui.ctx());
    let blocker = app.arena_blocker();
    let Some(project) = app.project.as_mut() else {
        return;
    };
    if !project.has_data() {
        empty_state(
            ui,
            "No tables yet",
            "Add a table on the Data step, then come back to compare models.",
        );
        return;
    }
    if let Some(blocker) = &blocker {
        message(ui, Tone::Note, blocker);
        ui.add_space(6.0);
    }

    section(ui, "Models");
    let settings = &mut project.arena;
    ui.horizontal_wrapped(|ui| {
        for choice in CONTENDERS {
            let mut ticked = settings.models.contains(&choice);
            if ui.checkbox(&mut ticked, choice.title()).changed() {
                if ticked {
                    settings.models.insert(choice);
                } else {
                    settings.models.remove(&choice);
                }
            }
        }
    });
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        labeled(ui, "Epochs", |ui| {
            ui.add(egui::DragValue::new(&mut settings.epochs).range(1..=100_000))
        });
        muted(
            ui,
            "For the neural models. Fewer gives a quicker first look.",
        );
    });
    ui.horizontal(|ui| {
        labeled(ui, "Time limit", |ui| {
            ui.add(
                egui::DragValue::new(&mut settings.budget_minutes)
                    .range(0..=10_000)
                    .suffix(" min"),
            )
        });
        muted(
            ui,
            "0 for none. Models still running at the limit are stopped.",
        );
    });
    ui.horizontal(|ui| {
        labeled(ui, "Hold back", |ui| {
            ui.add(
                egui::Slider::new(&mut settings.holdout_share, 0.05..=0.5)
                    .custom_formatter(|value, _| format!("{:.0}%", value * 100.0)),
            )
        });
        muted(ui, "of rows, unseen by any model, to score them on.");
    });

    let Some(report) = project.arena_report.clone() else {
        return;
    };
    section(ui, "Results");
    message(ui, Tone::Note, &report.explanation);
    ui.add_space(6.0);
    let mut chosen = None;
    egui::Grid::new("arena-results")
        .num_columns(7)
        .striped(true)
        .spacing([18.0, 6.0])
        .show(ui, |ui| {
            for title in [
                "Model", "Quality", "Validity", "Privacy", "Time", "Score", "",
            ] {
                ui.label(RichText::new(title).strong());
            }
            ui.end_row();
            for entry in &report.entries {
                ui.label(&entry.name);
                match &entry.outcome {
                    ArenaOutcome::Scored(scores) => {
                        ui.label(format!("{:.0}%", scores.quality * 100.0));
                        ui.label(format!("{:.0}%", scores.validity * 100.0));
                        risk_tag(ui, scores.risk, &palette);
                        ui.label(describe_duration(
                            scores.fit_seconds + scores.sample_seconds,
                        ));
                        ui.label(format!("{:.0}", scores.overall * 100.0));
                        if ui.button(format!("Use {}", entry.name)).clicked() {
                            chosen = Some(entry.name.clone());
                        }
                    }
                    ArenaOutcome::Skipped(reason) | ArenaOutcome::Failed(reason) => {
                        ui.label(RichText::new(reason).color(palette.muted));
                    }
                }
                ui.end_row();
            }
        });
    muted(
        ui,
        "Quality is scored on the rows no model saw. A model that copies real rows can't rank first, whatever its other scores. Time depends on this computer, so it can vary between runs.",
    );
    if let Some(name) = chosen {
        if let Some(choice) = CONTENDERS.iter().find(|choice| choice.arena_name() == name) {
            project.train.model = *choice;
            project.apply_arena_epochs();
        }
        app.screen = Screen::Train;
    }
}

/// The arena screen's pinned actions.
pub fn actions(app: &mut SynthRouteApp, ui: &mut Ui) {
    let ready = !app.is_busy() && app.arena_blocker().is_none();
    if primary_button(ui, "Compare models", ready).clicked() {
        app.save_project();
        app.run_arena();
    }
}
