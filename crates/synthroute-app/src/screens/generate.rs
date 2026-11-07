//! Generate new rows, optionally with some values fixed.

use egui::Ui;

use crate::app::SynthRouteApp;
use crate::state::{ConditionRow, Screen};
use crate::widgets::{
    Tone, empty_state, labeled, muted, primary_button, screen_header, section, table_preview,
};

pub fn show(app: &mut SynthRouteApp, ui: &mut Ui) {
    screen_header(
        ui,
        "Generate",
        "Make new rows from the trained model. Scoring follows automatically.",
    );
    let Some(project) = app.project.as_mut() else {
        return;
    };
    let Some(model) = &project.model else {
        empty_state(
            ui,
            "No model yet",
            "Train a model on the Train step, then come back to generate rows.",
        );
        return;
    };
    let metadata = model.synthesizer.metadata();
    let modeled: Vec<String> = metadata
        .only_table()
        .map(|(_, meta)| {
            meta.columns
                .iter()
                .filter(|(name, column)| {
                    !meta.is_key(name)
                        && (column.sdtype.is_continuous() || column.sdtype.is_discrete())
                })
                .map(|(name, _)| name.clone())
                .collect()
        })
        .unwrap_or_default();

    let settings = &mut project.generate;
    ui.horizontal(|ui| {
        labeled(ui, "Rows", |ui| {
            ui.add(
                egui::DragValue::new(&mut settings.rows)
                    .range(1..=100_000_000)
                    .speed(10),
            )
        });
        labeled(ui, "Seed", |ui| {
            ui.add(egui::DragValue::new(&mut settings.seed))
        });
    });
    egui::CollapsingHeader::new("More settings").show(ui, |ui| {
        ui.horizontal(|ui| {
            labeled(ui, "Batch size", |ui| {
                ui.add(egui::DragValue::new(&mut settings.batch_size))
            });
            muted(
                ui,
                "0 draws everything at once. Smaller batches show progress on large jobs.",
            );
        });
        ui.horizontal(|ui| {
            labeled(ui, "Tries per batch", |ui| {
                ui.add(egui::DragValue::new(&mut settings.max_tries).range(1..=100_000))
            });
            muted(ui, "Rare values and strict rules can take more tries.");
        });
    });

    section(ui, "Fix some values");
    muted(
        ui,
        "Generate only rows with these values. The other columns follow the patterns the model learned.",
    );
    let mut remove = None;
    for (index, row) in settings.conditions.iter_mut().enumerate() {
        ui.horizontal(|ui| {
            let column_name = ui.label("Column");
            egui::ComboBox::from_id_salt(("condition", index))
                .selected_text(if row.column.is_empty() {
                    "Choose a column"
                } else {
                    row.column.as_str()
                })
                .show_ui(ui, |ui| {
                    for column in &modeled {
                        ui.selectable_value(&mut row.column, column.clone(), column);
                    }
                })
                .response
                .labelled_by(column_name.id);
            labeled(ui, "Value", |ui| {
                ui.add(egui::TextEdit::singleline(&mut row.value).desired_width(180.0))
            });
            if ui.small_button("Remove").clicked() {
                remove = Some(index);
            }
        });
    }
    if let Some(index) = remove {
        settings.conditions.remove(index);
    }
    if ui.button("Add a fixed value").clicked() {
        settings.conditions.push(ConditionRow::default());
    }

    if let Some(table) = &project.synthetic {
        section(ui, "Generated rows");
        muted(
            ui,
            &format!(
                "{} rows. New values, not copies of real rows.",
                table.nrows()
            ),
        );
        ui.add_space(2.0);
        table_preview(ui, "synthetic-preview", table, 300.0);
    }
}

/// The generate screen's pinned actions.
pub fn actions(app: &mut SynthRouteApp, ui: &mut Ui) {
    if primary_button(ui, "Generate rows", !app.is_busy()).clicked() {
        app.save_project();
        app.generate();
    }
    let Some(project) = app.project.as_ref() else {
        return;
    };
    let (scored, generated) = (project.scores.is_some(), project.synthetic.is_some());
    if scored && primary_button(ui, "See the scores", true).clicked() {
        app.screen = Screen::Evaluate;
    }
    if generated
        && ui.button("Save as CSV").clicked()
        && let Some(path) = rfd::FileDialog::new()
            .add_filter("CSV", &["csv"])
            .set_file_name("synthetic.csv")
            .save_file()
        && let Err(error) = app.export_synthetic(&path)
    {
        app.notify(Tone::Bad, error.to_string());
    }
}
