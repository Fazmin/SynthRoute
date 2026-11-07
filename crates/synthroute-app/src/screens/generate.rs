//! Generate new rows, optionally with some values fixed.

use egui::Ui;

use crate::app::SynthRouteApp;
use crate::state::{ConditionRow, ModelHandle, Screen};
use crate::widgets::{
    Tone, empty_state, labeled, muted, primary_button, screen_header, section, table_preview,
};

fn single_table_settings(ui: &mut Ui, project: &mut crate::state::Project, modeled: &[String]) {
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

    fixed_values(
        ui,
        settings,
        modeled,
        "Fix some values",
        "Generate only rows with these values. The other columns follow the patterns the model learned.",
    );
}

/// The list of columns held at a value while generating.
fn fixed_values(
    ui: &mut Ui,
    settings: &mut crate::state::GenerateSettings,
    columns: &[String],
    title: &str,
    explanation: &str,
) {
    section(ui, title);
    muted(ui, explanation);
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
                    for column in columns {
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
}

fn sequence_settings(ui: &mut Ui, project: &mut crate::state::Project, context: &[String]) {
    let settings = &mut project.generate;
    ui.horizontal(|ui| {
        labeled(ui, "Sequences", |ui| {
            ui.add(
                egui::DragValue::new(&mut settings.sequences)
                    .range(0..=10_000_000)
                    .speed(5),
            )
        });
        muted(ui, "0 makes as many as the real data.");
    });
    ui.horizontal(|ui| {
        labeled(ui, "Length", |ui| {
            ui.add(egui::DragValue::new(&mut settings.sequence_length).range(0..=1_000_000))
        });
        muted(ui, "0 lets the model decide each sequence's length.");
    });
    ui.horizontal(|ui| {
        labeled(ui, "Seed", |ui| {
            ui.add(egui::DragValue::new(&mut settings.seed))
        });
    });
    if !context.is_empty() {
        fixed_values(
            ui,
            settings,
            context,
            "Fix a sequence's details",
            "Every sequence gets these values, and its rows follow what the model learned about them.",
        );
    }
}

fn linked_table_settings(ui: &mut Ui, project: &mut crate::state::Project) {
    let settings = &mut project.generate;
    ui.horizontal(|ui| {
        labeled(ui, "Scale", |ui| {
            ui.add(
                egui::DragValue::new(&mut settings.scale)
                    .range(0.01..=1000.0)
                    .speed(0.05),
            )
        });
        muted(
            ui,
            "1 makes as many top-level rows as the real data. Child rows follow from their parents.",
        );
    });
    ui.horizontal(|ui| {
        labeled(ui, "Seed", |ui| {
            ui.add(egui::DragValue::new(&mut settings.seed))
        });
    });
}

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
    let handle = model.handle.clone();
    match &handle {
        ModelHandle::Single(_) => {
            let metadata = handle.metadata();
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
            single_table_settings(ui, project, &modeled);
        }
        ModelHandle::Multi(_) => linked_table_settings(ui, project),
        ModelHandle::Sequential(model) => {
            let context = model.context_columns().to_vec();
            sequence_settings(ui, project, &context);
        }
    }

    if let Some(data) = &project.synthetic {
        section(ui, "Generated rows");
        muted(ui, &format!("{} rows.", project.synthetic_rows()));
        let names: Vec<String> = data.keys().cloned().collect();
        let active = project
            .active_table_name()
            .filter(|name| data.contains_key(name))
            .or_else(|| names.first().cloned())
            .unwrap_or_default();
        let mut choose = None;
        if names.len() > 1 {
            ui.horizontal_wrapped(|ui| {
                for name in &names {
                    if ui.selectable_label(*name == active, name).clicked() {
                        choose = Some(name.clone());
                    }
                }
            });
        }
        ui.add_space(2.0);
        if let Some(table) = data.get(&active) {
            table_preview(ui, &format!("synthetic-{active}"), table, 300.0);
        }
        if let Some(name) = choose {
            project.active_table = Some(name);
        }
    }
}

/// The generate screen's pinned actions.
pub fn actions(app: &mut SynthRouteApp, ui: &mut Ui) {
    // Once there are scores, reading them is the next step, not generating again.
    let scored = app.project.as_ref().is_some_and(|p| p.scores.is_some());
    let free = !app.is_busy();
    let generate = if scored {
        ui.add_enabled(free, egui::Button::new("Generate rows"))
    } else {
        primary_button(ui, "Generate rows", free)
    };
    if generate.clicked() {
        app.save_project();
        app.generate();
    }
    let Some(project) = app.project.as_ref() else {
        return;
    };
    let generated = project.synthetic.is_some();
    let single_table = project
        .synthetic
        .as_ref()
        .filter(|data| data.len() == 1)
        .and_then(|data| data.keys().next().cloned());
    if scored && primary_button(ui, "See the scores", true).clicked() {
        app.screen = Screen::Evaluate;
    }
    if !generated {
        return;
    }
    match single_table {
        Some(table) => {
            if ui.button("Save as CSV").clicked()
                && let Some(path) = rfd::FileDialog::new()
                    .add_filter("CSV", &["csv"])
                    .set_file_name(format!("{table}-synthetic.csv"))
                    .save_file()
                && let Err(error) = app.export_synthetic_table(&table, &path)
            {
                app.notify(Tone::Bad, error.to_string());
            }
        }
        None => {
            if ui.button("Save as CSV files").clicked()
                && let Some(folder) = rfd::FileDialog::new().pick_folder()
                && let Err(error) = app.export_synthetic_folder(&folder)
            {
                app.notify(Tone::Bad, error.to_string());
            }
        }
    }
}
