//! Generate new rows, optionally with some values fixed.

use std::collections::BTreeMap;

use egui::Ui;

use crate::app::SynthRouteApp;
use crate::state::{ConditionRow, ModelHandle, RebalanceSettings, Screen};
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

    if settings.rebalance.is_some() {
        return;
    }
    fixed_values(
        ui,
        settings,
        modeled,
        "Fix some values",
        "Generate only rows with these values. The other columns follow the patterns the model learned.",
    );
}

/// Sliders for a category column's shares. Starts from the real data's shares.
fn rebalance_settings(ui: &mut Ui, project: &mut crate::state::Project, categories: &[String]) {
    let active = project.active_table_name().unwrap_or_default();
    section(ui, "Change category shares");
    muted(
        ui,
        "Choose how often each category appears. Each category's rows keep the patterns the model learned for it.",
    );
    let current = project
        .generate
        .rebalance
        .as_ref()
        .map(|r| r.column.clone());
    let mut chosen = current.clone();
    ui.horizontal(|ui| {
        let name = ui.label("Column");
        egui::ComboBox::from_id_salt("rebalance-column")
            .selected_text(current.as_deref().unwrap_or("Keep the real shares"))
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut chosen, None, "Keep the real shares");
                for column in categories {
                    ui.selectable_value(&mut chosen, Some(column.clone()), column);
                }
            })
            .response
            .labelled_by(name.id);
    });
    if chosen != current {
        project.generate.rebalance = chosen.map(|column| RebalanceSettings {
            shares: project
                .tables
                .get(&active)
                .map(|loaded| real_shares(&loaded.table, &column))
                .unwrap_or_default(),
            column,
        });
    }
    if let Some(rebalance) = &mut project.generate.rebalance {
        let total: f64 = rebalance.shares.values().sum();
        egui::Grid::new("rebalance-shares")
            .num_columns(2)
            .spacing([12.0, 4.0])
            .show(ui, |ui| {
                for (category, share) in &mut rebalance.shares {
                    let name = ui.label(category);
                    ui.add(
                        egui::Slider::new(share, 0.0..=1.0)
                            .custom_formatter(|value, _| format!("{:.0}%", value * 100.0)),
                    )
                    .labelled_by(name.id);
                    ui.end_row();
                }
            });
        if (total - 1.0).abs() > 0.005 {
            muted(
                ui,
                &format!(
                    "These add up to {:.0}%, so they'll be scaled to 100%.",
                    total * 100.0
                ),
            );
        }
    }
}

/// Each category's share of a column, ignoring missing values.
fn real_shares(table: &synthroute::Table, column: &str) -> BTreeMap<String, f64> {
    let mut counts: BTreeMap<String, f64> = BTreeMap::new();
    if let Ok(found) = table.column(column) {
        for label in found.data.as_labels().into_iter().flatten() {
            *counts.entry(label).or_default() += 1.0;
        }
    }
    let total: f64 = counts.values().sum();
    if total > 0.0 {
        counts.values_mut().for_each(|count| *count /= total);
    }
    counts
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
            let categories: Vec<String> = metadata
                .only_table()
                .map(|(_, meta)| {
                    meta.columns
                        .iter()
                        .filter(|(name, column)| !meta.is_key(name) && column.sdtype.is_discrete())
                        .map(|(name, _)| name.clone())
                        .collect()
                })
                .unwrap_or_default();
            single_table_settings(ui, project, &modeled);
            if !categories.is_empty() {
                rebalance_settings(ui, project, &categories);
            }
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
    let save_database = ui.button("Save as SQLite").clicked();
    if save_database
        && let Some(path) = rfd::FileDialog::new()
            .add_filter("SQLite database", &["sqlite"])
            .set_file_name("synthetic.sqlite")
            .save_file()
        && let Err(error) = app.export_synthetic_database(&path)
    {
        app.notify(Tone::Bad, error.to_string());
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
