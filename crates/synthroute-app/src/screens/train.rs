//! Choose a model and train it.

use egui::{RichText, Ui};
use synthroute::{CategoryEncoding, DistributionKind, Sdtype};

use crate::app::SynthRouteApp;
use crate::state::{ModelChoice, Screen};
use crate::theme::Palette;
use crate::widgets::{
    Tone, empty_state, labeled, message, muted, primary_button, screen_header, section,
};

fn encoding_label(encoding: CategoryEncoding) -> &'static str {
    match encoding {
        CategoryEncoding::Uniform => "Uniform (default)",
        CategoryEncoding::Label => "Label",
        CategoryEncoding::OneHot => "One-hot",
    }
}

fn distribution_picker(ui: &mut Ui, id: &str, label: egui::Id, value: &mut DistributionKind) {
    egui::ComboBox::from_id_salt(id)
        .selected_text(value.name())
        .show_ui(ui, |ui| {
            for kind in DistributionKind::ALL {
                ui.selectable_value(value, kind, kind.name());
            }
        })
        .response
        .labelled_by(label);
}

fn copula_settings(ui: &mut Ui, project: &mut crate::state::Project) {
    let active = project.active_table_name().unwrap_or_default();
    let Some(meta) = project.metadata.tables.get(&active).cloned() else {
        return;
    };
    let settings = &mut project.train;
    ui.horizontal(|ui| {
        let name = ui.label("Default column shape");
        distribution_picker(
            ui,
            "default-distribution",
            name.id,
            &mut settings.default_distribution,
        );
    });
    egui::CollapsingHeader::new("Set a shape or encoding per column").show(ui, |ui| {
        muted(
            ui,
            "Kernel density follows unusual shapes most closely, and takes longest.",
        );
        egui::Grid::new("column-settings")
            .num_columns(2)
            .spacing([18.0, 4.0])
            .show(ui, |ui| {
                for (name, column) in &meta.columns {
                    if meta.is_key(name) {
                        continue;
                    }
                    if column.sdtype.is_continuous() {
                        let column_name = ui.label(name);
                        let mut current = settings.numerical_distributions.get(name).copied();
                        let shown =
                            current.map_or("Default".to_string(), |kind| kind.name().to_string());
                        egui::ComboBox::from_id_salt(format!("dist-{name}"))
                            .selected_text(shown)
                            .show_ui(ui, |ui| {
                                ui.selectable_value(&mut current, None, "Default");
                                for kind in DistributionKind::ALL {
                                    ui.selectable_value(&mut current, Some(kind), kind.name());
                                }
                            })
                            .response
                            .labelled_by(column_name.id);
                        match current {
                            Some(kind) => {
                                settings.numerical_distributions.insert(name.clone(), kind);
                            }
                            None => {
                                settings.numerical_distributions.remove(name);
                            }
                        }
                        ui.end_row();
                    } else if column.sdtype.is_discrete() {
                        let column_name = ui.label(name);
                        let mut current = settings
                            .category_encodings
                            .get(name)
                            .copied()
                            .unwrap_or(CategoryEncoding::Uniform);
                        egui::ComboBox::from_id_salt(format!("enc-{name}"))
                            .selected_text(encoding_label(current))
                            .show_ui(ui, |ui| {
                                for encoding in [
                                    CategoryEncoding::Uniform,
                                    CategoryEncoding::Label,
                                    CategoryEncoding::OneHot,
                                ] {
                                    ui.selectable_value(
                                        &mut current,
                                        encoding,
                                        encoding_label(encoding),
                                    );
                                }
                            })
                            .response
                            .labelled_by(column_name.id);
                        if current == CategoryEncoding::Uniform {
                            settings.category_encodings.remove(name);
                        } else {
                            settings.category_encodings.insert(name.clone(), current);
                        }
                        ui.end_row();
                    }
                }
            });
    });
}

fn common_settings(ui: &mut Ui, project: &mut crate::state::Project) {
    let active = project.active_table_name().unwrap_or_default();
    let sensitive: Vec<String> = project
        .metadata
        .tables
        .get(&active)
        .map(|meta| {
            meta.columns
                .iter()
                .filter(|(_, column)| {
                    column.is_sensitive() && matches!(column.sdtype, Sdtype::Semantic(_))
                })
                .map(|(name, _)| name.clone())
                .collect()
        })
        .unwrap_or_default();
    let settings = &mut project.train;
    ui.checkbox(
        &mut settings.enforce_min_max,
        "Keep numbers inside the real range",
    );
    ui.checkbox(
        &mut settings.enforce_rounding,
        "Match the real number of decimal places",
    );
    ui.horizontal(|ui| {
        labeled(ui, "Hold back", |ui| {
            ui.add(
                egui::Slider::new(&mut settings.holdout_share, 0.0..=0.5)
                    .custom_formatter(|value, _| format!("{:.0}%", value * 100.0)),
            )
        });
        muted(ui, "of rows, to test whether the model memorized its data.");
    });
    ui.horizontal(|ui| {
        labeled(ui, "Seed", |ui| {
            ui.add(egui::DragValue::new(&mut settings.seed))
        });
        muted(ui, "The same data, settings and seed give the same model.");
    });
    ui.horizontal(|ui| {
        labeled(ui, "Locales for fake values", |ui| {
            ui.add(egui::TextEdit::singleline(&mut settings.locales).desired_width(180.0))
        });
        muted(ui, "Like en_US, fr_CA");
    });
    if !sensitive.is_empty() {
        ui.add_space(4.0);
        ui.label("Keep repeats in these columns, with fake values:");
        muted(
            ui,
            "Each real value always maps to the same fake one, so frequencies and links survive.",
        );
        ui.horizontal_wrapped(|ui| {
            for column in &sensitive {
                let mut ticked = settings.pseudo_anonymized.contains(column);
                if ui.checkbox(&mut ticked, column).changed() {
                    if ticked {
                        settings.pseudo_anonymized.insert(column.clone());
                    } else {
                        settings.pseudo_anonymized.remove(column);
                    }
                }
            }
        });
    }
}

pub fn show(app: &mut SynthRouteApp, ui: &mut Ui) {
    screen_header(
        ui,
        "Train",
        "Teach a model the patterns in your data. It can then generate as many new rows as you need.",
    );
    let blocker = app.training_blocker();
    let palette = Palette::of(ui.ctx());
    let Some(project) = app.project.as_mut() else {
        return;
    };
    if !project.has_data() {
        empty_state(
            ui,
            "No tables yet",
            "Add a table on the Data step, then come back to train a model.",
        );
        return;
    }
    if let Some(blocker) = &blocker {
        message(ui, Tone::Warn, blocker);
        ui.add_space(6.0);
    }
    if project.model_is_stale {
        message(
            ui,
            Tone::Warn,
            "The schema, rules or data changed after this model was trained. Train again to apply the changes.",
        );
        ui.add_space(6.0);
    }

    section(ui, "Model");
    for choice in ModelChoice::ALL {
        ui.radio_value(
            &mut project.train.model,
            choice,
            RichText::new(choice.title()).strong(),
        );
        ui.indent(("model", choice.title()), |ui| {
            muted(ui, choice.description());
        });
    }
    ui.add_space(4.0);
    if project.train.model == ModelChoice::GaussianCopula {
        copula_settings(ui, project);
    }
    egui::CollapsingHeader::new("More settings")
        .default_open(false)
        .show(ui, |ui| {
            common_settings(ui, project);
        });

    let mut export = false;
    if let Some(model) = &project.model {
        section(ui, "Current model");
        ui.label(format!(
            "{} trained on {} rows, with {} rows held back.",
            model.synthesizer.parameters().name(),
            model.train.nrows(),
            model.holdout.as_ref().map_or(0, synthroute::Table::nrows),
        ));
        ui.label(RichText::new("Model files can contain values from your data, such as categories and ranges, and aren't encrypted.").color(palette.muted));
        if ui.button("Save a copy of the model").clicked() {
            export = true;
        }
        if let Ok(learned) = model.synthesizer.learned_distributions()
            && !learned.is_empty()
        {
            egui::CollapsingHeader::new("What each column learned").show(ui, |ui| {
                egui::Grid::new("learned")
                    .num_columns(3)
                    .striped(true)
                    .spacing([18.0, 4.0])
                    .show(ui, |ui| {
                        ui.label(RichText::new("Column").strong());
                        ui.label(RichText::new("Shape").strong());
                        ui.label(RichText::new("Parameters").strong());
                        ui.end_row();
                        for (name, distribution) in &learned {
                            ui.label(name);
                            ui.label(&distribution.distribution);
                            let parameters: Vec<String> = distribution
                                .parameters
                                .iter()
                                .map(|(key, value)| format!("{key} {value:.3}"))
                                .collect();
                            ui.label(RichText::new(parameters.join(", ")).monospace());
                            ui.end_row();
                        }
                    });
            });
        }
    }

    if export
        && let Some(path) = rfd::FileDialog::new()
            .add_filter("SynthRoute model", &["srm"])
            .set_file_name("model.srm")
            .save_file()
        && let Err(error) = app.export_model(&path)
    {
        app.notify(Tone::Bad, error.to_string());
    }
}

/// The train screen's pinned actions.
pub fn actions(app: &mut SynthRouteApp, ui: &mut Ui) {
    let ready = !app.is_busy() && app.training_blocker().is_none();
    if primary_button(ui, "Train model", ready).clicked() {
        app.save_project();
        app.train();
    }
    let trained = app
        .project
        .as_ref()
        .is_some_and(|project| project.model.is_some() && !project.model_is_stale);
    if trained && primary_button(ui, "Next: generate rows", true).clicked() {
        app.save_project();
        app.screen = Screen::Generate;
    }
}
