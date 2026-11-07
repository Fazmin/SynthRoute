//! Choose a model and train it.

use egui::{RichText, Ui};
use synthroute::{CategoryEncoding, DistributionKind, Sdtype};

use crate::app::SynthRouteApp;
use crate::state::{ModelChoice, ModelHandle, Project, Screen};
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

/// The column shapes this model allows.
fn shapes_for(model: ModelChoice) -> Vec<DistributionKind> {
    DistributionKind::ALL
        .iter()
        .copied()
        .filter(|kind| model.allows_kernel_density() || *kind != DistributionKind::GaussianKde)
        .collect()
}

fn copula_settings(ui: &mut Ui, project: &mut Project) {
    let active = project.active_table_name().unwrap_or_default();
    let names: Vec<String> = project.metadata.tables.keys().cloned().collect();
    let Some(meta) = project.metadata.tables.get(&active).cloned() else {
        return;
    };
    let model = project.train.model;
    let shapes = shapes_for(model);
    let settings = &mut project.train;
    if !model.allows_kernel_density()
        && settings.default_distribution == DistributionKind::GaussianKde
    {
        settings.default_distribution = DistributionKind::Beta;
    }
    ui.horizontal(|ui| {
        let name = ui.label("Default column shape");
        egui::ComboBox::from_id_salt("default-distribution")
            .selected_text(settings.default_distribution.name())
            .show_ui(ui, |ui| {
                for kind in &shapes {
                    ui.selectable_value(&mut settings.default_distribution, *kind, kind.name());
                }
            })
            .response
            .labelled_by(name.id);
    });
    let mut choose_table = None;
    egui::CollapsingHeader::new("Set a shape or encoding per column").show(ui, |ui| {
        if names.len() > 1 {
            ui.horizontal_wrapped(|ui| {
                for name in &names {
                    if ui.selectable_label(*name == active, name).clicked() {
                        choose_table = Some(name.clone());
                    }
                }
            });
        }
        if model.allows_kernel_density() {
            muted(
                ui,
                "Kernel density follows unusual shapes most closely, and takes longest.",
            );
        }
        let distributions = settings
            .numerical_distributions
            .entry(active.clone())
            .or_default();
        let encodings = settings
            .category_encodings
            .entry(active.clone())
            .or_default();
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
                        let mut current = distributions.get(name).copied();
                        let shown =
                            current.map_or("Default".to_string(), |kind| kind.name().to_string());
                        egui::ComboBox::from_id_salt(format!("dist-{active}-{name}"))
                            .selected_text(shown)
                            .show_ui(ui, |ui| {
                                ui.selectable_value(&mut current, None, "Default");
                                for kind in &shapes {
                                    ui.selectable_value(&mut current, Some(*kind), kind.name());
                                }
                            })
                            .response
                            .labelled_by(column_name.id);
                        match current {
                            Some(kind) => {
                                distributions.insert(name.clone(), kind);
                            }
                            None => {
                                distributions.remove(name);
                            }
                        }
                        ui.end_row();
                    } else if column.sdtype.is_discrete() {
                        let column_name = ui.label(name);
                        let mut current = encodings
                            .get(name)
                            .copied()
                            .unwrap_or(CategoryEncoding::Uniform);
                        egui::ComboBox::from_id_salt(format!("enc-{active}-{name}"))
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
                            encodings.remove(name);
                        } else {
                            encodings.insert(name.clone(), current);
                        }
                        ui.end_row();
                    }
                }
            });
    });
    if let Some(name) = choose_table {
        project.active_table = Some(name);
    }
}

fn common_settings(ui: &mut Ui, project: &mut Project) {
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
    let model = project.train.model;
    let settings = &mut project.train;
    ui.checkbox(
        &mut settings.enforce_min_max,
        "Keep numbers inside the real range",
    );
    ui.checkbox(
        &mut settings.enforce_rounding,
        "Match the real number of decimal places",
    );
    if model.supports_holdout() {
        ui.horizontal(|ui| {
            labeled(ui, "Hold back", |ui| {
                ui.add(
                    egui::Slider::new(&mut settings.holdout_share, 0.0..=0.5)
                        .custom_formatter(|value, _| format!("{:.0}%", value * 100.0)),
                )
            });
            muted(ui, "of rows, to test whether the model memorized its data.");
        });
    }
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
    if model == ModelChoice::MultiTable {
        ui.add_space(4.0);
        ui.checkbox(
            &mut settings.share_child_correlation,
            "Share one correlation across each table's children",
        );
        muted(
            ui,
            "This needs far fewer columns, and gives up how correlations differ between parents. Try it if training stops at the column limit.",
        );
        ui.horizontal(|ui| {
            labeled(ui, "Column limit", |ui| {
                ui.add(egui::DragValue::new(&mut settings.max_extended_columns).range(10..=20_000))
            });
            muted(ui, "Higher limits use much more memory and time.");
        });
    }
    if !sensitive.is_empty() {
        ui.add_space(4.0);
        ui.label(format!(
            "Keep repeats in these columns of {active}, with fake values:"
        ));
        muted(
            ui,
            "Each real value always maps to the same fake one, so frequencies and links survive.",
        );
        let chosen = settings
            .pseudo_anonymized
            .entry(active.clone())
            .or_default();
        ui.horizontal_wrapped(|ui| {
            for column in &sensitive {
                let mut ticked = chosen.contains(column);
                if ui.checkbox(&mut ticked, column).changed() {
                    if ticked {
                        chosen.insert(column.clone());
                    } else {
                        chosen.remove(column);
                    }
                }
            }
        });
    }
}

fn current_model_section(ui: &mut Ui, project: &Project, export: &mut bool) {
    let palette = Palette::of(ui.ctx());
    let Some(model) = &project.model else { return };
    section(ui, "Current model");
    ui.label(format!(
        "{} trained on {} rows, with {} rows held back.",
        model.handle.name(),
        model.train_rows(),
        model.holdout_rows(),
    ));
    ui.label(
        RichText::new(
            "Model files can contain values from your data, such as categories and ranges, and aren't encrypted.",
        )
        .color(palette.muted),
    );
    if ui.button("Save a copy of the model").clicked() {
        *export = true;
    }
    let active = project.active_table_name().unwrap_or_default();
    let learned = match &model.handle {
        ModelHandle::Single(synthesizer) => synthesizer.learned_distributions(),
        ModelHandle::Multi(synthesizer) => synthesizer.learned_distributions(&active),
    };
    if let Ok(learned) = learned
        && !learned.is_empty()
    {
        egui::CollapsingHeader::new(format!("What each column of {active} learned")).show(
            ui,
            |ui| {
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
            },
        );
    }
}

pub fn show(app: &mut SynthRouteApp, ui: &mut Ui) {
    screen_header(
        ui,
        "Train",
        "Teach a model the patterns in your data. It can then generate as many new rows as you need.",
    );
    let blocker = app.training_blocker();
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
    project.settle_model_choice();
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
    for choice in ModelChoice::available(project.tables.len()) {
        ui.radio_value(
            &mut project.train.model,
            *choice,
            RichText::new(choice.title()).strong(),
        );
        ui.indent(("model", choice.title()), |ui| {
            muted(ui, choice.description());
        });
    }
    ui.add_space(4.0);
    copula_settings(ui, project);
    egui::CollapsingHeader::new("More settings")
        .default_open(false)
        .show(ui, |ui| {
            common_settings(ui, project);
        });

    let mut export = false;
    current_model_section(ui, project, &mut export);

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
