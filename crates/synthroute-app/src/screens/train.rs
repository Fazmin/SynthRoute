//! Choose a model and train it.

use egui::{RichText, Ui};
use egui_plot::{Legend, Line, Plot, PlotPoints, log_grid_spacer};
use synthroute::{CategoryEncoding, DistributionKind, LossSeries, Sdtype};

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
    let per_column = if model.uses_category_encodings() {
        "Set a shape or encoding per column"
    } else {
        "Set a shape per column"
    };
    egui::CollapsingHeader::new(per_column).show(ui, |ui| {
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
                    } else if column.sdtype.is_discrete() && model.uses_category_encodings() {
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

/// A display name for a loss, from what training reports.
fn loss_name(metric: &str) -> String {
    match metric {
        "generator loss" => "Generator".to_string(),
        "discriminator loss" => "Discriminator".to_string(),
        "loss" => "Loss".to_string(),
        other => other.to_string(),
    }
}

/// Losses by epoch: the same chart during training and after it. The generator takes the
/// route color, since it's what makes the synthetic rows.
fn loss_chart(ui: &mut Ui, series: &[(String, Vec<[f64; 2]>)], palette: &Palette) {
    let mut plot = Plot::new("training-loss");
    if series.len() > 1 {
        plot = plot.legend(Legend::default());
    }
    plot.height(180.0)
        .allow_drag(false)
        .allow_zoom(false)
        .allow_scroll(false)
        .allow_boxed_zoom(false)
        .show_grid(false)
        .x_axis_label("Epoch")
        .y_axis_label("Loss")
        // Ticks at powers of 10 can leave a range with no labels at all: step 10 too
        // tight to label, and no multiple of 100 inside it. Powers of 5 leave no such gap.
        .y_grid_spacer(log_grid_spacer(5))
        .show(ui, |plot| {
            for (name, points) in series {
                let color = if name == "Discriminator" {
                    palette.muted
                } else {
                    palette.route
                };
                let line: PlotPoints<'static> = points.clone().into();
                plot.line(Line::new(name.clone(), line).color(color).width(2.0));
            }
        });
}

/// One labeled row of a settings grid.
fn setting_row(ui: &mut Ui, name: &str, add: &mut dyn FnMut(&mut Ui) -> egui::Response) {
    let label = ui.label(name);
    add(ui).labelled_by(label.id);
    ui.end_row();
}

fn par_settings(ui: &mut Ui, project: &mut Project) {
    let active = project.active_table_name().unwrap_or_default();
    let columns: Vec<String> = project
        .metadata
        .tables
        .get(&active)
        .map(|meta| {
            meta.columns
                .iter()
                .filter(|(name, column)| {
                    !meta.is_key(name)
                        && meta.sequence_index.as_deref() != Some(name.as_str())
                        && (column.sdtype.is_continuous() || column.sdtype.is_discrete())
                })
                .map(|(name, _)| name.clone())
                .collect()
        })
        .unwrap_or_default();
    let par = &mut project.train.par;
    ui.horizontal(|ui| {
        labeled(ui, "Epochs", |ui| {
            ui.add(egui::DragValue::new(&mut par.epochs).range(1..=100_000))
        });
        muted(
            ui,
            "Passes through the data. More can learn finer patterns, and take longer.",
        );
    });
    ui.add_space(4.0);
    ui.label("Details that stay the same through a sequence:");
    let chosen = par.context.entry(active).or_default();
    ui.horizontal_wrapped(|ui| {
        for column in &columns {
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
    egui::CollapsingHeader::new("Network settings").show(ui, |ui| {
        egui::Grid::new("par-settings")
            .num_columns(2)
            .spacing([18.0, 4.0])
            .show(ui, |ui| {
                setting_row(ui, "Candidates per row", &mut |ui| {
                    ui.add(egui::DragValue::new(&mut par.sample_size).range(1..=1000))
                });
                setting_row(ui, "Segment size (0 for none)", &mut |ui| {
                    ui.add(egui::DragValue::new(&mut par.segment_size).range(0..=1_000_000))
                });
                setting_row(ui, "Hidden size", &mut |ui| {
                    ui.add(egui::DragValue::new(&mut par.hidden_size).range(1..=4096))
                });
                setting_row(ui, "Sequences per step", &mut |ui| {
                    ui.add(egui::DragValue::new(&mut par.batch_size).range(1..=100_000))
                });
                setting_row(ui, "Learning rate", &mut |ui| {
                    ui.add(
                        egui::DragValue::new(&mut par.learning_rate)
                            .speed(1e-4)
                            .range(1e-6..=1.0)
                            .max_decimals(6),
                    )
                });
            });
    });
}

fn ctgan_settings(ui: &mut Ui, project: &mut Project) {
    let ctgan = &mut project.train.ctgan;
    ui.horizontal(|ui| {
        labeled(ui, "Epochs", |ui| {
            ui.add(egui::DragValue::new(&mut ctgan.epochs).range(1..=100_000))
        });
        muted(
            ui,
            "Passes through the data. More can learn finer patterns, and take longer.",
        );
    });
    egui::CollapsingHeader::new("Network settings").show(ui, |ui| {
        ui.checkbox(
            &mut ctgan.log_frequency,
            "Give rare categories extra training",
        );
        egui::Grid::new("ctgan-settings")
            .num_columns(2)
            .spacing([18.0, 4.0])
            .show(ui, |ui| {
                setting_row(ui, "Batch size", &mut |ui| {
                    ui.add(egui::DragValue::new(&mut ctgan.batch_size).range(2..=1_000_000))
                });
                setting_row(ui, "Pack size", &mut |ui| {
                    ui.add(egui::DragValue::new(&mut ctgan.pac).range(1..=100))
                });
                setting_row(ui, "Noise size", &mut |ui| {
                    ui.add(egui::DragValue::new(&mut ctgan.embedding_dim).range(1..=4096))
                });
                setting_row(ui, "Generator layers", &mut |ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut ctgan.generator_layers)
                            .desired_width(120.0),
                    )
                });
                setting_row(ui, "Discriminator layers", &mut |ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut ctgan.discriminator_layers)
                            .desired_width(120.0),
                    )
                });
                setting_row(ui, "Discriminator steps", &mut |ui| {
                    ui.add(egui::DragValue::new(&mut ctgan.discriminator_steps).range(1..=20))
                });
                setting_row(ui, "Generator learning rate", &mut |ui| {
                    ui.add(
                        egui::DragValue::new(&mut ctgan.generator_learning_rate)
                            .speed(1e-5)
                            .range(1e-6..=1.0)
                            .max_decimals(6),
                    )
                });
                setting_row(ui, "Discriminator learning rate", &mut |ui| {
                    ui.add(
                        egui::DragValue::new(&mut ctgan.discriminator_learning_rate)
                            .speed(1e-5)
                            .range(1e-6..=1.0)
                            .max_decimals(6),
                    )
                });
                setting_row(ui, "Generator weight decay", &mut |ui| {
                    ui.add(
                        egui::DragValue::new(&mut ctgan.generator_decay)
                            .speed(1e-6)
                            .range(0.0..=1.0)
                            .max_decimals(7),
                    )
                });
                setting_row(ui, "Discriminator weight decay", &mut |ui| {
                    ui.add(
                        egui::DragValue::new(&mut ctgan.discriminator_decay)
                            .speed(1e-6)
                            .range(0.0..=1.0)
                            .max_decimals(7),
                    )
                });
            });
    });
}

fn tvae_settings(ui: &mut Ui, project: &mut Project) {
    let tvae = &mut project.train.tvae;
    ui.horizontal(|ui| {
        labeled(ui, "Epochs", |ui| {
            ui.add(egui::DragValue::new(&mut tvae.epochs).range(1..=100_000))
        });
        muted(
            ui,
            "Passes through the data. More can learn finer patterns, and take longer.",
        );
    });
    egui::CollapsingHeader::new("Network settings").show(ui, |ui| {
        egui::Grid::new("tvae-settings")
            .num_columns(2)
            .spacing([18.0, 4.0])
            .show(ui, |ui| {
                let row = setting_row;
                row(ui, "Batch size", &mut |ui| {
                    ui.add(egui::DragValue::new(&mut tvae.batch_size).range(1..=1_000_000))
                });
                row(ui, "Latent size", &mut |ui| {
                    ui.add(egui::DragValue::new(&mut tvae.latent_size).range(1..=4096))
                });
                row(ui, "Encoder layers", &mut |ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut tvae.encoder_layers).desired_width(120.0),
                    )
                });
                row(ui, "Decoder layers", &mut |ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut tvae.decoder_layers).desired_width(120.0),
                    )
                });
                row(ui, "Learning rate", &mut |ui| {
                    ui.add(
                        egui::DragValue::new(&mut tvae.learning_rate)
                            .speed(1e-4)
                            .range(1e-6..=1.0)
                            .max_decimals(6),
                    )
                });
                row(ui, "L2 scale", &mut |ui| {
                    ui.add(
                        egui::DragValue::new(&mut tvae.l2scale)
                            .speed(1e-6)
                            .range(0.0..=1.0)
                            .max_decimals(7),
                    )
                });
                row(ui, "Reconstruction weight", &mut |ui| {
                    ui.add(
                        egui::DragValue::new(&mut tvae.loss_factor)
                            .speed(0.1)
                            .range(0.01..=1000.0),
                    )
                });
            });
    });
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
    let rounding = if model == ModelChoice::Tvae {
        &mut settings.tvae.enforce_rounding
    } else {
        &mut settings.enforce_rounding
    };
    ui.checkbox(rounding, "Match the real number of decimal places");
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
    let history = match &model.handle {
        ModelHandle::Single(synthesizer) => synthesizer.loss_history(),
        ModelHandle::Sequential(synthesizer) => vec![LossSeries {
            name: "Loss",
            values: synthesizer.loss_history().to_vec(),
        }],
        ModelHandle::Multi(_) => Vec::new(),
    };
    {
        let series: Vec<(String, Vec<[f64; 2]>)> = history
            .into_iter()
            .filter(|series| !series.values.is_empty())
            .map(|series| {
                let points = series
                    .values
                    .iter()
                    .enumerate()
                    .map(|(epoch, loss)| [epoch as f64, *loss])
                    .collect();
                (series.name.to_string(), points)
            })
            .collect();
        match series.as_slice() {
            [] => {}
            [(_, points)] => {
                ui.add_space(4.0);
                ui.label(format!(
                    "Training loss, ending at {:.2}. Lower is better, and a line that's still falling means more epochs could help.",
                    points.last().map_or(0.0, |point| point[1])
                ));
                loss_chart(ui, &series, &palette);
            }
            _ => {
                ui.add_space(4.0);
                ui.label(
                    "Training losses. These two networks compete, so look for the lines to settle, not to keep falling.",
                );
                loss_chart(ui, &series, &palette);
            }
        }
    }
    let active = project.active_table_name().unwrap_or_default();
    let learned = match &model.handle {
        ModelHandle::Single(synthesizer) => synthesizer.learned_distributions(),
        ModelHandle::Multi(synthesizer) => synthesizer.learned_distributions(&active),
        ModelHandle::Sequential(_) => Ok(Default::default()),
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
    let palette = Palette::of(ui.ctx());
    let running_loss: Vec<(String, Vec<[f64; 2]>)> = app
        .job
        .as_ref()
        .map(|job| {
            job.metrics
                .iter()
                .filter(|(name, _)| name.ends_with("loss"))
                .map(|(name, points)| (loss_name(name), points.clone()))
                .collect()
        })
        .unwrap_or_default();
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
    if !running_loss.is_empty() {
        section(ui, "Training");
        loss_chart(ui, &running_loss, &palette);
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

    if !project.train.model.supports_rules() && project.rule_count() > 0 {
        message(
            ui,
            Tone::Warn,
            "This model doesn't use rules, so the rules you added won't apply to its rows.",
        );
        ui.add_space(6.0);
    }

    section(ui, "Model");
    for choice in project.available_models() {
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
    match project.train.model {
        ModelChoice::Tvae => tvae_settings(ui, project),
        ModelChoice::Ctgan => ctgan_settings(ui, project),
        ModelChoice::CopulaGan => {
            ctgan_settings(ui, project);
            copula_settings(ui, project);
        }
        ModelChoice::GaussianCopula | ModelChoice::MultiTable => copula_settings(ui, project),
        ModelChoice::Par => par_settings(ui, project),
    }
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
    let trained = app
        .project
        .as_ref()
        .is_some_and(|project| project.model.is_some() && !project.model_is_stale);
    // Once there's a current model, moving on is the next step, not training again.
    let train = if trained {
        ui.add_enabled(ready, egui::Button::new("Train model"))
    } else {
        primary_button(ui, "Train model", ready)
    };
    if train.clicked() {
        app.save_project();
        app.train();
    }
    if trained && !app.is_busy() && primary_button(ui, "Next: generate rows", true).clicked() {
        app.save_project();
        app.screen = Screen::Generate;
    }
}
