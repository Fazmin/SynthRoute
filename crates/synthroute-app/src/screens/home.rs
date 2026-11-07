//! The project list: the first thing anyone sees.

use egui::{RichText, Ui};

use crate::app::SynthRouteApp;
use crate::theme::size;
use crate::widgets::{Tone, muted, primary_button, section};

pub fn show(app: &mut SynthRouteApp, ui: &mut Ui) {
    ui.label(RichText::new("SynthRoute").size(size::TITLE).strong());
    muted(
        ui,
        "Learn from real tables and generate realistic synthetic ones. Your data stays on this computer.",
    );
    ui.add_space(14.0);

    ui.horizontal(|ui| {
        if primary_button(ui, "Try it with sample data", !app.is_busy()).clicked() {
            app.add_sample_data();
        }
        muted(ui, "Fictional bike rentals, ready to run.");
    });
    ui.horizontal(|ui| {
        if ui
            .add_enabled(!app.is_busy(), egui::Button::new("Try linked tables"))
            .clicked()
        {
            app.add_linked_sample_data();
        }
        muted(ui, "Fictional stations and their rentals.");
    });
    ui.horizontal(|ui| {
        if ui
            .add_enabled(!app.is_busy(), egui::Button::new("Try sequences"))
            .clicked()
        {
            app.add_sequence_sample_data();
        }
        muted(ui, "Fictional machines and their hourly readings.");
    });
    ui.add_space(6.0);
    ui.horizontal(|ui| {
        crate::widgets::labeled(ui, "New project", |ui| {
            ui.add(
                egui::TextEdit::singleline(&mut app.new_project_name)
                    .hint_text("Name")
                    .desired_width(240.0),
            )
        });
        if ui.button("Create project").clicked() {
            let name = std::mem::take(&mut app.new_project_name);
            if let Err(error) = app.create_project(&name) {
                app.notify(Tone::Bad, error.to_string());
            }
        }
    });

    if app.projects.is_empty() {
        return;
    }
    section(ui, "Your projects");
    let mut open = None;
    let mut rename = None;
    let mut delete = None;
    let rows = app.projects.clone();
    egui::Grid::new("projects")
        .num_columns(3)
        .spacing([18.0, 6.0])
        .show(ui, |ui| {
            for row in &rows {
                let renaming = matches!(&app.rename_buffer, Some((id, _)) if *id == row.id);
                if renaming {
                    if let Some((_, text)) = &mut app.rename_buffer {
                        ui.add(egui::TextEdit::singleline(text).desired_width(240.0));
                    }
                } else if ui.link(&row.name).clicked() {
                    open = Some(row.id);
                }
                muted(
                    ui,
                    &format!("Changed {} UTC", super::format_time(row.updated_at)),
                );
                ui.horizontal(|ui| {
                    if renaming {
                        if ui.button("Save name").clicked() {
                            rename = app.rename_buffer.clone();
                        }
                        if ui.button("Keep the old name").clicked() {
                            app.rename_buffer = None;
                        }
                    } else if app.delete_confirm == Some(row.id) {
                        muted(
                            ui,
                            "Delete this project and its history? Your files stay where they are.",
                        );
                        if ui.button("Delete project").clicked() {
                            delete = Some(row.id);
                        }
                        if ui.button("Keep it").clicked() {
                            app.delete_confirm = None;
                        }
                    } else {
                        if ui.button("Rename").clicked() {
                            app.rename_buffer = Some((row.id, row.name.clone()));
                        }
                        if ui.button("Delete").clicked() {
                            app.delete_confirm = Some(row.id);
                        }
                    }
                });
                ui.end_row();
            }
        });
    if let Some(id) = open
        && !app.is_busy()
        && let Err(error) = app.open_project(id)
    {
        app.notify(Tone::Bad, error.to_string());
    }
    if let Some((id, name)) = rename {
        app.rename_buffer = None;
        if let Err(error) = app.rename_project(id, &name) {
            app.notify(Tone::Bad, error.to_string());
        }
    }
    if let Some(id) = delete {
        app.delete_confirm = None;
        if let Err(error) = app.delete_project(id) {
            app.notify(Tone::Bad, error.to_string());
        }
    }
}
