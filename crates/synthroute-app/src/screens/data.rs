//! Add tables, look through them, and see what PII Radar found.

use egui::{RichText, Ui};

use crate::app::SynthRouteApp;
use crate::state::Screen;
use crate::theme::Palette;
use crate::widgets::{
    Tone, empty_state, muted, primary_button, screen_header, section, table_preview, tag,
};
use crate::work;

fn pick_csv_files() -> Vec<std::path::PathBuf> {
    rfd::FileDialog::new()
        .add_filter(
            "CSV files and SQLite databases",
            &["csv", "sqlite", "sqlite3", "db"],
        )
        .pick_files()
        .unwrap_or_default()
}

pub fn show(app: &mut SynthRouteApp, ui: &mut Ui) {
    screen_header(
        ui,
        "Data",
        "Add the tables you want synthetic versions of. Drop CSV files anywhere in this window, or pick them.",
    );
    let busy = app.is_busy();
    let Some(project) = app.project.as_ref() else {
        return;
    };

    if !project.has_data() {
        empty_state(
            ui,
            "No tables yet",
            "Add a CSV file or a SQLite database to start, or use the fictional sample data.",
        );
        ui.horizontal(|ui| {
            if primary_button(ui, "Add files", !busy).clicked() {
                app.add_files(pick_csv_files());
            }
            if ui
                .add_enabled(!busy, egui::Button::new("Use sample data"))
                .clicked()
            {
                app.add_sample_data();
            }
        });
        return;
    }

    let palette = Palette::of(ui.ctx());
    let names: Vec<String> = project.tables.keys().cloned().collect();
    let active = project.active_table_name().unwrap_or_default();
    let mut choose = None;
    let mut add_more = false;
    ui.horizontal_wrapped(|ui| {
        for name in &names {
            if ui.selectable_label(*name == active, name).clicked() {
                choose = Some(name.clone());
            }
        }
        add_more = ui
            .add_enabled(!busy, egui::Button::new("Add files"))
            .clicked();
    });
    let Some(loaded) = project.tables.get(&active) else {
        return;
    };

    ui.add_space(4.0);
    muted(
        ui,
        &format!(
            "{} rows and {} columns, from {}",
            loaded.table.nrows(),
            loaded.table.ncols(),
            loaded.path.display()
        ),
    );
    ui.add_space(4.0);
    table_preview(ui, &format!("preview-{active}"), &loaded.table, 240.0);

    let mut apply = None;
    section(ui, "Columns");
    let findings = project.findings.get(&active).cloned().unwrap_or_default();
    let meta = project.metadata.tables.get(&active);
    egui::Grid::new("profile")
        .num_columns(5)
        .striped(true)
        .spacing([18.0, 4.0])
        .show(ui, |ui| {
            ui.label(RichText::new("Column").strong());
            ui.label(RichText::new("Type").strong());
            ui.label(RichText::new("Missing").strong());
            ui.label(RichText::new("Distinct values").strong());
            ui.label(RichText::new("Personal data check").strong());
            ui.end_row();
            for column in &loaded.profile {
                ui.label(&column.name);
                let kind = meta
                    .and_then(|m| m.columns.get(&column.name))
                    .map_or_else(String::new, |m| {
                        super::schema::type_label(m.sdtype.as_str())
                    });
                ui.label(kind);
                let rows = loaded.table.nrows().max(1) as f64;
                ui.label(format!("{:.1}%", column.missing as f64 / rows * 100.0));
                ui.label(column.distinct.to_string());
                match findings
                    .iter()
                    .find(|finding| finding.column == column.name)
                {
                    Some(finding) => {
                        ui.horizontal(|ui| {
                            tag(
                                ui,
                                &format!(
                                    "Looks like {} ({:.0}%)",
                                    finding.suggested_sdtype.replace('_', " "),
                                    finding.confidence * 100.0
                                ),
                                palette.warn,
                            )
                            .on_hover_text(&finding.evidence);
                            if ui.small_button("Replace with fake values").clicked() {
                                apply = Some(finding.clone());
                            }
                        });
                    }
                    None => {
                        ui.label("");
                    }
                }
                ui.end_row();
            }
        });

    if let Some(name) = choose
        && let Some(project) = app.project.as_mut()
    {
        project.active_table = Some(name);
    }
    if add_more {
        app.add_files(pick_csv_files());
    }
    if let Some(finding) = apply {
        if let Some(project) = app.project.as_mut() {
            let outcome = work::apply_finding(&mut project.metadata, &active, &finding);
            if outcome.is_ok() {
                if let Some(list) = project.findings.get_mut(&active) {
                    list.retain(|item| item.column != finding.column);
                }
                project.check_schema();
                project.mark_changed();
            }
            if let Err(error) = outcome {
                app.notify(Tone::Bad, error.to_string());
            }
        }
        app.save_project();
    }
}

/// The data screen's pinned actions.
pub fn actions(app: &mut SynthRouteApp, ui: &mut Ui) {
    let busy = app.is_busy();
    if primary_button(ui, "Next: review the schema", true).clicked() {
        app.screen = Screen::Schema;
    }
    let rules_apply = app
        .project
        .as_ref()
        .is_some_and(crate::state::Project::rules_apply);
    let hover = if rules_apply && app.settings.quick_start_rules {
        "Replace flagged personal data, add the rules Rule Finder suggests, train the chosen model, generate rows, and score them."
    } else {
        "Replace flagged personal data, train the chosen model, generate rows, and score them."
    };
    if ui
        .add_enabled(!busy, egui::Button::new("Quick start"))
        .on_hover_text(hover)
        .clicked()
    {
        app.quick_start();
    }
    if rules_apply {
        let mut use_rules = app.settings.quick_start_rules;
        if ui
            .add_enabled(
                !busy,
                egui::Checkbox::new(&mut use_rules, "Add suggested rules"),
            )
            .on_hover_text(
                "Quick start runs Rule Finder first and adds the rules it suggests, so the new rows follow them. You can review them on the Rules screen afterwards.",
            )
            .changed()
        {
            app.settings.quick_start_rules = use_rules;
            app.save_settings();
        }
    }
    if ui
        .add_enabled(!busy, egui::Button::new("Remove this table"))
        .on_hover_text("Takes the table out of this project. The file stays where it is.")
        .clicked()
    {
        let active = app
            .project
            .as_ref()
            .and_then(crate::state::Project::active_table_name);
        if let Some(name) = active {
            app.remove_table(&name);
        }
    }
}
