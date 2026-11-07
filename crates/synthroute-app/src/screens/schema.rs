//! Say what each column is, and how tables link together.

use egui::{RichText, Ui, vec2};
use synthroute::transforms::SUPPORTED_SDTYPES;
use synthroute::{ColumnMeta, Metadata, Sdtype, TableMeta};
use synthroute_core::Relationship;

use crate::app::SynthRouteApp;
use crate::state::Screen;
use crate::theme::{Palette, size};
use crate::widgets::{
    Tone, empty_state, labeled, message, muted, primary_button, screen_header, section,
};

const CORE_TYPES: [&str; 6] = [
    "numerical",
    "categorical",
    "ordinal",
    "boolean",
    "datetime",
    "id",
];

/// A plain description of a column type.
pub(crate) fn type_label(sdtype: &str) -> String {
    match sdtype {
        "numerical" => "Number".to_string(),
        "categorical" => "Category".to_string(),
        "ordinal" => "Ordered category".to_string(),
        "boolean" => "True or false".to_string(),
        "datetime" => "Date and time".to_string(),
        "id" => "ID".to_string(),
        other => format!("Fake {}", other.replace('_', " ")),
    }
}

/// A new column description of a type, keeping what still applies.
fn retype(old: &ColumnMeta, sdtype: &str) -> ColumnMeta {
    let mut meta = ColumnMeta::new(Sdtype::parse(sdtype));
    match meta.sdtype {
        Sdtype::Datetime => {
            meta.datetime_format = old
                .datetime_format
                .clone()
                .or_else(|| Some("%Y-%m-%d".to_string()));
        }
        Sdtype::Id => meta.regex_format = old.regex_format.clone(),
        Sdtype::Numerical => meta.decimal_places = old.decimal_places,
        _ => {}
    }
    meta
}

/// Text field that returns true when its value changes, with an optional value.
fn optional_text(ui: &mut Ui, value: &mut Option<String>, hint: &str) -> bool {
    let mut text = value.clone().unwrap_or_default();
    let changed = ui
        .add(
            egui::TextEdit::singleline(&mut text)
                .hint_text(hint)
                .desired_width(220.0),
        )
        .changed();
    if changed {
        *value = (!text.is_empty()).then_some(text);
    }
    changed
}

/// Shows and edits one column's type-specific options. Returns true on a change.
fn column_options(ui: &mut Ui, meta: &mut ColumnMeta) -> bool {
    match meta.sdtype {
        Sdtype::Datetime => optional_text(ui, &mut meta.datetime_format, "Format, like %Y-%m-%d"),
        Sdtype::Id => optional_text(
            ui,
            &mut meta.regex_format,
            "Optional format, like ORD-[0-9]{5}",
        ),
        Sdtype::Numerical => {
            let mut has_places = meta.decimal_places.is_some();
            let mut changed = ui.checkbox(&mut has_places, "Fixed decimals").changed();
            if changed {
                meta.decimal_places = has_places.then_some(0);
            }
            if let Some(places) = &mut meta.decimal_places {
                changed |= labeled(ui, "Places", |ui| {
                    ui.add(egui::DragValue::new(places).range(0..=12))
                })
                .changed();
            }
            changed
        }
        Sdtype::Ordinal => {
            let mut text = meta.range_value_labels().unwrap_or_default().join(", ");
            let changed = ui
                .add(
                    egui::TextEdit::singleline(&mut text)
                        .hint_text("Lowest to highest, with commas")
                        .desired_width(220.0),
                )
                .changed();
            if changed {
                let values: Vec<serde_json::Value> = text
                    .split(',')
                    .map(|value| serde_json::Value::String(value.trim().to_string()))
                    .collect();
                meta.range_values = Some(values);
            }
            changed
        }
        Sdtype::Semantic(_) => {
            let mut reuse = meta.pii == Some(false);
            let changed = ui
                .checkbox(&mut reuse, "Keep real values")
                .on_hover_text(
                    "Reuse the values in this column instead of replacing them with fakes.",
                )
                .changed();
            if changed {
                meta.pii = reuse.then_some(false);
            }
            changed
        }
        _ => false,
    }
}

fn key_picker(
    ui: &mut Ui,
    id: &str,
    label: &str,
    value: &mut Option<String>,
    options: &[String],
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        let name = ui.label(label);
        egui::ComboBox::from_id_salt(id)
            .selected_text(value.clone().unwrap_or_else(|| "None".to_string()))
            .show_ui(ui, |ui| {
                changed |= ui.selectable_value(value, None, "None").changed();
                for option in options {
                    changed |= ui
                        .selectable_value(value, Some(option.clone()), option)
                        .changed();
                }
            })
            .response
            .labelled_by(name.id);
    });
    changed
}

fn table_section(ui: &mut Ui, table_name: &str, meta: &mut TableMeta) -> bool {
    let mut changed = false;
    let names: Vec<String> = meta.columns.keys().cloned().collect();
    let key_options: Vec<String> = meta
        .columns
        .iter()
        .filter(|(_, column)| column.sdtype.can_be_key())
        .map(|(name, _)| name.clone())
        .collect();
    let index_options: Vec<String> = meta
        .columns
        .iter()
        .filter(|(_, column)| column.sdtype.is_continuous())
        .map(|(name, _)| name.clone())
        .collect();
    changed |= key_picker(
        ui,
        "primary-key",
        "Primary key",
        &mut meta.primary_key,
        &key_options,
    );
    egui::CollapsingHeader::new("Sequence options")
        .id_salt(format!("sequence-{table_name}"))
        .show(ui, |ui| {
            muted(ui, "Use these when rows are ordered events that belong to something, such as readings from one sensor.");
            changed |= key_picker(ui, "sequence-key", "Sequence key", &mut meta.sequence_key, &key_options);
            changed |= key_picker(ui, "sequence-index", "Sequence order", &mut meta.sequence_index, &index_options);
        });
    ui.add_space(8.0);
    egui::Grid::new(format!("schema-{table_name}"))
        .num_columns(3)
        .striped(true)
        .spacing([18.0, 5.0])
        .show(ui, |ui| {
            ui.label(RichText::new("Column").strong());
            ui.label(RichText::new("Type").strong());
            ui.label(RichText::new("Options").strong());
            ui.end_row();
            for name in &names {
                let Some(column) = meta.columns.get_mut(name) else {
                    continue;
                };
                let column_name = ui.label(name);
                let current = column.sdtype.as_str().to_string();
                let mut chosen = current.clone();
                egui::ComboBox::from_id_salt(format!("type-{table_name}-{name}"))
                    .selected_text(type_label(&current))
                    .width(190.0)
                    .show_ui(ui, |ui| {
                        for sdtype in CORE_TYPES {
                            ui.selectable_value(
                                &mut chosen,
                                sdtype.to_string(),
                                type_label(sdtype),
                            );
                        }
                        ui.separator();
                        for sdtype in SUPPORTED_SDTYPES {
                            ui.selectable_value(
                                &mut chosen,
                                (*sdtype).to_string(),
                                type_label(sdtype),
                            );
                        }
                    })
                    .response
                    .labelled_by(column_name.id);
                if chosen != current {
                    *column = retype(column, &chosen);
                    changed = true;
                }
                ui.horizontal(|ui| {
                    changed |= column_options(ui, column);
                });
                ui.end_row();
            }
        });
    changed
}

/// Where a table sits in the hierarchy: 0 for tables with no parent.
fn table_depth(metadata: &Metadata, table: &str) -> usize {
    let mut depth = 0;
    let mut frontier = vec![table.to_string()];
    // Bounded by the table count, so a cycle can't loop forever.
    for _ in 0..metadata.tables.len() {
        let parents: Vec<String> = frontier
            .iter()
            .flat_map(|name| metadata.parents_of(name))
            .map(|relationship| relationship.parent_table_name.clone())
            .collect();
        if parents.is_empty() {
            break;
        }
        depth += 1;
        frontier = parents;
    }
    depth
}

/// Draws tables left to right by depth, joined by lines in the route color.
fn relationship_diagram(ui: &mut Ui, metadata: &Metadata) {
    let palette = Palette::of(ui.ctx());
    const BOX_SIZE: egui::Vec2 = vec2(150.0, 30.0);
    const GAP: egui::Vec2 = vec2(70.0, 16.0);
    let mut by_depth: Vec<Vec<&String>> = Vec::new();
    for name in metadata.tables.keys() {
        let depth = table_depth(metadata, name);
        if by_depth.len() <= depth {
            by_depth.resize_with(depth + 1, Vec::new);
        }
        by_depth[depth].push(name);
    }
    let tallest = by_depth.iter().map(Vec::len).max().unwrap_or(0) as f32;
    let width = by_depth.len() as f32 * (BOX_SIZE.x + GAP.x);
    let height = tallest * (BOX_SIZE.y + GAP.y);
    let (rect, response) = ui.allocate_exact_size(vec2(width, height), egui::Sense::hover());
    response.widget_info(|| {
        egui::WidgetInfo::labeled(
            egui::Role::Image,
            true,
            format!(
                "Diagram of {} tables and {} links",
                metadata.tables.len(),
                metadata.relationships.len()
            ),
        )
    });
    let position = |name: &str| -> Option<egui::Rect> {
        for (depth, names) in by_depth.iter().enumerate() {
            if let Some(row) = names.iter().position(|n| n.as_str() == name) {
                let min = rect.min
                    + vec2(
                        depth as f32 * (BOX_SIZE.x + GAP.x),
                        row as f32 * (BOX_SIZE.y + GAP.y),
                    );
                return Some(egui::Rect::from_min_size(min, BOX_SIZE));
            }
        }
        None
    };
    let painter = ui.painter();
    for relationship in &metadata.relationships {
        if let (Some(parent), Some(child)) = (
            position(&relationship.parent_table_name),
            position(&relationship.child_table_name),
        ) {
            painter.line_segment(
                [parent.right_center(), child.left_center()],
                egui::Stroke::new(3.0, palette.route),
            );
            painter.circle_filled(child.left_center(), 4.0, palette.route);
        }
    }
    for name in metadata.tables.keys() {
        if let Some(cell) = position(name) {
            painter.rect(
                cell,
                3.0,
                palette.ground,
                egui::Stroke::new(1.0, palette.rule),
                egui::StrokeKind::Inside,
            );
            painter.text(
                cell.center(),
                egui::Align2::CENTER_CENTER,
                name,
                egui::FontId::proportional(size::SMALL + 1.0),
                palette.ink,
            );
        }
    }
}

fn links_section(ui: &mut Ui, metadata: &mut Metadata) -> bool {
    let mut changed = false;
    section(ui, "Links between tables");
    relationship_diagram(ui, metadata);
    ui.add_space(6.0);
    let mut remove = None;
    for (index, link) in metadata.relationships.iter().enumerate() {
        ui.horizontal(|ui| {
            ui.label(format!(
                "Each {} row can have many {} rows, through {}",
                link.parent_table_name, link.child_table_name, link.child_foreign_key
            ));
            if ui.small_button("Remove").clicked() {
                remove = Some(index);
            }
        });
    }
    if let Some(index) = remove {
        metadata.relationships.remove(index);
        changed = true;
    }
    let id = ui.scope_id().with("new-link");
    let mut draft: (String, String, String) =
        ui.data_mut(|data| data.get_temp(id)).unwrap_or_default();
    let tables: Vec<String> = metadata.tables.keys().cloned().collect();
    ui.horizontal(|ui| {
        let parent_name = ui.label("Add a link: parent");
        egui::ComboBox::from_id_salt("link-parent")
            .selected_text(draft.0.clone())
            .show_ui(ui, |ui| {
                for table in &tables {
                    ui.selectable_value(&mut draft.0, table.clone(), table);
                }
            })
            .response
            .labelled_by(parent_name.id);
        let child_name = ui.label("child");
        egui::ComboBox::from_id_salt("link-child")
            .selected_text(draft.1.clone())
            .show_ui(ui, |ui| {
                for table in tables.iter().filter(|table| **table != draft.0) {
                    ui.selectable_value(&mut draft.1, table.clone(), table);
                }
            })
            .response
            .labelled_by(child_name.id);
        let column_name = ui.label("through column");
        let columns: Vec<String> = metadata
            .tables
            .get(&draft.1)
            .map(|meta| meta.columns.keys().cloned().collect())
            .unwrap_or_default();
        egui::ComboBox::from_id_salt("link-column")
            .selected_text(draft.2.clone())
            .show_ui(ui, |ui| {
                for column in &columns {
                    ui.selectable_value(&mut draft.2, column.clone(), column);
                }
            })
            .response
            .labelled_by(column_name.id);
        let parent_key = metadata
            .tables
            .get(&draft.0)
            .and_then(|meta| meta.primary_key.clone());
        let ready = parent_key.is_some() && !draft.1.is_empty() && !draft.2.is_empty();
        if ui
            .add_enabled(ready, egui::Button::new("Add link"))
            .clicked()
            && let Some(key) = parent_key
        {
            metadata.relationships.push(Relationship {
                parent_table_name: draft.0.clone(),
                parent_primary_key: key,
                child_table_name: draft.1.clone(),
                child_foreign_key: draft.2.clone(),
            });
            changed = true;
        }
    });
    ui.data_mut(|data| data.insert_temp(id, draft));
    changed
}

pub fn show(app: &mut SynthRouteApp, ui: &mut Ui) {
    screen_header(
        ui,
        "Schema",
        "Say what each column holds. This decides how it's modeled, and which columns get fake values.",
    );
    let Some(project) = app.project.as_mut() else {
        return;
    };
    if !project.has_data() {
        empty_state(
            ui,
            "No tables yet",
            "Add a table on the Data step, and its columns will appear here.",
        );
        return;
    }
    match &project.schema_problem {
        Some(problem) => message(ui, Tone::Bad, problem),
        None => message(
            ui,
            Tone::Good,
            "The schema is valid, and the data matches it.",
        ),
    }
    ui.add_space(6.0);
    let names: Vec<String> = project.metadata.tables.keys().cloned().collect();
    let active = project.active_table_name().unwrap_or_default();
    if names.len() > 1 {
        ui.horizontal_wrapped(|ui| {
            for name in &names {
                if ui.selectable_label(*name == active, name).clicked() {
                    project.active_table = Some(name.clone());
                }
            }
        });
        ui.add_space(4.0);
    }
    let mut changed = false;
    if let Some(meta) = project.metadata.tables.get_mut(&active) {
        changed |= table_section(ui, &active, meta);
    }
    if names.len() > 1 {
        changed |= links_section(ui, &mut project.metadata);
    }
    if changed {
        project.check_schema();
        project.mark_changed();
    }

    if changed {
        app.save_project();
    }
}

/// The schema screen's pinned actions.
pub fn actions(app: &mut SynthRouteApp, ui: &mut Ui) {
    let ready = app.project.as_ref().is_some_and(project_ready);
    if primary_button(ui, "Next: add rules", ready).clicked() {
        app.screen = Screen::Rules;
    }
    if ui.button("Load metadata file").clicked()
        && let Some(path) = rfd::FileDialog::new()
            .add_filter("JSON", &["json"])
            .pick_file()
        && let Err(error) = app.import_metadata(&path)
    {
        app.notify(Tone::Bad, error.to_string());
    }
    if ui.button("Save metadata file").clicked()
        && let Some(path) = rfd::FileDialog::new()
            .add_filter("JSON", &["json"])
            .set_file_name("metadata.json")
            .save_file()
        && let Err(error) = app.export_metadata(&path)
    {
        app.notify(Tone::Bad, error.to_string());
    }
}

fn project_ready(project: &crate::state::Project) -> bool {
    project.schema_problem.is_none()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retyping_keeps_what_still_applies() {
        let mut number = ColumnMeta::numerical();
        number.decimal_places = Some(2);
        assert_eq!(retype(&number, "numerical").decimal_places, Some(2));
        assert_eq!(
            retype(&number, "datetime").datetime_format.as_deref(),
            Some("%Y-%m-%d")
        );
        assert_eq!(
            retype(&number, "email").sdtype,
            Sdtype::Semantic("email".to_string())
        );
    }

    #[test]
    fn table_labels_read_plainly() {
        assert_eq!(type_label("numerical"), "Number");
        assert_eq!(type_label("first_name"), "Fake first name");
    }

    #[test]
    fn depth_counts_generations_and_survives_cycles() {
        let mut metadata = Metadata::new();
        for name in ["a", "b", "c"] {
            metadata
                .tables
                .insert(name.to_string(), TableMeta::default());
        }
        let link = |parent: &str, child: &str| Relationship {
            parent_table_name: parent.to_string(),
            parent_primary_key: "id".to_string(),
            child_table_name: child.to_string(),
            child_foreign_key: "id".to_string(),
        };
        metadata.relationships = vec![link("a", "b"), link("b", "c")];
        assert_eq!(table_depth(&metadata, "a"), 0);
        assert_eq!(table_depth(&metadata, "c"), 2);
        metadata.relationships.push(link("c", "a"));
        assert!(table_depth(&metadata, "a") <= 3);
    }
}
