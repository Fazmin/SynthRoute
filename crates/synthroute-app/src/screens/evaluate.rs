//! How good is the generated data? Quality, validity, privacy and comparison charts.
//! Real data is always blue and synthetic data is always magenta.

use egui::{Color32, RichText, Sense, Ui, vec2};
use egui_plot::{Legend, Line, Plot, PlotPoints};
use synthroute_eval::{ColumnComparison, HintLevel, PairGrid, Risk, score_band};

use crate::app::SynthRouteApp;
use crate::theme::{Palette, size};
use crate::widgets::{
    Tone, empty_state, legend_entry, message, muted, primary_button, score_bar, score_route,
    screen_header, section,
};

fn numeric_chart(ui: &mut Ui, chart: &ColumnComparison, palette: &Palette) {
    let points = |values: &[f64]| -> PlotPoints<'static> {
        chart
            .edges
            .iter()
            .zip(values)
            .map(|(edge, share)| [*edge, *share])
            .collect::<Vec<[f64; 2]>>()
            .into()
    };
    Plot::new(format!("chart-{}", chart.column))
        .height(220.0)
        .allow_drag(false)
        .allow_zoom(false)
        .allow_scroll(false)
        .allow_boxed_zoom(false)
        .show_grid(false)
        .legend(Legend::default())
        .x_axis_label(chart.column.clone())
        .y_axis_label("Share of rows")
        .show(ui, |plot| {
            plot.line(
                Line::new("Real", points(&chart.real))
                    .color(palette.real)
                    .width(2.0),
            );
            plot.line(
                Line::new("Synthetic", points(&chart.synthetic))
                    .color(palette.route)
                    .width(2.0),
            );
        });
}

/// Paired bars per category, longest real share first.
fn category_chart(ui: &mut Ui, chart: &ColumnComparison, palette: &Palette) {
    ui.horizontal(|ui| {
        legend_entry(ui, palette.real, "Real");
        legend_entry(ui, palette.route, "Synthetic");
    });
    let largest = chart
        .real
        .iter()
        .chain(&chart.synthetic)
        .copied()
        .fold(0.0, f64::max)
        .max(1e-9);
    egui::Grid::new(format!("bars-{}", chart.column))
        .num_columns(2)
        .spacing([12.0, 6.0])
        .show(ui, |ui| {
            for (index, label) in chart.labels.iter().enumerate() {
                ui.label(label.as_str());
                let (rect, response) = ui.allocate_exact_size(vec2(420.0, 20.0), Sense::hover());
                let (real, synthetic) = (chart.real[index], chart.synthetic[index]);
                let bar = |y: f32, value: f64, color: Color32| {
                    let width = (value / largest) as f32 * (rect.width() - 56.0);
                    let row = egui::Rect::from_min_size(
                        egui::pos2(rect.left(), y),
                        vec2(width.max(1.0), 8.0),
                    );
                    ui.painter().rect_filled(row, 1.0, color);
                };
                bar(rect.top() + 1.0, real, palette.real);
                bar(rect.top() + 11.0, synthetic, palette.route);
                response.on_hover_text(format!(
                    "Real {:.1}%, synthetic {:.1}%",
                    real * 100.0,
                    synthetic * 100.0
                ));
                ui.end_row();
            }
        });
}

/// Mixes a color with the background by a strength from 0 to 1.
fn shade(background: Color32, color: Color32, strength: f64) -> Color32 {
    let mix = |from: u8, to: u8| {
        (f64::from(from) + (f64::from(to) - f64::from(from)) * strength.clamp(0.0, 1.0)) as u8
    };
    Color32::from_rgb(
        mix(background.r(), color.r()),
        mix(background.g(), color.g()),
        mix(background.b(), color.b()),
    )
}

fn heatmap(
    ui: &mut Ui,
    title: &str,
    values: &[Vec<Option<f64>>],
    columns: &[String],
    color: Color32,
    palette: &Palette,
) {
    const CELL: f32 = 20.0;
    ui.vertical(|ui| {
        ui.label(title);
        let size = vec2(CELL * values.len() as f32, CELL * values.len() as f32);
        let (rect, response) = ui.allocate_exact_size(size, Sense::hover());
        let accessible = format!("{title} link strengths across {} columns", values.len());
        response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Image, true, &accessible));
        let painter = ui.painter();
        for (row, cells) in values.iter().enumerate() {
            for (column, value) in cells.iter().enumerate() {
                let cell = egui::Rect::from_min_size(
                    rect.min + vec2(column as f32 * CELL, row as f32 * CELL),
                    vec2(CELL - 1.0, CELL - 1.0),
                );
                let fill = value.map_or(palette.ground, |strength| {
                    shade(palette.ground, color, strength)
                });
                painter.rect_filled(cell, 1.0, fill);
            }
        }
        if let Some(pointer) = response.hover_pos() {
            let column = ((pointer.x - rect.left()) / CELL) as usize;
            let row = ((pointer.y - rect.top()) / CELL) as usize;
            if let Some(value) = values.get(row).and_then(|cells| cells.get(column)) {
                let text = match value {
                    Some(strength) => {
                        format!("{} and {}: {:.2}", columns[row], columns[column], strength)
                    }
                    None => format!("{} and {}: no measure", columns[row], columns[column]),
                };
                response.on_hover_text_at_pointer(text);
            }
        }
    });
}

fn pair_section(ui: &mut Ui, grid: &PairGrid, palette: &Palette) {
    if grid.columns.len() < 2 {
        return;
    }
    section(ui, "How columns link together");
    muted(
        ui,
        "Darker squares mean a stronger link. The two grids should look alike. Hover a square for its columns.",
    );
    ui.add_space(4.0);
    ui.horizontal_top(|ui| {
        heatmap(ui, "Real", &grid.real, &grid.columns, palette.real, palette);
        ui.add_space(20.0);
        heatmap(
            ui,
            "Synthetic",
            &grid.synthetic,
            &grid.columns,
            palette.route,
            palette,
        );
    });
}

pub fn show(app: &mut SynthRouteApp, ui: &mut Ui) {
    screen_header(
        ui,
        "Evaluate",
        "How closely the generated data matches the real data, whether it's valid, and whether it gives away real rows.",
    );
    let busy = app.is_busy();
    let palette = Palette::of(ui.ctx());
    let Some(project) = app.project.as_mut() else {
        return;
    };

    let Some(scores) = project.scores.clone() else {
        if project.synthetic.is_some() {
            empty_state(
                ui,
                "Not scored yet",
                "Score the generated rows to see how they compare.",
            );
            let mut run = false;
            if primary_button(ui, "Score the generated rows", !busy).clicked() {
                run = true;
            }
            if run {
                app.evaluate();
            }
        } else {
            empty_state(
                ui,
                "Nothing to score yet",
                "Generate rows on the Generate step, and their scores will appear here.",
            );
        }
        return;
    };

    score_route(
        ui,
        "Quality",
        scores.quality.overall,
        score_band(scores.quality.overall),
    );
    ui.add_space(4.0);
    egui::Grid::new("properties")
        .num_columns(2)
        .spacing([18.0, 4.0])
        .show(ui, |ui| {
            for property in &scores.quality.properties {
                ui.label(&property.name);
                match property.score {
                    Some(score) => score_bar(ui, score),
                    None => {
                        muted(ui, "No strong patterns to compare");
                    }
                }
                ui.end_row();
            }
            ui.label(RichText::new("Validity").strong());
            score_bar(ui, scores.diagnostic.overall);
            ui.end_row();
        });

    section(ui, "What to do next");
    for hint in &scores.hints {
        let tone = match hint.level {
            HintLevel::Problem => Tone::Bad,
            HintLevel::Improve => Tone::Warn,
            HintLevel::Good => Tone::Good,
        };
        message(ui, tone, &hint.message);
    }

    if let Some(report) = &scores.sequential {
        section(ui, "Sequences");
        muted(
            ui,
            "How closely each sequence's summary matches the real ones, from 0% to 100%.",
        );
        let percent = |score: Option<f64>| {
            score.map_or("Nothing to score".to_string(), |value| {
                format!("{:.0}%", value * 100.0)
            })
        };
        ui.label(format!("Lengths: {}", percent(report.sequence_length)));
        egui::Grid::new("sequence-scores")
            .num_columns(5)
            .striped(true)
            .spacing([18.0, 4.0])
            .show(ui, |ui| {
                for title in ["Column", "Mean", "Median", "Spread", "Row to row"] {
                    ui.label(RichText::new(title).strong());
                }
                ui.end_row();
                for column in &report.columns {
                    ui.label(&column.column);
                    ui.label(percent(column.mean));
                    ui.label(percent(column.median));
                    ui.label(percent(column.std));
                    ui.label(percent(column.inter_row));
                    ui.end_row();
                }
            });
    }

    if !scores.audits.is_empty() {
        section(ui, "Privacy");
        let many = scores.audits.len() > 1;
        for (table, audit) in &scores.audits {
            if many {
                ui.label(RichText::new(table).strong());
            }
            let (tone, word) = match audit.risk {
                Risk::Low => (Tone::Good, "No sign of copied rows."),
                Risk::Medium => (Tone::Warn, "Some privacy risk. See the notes below."),
                Risk::High => (Tone::Bad, "This data may give away real rows."),
            };
            message(ui, tone, word);
            egui::Grid::new(("audit", table))
                .num_columns(2)
                .spacing([18.0, 4.0])
                .show(ui, |ui| {
                    ui.label("Exact copies of training rows");
                    ui.label(format!("{:.2}%", audit.exact_copy_rate * 100.0));
                    ui.end_row();
                    match audit.holdout_exact_rate {
                        Some(rate) => {
                            ui.label("Unseen rows that match a training row");
                            ui.label(format!("{:.2}%, for comparison", rate * 100.0));
                        }
                        None => {
                            ui.label("Real rows that repeat another real row");
                            ui.label(format!(
                                "{:.2}%, for comparison",
                                audit.training_repeat_rate * 100.0
                            ));
                        }
                    }
                    ui.end_row();
                    if let Some(distance) = &audit.holdout_distance {
                        ui.label("Rows closer to training data than unseen data");
                        ui.label(format!(
                            "{:.1}% (about 50% is expected)",
                            distance.closer_to_train_share * 100.0
                        ));
                        ui.end_row();
                    }
                    if let Some(attribute) = &audit.attribute_disclosure {
                        ui.label("Protection against guessing a sensitive value");
                        ui.label(format!("{:.0}%", attribute.score * 100.0));
                        ui.end_row();
                    }
                });
            for finding in &audit.findings {
                muted(ui, finding);
            }
        }
    }

    let tables: Vec<String> = scores.comparisons.keys().cloned().collect();
    let active = project
        .active_table_name()
        .filter(|name| scores.comparisons.contains_key(name))
        .or_else(|| tables.first().cloned())
        .unwrap_or_default();
    if tables.len() > 1 {
        section(ui, "Look at a table");
        let mut choose = None;
        ui.horizontal_wrapped(|ui| {
            for name in &tables {
                if ui.selectable_label(*name == active, name).clicked() {
                    choose = Some(name.clone());
                }
            }
        });
        if let Some(name) = choose {
            project.active_table = Some(name);
        }
    }
    let charts = scores.comparisons.get(&active).cloned().unwrap_or_default();
    if !charts.is_empty() {
        section(ui, "Compare a column");
        let selected = project
            .chart_column
            .clone()
            .filter(|name| charts.iter().any(|chart| &chart.column == name))
            .unwrap_or_else(|| charts[0].column.clone());
        let mut chosen = selected.clone();
        ui.horizontal(|ui| {
            let name = ui.label("Column");
            egui::ComboBox::from_id_salt("chart-column")
                .selected_text(chosen.clone())
                .show_ui(ui, |ui| {
                    for chart in &charts {
                        ui.selectable_value(&mut chosen, chart.column.clone(), &chart.column);
                    }
                })
                .response
                .labelled_by(name.id);
        });
        if chosen != selected {
            project.chart_column = Some(chosen.clone());
        }
        ui.add_space(4.0);
        if let Some(chart) = charts.iter().find(|chart| chart.column == chosen) {
            if chart.numeric {
                numeric_chart(ui, chart, &palette);
            } else {
                category_chart(ui, chart, &palette);
            }
        }
    }

    if let Some(grid) = scores.pairs.get(&active) {
        pair_section(ui, grid, &palette);
    }

    section(ui, "Each column");
    egui::Grid::new("column-scores")
        .num_columns(3)
        .striped(true)
        .spacing([18.0, 4.0])
        .show(ui, |ui| {
            ui.label(RichText::new("Column").strong());
            ui.label(RichText::new("Shape match").strong());
            ui.label(RichText::new("Metric").strong().size(size::BODY));
            ui.end_row();
            let mut rows = scores.quality.column_shapes.clone();
            rows.sort_by(|a, b| a.score.total_cmp(&b.score));
            for row in &rows {
                if tables.len() > 1 {
                    ui.label(format!("{}.{}", row.table, row.column));
                } else {
                    ui.label(&row.column);
                }
                score_bar(ui, row.score);
                muted(ui, &row.metric);
                ui.end_row();
            }
        });
}

/// The evaluate screen's pinned actions.
pub fn actions(app: &mut SynthRouteApp, ui: &mut Ui) {
    if ui.button("Save the report as JSON").clicked()
        && let Some(path) = rfd::FileDialog::new()
            .add_filter("JSON", &["json"])
            .set_file_name("report.json")
            .save_file()
        && let Err(error) = app.export_report(&path)
    {
        app.notify(Tone::Bad, error.to_string());
    }
}
