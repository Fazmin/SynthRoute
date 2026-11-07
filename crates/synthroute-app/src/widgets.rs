//! Shared pieces of the interface, including the route: the one place the app's
//! visual identity is spent. Everything else stays quiet.

use egui::{
    Align2, Button, Color32, FontFamily, FontId, Frame, Margin, Response, RichText, Sense, Stroke,
    Ui, WidgetInfo, vec2,
};
use synthroute_core::Table;

use crate::theme::{Palette, size};

/// A screen's title and one line on what it's for.
pub fn screen_header(ui: &mut Ui, title: &str, purpose: &str) {
    ui.label(RichText::new(title).size(size::TITLE).strong());
    let palette = Palette::of(ui.ctx());
    ui.label(RichText::new(purpose).color(palette.muted));
    ui.add_space(12.0);
}

/// A section heading inside a screen.
pub fn section(ui: &mut Ui, title: &str) {
    ui.add_space(14.0);
    ui.label(RichText::new(title).size(size::SECTION).strong());
    ui.add_space(2.0);
}

/// The main action on a screen, in the route color.
pub fn primary_button(ui: &mut Ui, text: &str, enabled: bool) -> Response {
    let palette = Palette::of(ui.ctx());
    let (fill, ink) = if enabled {
        (palette.route, palette.on_route)
    } else {
        (palette.raised, palette.muted)
    };
    ui.add_enabled(
        enabled,
        Button::new(RichText::new(text).strong().color(ink))
            .fill(fill)
            .min_size(vec2(0.0, 32.0)),
    )
}

/// A visible label and the field it names, tied together for screen readers.
pub fn labeled(ui: &mut Ui, label: &str, field: impl FnOnce(&mut Ui) -> Response) -> Response {
    let name = ui.label(label);
    field(ui).labelled_by(name.id)
}

/// How urgent a message is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tone {
    Good,
    Note,
    Warn,
    Bad,
}

impl Tone {
    pub fn color(self, palette: &Palette) -> Color32 {
        match self {
            Tone::Good => palette.good,
            Tone::Note => palette.muted,
            Tone::Warn => palette.warn,
            Tone::Bad => palette.bad,
        }
    }
}

/// A message with a colored bar on its leading edge.
pub fn message(ui: &mut Ui, tone: Tone, text: &str) {
    let palette = Palette::of(ui.ctx());
    Frame::new()
        .inner_margin(Margin::symmetric(10, 6))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            let response = ui.label(RichText::new(text));
            let left = ui.min_rect().left() - 10.0;
            let (top, bottom) = (response.rect.top() - 2.0, response.rect.bottom() + 2.0);
            ui.painter().line_segment(
                [egui::pos2(left, top), egui::pos2(left, bottom)],
                Stroke::new(3.0, tone.color(&palette)),
            );
        });
}

/// Small colored text, for a status next to something.
pub fn tag(ui: &mut Ui, text: &str, color: Color32) -> Response {
    ui.label(RichText::new(text).size(size::SMALL).color(color))
}

/// Text in the muted color.
pub fn muted(ui: &mut Ui, text: &str) -> Response {
    let palette = Palette::of(ui.ctx());
    ui.label(RichText::new(text).color(palette.muted))
}

/// An empty screen: says what's missing and offers the way forward.
pub fn empty_state(ui: &mut Ui, title: &str, detail: &str) {
    ui.add_space(24.0);
    ui.label(RichText::new(title).size(size::SECTION).strong());
    muted(ui, detail);
    ui.add_space(8.0);
}

/// Where a station stands on the route.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StationState {
    /// Finished, with its result in place.
    Done,
    /// Not done yet.
    Ahead,
    /// Done once, but a later change means it needs doing again.
    Stale,
}

/// One row of the route: a station on the line, with its name and status. The line
/// is solid through finished stations. Returns the row's response.
pub fn station(
    ui: &mut Ui,
    name: &str,
    status: &str,
    state: StationState,
    selected: bool,
    connects_up: Option<bool>,
    connects_down: Option<bool>,
) -> Response {
    const ROW_HEIGHT: f32 = 50.0;
    const LINE_X: f32 = 18.0;
    const STATION_RADIUS: f32 = 7.0;
    let palette = Palette::of(ui.ctx());
    let (rect, response) =
        ui.allocate_exact_size(vec2(ui.available_width(), ROW_HEIGHT), Sense::click());
    let label = if status.is_empty() {
        name.to_string()
    } else {
        format!("{name}: {status}")
    };
    response.widget_info(|| WidgetInfo::selected(egui::Role::Button, true, selected, &label));

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        if selected {
            painter.rect_filled(rect, 3.0, palette.surface);
        } else if response.hovered() {
            painter.rect_filled(rect, 3.0, palette.raised);
        }
        if response.has_focus() {
            painter.rect_stroke(
                rect.shrink(1.0),
                3.0,
                Stroke::new(2.0, palette.real),
                egui::StrokeKind::Inside,
            );
        }
        let center = egui::pos2(rect.left() + LINE_X, rect.center().y);
        let segment = |solid: bool| {
            if solid {
                Stroke::new(4.0, palette.route)
            } else {
                Stroke::new(2.0, palette.rule)
            }
        };
        if let Some(solid) = connects_up {
            painter.line_segment(
                [
                    egui::pos2(center.x, rect.top()),
                    egui::pos2(center.x, center.y - STATION_RADIUS),
                ],
                segment(solid),
            );
        }
        if let Some(solid) = connects_down {
            painter.line_segment(
                [
                    egui::pos2(center.x, center.y + STATION_RADIUS),
                    egui::pos2(center.x, rect.bottom()),
                ],
                segment(solid),
            );
        }
        match state {
            StationState::Done => {
                painter.circle_filled(center, STATION_RADIUS, palette.route);
                painter.circle_filled(center, STATION_RADIUS - 4.0, palette.ground);
            }
            StationState::Ahead => {
                painter.circle(
                    center,
                    STATION_RADIUS - 1.0,
                    palette.ground,
                    Stroke::new(2.0, palette.rule),
                );
            }
            StationState::Stale => {
                painter.circle(
                    center,
                    STATION_RADIUS - 1.0,
                    palette.ground,
                    Stroke::new(2.0, palette.warn),
                );
            }
        }
        let text_x = rect.left() + LINE_X + 18.0;
        // With no status, the name sits level with its station.
        let name_y = if status.is_empty() {
            center.y
        } else {
            center.y - 9.0
        };
        painter.text(
            egui::pos2(text_x, name_y),
            Align2::LEFT_CENTER,
            name,
            FontId::new(size::BODY, FontFamily::Proportional),
            if selected || state != StationState::Ahead {
                palette.ink
            } else {
                palette.muted
            },
        );
        painter.text(
            egui::pos2(text_x, center.y + 9.0),
            Align2::LEFT_CENTER,
            status,
            FontId::new(size::SMALL, FontFamily::Proportional),
            if state == StationState::Stale {
                palette.warn
            } else {
                palette.muted
            },
        );
    }
    response
}

/// The score as a position along a route, with stops at the bands' lower edges.
pub fn score_route(ui: &mut Ui, label: &str, score: f64, band: &str) {
    let palette = Palette::of(ui.ctx());
    ui.horizontal(|ui| {
        ui.vertical(|ui| {
            ui.set_width(150.0);
            ui.label(
                RichText::new(format!("{:.1}%", score * 100.0))
                    .size(size::SCORE)
                    .strong(),
            );
            ui.label(RichText::new(format!("{label}: {band}")).color(palette.muted));
        });
        let width = ui.available_width().min(620.0);
        let (rect, response) = ui.allocate_exact_size(vec2(width, 66.0), Sense::hover());
        response.widget_info(|| {
            WidgetInfo::labeled(
                egui::Role::Label,
                true,
                format!("{label}: {:.1} percent, {band}", score * 100.0),
            )
        });
        let painter = ui.painter();
        let y = rect.top() + 26.0;
        let x_at = |value: f64| rect.left() + 8.0 + (width - 16.0) * value.clamp(0.0, 1.0) as f32;
        painter.line_segment(
            [egui::pos2(x_at(0.0), y), egui::pos2(x_at(1.0), y)],
            Stroke::new(2.0, palette.rule),
        );
        painter.line_segment(
            [egui::pos2(x_at(0.0), y), egui::pos2(x_at(score), y)],
            Stroke::new(4.0, palette.route),
        );
        for (value, name, next) in [
            (0.0, "Poor", 0.6),
            (0.6, "Fair", 0.8),
            (0.8, "Good", 0.9),
            (0.9, "Excellent", 1.0),
        ] {
            let reached = score >= value;
            painter.circle(
                egui::pos2(x_at(value), y),
                4.0,
                palette.ground,
                Stroke::new(2.0, if reached { palette.route } else { palette.rule }),
            );
            let inside = score >= value && score < next;
            painter.text(
                egui::pos2(x_at(value), y + 18.0),
                Align2::LEFT_TOP,
                name,
                FontId::new(size::SMALL, FontFamily::Proportional),
                if inside { palette.ink } else { palette.muted },
            );
        }
        painter.circle_filled(egui::pos2(x_at(score), y), 8.0, palette.route);
    });
}

/// A thin bar for a score, with its value.
pub fn score_bar(ui: &mut Ui, score: f64) {
    let palette = Palette::of(ui.ctx());
    ui.horizontal(|ui| {
        let (rect, _) = ui.allocate_exact_size(vec2(120.0, 8.0), Sense::hover());
        let painter = ui.painter();
        painter.rect_filled(rect, 2.0, palette.raised);
        let mut filled = rect;
        filled.set_width(rect.width() * score.clamp(0.0, 1.0) as f32);
        painter.rect_filled(filled, 2.0, palette.route);
        ui.label(format!("{:.0}%", score * 100.0));
    });
}

/// A legend entry: real or synthetic, with its fixed color.
pub fn legend_entry(ui: &mut Ui, color: Color32, label: &str) {
    let (rect, _) = ui.allocate_exact_size(vec2(12.0, 12.0), Sense::hover());
    ui.painter().rect_filled(rect, 2.0, color);
    ui.label(label);
}

/// Rows shown at once in a table preview, so scrolling stays smooth.
const PREVIEW_ROW_HEIGHT: f32 = 20.0;

/// A scrolling preview of a table. Only visible rows are drawn, so size doesn't matter.
pub fn table_preview(ui: &mut Ui, id: &str, table: &Table, max_height: f32) {
    use egui_extras::{Column, TableBuilder};
    if table.ncols() == 0 {
        return;
    }
    let palette = Palette::of(ui.ctx());
    ui.push_id(id, |ui| {
        egui::ScrollArea::horizontal().id_salt("h").show(ui, |ui| {
            let mut builder = TableBuilder::new(ui)
                .striped(true)
                .resizable(true)
                .min_scrolled_height(0.0)
                .max_scroll_height(max_height)
                .cell_layout(egui::Layout::left_to_right(egui::Align::Center));
            for _ in table.columns() {
                builder = builder.column(Column::auto().at_least(70.0).at_most(280.0).clip(true));
            }
            builder
                .header(24.0, |mut header| {
                    for column in table.columns() {
                        header.col(|ui| {
                            ui.label(RichText::new(&column.name).strong());
                        });
                    }
                })
                .body(|body| {
                    body.rows(PREVIEW_ROW_HEIGHT, table.nrows(), |mut row| {
                        let index = row.index();
                        for column in table.columns() {
                            row.col(|ui| match column.data.text(index, None) {
                                Some(text) => {
                                    ui.add(
                                        egui::Label::new(RichText::new(text).monospace()).extend(),
                                    );
                                }
                                None => {
                                    ui.label(
                                        RichText::new("missing")
                                            .size(size::SMALL)
                                            .color(palette.muted),
                                    );
                                }
                            });
                        }
                    });
                });
        });
    });
}
