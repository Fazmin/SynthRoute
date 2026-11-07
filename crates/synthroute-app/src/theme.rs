//! Colors and type. Real data is always blue and synthetic data is always magenta,
//! so the two can be told apart anywhere in the app. The magenta is also the route
//! itself: the line that turns one into the other.

use egui::{Color32, Context, CornerRadius, FontFamily, FontId, Stroke, TextStyle, Theme, Visuals};

/// One theme's color tokens.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Palette {
    pub ground: Color32,
    pub surface: Color32,
    pub raised: Color32,
    pub ink: Color32,
    pub muted: Color32,
    pub rule: Color32,
    /// Synthetic data and the route.
    pub route: Color32,
    /// Text on a route-colored fill.
    pub on_route: Color32,
    /// Real data.
    pub real: Color32,
    pub good: Color32,
    pub warn: Color32,
    pub bad: Color32,
}

pub const LIGHT: Palette = Palette {
    ground: Color32::from_rgb(0xEE, 0xF2, 0xF4),
    surface: Color32::from_rgb(0xFB, 0xFC, 0xFD),
    raised: Color32::from_rgb(0xE3, 0xE9, 0xED),
    ink: Color32::from_rgb(0x16, 0x24, 0x2D),
    muted: Color32::from_rgb(0x56, 0x69, 0x74),
    rule: Color32::from_rgb(0xCF, 0xD8, 0xDD),
    route: Color32::from_rgb(0xB0, 0x18, 0x6C),
    on_route: Color32::from_rgb(0xFF, 0xFF, 0xFF),
    real: Color32::from_rgb(0x1F, 0x66, 0xA6),
    good: Color32::from_rgb(0x1E, 0x7A, 0x4C),
    warn: Color32::from_rgb(0x96, 0x61, 0x0B),
    bad: Color32::from_rgb(0xB9, 0x2C, 0x2C),
};

pub const DARK: Palette = Palette {
    ground: Color32::from_rgb(0x17, 0x22, 0x2B),
    surface: Color32::from_rgb(0x1F, 0x2D, 0x38),
    raised: Color32::from_rgb(0x2A, 0x3A, 0x46),
    ink: Color32::from_rgb(0xE6, 0xED, 0xF1),
    muted: Color32::from_rgb(0x9C, 0xB0, 0xBC),
    rule: Color32::from_rgb(0x33, 0x43, 0x4F),
    route: Color32::from_rgb(0xF0, 0x6A, 0xAE),
    on_route: Color32::from_rgb(0x17, 0x22, 0x2B),
    real: Color32::from_rgb(0x74, 0xB4, 0xEA),
    good: Color32::from_rgb(0x5C, 0xC9, 0x93),
    warn: Color32::from_rgb(0xE3, 0xB3, 0x41),
    bad: Color32::from_rgb(0xF4, 0x7F, 0x7F),
};

impl Palette {
    /// The palette for the theme in use.
    pub fn of(ctx: &Context) -> Palette {
        match ctx.theme() {
            Theme::Dark => DARK,
            Theme::Light => LIGHT,
        }
    }
}

/// Type sizes, in points.
pub mod size {
    pub const TITLE: f32 = 24.0;
    pub const SECTION: f32 = 15.0;
    pub const BODY: f32 = 14.0;
    pub const SMALL: f32 = 12.0;
    pub const SCORE: f32 = 40.0;
}

fn visuals_for(base: Visuals, palette: Palette) -> Visuals {
    let mut visuals = base;
    visuals.panel_fill = palette.ground;
    visuals.window_fill = palette.surface;
    visuals.window_stroke = Stroke::new(1.0, palette.rule);
    visuals.extreme_bg_color = palette.ground;
    visuals.faint_bg_color = palette.ground;
    visuals.code_bg_color = palette.raised;
    visuals.hyperlink_color = palette.real;
    visuals.warn_fg_color = palette.warn;
    visuals.error_fg_color = palette.bad;
    visuals.override_text_color = Some(palette.ink);
    visuals.selection.bg_fill = palette.route.gamma_multiply(0.28);
    visuals.selection.stroke = Stroke::new(1.0, palette.route);

    let radius = CornerRadius::same(3);
    let widgets = &mut visuals.widgets;
    widgets.noninteractive.bg_fill = palette.surface;
    widgets.noninteractive.weak_bg_fill = palette.surface;
    widgets.noninteractive.bg_stroke = Stroke::new(1.0, palette.rule);
    widgets.noninteractive.fg_stroke = Stroke::new(1.0, palette.ink);
    widgets.noninteractive.corner_radius = radius;

    widgets.inactive.bg_fill = palette.raised;
    widgets.inactive.weak_bg_fill = palette.raised;
    widgets.inactive.bg_stroke = Stroke::new(1.0, palette.rule);
    widgets.inactive.fg_stroke = Stroke::new(1.0, palette.ink);
    widgets.inactive.corner_radius = radius;

    widgets.hovered.bg_fill = palette.rule;
    widgets.hovered.weak_bg_fill = palette.rule;
    widgets.hovered.bg_stroke = Stroke::new(1.0, palette.muted);
    widgets.hovered.fg_stroke = Stroke::new(1.0, palette.ink);
    widgets.hovered.corner_radius = radius;

    widgets.active.bg_fill = palette.rule;
    widgets.active.weak_bg_fill = palette.rule;
    widgets.active.bg_stroke = Stroke::new(1.0, palette.route);
    widgets.active.fg_stroke = Stroke::new(1.0, palette.ink);
    widgets.active.corner_radius = radius;

    widgets.open.bg_fill = palette.raised;
    widgets.open.weak_bg_fill = palette.raised;
    widgets.open.bg_stroke = Stroke::new(1.0, palette.rule);
    widgets.open.fg_stroke = Stroke::new(1.0, palette.ink);
    widgets.open.corner_radius = radius;
    visuals
}

/// Sets colors and type for both themes. The theme itself is chosen elsewhere.
pub fn install(ctx: &Context) {
    ctx.set_visuals_of(Theme::Light, visuals_for(Visuals::light(), LIGHT));
    ctx.set_visuals_of(Theme::Dark, visuals_for(Visuals::dark(), DARK));
    for theme in [Theme::Light, Theme::Dark] {
        ctx.style_mut_of(theme, |style| {
            style.text_styles = [
                (
                    TextStyle::Heading,
                    FontId::new(size::TITLE, FontFamily::Proportional),
                ),
                (
                    TextStyle::Body,
                    FontId::new(size::BODY, FontFamily::Proportional),
                ),
                (
                    TextStyle::Button,
                    FontId::new(size::BODY, FontFamily::Proportional),
                ),
                (
                    TextStyle::Small,
                    FontId::new(size::SMALL, FontFamily::Proportional),
                ),
                (
                    TextStyle::Monospace,
                    FontId::new(size::SMALL + 0.5, FontFamily::Monospace),
                ),
            ]
            .into();
            style.spacing.item_spacing = egui::vec2(8.0, 6.0);
            style.spacing.button_padding = egui::vec2(10.0, 5.0);
            style.spacing.interact_size.y = 26.0;
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Relative luminance, per WCAG 2.
    fn luminance(color: Color32) -> f32 {
        let channel = |value: u8| {
            let v = f32::from(value) / 255.0;
            if v <= 0.03928 {
                v / 12.92
            } else {
                ((v + 0.055) / 1.055).powf(2.4)
            }
        };
        0.2126 * channel(color.r()) + 0.7152 * channel(color.g()) + 0.0722 * channel(color.b())
    }

    fn contrast(a: Color32, b: Color32) -> f32 {
        let (l1, l2) = (luminance(a), luminance(b));
        (l1.max(l2) + 0.05) / (l1.min(l2) + 0.05)
    }

    #[test]
    fn text_meets_wcag_aa_contrast_in_both_themes() {
        for palette in [LIGHT, DARK] {
            for background in [palette.ground, palette.surface] {
                for text in [
                    palette.ink,
                    palette.muted,
                    palette.route,
                    palette.real,
                    palette.good,
                    palette.warn,
                    palette.bad,
                ] {
                    let ratio = contrast(text, background);
                    assert!(
                        ratio >= 4.5,
                        "{text:?} on {background:?} has contrast {ratio}"
                    );
                }
            }
            assert!(contrast(palette.on_route, palette.route) >= 4.5);
            assert!(contrast(palette.ink, palette.raised) >= 4.5);
        }
    }

    #[test]
    fn real_and_synthetic_colors_stay_distinct() {
        for palette in [LIGHT, DARK] {
            let difference = i32::from(palette.route.r()) - i32::from(palette.real.r());
            assert!(difference.abs() > 100, "{difference}");
        }
    }
}
