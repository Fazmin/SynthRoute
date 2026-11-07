//! One module per screen. Each draws its part of the route and calls the app's actions.

pub mod arena;
pub mod data;
pub mod evaluate;
pub mod generate;
pub mod history;
pub mod home;
pub mod rules;
pub mod schema;
pub mod settings;
pub mod train;

/// Formats a stored time for display, in UTC.
pub(crate) fn format_time(seconds: i64) -> String {
    synthroute_core::table::format_datetime(seconds.saturating_mul(1_000_000), "%Y-%m-%d %H:%M")
}
