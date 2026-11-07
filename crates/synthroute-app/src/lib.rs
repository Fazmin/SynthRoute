//! The SynthRoute desktop app. A library so that tests can drive the interface.

pub mod app;
pub mod jobs;
pub mod screens;
pub mod state;
pub mod theme;
pub mod widgets;
pub mod work;

pub use app::{Settings, SynthRouteApp, ThemeChoice};
pub use state::{ModelChoice, Screen};
