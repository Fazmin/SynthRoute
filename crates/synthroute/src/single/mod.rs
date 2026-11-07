//! Single-table synthesis.

pub mod config;
pub mod copula;
mod rows;
pub mod synthesizer;
pub mod tvae;

pub use config::{CommonOptions, GaussianCopulaConfig, ModelConfig, TvaeConfig};
pub use copula::{CategoryEncoding, LearnedDistribution};
pub use synthesizer::{Condition, SampleOptions, Synthesizer};
