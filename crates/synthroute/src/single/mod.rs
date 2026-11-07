//! Single-table synthesis.

pub mod config;
pub mod copula;
pub mod synthesizer;

pub use config::{CommonOptions, GaussianCopulaConfig, ModelConfig};
pub use copula::{CategoryEncoding, LearnedDistribution};
pub use synthesizer::{Condition, SampleOptions, Synthesizer};
