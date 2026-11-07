//! Single-table synthesis.

pub mod config;
pub mod copula;
pub mod copula_gan;
pub mod ctgan;
mod rows;
pub mod synthesizer;
pub mod tvae;

pub use config::{
    CommonOptions, CopulaGanConfig, CtganConfig, GaussianCopulaConfig, ModelConfig, TvaeConfig,
};
pub use copula::{CategoryEncoding, LearnedDistribution};
pub use synthesizer::{Condition, LossSeries, SampleOptions, Synthesizer};
