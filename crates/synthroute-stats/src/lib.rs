//! Distributions, mixtures and copula math for SynthRoute.

pub mod copula;
pub mod linalg;
pub mod marginal;
pub mod mixture;
pub mod special;

pub use copula::{Copula, Fixed, MarginalSpec};
pub use linalg::{Square, correlation_matrix, repair_correlation};
pub use marginal::{DistributionKind, Marginal};
pub use mixture::{GaussianMixture, MixtureOptions};
