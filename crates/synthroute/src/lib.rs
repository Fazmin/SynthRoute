//! Tabular synthetic data: transforms, constraints, synthesizers and recipes.

pub mod arena;
pub mod constraints;
pub mod demo;
pub mod multi;
mod persist;
pub mod processor;
pub mod rebalance;
pub mod recipe;
pub mod rules;
pub mod sequential;
pub mod single;
pub mod split;
pub mod transforms;

pub use constraints::{CompareOp, Constraint, CustomConstraint};
pub use multi::{HmaConfig, MultiSynthesizer};
pub use persist::{Kind as ModelKind, model_kind};
pub use rules::{RuleFinderOptions, RuleSuggestion, find_rules};
pub use sequential::{ParConfig, SequentialSynthesizer};
pub use single::{
    CategoryEncoding, CommonOptions, Condition, CopulaGanConfig, CtganConfig, GaussianCopulaConfig,
    LearnedDistribution, LossSeries, ModelConfig, SampleOptions, Synthesizer, TvaeConfig,
};
pub use synthroute_core::{
    Column, ColumnData, ColumnMeta, Dataset, Job, Metadata, Relationship, Result, Sdtype,
    SynthError, Table, TableMeta, Value,
};
pub use synthroute_stats::DistributionKind;

/// Job events, for code that listens to progress.
pub mod job_event {
    pub use synthroute_core::JobEvent;
}
