//! Reports on synthetic data: quality, validity and privacy.
//!
//! This crate depends only on `synthroute-core`, so it shares no encoding code
//! with the models it scores. A bug in a model's encoder can't cancel itself out
//! in its own score.

pub mod diagnostic;
pub mod hints;
pub mod metrics;
pub mod plots;
pub mod privacy;
pub mod quality;
pub mod sequential;

pub use diagnostic::{DiagnosticReport, diagnostic, diagnostic_single};
pub use hints::{Hint, HintLevel, ModelFamily, diagnostic_hints, quality_hints, quality_hints_for};
pub use plots::{ColumnComparison, PairGrid, column_comparison, pair_grid};
pub use privacy::{
    AuditOptions, CapMethod, DisclosureBreakdown, HoldoutDistance, PrivacyAudit, Risk,
    disclosure_protection, disclosure_protection_estimate, privacy_audit,
};
pub use quality::{QualityReport, quality, quality_single, score_band};
pub use sequential::{SequentialReport, sequential_report};

use synthroute_core::{Dataset, Metadata, Result, SynthError};

/// Conforms every table in both datasets to the metadata.
pub(crate) fn conform_all(
    real: &Dataset,
    synthetic: &Dataset,
    metadata: &Metadata,
) -> Result<(Dataset, Dataset)> {
    let conform = |data: &Dataset| -> Result<Dataset> {
        metadata
            .tables
            .iter()
            .map(|(name, meta)| {
                let table = data
                    .get(name)
                    .ok_or_else(|| SynthError::UnknownTable(name.clone()))?;
                Ok((name.clone(), table.conform(meta)?))
            })
            .collect()
    };
    Ok((conform(real)?, conform(synthetic)?))
}
