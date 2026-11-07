//! Metrics for sequential data: compare per-sequence summaries with KSComplement
//! (Zhang et al. 2022, and `docs/clean-room/SPEC.md`, section 12).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use synthroute_core::{ColumnData, Result, Table, TableMeta};

use crate::metrics::{Statistic, ks_complement_values, statistic};
use crate::quality::{Role, role};

/// Groups row indices by sequence ID, skipping rows with no ID. Row order is kept.
pub fn group_sequences(sequence_ids: &ColumnData) -> BTreeMap<String, Vec<usize>> {
    let mut groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (row, id) in sequence_ids.as_labels().into_iter().enumerate() {
        if let Some(id) = id {
            groups.entry(id).or_default().push(row);
        }
    }
    groups
}

/// KSComplement of sequence lengths.
pub fn sequence_length_similarity(
    real_ids: &ColumnData,
    synthetic_ids: &ColumnData,
) -> Option<f64> {
    let lengths = |ids: &ColumnData| {
        group_sequences(ids)
            .values()
            .map(|rows| rows.len() as f64)
            .collect::<Vec<_>>()
    };
    ks_complement_values(&lengths(real_ids), &lengths(synthetic_ids))
}

/// One statistic per sequence, ignoring missing values. Sequences with no
/// present values are skipped.
fn per_sequence_statistic(ids: &ColumnData, values: &ColumnData, which: Statistic) -> Vec<f64> {
    let numbers = values.as_numbers().unwrap_or_default();
    group_sequences(ids)
        .values()
        .filter_map(|rows| {
            let present: Vec<f64> = rows
                .iter()
                .filter_map(|&row| numbers.get(row).copied().flatten())
                .collect();
            statistic(&present, which)
        })
        .collect()
}

/// KSComplement of a per-sequence statistic.
pub fn statistic_msas(
    real: (&ColumnData, &ColumnData),
    synthetic: (&ColumnData, &ColumnData),
    which: Statistic,
) -> Option<f64> {
    ks_complement_values(
        &per_sequence_statistic(real.0, real.1, which),
        &per_sequence_statistic(synthetic.0, synthetic.1, which),
    )
}

/// Differences between rows `lag` apart within each sequence, pooled. Pairs with
/// a missing value are skipped, and so are non-positive values when using logs.
fn inter_row_differences(
    ids: &ColumnData,
    values: &ColumnData,
    lag: usize,
    apply_log: bool,
) -> Vec<f64> {
    let numbers = values.as_numbers().unwrap_or_default();
    let mut differences = Vec::new();
    for rows in group_sequences(ids).values() {
        for window in rows.windows(lag + 1) {
            let (Some(Some(first)), Some(Some(last))) =
                (numbers.get(window[0]), numbers.get(window[lag]))
            else {
                continue;
            };
            let difference = if apply_log {
                if *first <= 0.0 || *last <= 0.0 {
                    continue;
                }
                last.ln() - first.ln()
            } else {
                last - first
            };
            differences.push(difference);
        }
    }
    differences
}

/// KSComplement of pooled differences between rows `lag` apart.
pub fn inter_row_msas(
    real: (&ColumnData, &ColumnData),
    synthetic: (&ColumnData, &ColumnData),
    lag: usize,
    apply_log: bool,
) -> Option<f64> {
    let lag = lag.max(1);
    ks_complement_values(
        &inter_row_differences(real.0, real.1, lag, apply_log),
        &inter_row_differences(synthetic.0, synthetic.1, lag, apply_log),
    )
}

/// Scores for one numeric column across sequences.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SequenceColumnScore {
    pub column: String,
    pub mean: Option<f64>,
    pub median: Option<f64>,
    pub std: Option<f64>,
    pub inter_row: Option<f64>,
}

/// The sequential quality report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SequentialReport {
    /// Average of all scores in the report.
    pub overall: f64,
    pub sequence_length: Option<f64>,
    pub columns: Vec<SequenceColumnScore>,
}

/// Scores sequence lengths and each numeric column of a sequential table.
pub fn sequential_report(
    real: &Table,
    synthetic: &Table,
    meta: &TableMeta,
) -> Result<SequentialReport> {
    let key = meta.sequence_key.as_deref().ok_or_else(|| {
        synthroute_core::SynthError::Metadata(
            "sequential evaluation needs a sequence_key".to_string(),
        )
    })?;
    let real = real.conform(meta)?;
    let synthetic = synthetic.conform(meta)?;
    let real_ids = &real.column(key)?.data;
    let synthetic_ids = &synthetic.column(key)?.data;
    let sequence_length = sequence_length_similarity(real_ids, synthetic_ids);
    let mut columns = Vec::new();
    for name in meta.columns.keys() {
        if role(meta, name) != Role::Continuous || meta.sequence_index.as_deref() == Some(name) {
            continue;
        }
        let real_values = &real.column(name)?.data;
        let synthetic_values = &synthetic.column(name)?.data;
        let per_sequence = |which| {
            statistic_msas(
                (real_ids, real_values),
                (synthetic_ids, synthetic_values),
                which,
            )
        };
        columns.push(SequenceColumnScore {
            column: name.clone(),
            mean: per_sequence(Statistic::Mean),
            median: per_sequence(Statistic::Median),
            std: per_sequence(Statistic::Std),
            inter_row: inter_row_msas(
                (real_ids, real_values),
                (synthetic_ids, synthetic_values),
                1,
                false,
            ),
        });
    }
    let all_scores = sequence_length.into_iter().chain(
        columns
            .iter()
            .flat_map(|c| [c.mean, c.median, c.std, c.inter_row].into_iter().flatten()),
    );
    let (sum, count) = all_scores.fold((0.0, 0usize), |(sum, count), score| {
        (sum + score, count + 1)
    });
    Ok(SequentialReport {
        overall: if count > 0 { sum / count as f64 } else { 0.0 },
        sequence_length,
        columns,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use synthroute_core::{Column, ColumnMeta};

    fn ids(values: &[&str]) -> ColumnData {
        ColumnData::Str(values.iter().map(|v| Some((*v).to_string())).collect())
    }

    fn nums(values: &[f64]) -> ColumnData {
        ColumnData::Num(values.iter().copied().map(Some).collect())
    }

    fn close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-9, "{actual} != {expected}");
    }

    #[test]
    fn sequence_length_matches_hand_worked_values() {
        // Real lengths {2, 1}. Synthetic lengths {3, 1}.
        let real = ids(&["a", "a", "b"]);
        let synthetic = ids(&["x", "x", "x", "y"]);
        // CDFs: at 1, .5 and .5. At 2, 1 and .5. At 3, 1 and 1. Gap .5.
        close(sequence_length_similarity(&real, &synthetic).unwrap(), 0.5);
    }

    #[test]
    fn sequence_ids_do_not_need_to_match() {
        let real = ids(&["a", "a"]);
        let synthetic = ids(&["z", "z"]);
        close(sequence_length_similarity(&real, &synthetic).unwrap(), 1.0);
    }

    #[test]
    fn statistic_msas_compares_per_sequence_values() {
        let real_ids = ids(&["a", "a", "b", "b"]);
        let real_values = nums(&[1.0, 3.0, 5.0, 7.0]); // Means 2 and 6.
        let synthetic_ids = ids(&["x", "x", "y", "y"]);
        let same_means = nums(&[0.0, 4.0, 6.0, 6.0]); // Means 2 and 6, different rows.
        close(
            statistic_msas(
                (&real_ids, &real_values),
                (&synthetic_ids, &same_means),
                Statistic::Mean,
            )
            .unwrap(),
            1.0,
        );
        let shifted = nums(&[10.0, 10.0, 20.0, 20.0]); // Means 10 and 20.
        close(
            statistic_msas(
                (&real_ids, &real_values),
                (&synthetic_ids, &shifted),
                Statistic::Mean,
            )
            .unwrap(),
            0.0,
        );
    }

    #[test]
    fn inter_row_msas_uses_differences_within_each_sequence_only() {
        let real_ids = ids(&["a", "a", "b", "b"]);
        // Differences: +1 and +1. The jump from 2 to 100 crosses sequences, so it doesn't count.
        let real_values = nums(&[1.0, 2.0, 100.0, 101.0]);
        let synthetic_ids = ids(&["x", "x", "x"]);
        let synthetic_values = nums(&[5.0, 6.0, 7.0]); // Differences: +1 and +1.
        close(
            inter_row_msas(
                (&real_ids, &real_values),
                (&synthetic_ids, &synthetic_values),
                1,
                false,
            )
            .unwrap(),
            1.0,
        );
    }

    #[test]
    fn inter_row_lag_and_log_change_what_is_compared() {
        let series = ids(&["a", "a", "a"]);
        let doubling = nums(&[1.0, 2.0, 4.0]);
        assert_eq!(
            inter_row_differences(&series, &doubling, 2, false),
            vec![3.0]
        );
        let logs = inter_row_differences(&series, &doubling, 1, true);
        close(logs[0], 2f64.ln());
        close(logs[1], 2f64.ln());
        // Non-positive values can't take a log.
        let bad = nums(&[0.0, 1.0, 2.0]);
        assert_eq!(inter_row_differences(&series, &bad, 1, true).len(), 1);
    }

    #[test]
    fn missing_values_are_ignored() {
        let series = ids(&["a", "a", "a"]);
        let values = ColumnData::Num(vec![Some(1.0), None, Some(3.0)]);
        assert!(inter_row_differences(&series, &values, 1, false).is_empty());
        assert_eq!(
            per_sequence_statistic(&series, &values, Statistic::Mean),
            vec![2.0]
        );
    }

    #[test]
    fn missing_ids_are_skipped() {
        let series = ColumnData::Str(vec![Some("a".into()), None, Some("a".into())]);
        assert_eq!(group_sequences(&series)["a"], vec![0, 2]);
    }

    fn sequence_meta() -> TableMeta {
        let mut meta = TableMeta {
            columns: [
                ("sid".to_string(), ColumnMeta::id()),
                ("t".to_string(), ColumnMeta::numerical()),
                ("v".to_string(), ColumnMeta::numerical()),
                ("k".to_string(), ColumnMeta::categorical()),
            ]
            .into_iter()
            .collect(),
            ..TableMeta::default()
        };
        meta.sequence_key = Some("sid".into());
        meta.sequence_index = Some("t".into());
        meta
    }

    #[test]
    fn report_scores_numeric_columns_and_skips_the_index() {
        let data = Table::new(vec![
            Column::new("sid", ids(&["a", "a", "b", "b"])),
            Column::new("t", nums(&[1.0, 2.0, 1.0, 2.0])),
            Column::new("v", nums(&[1.0, 3.0, 5.0, 7.0])),
            Column::new("k", ids(&["x", "y", "x", "y"])),
        ])
        .unwrap();
        let report = sequential_report(&data, &data, &sequence_meta()).unwrap();
        close(report.overall, 1.0);
        assert_eq!(report.columns.len(), 1);
        assert_eq!(report.columns[0].column, "v");
    }

    #[test]
    fn report_needs_a_sequence_key() {
        let mut meta = sequence_meta();
        meta.sequence_key = None;
        let data = Table::default();
        assert!(sequential_report(&data, &data, &meta).is_err());
    }
}
