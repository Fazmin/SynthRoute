//! Data behind comparison charts, in a form the app can draw and the CLI can export.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use synthroute_core::{ColumnData, Result, Table, TableMeta};

use crate::metrics::{Binner, complete_pairs, cramers_v, pearson, present_numbers};
use crate::quality::{Role, role};

/// Bins per numeric column in a comparison chart.
const CHART_BINS: usize = 24;
/// Categories per column in a comparison chart. The rest are combined.
const CHART_CATEGORIES: usize = 12;
/// Name for the combined rest.
const OTHER_LABEL: &str = "Other";
/// Name for missing values.
const MISSING_LABEL: &str = "Missing";

/// Real and synthetic shares over the same bins or categories.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColumnComparison {
    pub column: String,
    /// True if labels are numeric bins in order, false if they're categories.
    pub numeric: bool,
    pub labels: Vec<String>,
    /// For a numeric column, each bin's lower edge.
    pub edges: Vec<f64>,
    pub real: Vec<f64>,
    pub synthetic: Vec<f64>,
}

fn shares(counts: Vec<f64>) -> Vec<f64> {
    let total: f64 = counts.iter().sum();
    if total <= 0.0 {
        return counts;
    }
    counts.into_iter().map(|count| count / total).collect()
}

fn numeric_comparison(
    column: &str,
    real: &ColumnData,
    synthetic: &ColumnData,
) -> Option<ColumnComparison> {
    let real_values = present_numbers(real);
    let synthetic_values = present_numbers(synthetic);
    let binner = Binner::fit(&real_values, CHART_BINS)?;
    let low = real_values.iter().copied().fold(f64::INFINITY, f64::min);
    let high = real_values
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let width = (high - low) / CHART_BINS as f64;
    let count = |values: &[f64]| {
        let mut counts = vec![0.0; CHART_BINS];
        for value in values {
            counts[binner.bin(*value)] += 1.0;
        }
        shares(counts)
    };
    Some(ColumnComparison {
        column: column.to_string(),
        numeric: true,
        labels: (0..CHART_BINS)
            .map(|bin| format!("{:.4}", low + width * bin as f64))
            .collect(),
        edges: (0..CHART_BINS)
            .map(|bin| low + width * bin as f64)
            .collect(),
        real: count(&real_values),
        synthetic: count(&synthetic_values),
    })
}

fn category_comparison(
    column: &str,
    real: &ColumnData,
    synthetic: &ColumnData,
) -> ColumnComparison {
    let count = |data: &ColumnData| {
        let mut counts: BTreeMap<String, f64> = BTreeMap::new();
        for label in data.as_labels() {
            *counts
                .entry(label.unwrap_or_else(|| MISSING_LABEL.to_string()))
                .or_insert(0.0) += 1.0;
        }
        counts
    };
    let real_counts = count(real);
    let synthetic_counts = count(synthetic);
    let mut ranked: Vec<(&String, &f64)> = real_counts.iter().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(a.1).then_with(|| a.0.cmp(b.0)));
    let shown: Vec<String> = ranked
        .iter()
        .take(CHART_CATEGORIES)
        .map(|(label, _)| (*label).clone())
        .collect();
    let gather = |counts: &BTreeMap<String, f64>| {
        let mut values: Vec<f64> = shown
            .iter()
            .map(|label| counts.get(label).copied().unwrap_or(0.0))
            .collect();
        let rest: f64 = counts
            .iter()
            .filter(|(label, _)| !shown.contains(label))
            .map(|(_, count)| *count)
            .sum();
        values.push(rest);
        shares(values)
    };
    let real_shares = gather(&real_counts);
    let synthetic_shares = gather(&synthetic_counts);
    let mut labels = shown;
    let has_rest = real_shares.last().is_some_and(|v| *v > 0.0)
        || synthetic_shares.last().is_some_and(|v| *v > 0.0);
    let (mut real_final, mut synthetic_final) = (real_shares, synthetic_shares);
    if has_rest {
        labels.push(OTHER_LABEL.to_string());
    } else {
        real_final.pop();
        synthetic_final.pop();
    }
    ColumnComparison {
        column: column.to_string(),
        numeric: false,
        labels,
        edges: Vec::new(),
        real: real_final,
        synthetic: synthetic_final,
    }
}

/// Real and synthetic distributions of one column. `None` for keys, fake PII, or a
/// column with no real values.
pub fn column_comparison(
    real: &Table,
    synthetic: &Table,
    meta: &TableMeta,
    column: &str,
) -> Result<Option<ColumnComparison>> {
    let real = real.conform(meta)?;
    let synthetic = synthetic.conform(meta)?;
    let real_data = &real.column(column)?.data;
    let synthetic_data = &synthetic.column(column)?.data;
    Ok(match role(meta, column) {
        Role::Continuous => numeric_comparison(column, real_data, synthetic_data),
        Role::Discrete => Some(category_comparison(column, real_data, synthetic_data)),
        Role::Excluded => None,
    })
}

/// How strongly each pair of columns is linked in real and in synthetic data.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairGrid {
    pub columns: Vec<String>,
    /// Row by row, `|correlation|` or Cramér's V. `None` if undefined.
    pub real: Vec<Vec<Option<f64>>>,
    pub synthetic: Vec<Vec<Option<f64>>>,
}

fn pair_strength(a: &ColumnData, b: &ColumnData, roles: (Role, Role)) -> Option<f64> {
    if roles == (Role::Continuous, Role::Continuous) {
        return pearson(&complete_pairs(a, b)).map(f64::abs);
    }
    let labels = |data: &ColumnData, column_role: Role| {
        if column_role == Role::Continuous {
            Binner::fit(&present_numbers(data), crate::metrics::DEFAULT_BINS)
                .map_or_else(|| data.as_labels(), |binner| binner.labels(data))
        } else {
            data.as_labels()
        }
    };
    cramers_v(&labels(a, roles.0), &labels(b, roles.1))
}

/// Link strengths across modeled columns, for a side-by-side heatmap.
pub fn pair_grid(real: &Table, synthetic: &Table, meta: &TableMeta) -> Result<PairGrid> {
    let real = real.conform(meta)?;
    let synthetic = synthetic.conform(meta)?;
    let columns: Vec<(String, Role)> = meta
        .columns
        .keys()
        .map(|name| (name.clone(), role(meta, name)))
        .filter(|(_, column_role)| *column_role != Role::Excluded)
        .collect();
    let grid = |table: &Table| -> Result<Vec<Vec<Option<f64>>>> {
        let mut rows = Vec::with_capacity(columns.len());
        for (a, role_a) in &columns {
            let mut row = Vec::with_capacity(columns.len());
            for (b, role_b) in &columns {
                row.push(if a == b {
                    Some(1.0)
                } else {
                    pair_strength(
                        &table.column(a)?.data,
                        &table.column(b)?.data,
                        (*role_a, *role_b),
                    )
                });
            }
            rows.push(row);
        }
        Ok(rows)
    };
    Ok(PairGrid {
        real: grid(&real)?,
        synthetic: grid(&synthetic)?,
        columns: columns.into_iter().map(|(name, _)| name).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use synthroute_core::{Column, ColumnMeta};

    fn meta() -> TableMeta {
        TableMeta {
            primary_key: Some("id".to_string()),
            columns: [
                ("id".to_string(), ColumnMeta::id()),
                ("n".to_string(), ColumnMeta::numerical()),
                ("k".to_string(), ColumnMeta::categorical()),
            ]
            .into_iter()
            .collect(),
            ..TableMeta::default()
        }
    }

    fn table(numbers: &[f64], labels: &[&str]) -> Table {
        Table::new(vec![
            Column::string(
                "id",
                (0..numbers.len()).map(|i| Some(i.to_string())).collect(),
            ),
            Column::num("n", numbers.iter().copied().map(Some).collect()),
            Column::string("k", labels.iter().map(|v| Some((*v).to_string())).collect()),
        ])
        .unwrap()
    }

    fn sum(values: &[f64]) -> f64 {
        values.iter().sum()
    }

    #[test]
    fn numeric_charts_share_bins_and_each_side_sums_to_one() {
        let real = table(&[0.0, 5.0, 10.0], &["a", "a", "b"]);
        let synthetic = table(&[1.0, 2.0, 50.0], &["a", "b", "b"]);
        let chart = column_comparison(&real, &synthetic, &meta(), "n")
            .unwrap()
            .unwrap();
        assert!(chart.numeric);
        assert_eq!(chart.real.len(), CHART_BINS);
        assert_eq!(chart.edges.len(), CHART_BINS);
        assert!((sum(&chart.real) - 1.0).abs() < 1e-9);
        assert!((sum(&chart.synthetic) - 1.0).abs() < 1e-9);
        // The value outside the real range lands in the top bin instead of being lost.
        assert!((chart.synthetic[CHART_BINS - 1] - 1.0 / 3.0).abs() < 1e-9);
    }

    #[test]
    fn category_charts_rank_by_real_frequency() {
        let real = table(&[1.0, 2.0, 3.0], &["rare", "common", "common"]);
        let synthetic = table(&[1.0, 2.0, 3.0], &["rare", "rare", "new"]);
        let chart = column_comparison(&real, &synthetic, &meta(), "k")
            .unwrap()
            .unwrap();
        assert!(!chart.numeric);
        assert_eq!(chart.labels, vec!["common", "rare", "Other"]);
        assert!((chart.real[0] - 2.0 / 3.0).abs() < 1e-9);
        assert!((chart.synthetic[1] - 2.0 / 3.0).abs() < 1e-9);
        assert!((chart.synthetic[2] - 1.0 / 3.0).abs() < 1e-9);
    }

    #[test]
    fn long_category_lists_are_combined() {
        let labels: Vec<String> = (0..40).map(|i| format!("c{i}")).collect();
        let refs: Vec<&str> = labels.iter().map(String::as_str).collect();
        let numbers: Vec<f64> = (0..40).map(f64::from).collect();
        let data = table(&numbers, &refs);
        let chart = column_comparison(&data, &data, &meta(), "k")
            .unwrap()
            .unwrap();
        assert_eq!(chart.labels.len(), CHART_CATEGORIES + 1);
        assert_eq!(chart.labels.last().unwrap(), "Other");
        assert!((sum(&chart.real) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn keys_have_no_chart() {
        let data = table(&[1.0], &["a"]);
        assert_eq!(
            column_comparison(&data, &data, &meta(), "id").unwrap(),
            None
        );
    }

    #[test]
    fn pair_grid_uses_modeled_columns_and_gives_one_on_the_diagonal() {
        let data = table(&[1.0, 2.0, 3.0, 4.0], &["a", "a", "b", "b"]);
        let grid = pair_grid(&data, &data, &meta()).unwrap();
        assert_eq!(grid.columns, vec!["n", "k"]);
        assert_eq!(grid.real[0][0], Some(1.0));
        assert_eq!(grid.real, grid.synthetic);
        assert!(grid.real[0][1].unwrap() > 0.9);
    }
}
