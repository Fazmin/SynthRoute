//! Individual metrics. Definitions are in `docs/clean-room/SPEC.md`, section 12.
//!
//! Each score runs from 0 (worst) to 1 (best). A metric returns `None` when the
//! real data gives it nothing to compare, so callers can leave it out of an
//! average rather than count it as a success or a failure.

use std::collections::{BTreeMap, BTreeSet};

use synthroute_core::ColumnData;

/// Non-missing numeric values of a column. Datetimes become seconds and booleans
/// 0 or 1. Text columns give an empty list.
pub fn present_numbers(data: &ColumnData) -> Vec<f64> {
    data.as_numbers()
        .unwrap_or_default()
        .into_iter()
        .flatten()
        .collect()
}

/// The two-sample Kolmogorov-Smirnov statistic: the largest gap between two
/// empirical CDFs. Both inputs must be non-empty.
pub fn ks_statistic(a: &[f64], b: &[f64]) -> f64 {
    let mut a = a.to_vec();
    let mut b = b.to_vec();
    a.sort_unstable_by(f64::total_cmp);
    b.sort_unstable_by(f64::total_cmp);
    let (mut i, mut j, mut largest) = (0usize, 0usize, 0f64);
    while i < a.len() && j < b.len() {
        let value = a[i].min(b[j]);
        // Steps past all copies of a value before comparing, so ties don't count as gaps.
        while i < a.len() && a[i] <= value {
            i += 1;
        }
        while j < b.len() && b[j] <= value {
            j += 1;
        }
        let gap = (i as f64 / a.len() as f64 - j as f64 / b.len() as f64).abs();
        largest = largest.max(gap);
    }
    largest
}

/// `1 − KS`, ignoring missing values. `None` if the real data has no values;
/// 0 if only the synthetic data is empty.
pub fn ks_complement_values(real: &[f64], synthetic: &[f64]) -> Option<f64> {
    if real.is_empty() {
        return None;
    }
    if synthetic.is_empty() {
        return Some(0.0);
    }
    Some(1.0 - ks_statistic(real, synthetic))
}

/// `1 − KS` for two columns.
pub fn ks_complement(real: &ColumnData, synthetic: &ColumnData) -> Option<f64> {
    ks_complement_values(&present_numbers(real), &present_numbers(synthetic))
}

/// Counts each present label.
fn label_counts(data: &ColumnData) -> (BTreeMap<String, f64>, f64) {
    let mut counts = BTreeMap::new();
    let mut total = 0.0;
    for label in data.as_labels().into_iter().flatten() {
        *counts.entry(label).or_insert(0.0) += 1.0;
        total += 1.0;
    }
    (counts, total)
}

/// `1 − ½ Σ|R − S|` over category frequencies, ignoring missing values.
pub fn tv_complement(real: &ColumnData, synthetic: &ColumnData) -> Option<f64> {
    let (real_counts, real_total) = label_counts(real);
    if real_total == 0.0 {
        return None;
    }
    let (synthetic_counts, synthetic_total) = label_counts(synthetic);
    if synthetic_total == 0.0 {
        return Some(0.0);
    }
    let categories: BTreeSet<&String> = real_counts.keys().chain(synthetic_counts.keys()).collect();
    let distance: f64 = categories
        .into_iter()
        .map(|category| {
            let r = real_counts.get(category).copied().unwrap_or(0.0) / real_total;
            let s = synthetic_counts.get(category).copied().unwrap_or(0.0) / synthetic_total;
            (r - s).abs()
        })
        .sum();
    Some(1.0 - 0.5 * distance)
}

/// Pearson correlation of paired values, or `None` if either side is constant
/// or there are fewer than two pairs.
pub fn pearson(pairs: &[(f64, f64)]) -> Option<f64> {
    if pairs.len() < 2 {
        return None;
    }
    let n = pairs.len() as f64;
    let mean_x = pairs.iter().map(|p| p.0).sum::<f64>() / n;
    let mean_y = pairs.iter().map(|p| p.1).sum::<f64>() / n;
    let (mut xx, mut yy, mut xy) = (0.0, 0.0, 0.0);
    for (x, y) in pairs {
        xx += (x - mean_x).powi(2);
        yy += (y - mean_y).powi(2);
        xy += (x - mean_x) * (y - mean_y);
    }
    if xx <= 0.0 || yy <= 0.0 {
        return None;
    }
    Some((xy / (xx * yy).sqrt()).clamp(-1.0, 1.0))
}

/// Ranks with ties sharing their average rank.
fn ranks(values: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_unstable_by(|&a, &b| values[a].total_cmp(&values[b]));
    let mut result = vec![0.0; values.len()];
    let mut start = 0;
    while start < order.len() {
        let mut end = start + 1;
        while end < order.len() && values[order[end]] == values[order[start]] {
            end += 1;
        }
        let average = (start + end - 1) as f64 / 2.0 + 1.0;
        for &index in &order[start..end] {
            result[index] = average;
        }
        start = end;
    }
    result
}

/// Spearman correlation: Pearson on ranks.
pub fn spearman(pairs: &[(f64, f64)]) -> Option<f64> {
    let xs: Vec<f64> = pairs.iter().map(|p| p.0).collect();
    let ys: Vec<f64> = pairs.iter().map(|p| p.1).collect();
    let rank_pairs: Vec<(f64, f64)> = ranks(&xs).into_iter().zip(ranks(&ys)).collect();
    pearson(&rank_pairs)
}

/// Rows where both numeric columns are present.
pub fn complete_pairs(a: &ColumnData, b: &ColumnData) -> Vec<(f64, f64)> {
    match (a.as_numbers(), b.as_numbers()) {
        (Some(a), Some(b)) => a
            .into_iter()
            .zip(b)
            .filter_map(|(x, y)| Some((x?, y?)))
            .collect(),
        _ => Vec::new(),
    }
}

/// The correlation coefficient to compare.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Coefficient {
    Pearson,
    Spearman,
}

/// `1 − |S − R| / 2`. `None` if the real correlation is undefined. A synthetic
/// correlation that's undefined, such as from a constant column, counts as 0.
pub fn correlation_similarity(
    real: (&ColumnData, &ColumnData),
    synthetic: (&ColumnData, &ColumnData),
    coefficient: Coefficient,
) -> Option<f64> {
    let compute = |pairs: &[(f64, f64)]| match coefficient {
        Coefficient::Pearson => pearson(pairs),
        Coefficient::Spearman => spearman(pairs),
    };
    let r = compute(&complete_pairs(real.0, real.1))?;
    let s = compute(&complete_pairs(synthetic.0, synthetic.1)).unwrap_or(0.0);
    Some(1.0 - (s - r).abs() / 2.0)
}

/// A normalized contingency table over category pairs.
fn contingency(
    a: &[Option<String>],
    b: &[Option<String>],
) -> BTreeMap<(Option<String>, Option<String>), f64> {
    let mut table = BTreeMap::new();
    let total = a.len().min(b.len()) as f64;
    if total == 0.0 {
        return table;
    }
    for (x, y) in a.iter().zip(b) {
        *table.entry((x.clone(), y.clone())).or_insert(0.0) += 1.0 / total;
    }
    table
}

/// `1 − ½ Σ|S − R|` over joint frequencies. Missing counts as its own category.
pub fn contingency_similarity_labels(
    real: (&[Option<String>], &[Option<String>]),
    synthetic: (&[Option<String>], &[Option<String>]),
) -> Option<f64> {
    let real_table = contingency(real.0, real.1);
    if real_table.is_empty() {
        return None;
    }
    let synthetic_table = contingency(synthetic.0, synthetic.1);
    if synthetic_table.is_empty() {
        return Some(0.0);
    }
    let keys: BTreeSet<_> = real_table.keys().chain(synthetic_table.keys()).collect();
    let distance: f64 = keys
        .into_iter()
        .map(|key| {
            (real_table.get(key).copied().unwrap_or(0.0)
                - synthetic_table.get(key).copied().unwrap_or(0.0))
            .abs()
        })
        .sum();
    Some(1.0 - 0.5 * distance)
}

/// Cramér's V between two label columns, from 0 (no association) to 1. Missing
/// counts as its own category. `None` if either column has a single category.
pub fn cramers_v(a: &[Option<String>], b: &[Option<String>]) -> Option<f64> {
    let n = a.len().min(b.len()) as f64;
    if n == 0.0 {
        return None;
    }
    let mut joint: BTreeMap<(&Option<String>, &Option<String>), f64> = BTreeMap::new();
    let mut left: BTreeMap<&Option<String>, f64> = BTreeMap::new();
    let mut right: BTreeMap<&Option<String>, f64> = BTreeMap::new();
    for (x, y) in a.iter().zip(b) {
        *joint.entry((x, y)).or_insert(0.0) += 1.0;
        *left.entry(x).or_insert(0.0) += 1.0;
        *right.entry(y).or_insert(0.0) += 1.0;
    }
    let smaller = left.len().min(right.len());
    if smaller < 2 {
        return None;
    }
    let mut chi_square = 0.0;
    for (x, x_count) in &left {
        for (y, y_count) in &right {
            let expected = x_count * y_count / n;
            let observed = joint.get(&(*x, *y)).copied().unwrap_or(0.0);
            chi_square += (observed - expected).powi(2) / expected;
        }
    }
    Some(
        (chi_square / (n * (smaller - 1) as f64))
            .sqrt()
            .clamp(0.0, 1.0),
    )
}

/// Equal-width bins fitted to real values and applied to both real and synthetic
/// data. Synthetic values outside the real range go in the end bins (decision D-060).
#[derive(Debug, Clone)]
pub struct Binner {
    low: f64,
    width: f64,
    bins: usize,
}

impl Binner {
    /// Fits bins to the values. `None` if there are no values.
    pub fn fit(values: &[f64], bins: usize) -> Option<Self> {
        let low = values.iter().copied().reduce(f64::min)?;
        let high = values.iter().copied().reduce(f64::max)?;
        Some(Self {
            low,
            width: (high - low) / bins.max(1) as f64,
            bins: bins.max(1),
        })
    }

    pub fn bin(&self, value: f64) -> usize {
        if self.width <= 0.0 {
            return 0;
        }
        (((value - self.low) / self.width).floor().max(0.0) as usize).min(self.bins - 1)
    }

    /// Turns a numeric column into bin labels, keeping missing values missing.
    pub fn labels(&self, data: &ColumnData) -> Vec<Option<String>> {
        data.as_numbers()
            .unwrap_or_default()
            .into_iter()
            .map(|value| value.map(|v| format!("bin{}", self.bin(v))))
            .collect()
    }
}

/// Default number of bins for numeric columns in mixed comparisons.
pub const DEFAULT_BINS: usize = 10;

/// Share of synthetic values inside the real min and max. Missing synthetic
/// values count as valid only if the real data has missing values.
pub fn boundary_adherence(real: &ColumnData, synthetic: &ColumnData) -> Option<f64> {
    let values = present_numbers(real);
    let low = values.iter().copied().reduce(f64::min)?;
    let high = values.iter().copied().reduce(f64::max)?;
    let real_has_missing = real.null_count() > 0;
    let synthetic_values = synthetic.as_numbers()?;
    if synthetic_values.is_empty() {
        return Some(0.0);
    }
    let valid = synthetic_values
        .iter()
        .filter(|value| match value {
            Some(v) => (low..=high).contains(v),
            None => real_has_missing,
        })
        .count();
    Some(valid as f64 / synthetic_values.len() as f64)
}

/// Share of synthetic values that are real categories. Missing synthetic values
/// count as valid only if the real data has missing values.
pub fn category_adherence(real: &ColumnData, synthetic: &ColumnData) -> Option<f64> {
    let real_labels = real.as_labels();
    if real_labels.is_empty() {
        return None;
    }
    let known: BTreeSet<&Option<String>> = real_labels.iter().collect();
    let synthetic_labels = synthetic.as_labels();
    if synthetic_labels.is_empty() {
        return Some(0.0);
    }
    let valid = synthetic_labels
        .iter()
        .filter(|label| known.contains(label))
        .count();
    Some(valid as f64 / synthetic_labels.len() as f64)
}

/// Share of values that are unique and present. A missing key never counts.
pub fn key_uniqueness(data: &ColumnData) -> Option<f64> {
    let labels = data.as_labels();
    if labels.is_empty() {
        return None;
    }
    let distinct: BTreeSet<&String> = labels.iter().flatten().collect();
    Some(distinct.len() as f64 / labels.len() as f64)
}

/// Share of present foreign key values that match a parent key.
pub fn referential_integrity(parent_key: &ColumnData, foreign_key: &ColumnData) -> Option<f64> {
    let parents = parent_key.as_labels();
    let known: BTreeSet<&String> = parents.iter().flatten().collect();
    let children = foreign_key.as_labels();
    let present: Vec<&String> = children.iter().flatten().collect();
    if present.is_empty() {
        return None;
    }
    let valid = present
        .iter()
        .filter(|value| known.contains(*value))
        .count();
    Some(valid as f64 / present.len() as f64)
}

/// Child rows per parent row, including parents with none.
pub fn child_counts(parent_key: &ColumnData, foreign_key: &ColumnData) -> Vec<f64> {
    let mut counts: BTreeMap<String, f64> = BTreeMap::new();
    for key in parent_key.as_labels().into_iter().flatten() {
        counts.insert(key, 0.0);
    }
    for key in foreign_key.as_labels().into_iter().flatten() {
        if let Some(count) = counts.get_mut(&key) {
            *count += 1.0;
        }
    }
    counts.into_values().collect()
}

/// KSComplement of child counts per parent.
pub fn cardinality_shape_similarity(
    real: (&ColumnData, &ColumnData),
    synthetic: (&ColumnData, &ColumnData),
) -> Option<f64> {
    ks_complement_values(
        &child_counts(real.0, real.1),
        &child_counts(synthetic.0, synthetic.1),
    )
}

/// Share of synthetic parents whose child count lies within the real min and max.
pub fn cardinality_boundary_adherence(
    real: (&ColumnData, &ColumnData),
    synthetic: (&ColumnData, &ColumnData),
) -> Option<f64> {
    let real_counts = child_counts(real.0, real.1);
    let low = real_counts.iter().copied().reduce(f64::min)?;
    let high = real_counts.iter().copied().reduce(f64::max)?;
    let synthetic_counts = child_counts(synthetic.0, synthetic.1);
    if synthetic_counts.is_empty() {
        return Some(0.0);
    }
    let valid = synthetic_counts
        .iter()
        .filter(|c| (low..=high).contains(*c))
        .count();
    Some(valid as f64 / synthetic_counts.len() as f64)
}

/// `1 − |S_p − R_p|` on the share of missing values.
pub fn missing_value_similarity(real: &ColumnData, synthetic: &ColumnData) -> Option<f64> {
    if real.is_empty() {
        return None;
    }
    if synthetic.is_empty() {
        return Some(0.0);
    }
    let share = |data: &ColumnData| data.null_count() as f64 / data.len() as f64;
    Some(1.0 - (share(synthetic) - share(real)).abs())
}

/// How much of the real range the synthetic values reach. Going past the real
/// range isn't penalized.
pub fn range_coverage(real: &ColumnData, synthetic: &ColumnData) -> Option<f64> {
    let real_values = present_numbers(real);
    let real_low = real_values.iter().copied().reduce(f64::min)?;
    let real_high = real_values.iter().copied().reduce(f64::max)?;
    let span = real_high - real_low;
    if span <= 0.0 {
        return None;
    }
    let synthetic_values = present_numbers(synthetic);
    let Some(synthetic_low) = synthetic_values.iter().copied().reduce(f64::min) else {
        return Some(0.0);
    };
    let synthetic_high = synthetic_values
        .iter()
        .copied()
        .reduce(f64::max)
        .unwrap_or(synthetic_low);
    let shortfall = ((synthetic_low - real_low) / span).max(0.0)
        + ((real_high - synthetic_high) / span).max(0.0);
    Some((1.0 - shortfall).max(0.0))
}

/// Share of real categories that appear in the synthetic data.
pub fn category_coverage(real: &ColumnData, synthetic: &ColumnData) -> Option<f64> {
    let (real_counts, _) = label_counts(real);
    if real_counts.is_empty() {
        return None;
    }
    let (synthetic_counts, _) = label_counts(synthetic);
    let covered = real_counts
        .keys()
        .filter(|k| synthetic_counts.contains_key(*k))
        .count();
    Some(covered as f64 / real_counts.len() as f64)
}

/// A summary statistic for comparing columns or sequences.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Statistic {
    Mean,
    Median,
    Std,
    Min,
    Max,
}

/// Computes a statistic. `None` on empty input.
pub fn statistic(values: &[f64], which: Statistic) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let n = values.len() as f64;
    Some(match which {
        Statistic::Mean => values.iter().sum::<f64>() / n,
        Statistic::Median => {
            let mut sorted = values.to_vec();
            sorted.sort_unstable_by(f64::total_cmp);
            let mid = sorted.len() / 2;
            if sorted.len() % 2 == 1 {
                sorted[mid]
            } else {
                (sorted[mid - 1] + sorted[mid]) / 2.0
            }
        }
        Statistic::Std => {
            let mean = values.iter().sum::<f64>() / n;
            (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt()
        }
        Statistic::Min => values.iter().copied().fold(f64::INFINITY, f64::min),
        Statistic::Max => values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    })
}

/// `1 − |f(r) − f(s)| / (max(r) − min(r))`, clipped to 0.
pub fn statistic_similarity(
    real: &ColumnData,
    synthetic: &ColumnData,
    which: Statistic,
) -> Option<f64> {
    let real_values = present_numbers(real);
    let span = statistic(&real_values, Statistic::Max)? - statistic(&real_values, Statistic::Min)?;
    if span <= 0.0 {
        return None;
    }
    let real_stat = statistic(&real_values, which)?;
    let Some(synthetic_stat) = statistic(&present_numbers(synthetic), which) else {
        return Some(0.0);
    };
    Some((1.0 - (real_stat - synthetic_stat).abs() / span).max(0.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nums(values: &[f64]) -> ColumnData {
        ColumnData::Num(values.iter().copied().map(Some).collect())
    }

    fn labels(values: &[&str]) -> ColumnData {
        ColumnData::Str(values.iter().map(|v| Some((*v).to_string())).collect())
    }

    fn opt_labels(values: &[Option<&str>]) -> Vec<Option<String>> {
        values.iter().map(|v| v.map(str::to_string)).collect()
    }

    fn close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-9, "{actual} != {expected}");
    }

    // Each expected value below is worked out by hand in a comment.

    #[test]
    fn ks_matches_hand_worked_values() {
        // CDFs of [1,2,3,4] and [3,4,5,6]: at 2, 0.5 vs 0. At 4, 1 vs 0.5. Largest gap 0.5.
        close(
            ks_statistic(&[1.0, 2.0, 3.0, 4.0], &[3.0, 4.0, 5.0, 6.0]),
            0.5,
        );
        // Fully separated samples: gap 1.
        close(ks_statistic(&[1.0, 2.0], &[3.0, 4.0]), 1.0);
        // Same sample: gap 0.
        close(ks_statistic(&[1.0, 2.0, 2.0], &[1.0, 2.0, 2.0]), 0.0);
        // [1,1,2] vs [1,2,2]: at 1, 2/3 vs 1/3. At 2, 1 vs 1. Largest gap 1/3.
        close(ks_statistic(&[1.0, 1.0, 2.0], &[1.0, 2.0, 2.0]), 1.0 / 3.0);
    }

    #[test]
    fn ks_complement_handles_missing_and_empty() {
        let real = ColumnData::Num(vec![Some(1.0), None, Some(2.0)]);
        let same = ColumnData::Num(vec![None, Some(2.0), Some(1.0)]);
        close(ks_complement(&real, &same).unwrap(), 1.0);
        assert_eq!(ks_complement(&ColumnData::Num(vec![None]), &same), None);
        close(
            ks_complement(&real, &ColumnData::Num(vec![None])).unwrap(),
            0.0,
        );
    }

    #[test]
    fn ks_complement_reads_datetimes_as_numbers() {
        let real = ColumnData::Time(vec![Some(0), Some(1_000_000)]);
        let synthetic = ColumnData::Time(vec![Some(5_000_000), Some(6_000_000)]);
        close(ks_complement(&real, &synthetic).unwrap(), 0.0);
    }

    #[test]
    fn tv_complement_matches_hand_worked_values() {
        // R = {a: .5, b: .5}, S = {a: .75, b: .25}. Distance ½(.25+.25) = .25.
        close(
            tv_complement(&labels(&["a", "b"]), &labels(&["a", "a", "a", "b"])).unwrap(),
            0.75,
        );
        // No overlap: distance 1.
        close(
            tv_complement(&labels(&["a"]), &labels(&["b"])).unwrap(),
            0.0,
        );
        // Missing values are ignored on both sides.
        let with_missing = ColumnData::Str(vec![Some("a".into()), None]);
        close(tv_complement(&with_missing, &labels(&["a"])).unwrap(), 1.0);
    }

    #[test]
    fn pearson_matches_hand_worked_values() {
        close(pearson(&[(1.0, 2.0), (2.0, 4.0), (3.0, 6.0)]).unwrap(), 1.0);
        close(
            pearson(&[(1.0, 3.0), (2.0, 2.0), (3.0, 1.0)]).unwrap(),
            -1.0,
        );
        // x=[1,2,3], y=[1,3,2]: cov sum = 1, var sums = 2 and 2, so r = 1/2.
        close(pearson(&[(1.0, 1.0), (2.0, 3.0), (3.0, 2.0)]).unwrap(), 0.5);
        assert_eq!(pearson(&[(1.0, 1.0), (1.0, 2.0)]), None);
        assert_eq!(pearson(&[(1.0, 1.0)]), None);
    }

    #[test]
    fn spearman_sees_monotonic_relationships_pearson_understates() {
        let pairs: Vec<(f64, f64)> = (1..=5)
            .map(|x| (f64::from(x), f64::from(x).powi(5)))
            .collect();
        close(spearman(&pairs).unwrap(), 1.0);
        assert!(pearson(&pairs).unwrap() < 1.0);
        // Ties share their average rank: ranks of [1,1,2] are [1.5,1.5,3].
        assert_eq!(ranks(&[1.0, 1.0, 2.0]), vec![1.5, 1.5, 3.0]);
    }

    #[test]
    fn correlation_similarity_matches_formula() {
        let a = nums(&[1.0, 2.0, 3.0]);
        let up = nums(&[1.0, 2.0, 3.0]);
        let down = nums(&[3.0, 2.0, 1.0]);
        // R = 1, S = -1: 1 - 2/2 = 0.
        close(
            correlation_similarity((&a, &up), (&a, &down), Coefficient::Pearson).unwrap(),
            0.0,
        );
        close(
            correlation_similarity((&a, &up), (&a, &up), Coefficient::Spearman).unwrap(),
            1.0,
        );
        // Constant real column: undefined, so left out.
        let flat = nums(&[1.0, 1.0, 1.0]);
        assert_eq!(
            correlation_similarity((&a, &flat), (&a, &up), Coefficient::Pearson),
            None
        );
        // Constant synthetic column: S counts as 0. R = 1, so 1 - 1/2 = 0.5.
        close(
            correlation_similarity((&a, &up), (&a, &flat), Coefficient::Pearson).unwrap(),
            0.5,
        );
    }

    #[test]
    fn contingency_similarity_matches_hand_worked_values() {
        let a = opt_labels(&[Some("x"), Some("x"), Some("y"), Some("y")]);
        let b = opt_labels(&[Some("p"), Some("q"), Some("p"), Some("q")]);
        close(
            contingency_similarity_labels((&a, &b), (&a, &b)).unwrap(),
            1.0,
        );
        // Real: (x,p)(x,q)(y,p)(y,q), each .25. Synthetic: (x,p) only.
        // Distance: |.25-1| + 3(.25) = 1.5, so score = 1 - .75 = .25.
        let sa = opt_labels(&[Some("x")]);
        let sb = opt_labels(&[Some("p")]);
        close(
            contingency_similarity_labels((&a, &b), (&sa, &sb)).unwrap(),
            0.25,
        );
    }

    #[test]
    fn contingency_similarity_counts_missing_as_a_category() {
        let a = opt_labels(&[None, Some("x")]);
        let b = opt_labels(&[Some("p"), Some("p")]);
        let sa = opt_labels(&[Some("x"), Some("x")]);
        let sb = opt_labels(&[Some("p"), Some("p")]);
        // Real: (none,p) .5, (x,p) .5. Synthetic: (x,p) 1. Distance .5 + .5 = 1, score .5.
        close(
            contingency_similarity_labels((&a, &b), (&sa, &sb)).unwrap(),
            0.5,
        );
    }

    #[test]
    fn cramers_v_matches_hand_worked_values() {
        // A perfect association across two categories: V = 1.
        let a = opt_labels(&[Some("x"), Some("x"), Some("y"), Some("y")]);
        let b = opt_labels(&[Some("p"), Some("p"), Some("q"), Some("q")]);
        close(cramers_v(&a, &b).unwrap(), 1.0);
        // Independent: each cell equals its expectation, so V = 0.
        let c = opt_labels(&[Some("p"), Some("q"), Some("p"), Some("q")]);
        close(cramers_v(&a, &c).unwrap(), 0.0);
        // One category: undefined.
        let flat = opt_labels(&[Some("p"), Some("p"), Some("p"), Some("p")]);
        assert_eq!(cramers_v(&a, &flat), None);
    }

    #[test]
    fn binner_uses_the_real_range_and_clamps_outside_values() {
        let bins = Binner::fit(&[0.0, 10.0], 10).unwrap();
        assert_eq!(bins.bin(0.0), 0);
        assert_eq!(bins.bin(5.0), 5);
        assert_eq!(bins.bin(10.0), 9);
        assert_eq!(bins.bin(-3.0), 0);
        assert_eq!(bins.bin(99.0), 9);
        let flat = Binner::fit(&[2.0, 2.0], 10).unwrap();
        assert_eq!(flat.bin(2.0), 0);
        assert!(Binner::fit(&[], 10).is_none());
    }

    #[test]
    fn boundary_adherence_matches_hand_worked_values() {
        let real = nums(&[0.0, 10.0]);
        // 0, 5 and 10 are in. 11 is out. Score 3/4.
        close(
            boundary_adherence(&real, &nums(&[0.0, 5.0, 10.0, 11.0])).unwrap(),
            0.75,
        );
    }

    #[test]
    fn boundary_adherence_treats_missing_by_what_real_has() {
        let synthetic = ColumnData::Num(vec![Some(1.0), None]);
        close(
            boundary_adherence(&nums(&[0.0, 2.0]), &synthetic).unwrap(),
            0.5,
        );
        let real = ColumnData::Num(vec![Some(0.0), Some(2.0), None]);
        close(boundary_adherence(&real, &synthetic).unwrap(), 1.0);
    }

    #[test]
    fn category_adherence_treats_missing_by_what_real_has() {
        let synthetic = ColumnData::Str(vec![Some("a".into()), Some("z".into()), None, None]);
        close(
            category_adherence(&labels(&["a", "b"]), &synthetic).unwrap(),
            0.25,
        );
        let real = ColumnData::Str(vec![Some("a".into()), None]);
        close(category_adherence(&real, &synthetic).unwrap(), 0.75);
    }

    #[test]
    fn key_uniqueness_counts_repeats_and_missing_keys() {
        close(key_uniqueness(&labels(&["a", "b"])).unwrap(), 1.0);
        close(key_uniqueness(&labels(&["a", "a"])).unwrap(), 0.5);
        close(
            key_uniqueness(&ColumnData::Str(vec![Some("a".into()), None])).unwrap(),
            0.5,
        );
    }

    #[test]
    fn referential_integrity_ignores_missing_foreign_keys() {
        let parents = labels(&["a", "b"]);
        let children = ColumnData::Str(vec![Some("a".into()), Some("z".into()), None]);
        close(referential_integrity(&parents, &children).unwrap(), 0.5);
        assert_eq!(
            referential_integrity(&parents, &ColumnData::Str(vec![None])),
            None
        );
    }

    #[test]
    fn child_counts_include_parents_with_no_children() {
        let parents = labels(&["a", "b", "c"]);
        let children = labels(&["a", "a", "c", "orphan"]);
        // a: 2, b: 0, c: 1.
        assert_eq!(child_counts(&parents, &children), vec![2.0, 0.0, 1.0]);
    }

    #[test]
    fn cardinality_metrics_match_hand_worked_values() {
        let real_parents = labels(&["a", "b"]);
        let real_children = labels(&["a", "a", "b"]); // counts 2, 1
        let synthetic_parents = labels(&["x", "y"]);
        let synthetic_children = labels(&["x", "x", "x", "y"]); // counts 3, 1
        // CDFs: at 1, .5 and .5. At 2, 1 and .5. At 3, 1 and 1. Gap .5.
        close(
            cardinality_shape_similarity(
                (&real_parents, &real_children),
                (&synthetic_parents, &synthetic_children),
            )
            .unwrap(),
            0.5,
        );
        // Real bounds 1 to 2. Synthetic 3 is out, 1 is in.
        close(
            cardinality_boundary_adherence(
                (&real_parents, &real_children),
                (&synthetic_parents, &synthetic_children),
            )
            .unwrap(),
            0.5,
        );
    }

    #[test]
    fn missing_value_similarity_matches_formula() {
        let real = ColumnData::Num(vec![None, Some(1.0)]);
        let synthetic = ColumnData::Num(vec![Some(1.0), Some(2.0), Some(3.0), None]);
        // |.25 - .5| = .25.
        close(missing_value_similarity(&real, &synthetic).unwrap(), 0.75);
    }

    #[test]
    fn range_coverage_matches_hand_worked_values() {
        let real = nums(&[0.0, 10.0]);
        close(range_coverage(&real, &nums(&[0.0, 10.0])).unwrap(), 1.0);
        // Falls short by 2 at the bottom and 3 at the top: 1 - .2 - .3 = .5.
        close(range_coverage(&real, &nums(&[2.0, 7.0])).unwrap(), 0.5);
        // Going past the range isn't penalized.
        close(range_coverage(&real, &nums(&[-5.0, 15.0])).unwrap(), 1.0);
        // No overlap at all clips to 0.
        close(range_coverage(&real, &nums(&[20.0, 30.0])).unwrap(), 0.0);
    }

    #[test]
    fn category_coverage_matches_formula() {
        close(
            category_coverage(&labels(&["a", "b"]), &labels(&["a", "z"])).unwrap(),
            0.5,
        );
    }

    #[test]
    fn statistics_match_hand_worked_values() {
        let values = [1.0, 2.0, 3.0, 4.0];
        close(statistic(&values, Statistic::Mean).unwrap(), 2.5);
        close(statistic(&values, Statistic::Median).unwrap(), 2.5);
        close(statistic(&[1.0, 5.0, 9.0], Statistic::Median).unwrap(), 5.0);
        close(statistic(&values, Statistic::Std).unwrap(), 1.25f64.sqrt());
        close(statistic(&values, Statistic::Min).unwrap(), 1.0);
        close(statistic(&values, Statistic::Max).unwrap(), 4.0);
        assert_eq!(statistic(&[], Statistic::Mean), None);
    }

    #[test]
    fn statistic_similarity_matches_formula() {
        let real = nums(&[0.0, 10.0]); // Mean 5, range 10.
        let synthetic = nums(&[7.0, 7.0]); // Mean 7.
        close(
            statistic_similarity(&real, &synthetic, Statistic::Mean).unwrap(),
            0.8,
        );
        // A large gap clips to 0.
        close(
            statistic_similarity(&real, &nums(&[100.0]), Statistic::Mean).unwrap(),
            0.0,
        );
    }
}
