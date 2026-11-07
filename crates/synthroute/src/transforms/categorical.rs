//! Category encoders: uniform, label and one-hot. A missing value counts as its
//! own category, so missingness is modeled with everything else.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use synthroute_core::SynthRng;

/// The categories of a column, in a fixed order, with their shares of the data.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CategoryIndex {
    labels: Vec<Option<String>>,
    shares: Vec<f64>,
    positions: BTreeMap<Option<String>, usize>,
}

impl CategoryIndex {
    /// Learns categories from labels. With a given `order` (an ordinal column),
    /// categories follow it, with others after. Without one, they run from most to
    /// least frequent, breaking ties by label, so the order never depends on
    /// anything but the data (decision D-014).
    pub fn fit(labels: &[Option<String>], order: Option<&[String]>) -> Self {
        let mut counts: BTreeMap<Option<String>, usize> = BTreeMap::new();
        for label in labels {
            *counts.entry(label.clone()).or_insert(0) += 1;
        }
        let mut ranked: Vec<(Option<String>, usize)> = counts.into_iter().collect();
        match order {
            Some(order) => {
                let rank = |label: &Option<String>| match label {
                    Some(text) => order.iter().position(|o| o == text).unwrap_or(order.len()),
                    None => order.len() + 1,
                };
                ranked.sort_by(|a, b| rank(&a.0).cmp(&rank(&b.0)).then_with(|| a.0.cmp(&b.0)));
            }
            None => ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0))),
        }
        let total = labels.len().max(1) as f64;
        let shares = ranked
            .iter()
            .map(|(_, count)| *count as f64 / total)
            .collect();
        let labels: Vec<Option<String>> = ranked.into_iter().map(|(label, _)| label).collect();
        let positions = labels
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, label)| (label, index))
            .collect();
        Self {
            labels,
            shares,
            positions,
        }
    }

    /// Number of categories.
    pub fn len(&self) -> usize {
        self.labels.len()
    }

    pub fn is_empty(&self) -> bool {
        self.labels.is_empty()
    }

    pub fn labels(&self) -> &[Option<String>] {
        &self.labels
    }

    pub fn shares(&self) -> &[f64] {
        &self.shares
    }

    /// Position of a label, if it was seen in training.
    pub fn position(&self, label: &Option<String>) -> Option<usize> {
        self.positions.get(label).copied()
    }

    /// Position of a label, with unseen labels going to the most common category.
    pub fn position_or_common(&self, label: &Option<String>) -> usize {
        self.position(label).unwrap_or_else(|| {
            (0..self.len())
                .max_by(|a, b| {
                    self.shares[*a]
                        .total_cmp(&self.shares[*b])
                        .then_with(|| b.cmp(a))
                })
                .unwrap_or(0)
        })
    }

    /// The label at a position, clamped to the valid range.
    pub fn label(&self, position: usize) -> Option<String> {
        self.labels
            .get(position.min(self.len().saturating_sub(1)))
            .cloned()
            .flatten()
    }
}

/// Maps categories to sub-intervals of `[0, 1]` sized by their shares. Values are
/// drawn uniformly inside the interval, which gives the column a uniform marginal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UniformEncoder {
    /// Upper edge of each category's interval.
    upper: Vec<f64>,
}

impl UniformEncoder {
    pub fn fit(index: &CategoryIndex) -> Self {
        Self::from_shares(index.shares())
    }

    /// Builds intervals from category shares that sum to 1.
    pub fn from_shares(shares: &[f64]) -> Self {
        let mut total = 0.0;
        let mut upper: Vec<f64> = shares
            .iter()
            .map(|share| {
                total += share;
                total
            })
            .collect();
        if let Some(last) = upper.last_mut() {
            *last = 1.0;
        }
        Self { upper }
    }

    /// Each interval's upper end, in order. The last is 1.
    pub fn upper_ends(&self) -> &[f64] {
        &self.upper
    }

    /// The interval for a category.
    pub fn interval(&self, position: usize) -> (f64, f64) {
        let low = if position == 0 {
            0.0
        } else {
            self.upper[position - 1]
        };
        (low, self.upper[position])
    }

    pub fn encode(&self, position: usize, rng: &mut SynthRng) -> f64 {
        let (low, high) = self.interval(position);
        rng.uniform_range(low, high)
    }

    /// The category whose interval holds `value`.
    pub fn decode(&self, value: f64) -> usize {
        let position = self.upper.partition_point(|edge| *edge <= value);
        position.min(self.upper.len().saturating_sub(1))
    }
}

/// Maps categories to their positions as plain numbers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LabelEncoder;

impl LabelEncoder {
    pub fn encode(position: usize) -> f64 {
        position as f64
    }

    /// Rounds to the nearest valid position.
    pub fn decode(value: f64, categories: usize) -> usize {
        if !value.is_finite() || categories == 0 {
            return 0;
        }
        (value.round().max(0.0) as usize).min(categories - 1)
    }
}

/// Maps categories to one 0-or-1 value per category.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OneHotEncoder;

impl OneHotEncoder {
    pub fn encode(position: usize, categories: usize) -> Vec<f64> {
        let mut values = vec![0.0; categories];
        if let Some(slot) = values.get_mut(position) {
            *slot = 1.0;
        }
        values
    }

    /// The position of the largest value. The first one wins a tie.
    pub fn decode(values: &[f64]) -> usize {
        let mut best = 0;
        for (index, value) in values.iter().enumerate() {
            if *value > values[best] {
                best = index;
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn labels(values: &[&str]) -> Vec<Option<String>> {
        values
            .iter()
            .map(|v| {
                if v.is_empty() {
                    None
                } else {
                    Some((*v).to_string())
                }
            })
            .collect()
    }

    #[test]
    fn categories_run_from_most_to_least_frequent_with_stable_ties() {
        let index = CategoryIndex::fit(&labels(&["b", "a", "c", "c", "a", "c"]), None);
        assert_eq!(index.labels(), labels(&["c", "a", "b"]).as_slice());
        assert_eq!(index.shares(), &[0.5, 2.0 / 6.0, 1.0 / 6.0]);
        // Ties break by label, whatever order they arrive in.
        let forward = CategoryIndex::fit(&labels(&["x", "y"]), None);
        let backward = CategoryIndex::fit(&labels(&["y", "x"]), None);
        assert_eq!(forward, backward);
    }

    #[test]
    fn an_ordinal_order_is_respected_with_others_after() {
        let order = vec!["low".to_string(), "mid".to_string(), "high".to_string()];
        let index = CategoryIndex::fit(&labels(&["high", "low", "other", "", "low"]), Some(&order));
        assert_eq!(
            index.labels(),
            labels(&["low", "high", "other", ""]).as_slice()
        );
    }

    #[test]
    fn missing_is_its_own_category() {
        let index = CategoryIndex::fit(&labels(&["a", ""]), None);
        assert_eq!(index.len(), 2);
        assert!(index.position(&None).is_some());
    }

    #[test]
    fn unseen_labels_go_to_the_most_common_category() {
        let index = CategoryIndex::fit(&labels(&["a", "a", "b"]), None);
        assert_eq!(index.position(&Some("zzz".into())), None);
        assert_eq!(index.position_or_common(&Some("zzz".into())), 0);
        let order = vec!["b".to_string(), "a".to_string()];
        let ordered = CategoryIndex::fit(&labels(&["a", "a", "b"]), Some(&order));
        assert_eq!(
            ordered.label(ordered.position_or_common(&Some("zzz".into()))),
            Some("a".into())
        );
    }

    #[test]
    fn uniform_intervals_match_shares() {
        let index = CategoryIndex::fit(&labels(&["a", "a", "a", "b"]), None);
        let encoder = UniformEncoder::fit(&index);
        assert_eq!(encoder.interval(0), (0.0, 0.75));
        assert_eq!(encoder.interval(1), (0.75, 1.0));
        assert_eq!(encoder.decode(0.0), 0);
        assert_eq!(encoder.decode(0.74), 0);
        assert_eq!(encoder.decode(0.75), 1);
        assert_eq!(encoder.decode(1.0), 1);
        assert_eq!(encoder.decode(5.0), 1);
        assert_eq!(encoder.decode(-5.0), 0);
    }

    #[test]
    fn label_encoder_rounds_and_clamps() {
        assert_eq!(LabelEncoder::decode(1.4, 3), 1);
        assert_eq!(LabelEncoder::decode(-1.0, 3), 0);
        assert_eq!(LabelEncoder::decode(9.0, 3), 2);
        assert_eq!(LabelEncoder::decode(f64::NAN, 3), 0);
    }

    #[test]
    fn one_hot_encoder_picks_the_largest() {
        assert_eq!(OneHotEncoder::encode(1, 3), vec![0.0, 1.0, 0.0]);
        assert_eq!(OneHotEncoder::decode(&[0.1, 0.7, 0.2]), 1);
        assert_eq!(OneHotEncoder::decode(&[0.5, 0.5]), 0);
    }

    proptest! {
        // The gate for this milestone: every encoder reverses exactly.
        #[test]
        fn every_encoder_reverses(
            raw in prop::collection::vec(0u8..12, 1..200),
            seed in any::<u64>(),
        ) {
            let values: Vec<Option<String>> = raw
                .iter()
                .map(|v| if *v == 0 { None } else { Some(format!("c{v}")) })
                .collect();
            let index = CategoryIndex::fit(&values, None);
            let uniform = UniformEncoder::fit(&index);
            let mut rng = SynthRng::new(seed);
            for value in &values {
                let position = index.position(value).unwrap();
                prop_assert_eq!(&index.label(position), value);
                prop_assert_eq!(uniform.decode(uniform.encode(position, &mut rng)), position);
                prop_assert_eq!(LabelEncoder::decode(LabelEncoder::encode(position), index.len()), position);
                prop_assert_eq!(OneHotEncoder::decode(&OneHotEncoder::encode(position, index.len())), position);
            }
        }

        // Draws through the encoder reproduce category shares.
        #[test]
        fn uniform_decoding_of_uniform_values_follows_shares(
            raw in prop::collection::vec(0u8..4, 50..200),
            seed in any::<u64>(),
        ) {
            let values: Vec<Option<String>> = raw.iter().map(|v| Some(v.to_string())).collect();
            let index = CategoryIndex::fit(&values, None);
            let encoder = UniformEncoder::fit(&index);
            let mut rng = SynthRng::new(seed);
            let draws = 20_000;
            let mut counts = vec![0usize; index.len()];
            for _ in 0..draws {
                counts[encoder.decode(rng.uniform())] += 1;
            }
            for (count, share) in counts.iter().zip(index.shares()) {
                prop_assert!((*count as f64 / draws as f64 - share).abs() < 0.02);
            }
        }
    }
}
