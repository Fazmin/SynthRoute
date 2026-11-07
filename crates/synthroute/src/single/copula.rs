//! The Gaussian copula model. See `docs/clean-room/SPEC.md`, section 4.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use synthroute_core::{Job, Result, SynthError, SynthRng};
use synthroute_stats::{Copula, DistributionKind, Fixed, Marginal, MarginalSpec};

use crate::processor::{Encoded, EncodedColumn, EncodedCondition, EncodedKind};
use crate::single::config::GaussianCopulaConfig;
use crate::transforms::{LabelEncoder, OneHotEncoder, UniformEncoder};

/// How a copula represents a category column as numbers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CategoryEncoding {
    /// A sub-interval of `[0, 1]` sized by the category's share. The default.
    Uniform,
    /// The category's position, as a plain number.
    Label,
    /// One 0-or-1 column per category.
    OneHot,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
enum Slot {
    Continuous {
        name: String,
        index: usize,
    },
    Uniform {
        name: String,
        index: usize,
        encoder: UniformEncoder,
        kind: EncodedKind,
        /// Category position at each interval, from the lowest interval up.
        order: Vec<usize>,
    },
    Label {
        name: String,
        index: usize,
        kind: EncodedKind,
        categories: usize,
    },
    OneHot {
        name: String,
        first: usize,
        kind: EncodedKind,
        categories: usize,
    },
}

/// What a column learned, for reports.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LearnedDistribution {
    pub distribution: String,
    pub parameters: BTreeMap<String, f64>,
}

/// A fitted Gaussian copula model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CopulaModel {
    slots: Vec<Slot>,
    copula: Copula,
}

impl CopulaModel {
    pub fn fit(
        encoded: &Encoded,
        config: &GaussianCopulaConfig,
        seed: u64,
        job: &Job,
    ) -> Result<Self> {
        let orders = association_orders(encoded);
        let mut slots = Vec::with_capacity(encoded.columns.len());
        let mut values: Vec<Vec<f64>> = Vec::new();
        let mut specs: Vec<MarginalSpec> = Vec::new();
        for (position, column) in encoded.columns.iter().enumerate() {
            let name = column.name.clone();
            let EncodedKind::Discrete { shares, .. } = &column.kind else {
                let kind = config
                    .numerical_distributions
                    .get(&name)
                    .copied()
                    .unwrap_or(config.default_distribution);
                slots.push(Slot::Continuous {
                    name,
                    index: values.len(),
                });
                values.push(column.values.clone());
                specs.push(MarginalSpec::Fit(kind));
                continue;
            };
            let encoding = config
                .category_encodings
                .get(&name)
                .copied()
                .unwrap_or(CategoryEncoding::Uniform);
            match encoding {
                CategoryEncoding::Uniform => {
                    let order = orders[position].clone();
                    let ranked: Vec<f64> = order.iter().map(|&category| shares[category]).collect();
                    let encoder = UniformEncoder::from_shares(&ranked);
                    let mut rank_of = vec![0; shares.len()];
                    for (rank, &category) in order.iter().enumerate() {
                        rank_of[category] = rank;
                    }
                    let mut rng = SynthRng::keyed_path(seed, "copula-encode", &[position as u64]);
                    let encoded_values = column
                        .values
                        .iter()
                        .map(|value| encoder.encode(rank_of[value.round() as usize], &mut rng))
                        .collect();
                    slots.push(Slot::Uniform {
                        name,
                        index: values.len(),
                        encoder,
                        kind: column.kind.clone(),
                        order,
                    });
                    values.push(encoded_values);
                    specs.push(MarginalSpec::Known(Marginal::Uniform {
                        low: 0.0,
                        high: 1.0,
                    }));
                }
                CategoryEncoding::Label => {
                    slots.push(Slot::Label {
                        name,
                        index: values.len(),
                        kind: column.kind.clone(),
                        categories: shares.len(),
                    });
                    values.push(column.values.clone());
                    specs.push(MarginalSpec::Fit(DistributionKind::GaussianKde));
                }
                CategoryEncoding::OneHot => {
                    slots.push(Slot::OneHot {
                        name,
                        first: values.len(),
                        kind: column.kind.clone(),
                        categories: shares.len(),
                    });
                    for category in 0..shares.len() {
                        values.push(
                            column
                                .values
                                .iter()
                                .map(|value| {
                                    f64::from(u8::from(value.round() as usize == category))
                                })
                                .collect(),
                        );
                        specs.push(MarginalSpec::Fit(DistributionKind::Norm));
                    }
                }
            }
        }
        let copula = Copula::fit_specs(&values, &specs, job)?;
        Ok(Self { slots, copula })
    }

    /// Draws rows, with any fixed values. Conditions this encoding can't express
    /// directly are left for the caller to check after sampling.
    pub fn sample(
        &self,
        rows: usize,
        conditions: &[(String, EncodedCondition)],
        seed: u64,
        job: &Job,
    ) -> Result<Encoded> {
        let fixed = self.fixed_values(conditions)?;
        let drawn = self.copula.sample_fixed(rows, &fixed, seed, job)?;
        let mut columns = Vec::with_capacity(self.slots.len());
        for slot in &self.slots {
            columns.push(match slot {
                Slot::Continuous { name, index } => EncodedColumn {
                    name: name.clone(),
                    kind: EncodedKind::Continuous,
                    values: drawn[*index].clone(),
                },
                Slot::Uniform {
                    name,
                    index,
                    encoder,
                    kind,
                    order,
                } => EncodedColumn {
                    name: name.clone(),
                    kind: kind.clone(),
                    values: drawn[*index]
                        .iter()
                        .map(|u| order[encoder.decode(*u)] as f64)
                        .collect(),
                },
                Slot::Label {
                    name,
                    index,
                    kind,
                    categories,
                } => EncodedColumn {
                    name: name.clone(),
                    kind: kind.clone(),
                    values: drawn[*index]
                        .iter()
                        .map(|value| LabelEncoder::decode(*value, *categories) as f64)
                        .collect(),
                },
                Slot::OneHot {
                    name,
                    first,
                    kind,
                    categories,
                } => EncodedColumn {
                    name: name.clone(),
                    kind: kind.clone(),
                    values: (0..rows)
                        .map(|row| {
                            let scores: Vec<f64> =
                                (0..*categories).map(|k| drawn[first + k][row]).collect();
                            OneHotEncoder::decode(&scores) as f64
                        })
                        .collect(),
                },
            });
        }
        Ok(Encoded { columns, rows })
    }

    fn fixed_values(
        &self,
        conditions: &[(String, EncodedCondition)],
    ) -> Result<Vec<(usize, Fixed)>> {
        let mut fixed = Vec::with_capacity(conditions.len());
        for (name, condition) in conditions {
            let slot = self
                .slots
                .iter()
                .find(|slot| slot_name(slot) == name)
                .ok_or_else(|| SynthError::UnknownColumn(name.clone()))?;
            match (slot, condition) {
                (Slot::Continuous { index, .. }, EncodedCondition::Point(value)) => {
                    fixed.push((*index, Fixed::Value(*value)));
                }
                (
                    Slot::Uniform {
                        index,
                        encoder,
                        order,
                        ..
                    },
                    EncodedCondition::Category(position),
                ) => {
                    let rank = order
                        .iter()
                        .position(|category| category == position)
                        .ok_or_else(|| {
                            SynthError::Config(format!(
                                "column '{name}' has no category at position {position}"
                            ))
                        })?;
                    let (low, high) = encoder.interval(rank);
                    // Stops just short of the top edge, which belongs to the next category.
                    fixed.push((*index, Fixed::Interval(low, high - (high - low) * 1e-9)));
                }
                (Slot::Label { index, .. }, EncodedCondition::Category(position)) => {
                    fixed.push((*index, Fixed::Value(LabelEncoder::encode(*position))));
                }
                // One-hot columns can't be fixed as one number: the caller checks after sampling.
                (Slot::OneHot { .. }, _) => {}
                _ => {
                    return Err(SynthError::Config(format!(
                        "the requested value doesn't fit column '{name}'"
                    )));
                }
            }
        }
        Ok(fixed)
    }

    /// Fitted distributions of the continuous columns. Kernel density has no fixed
    /// set of parameters, so it's left out, as the docs describe.
    pub fn learned_distributions(&self) -> BTreeMap<String, LearnedDistribution> {
        let mut learned = BTreeMap::new();
        for slot in &self.slots {
            if let Slot::Continuous { name, index } = slot {
                let marginal = &self.copula.marginals()[*index];
                if !matches!(marginal, Marginal::Kde { .. }) {
                    learned.insert(
                        name.clone(),
                        LearnedDistribution {
                            distribution: marginal.kind_name().to_string(),
                            parameters: marginal.parameters(),
                        },
                    );
                }
            }
        }
        learned
    }

    /// The fitted correlation between two encoded columns, for tests and reports.
    pub fn correlation_between(&self, a: &str, b: &str) -> Option<f64> {
        let index = |name: &str| {
            self.slots.iter().find_map(|slot| match slot {
                Slot::Continuous { name: n, index }
                | Slot::Uniform { name: n, index, .. }
                | Slot::Label { name: n, index, .. }
                    if n == name =>
                {
                    Some(*index)
                }
                _ => None,
            })
        };
        Some(self.copula.correlation().get(index(a)?, index(b)?))
    }
}

/// How many passes [`association_orders`] makes. A second pass lets category columns
/// respond to each other's new orders.
const ORDERING_PASSES: usize = 2;
/// Below this share of explained variance, a link is treated as noise and the
/// category order isn't changed.
const MIN_ASSOCIATION: f64 = 0.01;

/// Chooses an interval order for each category column. A copula's correlation can
/// only express a monotonic link, so intervals are ordered by the mean of whichever
/// other column the category explains best. A column with no clear link keeps its
/// frequency order, and a column with a meaningful order keeps it (decision D-019).
fn association_orders(encoded: &Encoded) -> Vec<Vec<usize>> {
    let mut orders: Vec<Vec<usize>> = encoded
        .columns
        .iter()
        .map(|column| match &column.kind {
            EncodedKind::Continuous => Vec::new(),
            EncodedKind::Discrete { shares, .. } => (0..shares.len()).collect(),
        })
        .collect();
    // A numeric stand-in for each column: its value, or its interval's center.
    let mut scores: Vec<Vec<f64>> = encoded
        .columns
        .iter()
        .zip(&orders)
        .map(|(column, order)| column_scores(column, order))
        .collect();
    for _ in 0..ORDERING_PASSES {
        for (position, column) in encoded.columns.iter().enumerate() {
            let EncodedKind::Discrete { shares, ordered } = &column.kind else {
                continue;
            };
            // Two categories are monotonic in either order.
            if *ordered || shares.len() < 3 {
                continue;
            }
            let best = scores
                .iter()
                .enumerate()
                .filter(|(other, _)| *other != position)
                .filter_map(|(_, other_scores)| {
                    category_means(&column.values, other_scores, shares.len())
                })
                .filter(|(explained, _)| *explained >= MIN_ASSOCIATION)
                .reduce(|best, next| if next.0 > best.0 { next } else { best });
            if let Some((_, means)) = best {
                let mut order: Vec<usize> = (0..shares.len()).collect();
                order.sort_by(|a, b| means[*a].total_cmp(&means[*b]).then_with(|| a.cmp(b)));
                scores[position] = column_scores(column, &order);
                orders[position] = order;
            }
        }
    }
    orders
}

/// The share of `scores`' variance that categories explain, and each category's
/// mean score. `None` if the scores don't vary.
fn category_means(positions: &[f64], scores: &[f64], categories: usize) -> Option<(f64, Vec<f64>)> {
    let count = scores.len().max(1) as f64;
    let overall = scores.iter().sum::<f64>() / count;
    let total_spread: f64 = scores.iter().map(|v| (v - overall).powi(2)).sum();
    if total_spread <= 0.0 {
        return None;
    }
    let mut sums = vec![0.0; categories];
    let mut counts = vec![0.0; categories];
    for (position, score) in positions.iter().zip(scores) {
        let category = (position.round() as usize).min(categories - 1);
        sums[category] += score;
        counts[category] += 1.0;
    }
    let means: Vec<f64> = sums
        .iter()
        .zip(&counts)
        .map(|(sum, n)| if *n > 0.0 { sum / n } else { overall })
        .collect();
    let between: f64 = means
        .iter()
        .zip(&counts)
        .map(|(mean, n)| n * (mean - overall).powi(2))
        .sum();
    Some((between / total_spread, means))
}

/// A column's values as numbers. A category becomes the center of its interval.
fn column_scores(column: &EncodedColumn, order: &[usize]) -> Vec<f64> {
    match &column.kind {
        EncodedKind::Continuous => column.values.clone(),
        EncodedKind::Discrete { shares, .. } => {
            let mut centers = vec![0.0; shares.len()];
            let mut edge = 0.0;
            for &category in order {
                centers[category] = edge + shares[category] / 2.0;
                edge += shares[category];
            }
            column
                .values
                .iter()
                .map(|value| centers[(value.round() as usize).min(shares.len() - 1)])
                .collect()
        }
    }
}

fn slot_name(slot: &Slot) -> &str {
    match slot {
        Slot::Continuous { name, .. }
        | Slot::Uniform { name, .. }
        | Slot::Label { name, .. }
        | Slot::OneHot { name, .. } => name,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn discrete(name: &str, values: Vec<f64>, categories: usize, ordered: bool) -> EncodedColumn {
        let total = values.len() as f64;
        let shares = (0..categories)
            .map(|k| values.iter().filter(|v| v.round() as usize == k).count() as f64 / total)
            .collect();
        EncodedColumn {
            name: name.to_string(),
            kind: EncodedKind::Discrete { shares, ordered },
            values,
        }
    }

    fn continuous(name: &str, values: Vec<f64>) -> EncodedColumn {
        EncodedColumn {
            name: name.to_string(),
            kind: EncodedKind::Continuous,
            values,
        }
    }

    fn encoded(columns: Vec<EncodedColumn>) -> Encoded {
        let rows = columns[0].values.len();
        Encoded { columns, rows }
    }

    #[test]
    fn categories_are_ordered_by_the_column_they_explain_best() {
        // Positions run 0, 1, 2, but the linked number has means 20, 30, 10.
        let categories = vec![0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0];
        let linked = vec![20.0, 20.0, 20.0, 30.0, 30.0, 10.0, 10.0];
        let orders = association_orders(&encoded(vec![
            discrete("c", categories, 3, false),
            continuous("x", linked),
        ]));
        assert_eq!(orders[0], vec![2, 0, 1]);
    }

    #[test]
    fn a_declared_order_is_kept() {
        let orders = association_orders(&encoded(vec![
            discrete("c", vec![0.0, 1.0, 2.0], 3, true),
            continuous("x", vec![3.0, 2.0, 1.0]),
        ]));
        assert_eq!(orders[0], vec![0, 1, 2]);
    }

    #[test]
    fn with_no_link_the_frequency_order_is_kept() {
        // The number takes the same values in each category, so nothing is explained.
        let orders = association_orders(&encoded(vec![
            discrete("c", vec![0.0, 0.0, 1.0, 1.0, 2.0, 2.0], 3, false),
            continuous("x", vec![1.0, 2.0, 1.0, 2.0, 1.0, 2.0]),
        ]));
        assert_eq!(orders[0], vec![0, 1, 2]);
    }

    #[test]
    fn category_columns_order_against_each_other() {
        // Each value of a goes with one value of b, in a scrambled way: (1,0) (2,1) (0,2).
        let a = vec![1.0, 1.0, 2.0, 2.0, 0.0, 0.0];
        let b = vec![0.0, 0.0, 1.0, 1.0, 2.0, 2.0];
        let orders = association_orders(&encoded(vec![
            discrete("a", a, 3, false),
            discrete("b", b, 3, false),
        ]));
        let rank = |order: &[usize], category: usize| order.iter().position(|c| *c == category);
        // Running through b's order must run through a's matched values in one direction.
        let matched = [1usize, 2, 0];
        let by_b: Vec<usize> = orders[1]
            .iter()
            .map(|&b_value| rank(&orders[0], matched[b_value]).unwrap())
            .collect();
        let ascending = by_b.windows(2).all(|pair| pair[0] < pair[1]);
        let descending = by_b.windows(2).all(|pair| pair[0] > pair[1]);
        assert!(ascending || descending, "{orders:?}");
    }

    #[test]
    fn two_categories_are_left_alone() {
        let orders = association_orders(&encoded(vec![
            discrete("c", vec![0.0, 1.0], 2, false),
            continuous("x", vec![9.0, 1.0]),
        ]));
        assert_eq!(orders[0], vec![0, 1]);
    }
}
