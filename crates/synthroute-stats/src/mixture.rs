//! A one-dimensional variational Bayesian Gaussian mixture, following Bishop's
//! PRML section 10.2. A small Dirichlet concentration lets unneeded components
//! shrink away, so the number of modes is learned. The default limits of 10
//! components and 0.005 weight are documented for the cluster normalizer.

use serde::{Deserialize, Serialize};
use synthroute_core::SynthRng;

use crate::special::digamma;

/// Settings for [`GaussianMixture::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MixtureOptions {
    pub max_components: usize,
    /// A component needs at least this weight to be kept.
    pub weight_threshold: f64,
    pub max_iterations: usize,
    /// At most this many values are used, evenly spaced through the sorted data.
    pub max_fit_rows: usize,
}

impl Default for MixtureOptions {
    fn default() -> Self {
        Self {
            max_components: 10,
            weight_threshold: 0.005,
            max_iterations: 200,
            max_fit_rows: 20_000,
        }
    }
}

/// A fitted mixture. Weights sum to 1.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GaussianMixture {
    pub weights: Vec<f64>,
    pub means: Vec<f64>,
    pub stds: Vec<f64>,
}

/// Dirichlet concentration for the prior over weights. Small values favor
/// leaving components empty, per PRML 10.2.
const WEIGHT_CONCENTRATION: f64 = 1e-3;
/// How strongly the prior pulls component means toward the overall mean.
const MEAN_PRECISION: f64 = 1e-3;

impl GaussianMixture {
    /// Fits a mixture. Non-finite values are ignored. With fewer than two distinct
    /// values, the result is a single narrow component.
    pub fn fit(values: &[f64], options: &MixtureOptions) -> GaussianMixture {
        let mut sorted: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
        sorted.sort_unstable_by(f64::total_cmp);
        if sorted.is_empty() {
            return Self::single(0.0, 1.0);
        }
        let n = sorted.len() as f64;
        let mean = sorted.iter().sum::<f64>() / n;
        let variance = sorted.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
        let range = sorted[sorted.len() - 1] - sorted[0];
        // Floors component width so a repeated value can't produce a zero width.
        let min_std = (1e-3 * variance.sqrt()).max(1e-6 * range).max(1e-9);
        if variance <= 0.0 || range <= 0.0 {
            return Self::single(mean, min_std);
        }

        let data: Vec<f64> = if sorted.len() > options.max_fit_rows {
            (0..options.max_fit_rows)
                .map(|i| sorted[i * sorted.len() / options.max_fit_rows])
                .collect()
        } else {
            sorted
        };
        let components = options.max_components.clamp(1, data.len());
        let fit = run_variational(&data, components, mean, variance, options.max_iterations);

        let total: f64 = fit.alpha.iter().sum();
        let fitted: Vec<Part> = (0..components)
            .map(|k| Part {
                weight: fit.alpha[k] / total,
                mean: fit.m[k],
                std: (fit.b[k] / fit.a[k]).sqrt().max(min_std),
            })
            .collect();
        // Merging comes first, so a small slice of a large mode joins it rather
        // than being dropped by the weight threshold.
        let kept: Vec<Part> = merge_unimodal(fitted)
            .into_iter()
            .filter(|part| part.weight >= options.weight_threshold)
            .collect();
        if kept.is_empty() {
            return Self::single(mean, variance.sqrt());
        }
        let kept_total: f64 = kept.iter().map(|part| part.weight).sum();
        GaussianMixture {
            weights: kept.iter().map(|part| part.weight / kept_total).collect(),
            means: kept.iter().map(|part| part.mean).collect(),
            stds: kept.iter().map(|part| part.std).collect(),
        }
    }

    fn single(mean: f64, std: f64) -> Self {
        Self {
            weights: vec![1.0],
            means: vec![mean],
            stds: vec![std],
        }
    }

    pub fn components(&self) -> usize {
        self.weights.len()
    }

    /// `ρ_k = weight_k × N(x; mean_k, std_k)` for each component, without the
    /// shared `1/√(2π)` factor, which cancels when normalizing.
    pub fn weighted_densities(&self, x: f64, out: &mut Vec<f64>) {
        out.clear();
        for k in 0..self.components() {
            let z = (x - self.means[k]) / self.stds[k];
            out.push(self.weights[k] / self.stds[k] * (-0.5 * z * z).exp());
        }
    }

    /// Picks a component for `x` in proportion to its density there. A value far
    /// from every component falls back to the one with the nearest mean.
    pub fn sample_component(&self, x: f64, rng: &mut SynthRng, scratch: &mut Vec<f64>) -> usize {
        self.weighted_densities(x, scratch);
        if scratch.iter().sum::<f64>() > 0.0 {
            rng.weighted_index(scratch)
        } else {
            self.nearest_component(x)
        }
    }

    fn nearest_component(&self, x: f64) -> usize {
        (0..self.components())
            .min_by(|&a, &b| {
                let distance = |k: usize| ((x - self.means[k]) / self.stds[k]).abs();
                distance(a).total_cmp(&distance(b))
            })
            .unwrap_or(0)
    }
}

/// One mixture component.
#[derive(Debug, Clone, Copy)]
struct Part {
    weight: f64,
    mean: f64,
    std: f64,
}

/// True if two components together form a single peak: no dip between their means.
fn forms_one_peak(a: Part, b: Part) -> bool {
    const POINTS: usize = 65;
    let density = |x: f64| {
        let term = |part: Part| {
            let z = (x - part.mean) / part.std;
            part.weight / part.std * (-0.5 * z * z).exp()
        };
        term(a) + term(b)
    };
    let values: Vec<f64> = (0..POINTS)
        .map(|i| density(a.mean + (b.mean - a.mean) * i as f64 / (POINTS - 1) as f64))
        .collect();
    !values.windows(3).any(|w| w[1] < w[0] && w[1] < w[2])
}

/// Widest allowed ratio between two components' standard deviations for a merge.
/// A narrow body and a wide tail describe different scales, and a neural encoding
/// loses resolution on the body if they're forced together.
const MAX_MERGE_WIDTH_RATIO: f64 = 2.0;

/// Variational fits often describe one mode with several near-duplicate
/// components. Merges neighbors of similar width that form one peak, closest
/// first. A merged pair keeps the mean and variance of the two together.
fn merge_unimodal(mut parts: Vec<Part>) -> Vec<Part> {
    parts.sort_unstable_by(|a, b| a.mean.total_cmp(&b.mean));
    loop {
        let closest = parts
            .windows(2)
            .enumerate()
            .filter(|(_, pair)| {
                pair[0].std.max(pair[1].std) <= MAX_MERGE_WIDTH_RATIO * pair[0].std.min(pair[1].std)
                    && forms_one_peak(pair[0], pair[1])
            })
            .min_by(|(_, a), (_, b)| (a[1].mean - a[0].mean).total_cmp(&(b[1].mean - b[0].mean)))
            .map(|(index, _)| index);
        let Some(index) = closest else {
            return parts;
        };
        let (a, b) = (parts[index], parts[index + 1]);
        let weight = a.weight + b.weight;
        let mean = (a.weight * a.mean + b.weight * b.mean) / weight;
        let second_moment = (a.weight * (a.std * a.std + a.mean * a.mean)
            + b.weight * (b.std * b.std + b.mean * b.mean))
            / weight;
        parts[index] = Part {
            weight,
            mean,
            std: (second_moment - mean * mean)
                .max(0.0)
                .sqrt()
                .max(a.std.min(b.std)),
        };
        parts.remove(index + 1);
    }
}

struct VariationalFit {
    alpha: Vec<f64>,
    m: Vec<f64>,
    a: Vec<f64>,
    b: Vec<f64>,
}

/// Coordinate ascent on the variational bound. `data` must be sorted.
fn run_variational(
    data: &[f64],
    components: usize,
    mean: f64,
    variance: f64,
    iterations: usize,
) -> VariationalFit {
    let n = data.len();
    // Normal-Gamma prior: weakly informative, scaled to the data.
    let a0 = 1.0;
    let b0 = variance / components as f64;

    // Starts components at evenly spaced quantiles with wide, overlapping shares of
    // the data. Hard slices get stuck as narrow pieces of one mode. This start needs
    // no randomness, so fitting is deterministic.
    let start_width = variance.sqrt() / 2.0;
    let centers: Vec<f64> = (0..components)
        .map(|k| data[(2 * k + 1) * n / (2 * components)])
        .collect();
    let mut responsibilities = vec![0.0; n * components];
    for (i, value) in data.iter().enumerate() {
        let row = &mut responsibilities[i * components..(i + 1) * components];
        let mut total = 0.0;
        for (slot, center) in row.iter_mut().zip(&centers) {
            let z = (value - center) / start_width;
            *slot = (-0.5 * z * z).exp();
            total += *slot;
        }
        for slot in row.iter_mut() {
            *slot /= total;
        }
    }

    let mut fit = VariationalFit {
        alpha: vec![0.0; components],
        m: vec![0.0; components],
        a: vec![0.0; components],
        b: vec![0.0; components],
    };
    let mut beta = vec![0.0; components];
    let mut previous_counts = vec![f64::MAX; components];

    for _ in 0..iterations.max(1) {
        // Update the parameters from the responsibilities.
        let mut counts = vec![0.0; components];
        let mut sums = vec![0.0; components];
        for (i, value) in data.iter().enumerate() {
            for k in 0..components {
                let r = responsibilities[i * components + k];
                counts[k] += r;
                sums[k] += r * value;
            }
        }
        let mut scatter = vec![0.0; components];
        for (i, value) in data.iter().enumerate() {
            for k in 0..components {
                if counts[k] > 0.0 {
                    let centered = value - sums[k] / counts[k];
                    scatter[k] += responsibilities[i * components + k] * centered * centered;
                }
            }
        }
        for k in 0..components {
            let component_mean = if counts[k] > 0.0 {
                sums[k] / counts[k]
            } else {
                mean
            };
            fit.alpha[k] = WEIGHT_CONCENTRATION + counts[k];
            beta[k] = MEAN_PRECISION + counts[k];
            fit.m[k] = (MEAN_PRECISION * mean + counts[k] * component_mean) / beta[k];
            fit.a[k] = a0 + 0.5 * counts[k];
            fit.b[k] = b0
                + 0.5
                    * (scatter[k]
                        + MEAN_PRECISION * counts[k] * (component_mean - mean).powi(2) / beta[k]);
        }

        let change: f64 = counts
            .iter()
            .zip(&previous_counts)
            .map(|(now, before)| (now - before).abs())
            .fold(0.0, f64::max);
        previous_counts.copy_from_slice(&counts);
        if change < 1e-3 * n as f64 / components as f64 * 1e-2 {
            break;
        }

        // Update the responsibilities from the parameters.
        let alpha_total: f64 = fit.alpha.iter().sum();
        let log_weight: Vec<f64> = fit
            .alpha
            .iter()
            .map(|a| digamma(*a) - digamma(alpha_total))
            .collect();
        let log_precision: Vec<f64> = (0..components)
            .map(|k| digamma(fit.a[k]) - fit.b[k].ln())
            .collect();
        let precision: Vec<f64> = (0..components).map(|k| fit.a[k] / fit.b[k]).collect();
        for (i, value) in data.iter().enumerate() {
            let row = &mut responsibilities[i * components..(i + 1) * components];
            let mut largest = f64::NEG_INFINITY;
            for k in 0..components {
                let squared = (value - fit.m[k]).powi(2);
                row[k] = log_weight[k] + 0.5 * log_precision[k]
                    - 0.5 * (1.0 / beta[k] + precision[k] * squared);
                largest = largest.max(row[k]);
            }
            let mut total = 0.0;
            for r in row.iter_mut() {
                *r = (*r - largest).exp();
                total += *r;
            }
            for r in row.iter_mut() {
                *r /= total;
            }
        }
    }
    fit
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn mixture_sample(parts: &[(f64, f64, usize)], seed: u64) -> Vec<f64> {
        let mut rng = SynthRng::new(seed);
        let mut values = Vec::new();
        for (mean, std, count) in parts {
            values.extend((0..*count).map(|_| mean + std * rng.normal()));
        }
        values
    }

    fn close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{actual} != {expected} (tolerance {tolerance})"
        );
    }

    #[test]
    fn milestone_gate_recovers_planted_modes() {
        let values = mixture_sample(
            &[(-10.0, 1.0, 3000), (0.0, 0.5, 2000), (20.0, 2.0, 5000)],
            1,
        );
        let fit = GaussianMixture::fit(&values, &MixtureOptions::default());
        assert_eq!(fit.components(), 3, "{fit:?}");
        close(fit.means[0], -10.0, 0.2);
        close(fit.means[1], 0.0, 0.2);
        close(fit.means[2], 20.0, 0.3);
        close(fit.stds[0], 1.0, 0.15);
        close(fit.stds[1], 0.5, 0.15);
        close(fit.stds[2], 2.0, 0.25);
        close(fit.weights[0], 0.3, 0.02);
        close(fit.weights[1], 0.2, 0.02);
        close(fit.weights[2], 0.5, 0.02);
    }

    #[test]
    fn one_mode_becomes_one_component() {
        let values = mixture_sample(&[(5.0, 1.0, 10_000)], 2);
        let fit = GaussianMixture::fit(&values, &MixtureOptions::default());
        assert_eq!(fit.components(), 1, "{fit:?}");
        close(fit.means[0], 5.0, 0.05);
        close(fit.stds[0], 1.0, 0.05);
    }

    #[test]
    fn weights_sum_to_one_and_respect_the_threshold() {
        let values = mixture_sample(&[(0.0, 1.0, 5000), (50.0, 1.0, 5000)], 3);
        let options = MixtureOptions {
            weight_threshold: 0.2,
            ..MixtureOptions::default()
        };
        let fit = GaussianMixture::fit(&values, &options);
        close(fit.weights.iter().sum::<f64>(), 1.0, 1e-9);
        assert!(fit.weights.iter().all(|w| *w >= 0.2));
    }

    #[test]
    fn component_limit_is_respected() {
        let values = mixture_sample(
            &[
                (0.0, 0.1, 100),
                (10.0, 0.1, 100),
                (20.0, 0.1, 100),
                (30.0, 0.1, 100),
            ],
            4,
        );
        let options = MixtureOptions {
            max_components: 2,
            ..MixtureOptions::default()
        };
        assert!(GaussianMixture::fit(&values, &options).components() <= 2);
    }

    #[test]
    fn a_rare_mode_above_the_threshold_survives() {
        let values = mixture_sample(&[(0.0, 1.0, 9800), (100.0, 1.0, 200)], 5);
        let fit = GaussianMixture::fit(&values, &MixtureOptions::default());
        let rare = fit.means.iter().position(|m| (*m - 100.0).abs() < 2.0);
        assert!(rare.is_some(), "{fit:?}");
        close(fit.weights[rare.unwrap()], 0.02, 0.005);
    }

    #[test]
    fn merging_requires_a_single_peak_and_preserves_moments() {
        let part = |weight, mean, std| Part { weight, mean, std };
        // Means 1 apart with std 1: certainly unimodal, so they merge.
        let merged = merge_unimodal(vec![part(0.5, 0.0, 1.0), part(0.5, 1.0, 1.0)]);
        assert_eq!(merged.len(), 1);
        close(merged[0].mean, 0.5, 1e-12);
        // Variance of the pair: 1 + .25 = 1.25.
        close(merged[0].std, 1.25f64.sqrt(), 1e-12);
        // Means 10 apart with std 1: two real modes, so they stay apart.
        assert_eq!(
            merge_unimodal(vec![part(0.5, 0.0, 1.0), part(0.5, 10.0, 1.0)]).len(),
            2
        );
    }

    #[test]
    fn a_narrow_body_and_wide_tail_stay_separate() {
        let part = |weight, mean, std| Part { weight, mean, std };
        let body_and_tail = vec![part(0.9, 0.0, 1.0), part(0.1, 1.0, 20.0)];
        assert_eq!(merge_unimodal(body_and_tail).len(), 2);
    }

    #[test]
    fn a_skewed_mode_keeps_enough_components_to_cover_its_tail() {
        let mut rng = SynthRng::new(10);
        let values: Vec<f64> = (0..10_000).map(|_| rng.gamma(1.0)).collect();
        let fit = GaussianMixture::fit(&values, &MixtureOptions::default());
        // Whatever the count, nearly every value must sit within 4 std of some
        // component, because that's the range the neural encoding can represent.
        let covered = values
            .iter()
            .filter(|v| {
                fit.means
                    .iter()
                    .zip(&fit.stds)
                    .any(|(m, s)| (*v - m).abs() <= 4.0 * s)
            })
            .count();
        assert!(
            covered as f64 / values.len() as f64 > 0.99,
            "{covered}, {fit:?}"
        );
    }

    #[test]
    fn degenerate_inputs_give_one_narrow_component() {
        for values in [
            vec![],
            vec![3.0],
            vec![3.0, 3.0, 3.0],
            vec![f64::NAN, f64::INFINITY],
        ] {
            let fit = GaussianMixture::fit(&values, &MixtureOptions::default());
            assert_eq!(fit.components(), 1);
            assert!(fit.stds[0] > 0.0);
            assert!(fit.means[0].is_finite());
        }
    }

    #[test]
    fn fitting_is_deterministic() {
        let values = mixture_sample(&[(0.0, 1.0, 1000), (5.0, 1.0, 1000)], 6);
        let options = MixtureOptions::default();
        assert_eq!(
            GaussianMixture::fit(&values, &options),
            GaussianMixture::fit(&values, &options)
        );
    }

    #[test]
    fn large_data_is_thinned_without_changing_the_answer_much() {
        let values = mixture_sample(&[(0.0, 1.0, 30_000), (20.0, 1.0, 30_000)], 7);
        let options = MixtureOptions {
            max_fit_rows: 2000,
            ..MixtureOptions::default()
        };
        let fit = GaussianMixture::fit(&values, &options);
        assert_eq!(fit.components(), 2);
        close(fit.means[0], 0.0, 0.2);
        close(fit.means[1], 20.0, 0.2);
    }

    #[test]
    fn sampling_a_component_follows_density_and_handles_far_values() {
        let fit = GaussianMixture {
            weights: vec![0.5, 0.5],
            means: vec![0.0, 10.0],
            stds: vec![1.0, 1.0],
        };
        let mut rng = SynthRng::new(8);
        let mut scratch = Vec::new();
        for _ in 0..100 {
            assert_eq!(fit.sample_component(0.0, &mut rng, &mut scratch), 0);
            assert_eq!(fit.sample_component(10.0, &mut rng, &mut scratch), 1);
        }
        // So far out that every density is zero: uses the nearest mean.
        assert_eq!(fit.sample_component(1e9, &mut rng, &mut scratch), 1);
        assert_eq!(fit.sample_component(-1e9, &mut rng, &mut scratch), 0);
        // Halfway, both components should come up.
        let upper = (0..2000)
            .filter(|_| fit.sample_component(5.0, &mut rng, &mut scratch) == 1)
            .count();
        assert!((upper as i64 - 1000).abs() < 120, "{upper}");
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(30))]

        #[test]
        fn any_finite_input_gives_a_valid_mixture(values in prop::collection::vec(-1e9f64..1e9, 1..200)) {
            let fit = GaussianMixture::fit(&values, &MixtureOptions::default());
            prop_assert!(fit.components() >= 1);
            prop_assert!((fit.weights.iter().sum::<f64>() - 1.0).abs() < 1e-9);
            prop_assert!(fit.stds.iter().all(|s| *s > 0.0 && s.is_finite()));
            prop_assert!(fit.means.iter().all(|m| m.is_finite()));
        }
    }
}
