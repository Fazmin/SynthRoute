//! Numeric normalizers: to a standard normal through a fitted distribution, or to
//! a mode and position within it through a mixture.

use serde::{Deserialize, Serialize};
use synthroute_core::SynthRng;
use synthroute_stats::{DistributionKind, GaussianMixture, Marginal, MixtureOptions};

/// Maps a column to standard normal scores through its fitted distribution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GaussianNormalizer {
    marginal: Marginal,
}

impl GaussianNormalizer {
    pub fn fit(kind: DistributionKind, values: &[f64]) -> Self {
        Self {
            marginal: Marginal::fit(kind, values),
        }
    }

    pub fn marginal(&self) -> &Marginal {
        &self.marginal
    }

    pub fn forward(&self, value: f64) -> f64 {
        self.marginal.to_normal(value)
    }

    pub fn reverse(&self, score: f64) -> f64 {
        self.marginal.from_normal(score)
    }
}

/// Mode-specific normalization (Xu et al. 2019, section 4.2). A value becomes the
/// component it belongs to, plus its position relative to that component.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClusterNormalizer {
    mixture: GaussianMixture,
}

/// The paper's scale: positions are in units of four standard deviations.
const STD_SPAN: f64 = 4.0;

impl ClusterNormalizer {
    pub fn fit(values: &[f64], options: &MixtureOptions) -> Self {
        Self {
            mixture: GaussianMixture::fit(values, options),
        }
    }

    pub fn components(&self) -> usize {
        self.mixture.components()
    }

    pub fn mixture(&self) -> &GaussianMixture {
        &self.mixture
    }

    /// Samples a component in proportion to its density at `value`, then computes
    /// `α = (value − mean) / (4 std)`, clipped to `[-1, 1]`, the range of the
    /// generator's tanh output. The paper leaves clipping implicit (decision D-018).
    pub fn encode(&self, value: f64, rng: &mut SynthRng, scratch: &mut Vec<f64>) -> (f64, usize) {
        let component = self.mixture.sample_component(value, rng, scratch);
        let alpha =
            (value - self.mixture.means[component]) / (STD_SPAN * self.mixture.stds[component]);
        (alpha.clamp(-1.0, 1.0), component)
    }

    /// `value = mean + 4 std α`.
    pub fn decode(&self, alpha: f64, component: usize) -> f64 {
        let component = component.min(self.components() - 1);
        self.mixture.means[component]
            + STD_SPAN * self.mixture.stds[component] * alpha.clamp(-1.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn gaussian_normalizer_gives_standard_normal_scores() {
        let mut rng = SynthRng::new(1);
        let values: Vec<f64> = (0..20_000).map(|_| 3.0 * rng.gamma(2.0)).collect();
        let normalizer = GaussianNormalizer::fit(DistributionKind::Gamma, &values);
        let scores: Vec<f64> = values.iter().map(|v| normalizer.forward(*v)).collect();
        let mean = scores.iter().sum::<f64>() / scores.len() as f64;
        let variance = scores.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / scores.len() as f64;
        assert!(mean.abs() < 0.03, "{mean}");
        assert!((variance - 1.0).abs() < 0.05, "{variance}");
    }

    #[test]
    fn cluster_normalizer_uses_the_papers_formula() {
        let normalizer = ClusterNormalizer {
            mixture: GaussianMixture {
                weights: vec![1.0],
                means: vec![10.0],
                stds: vec![2.0],
            },
        };
        let mut rng = SynthRng::new(2);
        let mut scratch = Vec::new();
        // α = (14 − 10) / (4 × 2) = 0.5.
        assert_eq!(normalizer.encode(14.0, &mut rng, &mut scratch), (0.5, 0));
        assert_eq!(normalizer.decode(0.5, 0), 14.0);
    }

    #[test]
    fn cluster_normalizer_places_values_in_their_own_mode() {
        let mut rng = SynthRng::new(3);
        let mut values: Vec<f64> = (0..5000).map(|_| -20.0 + rng.normal()).collect();
        values.extend((0..5000).map(|_| 20.0 + rng.normal()));
        let normalizer = ClusterNormalizer::fit(&values, &MixtureOptions::default());
        assert_eq!(normalizer.components(), 2);
        let mut scratch = Vec::new();
        assert_eq!(normalizer.encode(-20.0, &mut rng, &mut scratch).1, 0);
        assert_eq!(normalizer.encode(20.0, &mut rng, &mut scratch).1, 1);
    }

    #[test]
    fn far_outliers_are_clipped_and_decode_within_the_span() {
        let normalizer = ClusterNormalizer {
            mixture: GaussianMixture {
                weights: vec![1.0],
                means: vec![0.0],
                stds: vec![1.0],
            },
        };
        let mut rng = SynthRng::new(4);
        let mut scratch = Vec::new();
        let (alpha, component) = normalizer.encode(1e9, &mut rng, &mut scratch);
        assert_eq!(alpha, 1.0);
        assert_eq!(normalizer.decode(alpha, component), 4.0);
    }

    #[test]
    fn an_out_of_range_component_is_clamped() {
        let normalizer = ClusterNormalizer {
            mixture: GaussianMixture {
                weights: vec![1.0],
                means: vec![5.0],
                stds: vec![1.0],
            },
        };
        assert_eq!(normalizer.decode(0.0, 99), 5.0);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(30))]

        // The gate for this milestone: values within the normalizer's range reverse exactly.
        #[test]
        fn cluster_normalizer_reverses(
            means in prop::collection::vec(-100f64..100.0, 1..5),
            seed in any::<u64>(),
        ) {
            let mut rng = SynthRng::new(seed);
            let values: Vec<f64> = (0..400)
                .map(|i| means[i % means.len()] + rng.normal())
                .collect();
            let normalizer = ClusterNormalizer::fit(&values, &MixtureOptions::default());
            let mut scratch = Vec::new();
            for value in values.iter().take(100) {
                let (alpha, component) = normalizer.encode(*value, &mut rng, &mut scratch);
                prop_assert!((-1.0..=1.0).contains(&alpha));
                // Only values clipped at the span's edge can change.
                if alpha.abs() < 1.0 {
                    prop_assert!((normalizer.decode(alpha, component) - value).abs() < 1e-6);
                }
            }
        }

        // Scores map back to nearly the same value.
        #[test]
        fn gaussian_normalizer_reverses(
            values in prop::collection::vec(-1000f64..1000.0, 5..60),
            pick in 0usize..1000,
        ) {
            let spread = values.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                - values.iter().copied().fold(f64::INFINITY, f64::min);
            prop_assume!(spread > 1e-3);
            let value = values[pick % values.len()];
            for kind in DistributionKind::ALL {
                let normalizer = GaussianNormalizer::fit(kind, &values);
                let back = normalizer.reverse(normalizer.forward(value));
                prop_assert!((back - value).abs() <= 0.08 * spread + 1e-6, "{kind:?}: {value} became {back}");
            }
        }
    }
}
