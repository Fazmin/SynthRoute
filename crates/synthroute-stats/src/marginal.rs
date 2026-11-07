//! Single-column distributions: fit, CDF, and inverse CDF.
//!
//! Beta, gamma and KDE have no closed-form inverse, so fitting builds a lookup
//! table with a capped bisection (decision D-010). The table is indexed by normal
//! score, which concentrates its points in the tails, where copulas need them.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use synthroute_core::{Result, SynthError};

use crate::special::{digamma, norm_cdf, norm_ppf, reg_inc_beta, reg_lower_gamma, trigamma};

/// A distribution shape the user can ask for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DistributionKind {
    Norm,
    Beta,
    #[serde(rename = "truncnorm")]
    TruncNorm,
    Uniform,
    Gamma,
    #[serde(rename = "gaussian_kde")]
    GaussianKde,
}

impl DistributionKind {
    /// All kinds, in the order they're offered to users.
    pub const ALL: [DistributionKind; 6] = [
        DistributionKind::Beta,
        DistributionKind::TruncNorm,
        DistributionKind::Norm,
        DistributionKind::Uniform,
        DistributionKind::Gamma,
        DistributionKind::GaussianKde,
    ];

    /// The name used in configuration files.
    pub fn name(self) -> &'static str {
        match self {
            DistributionKind::Norm => "norm",
            DistributionKind::Beta => "beta",
            DistributionKind::TruncNorm => "truncnorm",
            DistributionKind::Uniform => "uniform",
            DistributionKind::Gamma => "gamma",
            DistributionKind::GaussianKde => "gaussian_kde",
        }
    }

    /// Reads a configuration name.
    pub fn parse(name: &str) -> Result<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|kind| kind.name() == name)
            .ok_or_else(|| {
                let options: Vec<&str> = Self::ALL.iter().map(|kind| kind.name()).collect();
                SynthError::Config(format!(
                    "unknown distribution '{name}'. Options: {}",
                    options.join(", ")
                ))
            })
    }
}

/// CDF values are kept this far from 0 and 1, so normal scores stay finite.
const CDF_MARGIN: f64 = 1e-9;

/// Normal scores from `-Z_LIMIT` to `Z_LIMIT` cover the clamped CDF range.
const Z_LIMIT: f64 = 6.2;
const TABLE_POINTS: usize = 257;
const BISECTION_STEPS: usize = 50;

/// KDE keeps at most this many points, because each CDF evaluation visits them all.
const KDE_MAX_POINTS: usize = 2000;
const KDE_CDF_POINTS: usize = 1025;

/// An inverse CDF stored at evenly spaced normal scores.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantileTable {
    values: Vec<f64>,
}

impl QuantileTable {
    /// Builds the table by bisecting `cdf` over `[low, high]`. The number of CDF
    /// calls is fixed, so a misbehaving CDF can't cause a hang.
    fn build(low: f64, high: f64, cdf: impl Fn(f64) -> f64) -> Self {
        let mut values = Vec::with_capacity(TABLE_POINTS);
        let mut floor = low;
        for index in 0..TABLE_POINTS {
            let z = -Z_LIMIT + 2.0 * Z_LIMIT * index as f64 / (TABLE_POINTS - 1) as f64;
            let target = norm_cdf(z);
            let (mut left, mut right) = (floor, high);
            for _ in 0..BISECTION_STEPS {
                let middle = 0.5 * (left + right);
                // A NaN comparison is false, so a bad CDF moves left rather than spinning.
                if cdf(middle) < target {
                    left = middle;
                } else {
                    right = middle;
                }
            }
            let value = 0.5 * (left + right);
            values.push(value);
            // Keeps the table non-decreasing.
            floor = value;
        }
        Self { values }
    }

    /// The value at a normal score, by linear interpolation.
    fn at_normal(&self, z: f64) -> f64 {
        let position =
            (z.clamp(-Z_LIMIT, Z_LIMIT) + Z_LIMIT) / (2.0 * Z_LIMIT) * (TABLE_POINTS - 1) as f64;
        if position.is_nan() {
            return f64::NAN;
        }
        let lower = position.floor() as usize;
        let upper = (lower + 1).min(TABLE_POINTS - 1);
        let fraction = position - lower as f64;
        self.values[lower] * (1.0 - fraction) + self.values[upper] * fraction
    }
}

/// A fitted distribution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Marginal {
    /// Every value is the same, or nothing could be fitted.
    Constant {
        value: f64,
    },
    Norm {
        loc: f64,
        scale: f64,
    },
    TruncNorm {
        low: f64,
        high: f64,
        loc: f64,
        scale: f64,
    },
    Uniform {
        low: f64,
        high: f64,
    },
    Beta {
        a: f64,
        b: f64,
        loc: f64,
        scale: f64,
        table: QuantileTable,
    },
    Gamma {
        shape: f64,
        loc: f64,
        scale: f64,
        table: QuantileTable,
    },
    Kde {
        low: f64,
        high: f64,
        bandwidth: f64,
        /// CDF values at evenly spaced points from `low` to `high`.
        cdf_grid: Vec<f64>,
        table: QuantileTable,
    },
}

/// Mean and standard deviation.
fn moments(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
    (mean, variance.sqrt())
}

impl Marginal {
    /// Fits a distribution to values. Non-finite values are ignored. If the
    /// requested shape can't fit, this falls back to `truncnorm`. Use
    /// [`Marginal::kind_name`] to see what was actually fitted.
    pub fn fit(kind: DistributionKind, values: &[f64]) -> Marginal {
        let finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
        let Some(low) = finite.iter().copied().reduce(f64::min) else {
            return Marginal::Constant { value: 0.0 };
        };
        let high = finite.iter().copied().fold(low, f64::max);
        let (mean, std) = moments(&finite);
        if high <= low || std <= 0.0 {
            return Marginal::Constant { value: low };
        }
        match kind {
            DistributionKind::Norm => Marginal::Norm {
                loc: mean,
                scale: std,
            },
            DistributionKind::Uniform => Marginal::Uniform { low, high },
            DistributionKind::TruncNorm => fit_truncnorm(low, high, mean, std),
            DistributionKind::Beta => fit_beta(low, high, mean, std)
                .unwrap_or_else(|| fit_truncnorm(low, high, mean, std)),
            DistributionKind::Gamma => {
                fit_gamma(&finite, low, high).unwrap_or_else(|| fit_truncnorm(low, high, mean, std))
            }
            DistributionKind::GaussianKde => fit_kde(&finite, low, high, std),
        }
    }

    /// Short name of what was fitted, which may differ from what was requested.
    pub fn kind_name(&self) -> &'static str {
        match self {
            Marginal::Constant { .. } => "constant",
            Marginal::Norm { .. } => "norm",
            Marginal::TruncNorm { .. } => "truncnorm",
            Marginal::Uniform { .. } => "uniform",
            Marginal::Beta { .. } => "beta",
            Marginal::Gamma { .. } => "gamma",
            Marginal::Kde { .. } => "gaussian_kde",
        }
    }

    /// Fitted parameters by name. Empty for KDE, which has no fixed set of them.
    pub fn parameters(&self) -> BTreeMap<String, f64> {
        let pairs: Vec<(&str, f64)> = match self {
            Marginal::Constant { value } => vec![("value", *value)],
            Marginal::Norm { loc, scale } => vec![("loc", *loc), ("scale", *scale)],
            Marginal::TruncNorm {
                low,
                high,
                loc,
                scale,
            } => {
                vec![
                    ("low", *low),
                    ("high", *high),
                    ("loc", *loc),
                    ("scale", *scale),
                ]
            }
            Marginal::Uniform { low, high } => vec![("low", *low), ("high", *high)],
            Marginal::Beta {
                a, b, loc, scale, ..
            } => {
                vec![("a", *a), ("b", *b), ("loc", *loc), ("scale", *scale)]
            }
            Marginal::Gamma {
                shape, loc, scale, ..
            } => {
                vec![("shape", *shape), ("loc", *loc), ("scale", *scale)]
            }
            Marginal::Kde { .. } => Vec::new(),
        };
        pairs
            .into_iter()
            .map(|(name, value)| (name.to_string(), value))
            .collect()
    }

    /// The CDF. For a constant, values at or above it give 1.
    pub fn cdf(&self, x: f64) -> f64 {
        match self {
            Marginal::Constant { value } => {
                if x >= *value {
                    1.0
                } else {
                    0.0
                }
            }
            Marginal::Norm { loc, scale } => norm_cdf((x - loc) / scale),
            Marginal::TruncNorm {
                low,
                high,
                loc,
                scale,
            } => truncnorm_cdf(x, *low, *high, *loc, *scale),
            Marginal::Uniform { low, high } => ((x - low) / (high - low)).clamp(0.0, 1.0),
            Marginal::Beta {
                a, b, loc, scale, ..
            } => reg_inc_beta(*a, *b, (x - loc) / scale),
            Marginal::Gamma {
                shape, loc, scale, ..
            } => reg_lower_gamma(*shape, (x - loc) / scale),
            Marginal::Kde {
                low,
                high,
                cdf_grid,
                ..
            } => {
                if x.is_nan() {
                    return f64::NAN;
                }
                if x <= *low {
                    return 0.0;
                }
                if x >= *high {
                    return 1.0;
                }
                let position = (x - low) / (high - low) * (cdf_grid.len() - 1) as f64;
                let lower = position.floor() as usize;
                let upper = (lower + 1).min(cdf_grid.len() - 1);
                let fraction = position - lower as f64;
                cdf_grid[lower] * (1.0 - fraction) + cdf_grid[upper] * fraction
            }
        }
    }

    /// Maps a value to a standard normal score. Always finite for finite input.
    pub fn to_normal(&self, x: f64) -> f64 {
        if let Marginal::Constant { .. } = self {
            return 0.0;
        }
        norm_ppf(self.cdf(x).clamp(CDF_MARGIN, 1.0 - CDF_MARGIN))
    }

    /// Maps a standard normal score back to a value.
    pub fn from_normal(&self, z: f64) -> f64 {
        match self {
            Marginal::Constant { value } => *value,
            Marginal::Norm { loc, scale } => loc + scale * z.clamp(-Z_LIMIT, Z_LIMIT),
            Marginal::TruncNorm {
                low,
                high,
                loc,
                scale,
            } => {
                let lower = norm_cdf((low - loc) / scale);
                let upper = norm_cdf((high - loc) / scale);
                let u = lower + norm_cdf(z) * (upper - lower);
                (loc + scale * norm_ppf(u.clamp(1e-300, 1.0 - 1e-16))).clamp(*low, *high)
            }
            Marginal::Uniform { low, high } => low + (high - low) * norm_cdf(z),
            Marginal::Beta { table, .. }
            | Marginal::Gamma { table, .. }
            | Marginal::Kde { table, .. } => table.at_normal(z),
        }
    }

    /// The inverse CDF.
    pub fn ppf(&self, u: f64) -> f64 {
        self.from_normal(norm_ppf(u.clamp(CDF_MARGIN, 1.0 - CDF_MARGIN)))
    }
}

fn truncnorm_cdf(x: f64, low: f64, high: f64, loc: f64, scale: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x <= low {
        return 0.0;
    }
    if x >= high {
        return 1.0;
    }
    let lower = norm_cdf((low - loc) / scale);
    let upper = norm_cdf((high - loc) / scale);
    let span = upper - lower;
    if span <= 0.0 {
        return (x - low) / (high - low);
    }
    (norm_cdf((x - loc) / scale) - lower) / span
}

/// Mean and variance of a truncated normal.
fn truncnorm_moments(low: f64, high: f64, loc: f64, scale: f64) -> Option<(f64, f64)> {
    let alpha = (low - loc) / scale;
    let beta = (high - loc) / scale;
    let span = norm_cdf(beta) - norm_cdf(alpha);
    if span <= 1e-12 {
        return None;
    }
    let (pdf_a, pdf_b) = (
        crate::special::norm_pdf(alpha),
        crate::special::norm_pdf(beta),
    );
    let delta = (pdf_a - pdf_b) / span;
    let mean = loc + scale * delta;
    let variance = scale * scale * (1.0 + (alpha * pdf_a - beta * pdf_b) / span - delta * delta);
    (variance > 0.0).then_some((mean, variance))
}

/// Matches the truncated distribution's moments to the sample's, with a fixed cap
/// on iterations. Bounds are the sample's range.
fn fit_truncnorm(low: f64, high: f64, mean: f64, std: f64) -> Marginal {
    let (mut loc, mut scale) = (mean, std);
    let target_variance = std * std;
    for _ in 0..200 {
        let Some((current_mean, current_variance)) = truncnorm_moments(low, high, loc, scale)
        else {
            break;
        };
        let next_loc = loc + (mean - current_mean);
        let next_scale = scale * (target_variance / current_variance).sqrt();
        // Near-uniform data sends these to infinity: stop at a very flat shape.
        if !next_loc.is_finite() || !next_scale.is_finite() || next_scale > 100.0 * (high - low) {
            break;
        }
        let change = (next_loc - loc).abs() + (next_scale - scale).abs();
        loc = next_loc;
        scale = next_scale;
        if change < 1e-9 * (high - low) {
            break;
        }
    }
    Marginal::TruncNorm {
        low,
        high,
        loc,
        scale,
    }
}

/// Method of moments on the sample's range. `None` if the shape is unusable.
fn fit_beta(low: f64, high: f64, mean: f64, std: f64) -> Option<Marginal> {
    let scale = high - low;
    let m = (mean - low) / scale;
    let v = (std / scale).powi(2);
    let common = m * (1.0 - m) / v - 1.0;
    let (a, b) = (m * common, (1.0 - m) * common);
    if !(a.is_finite() && b.is_finite() && a > 0.0 && b > 0.0 && a < 1e6 && b < 1e6) {
        return None;
    }
    let table = QuantileTable::build(low, high, |x| reg_inc_beta(a, b, (x - low) / scale));
    Some(Marginal::Beta {
        a,
        b,
        loc: low,
        scale,
        table,
    })
}

/// Maximum likelihood on the data shifted to start just below its minimum.
/// `None` if the shape is unusable.
fn fit_gamma(values: &[f64], low: f64, high: f64) -> Option<Marginal> {
    let loc = low - 1e-3 * (high - low);
    let shifted: Vec<f64> = values.iter().map(|v| v - loc).collect();
    let n = shifted.len() as f64;
    let mean = shifted.iter().sum::<f64>() / n;
    let mean_log = shifted.iter().map(|v| v.ln()).sum::<f64>() / n;
    let s = mean.ln() - mean_log;
    if !(s.is_finite() && s > 0.0) {
        return None;
    }
    // A standard closed-form start, then a few Newton steps on the log-likelihood.
    let mut shape = (3.0 - s + ((s - 3.0).powi(2) + 24.0 * s).sqrt()) / (12.0 * s);
    for _ in 0..8 {
        let next = shape - (shape.ln() - digamma(shape) - s) / (1.0 / shape - trigamma(shape));
        if !next.is_finite() || next <= 0.0 {
            break;
        }
        shape = next;
    }
    if !(shape.is_finite() && shape > 0.0) {
        return None;
    }
    let scale = mean / shape;
    // Roomy upper bound for the table: the data's top plus many standard deviations.
    let top = loc + scale * (shape + 20.0 * shape.sqrt() + 40.0);
    let table = QuantileTable::build(loc, top, |x| reg_lower_gamma(shape, (x - loc) / scale));
    Some(Marginal::Gamma {
        shape,
        loc,
        scale,
        table,
    })
}

/// Multiples of the rule-of-thumb bandwidth to try. The rule assumes one
/// normal-shaped peak, so it oversmooths data with several peaks.
const BANDWIDTH_MULTIPLES: [f64; 5] = [1.0, 0.7, 0.5, 0.3, 0.15];
/// Leave-one-out checks compare every pair, so they use at most this many points.
const BANDWIDTH_CHECK_POINTS: usize = 500;

/// Picks the candidate with the best leave-one-out log likelihood. `sorted` must
/// be sorted. Starts from Silverman's rule of thumb.
fn choose_bandwidth(sorted: &[f64], std: f64, total: usize, range: f64) -> f64 {
    let rule_of_thumb = 1.06 * std * (total as f64).powf(-0.2);
    let floor = 1e-9 * range;
    let check: Vec<f64> = if sorted.len() > BANDWIDTH_CHECK_POINTS {
        (0..BANDWIDTH_CHECK_POINTS)
            .map(|i| sorted[i * sorted.len() / BANDWIDTH_CHECK_POINTS])
            .collect()
    } else {
        sorted.to_vec()
    };
    if check.len() < 3 {
        return rule_of_thumb.max(floor);
    }
    let score = |bandwidth: f64| -> f64 {
        check
            .iter()
            .enumerate()
            .map(|(i, x)| {
                let density: f64 = check
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| *j != i)
                    .map(|(_, y)| {
                        let z = (x - y) / bandwidth;
                        (-0.5 * z * z).exp()
                    })
                    .sum();
                // A floor stops one isolated point from ruling out narrow bandwidths.
                (density / ((check.len() - 1) as f64 * bandwidth))
                    .max(1e-12)
                    .ln()
            })
            .sum()
    };
    BANDWIDTH_MULTIPLES
        .iter()
        .map(|multiple| (multiple * rule_of_thumb).max(floor))
        .map(|bandwidth| (bandwidth, score(bandwidth)))
        .reduce(|best, next| if next.1 > best.1 { next } else { best })
        .map_or(rule_of_thumb.max(floor), |(bandwidth, _)| bandwidth)
}

/// A Gaussian kernel density, with its bandwidth chosen by cross-validation.
fn fit_kde(values: &[f64], low: f64, high: f64, std: f64) -> Marginal {
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let kept: Vec<f64> = if sorted.len() > KDE_MAX_POINTS {
        (0..KDE_MAX_POINTS)
            .map(|i| sorted[i * sorted.len() / KDE_MAX_POINTS])
            .collect()
    } else {
        sorted
    };
    let bandwidth = choose_bandwidth(&kept, std, values.len(), high - low);
    let grid_low = low - 4.0 * bandwidth;
    let grid_high = high + 4.0 * bandwidth;
    let kernel_cdf = |x: f64| {
        kept.iter()
            .map(|point| norm_cdf((x - point) / bandwidth))
            .sum::<f64>()
            / kept.len() as f64
    };
    let cdf_grid: Vec<f64> = (0..KDE_CDF_POINTS)
        .map(|i| {
            kernel_cdf(grid_low + (grid_high - grid_low) * i as f64 / (KDE_CDF_POINTS - 1) as f64)
        })
        .collect();
    let lookup = |x: f64| {
        let position = (x - grid_low) / (grid_high - grid_low) * (KDE_CDF_POINTS - 1) as f64;
        let position = position.clamp(0.0, (KDE_CDF_POINTS - 1) as f64);
        let lower = position.floor() as usize;
        let upper = (lower + 1).min(KDE_CDF_POINTS - 1);
        let fraction = position - lower as f64;
        cdf_grid[lower] * (1.0 - fraction) + cdf_grid[upper] * fraction
    };
    let table = QuantileTable::build(grid_low, grid_high, lookup);
    Marginal::Kde {
        low: grid_low,
        high: grid_high,
        bandwidth,
        cdf_grid,
        table,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use synthroute_core::SynthRng;

    fn close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{actual} != {expected} (tolerance {tolerance})"
        );
    }

    fn normal_sample(n: usize, loc: f64, scale: f64, seed: u64) -> Vec<f64> {
        let mut rng = SynthRng::new(seed);
        (0..n).map(|_| loc + scale * rng.normal()).collect()
    }

    fn ks(values: &[f64], marginal: &Marginal) -> f64 {
        let mut sorted = values.to_vec();
        sorted.sort_unstable_by(f64::total_cmp);
        let n = sorted.len() as f64;
        sorted
            .iter()
            .enumerate()
            .map(|(i, value)| {
                let cdf = marginal.cdf(*value);
                (cdf - i as f64 / n)
                    .abs()
                    .max((cdf - (i + 1) as f64 / n).abs())
            })
            .fold(0.0, f64::max)
    }

    #[test]
    fn names_round_trip_and_unknown_names_list_options() {
        for kind in DistributionKind::ALL {
            assert_eq!(DistributionKind::parse(kind.name()).unwrap(), kind);
        }
        let error = DistributionKind::parse("nope").unwrap_err().to_string();
        assert!(error.contains("truncnorm"), "{error}");
    }

    #[test]
    fn norm_recovers_parameters() {
        let values = normal_sample(50_000, 10.0, 2.0, 1);
        let marginal = Marginal::fit(DistributionKind::Norm, &values);
        let params = marginal.parameters();
        close(params["loc"], 10.0, 0.05);
        close(params["scale"], 2.0, 0.05);
        close(marginal.cdf(10.0), 0.5, 0.01);
    }

    #[test]
    fn uniform_uses_the_range() {
        let marginal = Marginal::fit(DistributionKind::Uniform, &[2.0, 3.0, 6.0]);
        close(marginal.cdf(4.0), 0.5, 1e-12);
        close(marginal.ppf(0.25), 3.0, 1e-9);
        close(marginal.cdf(1.0), 0.0, 1e-12);
        close(marginal.cdf(9.0), 1.0, 1e-12);
    }

    #[test]
    fn truncnorm_recovers_a_truncated_normal() {
        // Keeps a standard normal inside [-1, 2].
        let values: Vec<f64> = normal_sample(200_000, 0.0, 1.0, 2)
            .into_iter()
            .filter(|v| (-1.0..=2.0).contains(v))
            .collect();
        let marginal = Marginal::fit(DistributionKind::TruncNorm, &values);
        let params = marginal.parameters();
        close(params["loc"], 0.0, 0.1);
        close(params["scale"], 1.0, 0.1);
        assert!(ks(&values, &marginal) < 0.01, "{}", ks(&values, &marginal));
    }

    #[test]
    fn beta_recovers_shape_from_a_planted_sample() {
        let mut rng = SynthRng::new(3);
        // Beta(2, 5) through two gamma draws, stretched onto [10, 20].
        let values: Vec<f64> = (0..50_000)
            .map(|_| {
                let (x, y) = (rng.gamma(2.0), rng.gamma(5.0));
                10.0 + 10.0 * x / (x + y)
            })
            .collect();
        let marginal = Marginal::fit(DistributionKind::Beta, &values);
        assert_eq!(marginal.kind_name(), "beta");
        let params = marginal.parameters();
        close(params["a"], 2.0, 0.2);
        close(params["b"], 5.0, 0.5);
        assert!(ks(&values, &marginal) < 0.02, "{}", ks(&values, &marginal));
    }

    #[test]
    fn gamma_recovers_shape_from_a_planted_sample() {
        let mut rng = SynthRng::new(4);
        let values: Vec<f64> = (0..50_000).map(|_| 3.0 * rng.gamma(4.0)).collect();
        let marginal = Marginal::fit(DistributionKind::Gamma, &values);
        assert_eq!(marginal.kind_name(), "gamma");
        let params = marginal.parameters();
        close(params["shape"], 4.0, 0.4);
        close(params["scale"], 3.0, 0.4);
        assert!(ks(&values, &marginal) < 0.02, "{}", ks(&values, &marginal));
    }

    #[test]
    fn kde_follows_a_two_peaked_sample_that_one_normal_cannot() {
        let mut values = normal_sample(5000, -5.0, 0.5, 5);
        values.extend(normal_sample(5000, 5.0, 0.5, 6));
        let kde = Marginal::fit(DistributionKind::GaussianKde, &values);
        let norm = Marginal::fit(DistributionKind::Norm, &values);
        assert!(ks(&values, &kde) < 0.05, "{}", ks(&values, &kde));
        assert!(ks(&values, &norm) > 0.2, "{}", ks(&values, &norm));
        assert!(kde.parameters().is_empty());
    }

    #[test]
    fn cross_validated_bandwidth_narrows_for_several_peaks_only() {
        let one_peak = normal_sample(2000, 0.0, 1.0, 8);
        let mut sorted = one_peak.clone();
        sorted.sort_unstable_by(f64::total_cmp);
        let rule = 1.06 * moments(&one_peak).1 * 2000f64.powf(-0.2);
        assert!(choose_bandwidth(&sorted, 1.0, 2000, 8.0) >= 0.5 * rule);

        let mut two_peaks = normal_sample(1000, -5.0, 0.5, 9);
        two_peaks.extend(normal_sample(1000, 5.0, 0.5, 10));
        let spread = moments(&two_peaks).1;
        two_peaks.sort_unstable_by(f64::total_cmp);
        let rule = 1.06 * spread * 2000f64.powf(-0.2);
        assert!(choose_bandwidth(&two_peaks, spread, 2000, 20.0) < 0.5 * rule);
    }

    #[test]
    fn every_kind_inverts_its_own_cdf() {
        let values: Vec<f64> = normal_sample(20_000, 50.0, 8.0, 7)
            .into_iter()
            .filter(|v| *v > 20.0 && *v < 80.0)
            .collect();
        for kind in DistributionKind::ALL {
            let marginal = Marginal::fit(kind, &values);
            for u in [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99] {
                let x = marginal.ppf(u);
                close(marginal.cdf(x), u, 0.003);
            }
        }
    }

    #[test]
    fn every_kind_gives_finite_normal_scores_at_and_beyond_its_range() {
        let values = [1.0, 2.0, 2.5, 3.0, 4.0, 7.0];
        for kind in DistributionKind::ALL {
            let marginal = Marginal::fit(kind, &values);
            for x in [-1e12, 0.0, 1.0, 3.0, 7.0, 1e12] {
                let z = marginal.to_normal(x);
                assert!(z.is_finite(), "{kind:?} at {x}: {z}");
                assert!(marginal.from_normal(z).is_finite(), "{kind:?} at {x}");
            }
        }
    }

    #[test]
    fn constant_and_empty_columns_become_constant() {
        for kind in DistributionKind::ALL {
            let constant = Marginal::fit(kind, &[5.0, 5.0, 5.0]);
            assert_eq!(constant.kind_name(), "constant");
            assert_eq!(constant.from_normal(1.5), 5.0);
            assert_eq!(constant.to_normal(5.0), 0.0);
            assert_eq!(Marginal::fit(kind, &[]).kind_name(), "constant");
        }
    }

    #[test]
    fn milestone_gate_non_finite_input_cannot_hang_or_poison_a_fit() {
        for kind in DistributionKind::ALL {
            let mixed = [
                1.0,
                f64::NAN,
                2.0,
                f64::INFINITY,
                3.0,
                f64::NEG_INFINITY,
                4.0,
            ];
            let marginal = Marginal::fit(kind, &mixed);
            assert_ne!(marginal.kind_name(), "constant", "{kind:?}");
            for value in marginal.parameters().values() {
                assert!(value.is_finite(), "{kind:?}: {value}");
            }
            assert!(
                Marginal::fit(kind, &[f64::NAN, f64::NAN])
                    .from_normal(0.0)
                    .is_finite()
            );
            // Bad inputs to the fitted distribution must return promptly.
            let _ = marginal.cdf(f64::NAN);
            let _ = marginal.ppf(f64::NAN);
            let _ = marginal.from_normal(f64::NAN);
            let _ = marginal.to_normal(f64::NAN);
        }
    }

    #[test]
    fn beta_falls_back_to_truncnorm_when_its_shape_is_unusable() {
        // Two far-apart values have the largest possible variance for their range,
        // so the moment equations have no valid solution.
        let marginal = Marginal::fit(DistributionKind::Beta, &[0.0, 1.0]);
        assert_eq!(marginal.kind_name(), "truncnorm");
    }

    #[test]
    fn table_stays_monotonic_even_with_a_misbehaving_cdf() {
        let table = QuantileTable::build(0.0, 1.0, |x| if x < 0.5 { f64::NAN } else { x });
        assert!(table.values.windows(2).all(|pair| pair[0] <= pair[1]));
        let flat = QuantileTable::build(0.0, 1.0, |_| 0.5);
        assert!(flat.values.windows(2).all(|pair| pair[0] <= pair[1]));
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(40))]

        // Sampling through the normal score and back must stay in the fitted range.
        #[test]
        fn bounded_kinds_stay_in_range(
            values in prop::collection::vec(-1e6f64..1e6, 2..60),
            z in -10f64..10.0,
        ) {
            let low = values.iter().copied().fold(f64::INFINITY, f64::min);
            let high = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            for kind in [DistributionKind::Uniform, DistributionKind::TruncNorm, DistributionKind::Beta] {
                let x = Marginal::fit(kind, &values).from_normal(z);
                prop_assert!(x >= low - 1e-6 && x <= high + 1e-6, "{kind:?}: {x} not in [{low}, {high}]");
            }
        }

        // The mapping to normal scores and back must preserve values.
        #[test]
        fn normal_scores_round_trip(
            values in prop::collection::vec(-1000f64..1000.0, 5..60),
            pick in 0usize..1000,
        ) {
            let x = values[pick % values.len()];
            let spread = values.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                - values.iter().copied().fold(f64::INFINITY, f64::min);
            prop_assume!(spread > 1e-3);
            for kind in DistributionKind::ALL {
                let marginal = Marginal::fit(kind, &values);
                let back = marginal.from_normal(marginal.to_normal(x));
                // Table and clamp resolution set the tolerance: a small share of the range.
                prop_assert!((back - x).abs() <= 0.08 * spread + 1e-6, "{kind:?}: {x} became {back}");
            }
        }
    }
}
