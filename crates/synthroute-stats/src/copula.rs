//! Gaussian copula math on already-numeric columns: fit, sample, and condition.
//! Specified in `docs/clean-room/SPEC.md`, section 4, and the 2016 thesis, 4.1,
//! 5.1 and 5.2.1. Conditioning on an interval uses sequential truncated draws with
//! importance weights, the GHK simulator (decision D-015).

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use synthroute_core::{Job, Result, SynthError, SynthRng};

use crate::linalg::{Square, correlation_matrix, repair_correlation};
use crate::marginal::{DistributionKind, Marginal};
use crate::special::{norm_cdf, norm_pdf, norm_ppf};

/// What to fix a column to when sampling.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Fixed {
    /// An exact value in the column's own scale.
    Value(f64),
    /// A range in the column's own scale, such as a category's interval.
    Interval(f64, f64),
}

/// How to get a column's marginal when fitting.
#[derive(Debug, Clone, PartialEq)]
pub enum MarginalSpec {
    /// Fit this shape to the column.
    Fit(DistributionKind),
    /// Use this marginal as it is.
    Known(Marginal),
}

/// A fitted copula.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Copula {
    marginals: Vec<Marginal>,
    correlation: Square,
    cholesky: Square,
}

impl Copula {
    /// Fits one marginal per column, then the correlation of their normal scores.
    /// All columns must have the same length.
    pub fn fit(columns: &[Vec<f64>], kinds: &[DistributionKind], job: &Job) -> Result<Copula> {
        let specs: Vec<MarginalSpec> = kinds.iter().copied().map(MarginalSpec::Fit).collect();
        Self::fit_specs(columns, &specs, job)
    }

    /// Like [`Copula::fit`], but a column can use a marginal that's already known,
    /// such as the uniform shape of an encoded category.
    pub fn fit_specs(columns: &[Vec<f64>], specs: &[MarginalSpec], job: &Job) -> Result<Copula> {
        if columns.len() != specs.len() {
            return Err(SynthError::Config(format!(
                "{} columns but {} distribution choices",
                columns.len(),
                specs.len()
            )));
        }
        job.check()?;
        job.stage("Learning column distributions");
        let fitted: Vec<(Marginal, Vec<f64>)> = columns
            .par_iter()
            .zip(specs.par_iter())
            .map(|(column, spec)| {
                let marginal = match spec {
                    MarginalSpec::Fit(kind) => Marginal::fit(*kind, column),
                    MarginalSpec::Known(marginal) => marginal.clone(),
                };
                let scores = column
                    .iter()
                    .map(|value| marginal.to_normal(*value))
                    .collect();
                (marginal, scores)
            })
            .collect();
        job.check()?;
        job.stage("Learning correlations");
        let (marginals, scores): (Vec<Marginal>, Vec<Vec<f64>>) = fitted.into_iter().unzip();
        let raw = correlation_matrix(&scores);
        Self::from_parts(marginals, &raw)
    }

    /// Builds a copula from marginals and a correlation matrix, repairing the
    /// matrix if it isn't a valid correlation.
    pub fn from_parts(marginals: Vec<Marginal>, correlation: &Square) -> Result<Copula> {
        if marginals.len() != correlation.size() {
            return Err(SynthError::Numeric(format!(
                "{} marginals but a {}-sized correlation matrix",
                marginals.len(),
                correlation.size()
            )));
        }
        let correlation = repair_correlation(correlation);
        let cholesky = correlation.cholesky().ok_or_else(|| {
            SynthError::Numeric("the correlation matrix can't be factored".to_string())
        })?;
        Ok(Copula {
            marginals,
            correlation,
            cholesky,
        })
    }

    pub fn marginals(&self) -> &[Marginal] {
        &self.marginals
    }

    pub fn correlation(&self) -> &Square {
        &self.correlation
    }

    /// Draws rows, returned column by column. Fixed chunks of work get their own
    /// random stream, so the result doesn't depend on thread count.
    pub fn sample(&self, rows: usize, seed: u64, job: &Job) -> Result<Vec<Vec<f64>>> {
        let d = self.marginals.len();
        job.check()?;
        let chunks: Vec<(usize, usize)> = chunk_ranges(rows);
        let results: Vec<Vec<Vec<f64>>> = chunks
            .par_iter()
            .enumerate()
            .map(|(chunk, &(start, end))| {
                let mut rng = SynthRng::keyed_path(seed, "copula-sample", &[chunk as u64]);
                let mut columns = vec![Vec::with_capacity(end - start); d];
                let mut noise = vec![0.0; d];
                let mut scores = vec![0.0; d];
                for _ in start..end {
                    for value in &mut noise {
                        *value = rng.normal();
                    }
                    self.cholesky.lower_mul(&noise, &mut scores);
                    for (index, column) in columns.iter_mut().enumerate() {
                        column.push(self.marginals[index].from_normal(scores[index]));
                    }
                }
                columns
            })
            .collect();
        Ok(join_chunks(results, d))
    }

    /// Draws rows with some columns fixed. Importance weights keep the result
    /// faithful when several intervals are fixed at once.
    pub fn sample_fixed(
        &self,
        rows: usize,
        fixed: &[(usize, Fixed)],
        seed: u64,
        job: &Job,
    ) -> Result<Vec<Vec<f64>>> {
        if fixed.is_empty() {
            return self.sample(rows, seed, job);
        }
        job.check()?;
        let plan = ConditionPlan::new(self, fixed)?;
        // Weighted draws lose effective rows, so draw extra when weights can vary.
        let oversample = if plan.needs_weights { 4 } else { 1 };
        let candidates = rows * oversample;
        let chunks = chunk_ranges(candidates);
        let drawn: Vec<(Vec<Vec<f64>>, Vec<f64>)> = chunks
            .par_iter()
            .enumerate()
            .map(|(chunk, &(start, end))| {
                let mut rng = SynthRng::keyed_path(seed, "copula-condition", &[chunk as u64]);
                let mut z = vec![Vec::with_capacity(end - start); self.marginals.len()];
                let mut weights = Vec::with_capacity(end - start);
                for _ in start..end {
                    let (row, weight) = plan.draw(&mut rng);
                    for (column, value) in z.iter_mut().zip(&row) {
                        column.push(*value);
                    }
                    weights.push(weight);
                }
                (z, weights)
            })
            .collect();
        let mut all_weights = Vec::with_capacity(candidates);
        let mut parts = Vec::with_capacity(drawn.len());
        for (z, weights) in drawn {
            parts.push(z);
            all_weights.extend(weights);
        }
        let columns = join_chunks(parts, self.marginals.len());

        let total: f64 = all_weights.iter().sum();
        if !(total.is_finite() && total > 0.0) {
            return Err(SynthError::Sampling(
                "the requested values are too unlikely under the model".to_string(),
            ));
        }
        let picks: Vec<usize> = if plan.needs_weights {
            let mut rng = SynthRng::keyed(seed, "copula-resample");
            systematic_resample(&all_weights, rows, &mut rng)
        } else {
            (0..rows).collect()
        };
        Ok(columns
            .iter()
            .zip(&self.marginals)
            .zip(&plan.outcomes)
            .map(|((column, marginal), outcome)| {
                picks
                    .iter()
                    .map(|&row| outcome.finish(marginal.from_normal(column[row])))
                    .collect()
            })
            .collect())
    }
}

/// Rows per unit of parallel work. Fixed, so random streams don't depend on threads.
const CHUNK_ROWS: usize = 4096;

fn chunk_ranges(rows: usize) -> Vec<(usize, usize)> {
    (0..rows.div_ceil(CHUNK_ROWS))
        .map(|chunk| (chunk * CHUNK_ROWS, ((chunk + 1) * CHUNK_ROWS).min(rows)))
        .collect()
}

fn join_chunks(chunks: Vec<Vec<Vec<f64>>>, columns: usize) -> Vec<Vec<f64>> {
    let mut joined = vec![Vec::new(); columns];
    for chunk in chunks {
        for (target, part) in joined.iter_mut().zip(chunk) {
            target.extend(part);
        }
    }
    joined
}

/// Draws evenly spaced points along cumulative weights, which has less noise than
/// independent weighted draws.
fn systematic_resample(weights: &[f64], count: usize, rng: &mut SynthRng) -> Vec<usize> {
    let total: f64 = weights.iter().sum();
    let step = total / count.max(1) as f64;
    let mut position = rng.uniform() * step;
    let mut cumulative = 0.0;
    let mut index = 0;
    let mut picks = Vec::with_capacity(count);
    for _ in 0..count {
        while index + 1 < weights.len() && cumulative + weights[index] <= position {
            cumulative += weights[index];
            index += 1;
        }
        picks.push(index);
        position += step;
    }
    // Picks are in row order. Shuffled, so that callers can't see groups of copies.
    rng.shuffle(&mut picks);
    picks
}

/// What a fixed column's value must be, in its own scale.
#[derive(Debug, Clone, Copy)]
enum Outcome {
    Free,
    Exact(f64),
    Within(f64, f64),
}

impl Outcome {
    /// Removes any drift from the round trip through normal scores.
    fn finish(self, value: f64) -> f64 {
        match self {
            Outcome::Free => value,
            Outcome::Exact(exact) => exact,
            Outcome::Within(low, high) => value.clamp(low, high),
        }
    }
}

/// A prepared condition, ready to draw from repeatedly.
struct ConditionPlan<'a> {
    copula: &'a Copula,
    /// Fixed columns, in the order they're drawn.
    fixed_columns: Vec<usize>,
    fixed_bounds: Vec<Bound>,
    /// Cholesky factor of the correlation among fixed columns.
    fixed_cholesky: Square,
    free_columns: Vec<usize>,
    /// `Σ_free,fixed Σ_fixed⁻¹`, row by row.
    regression: Vec<Vec<f64>>,
    /// Cholesky factor of the remaining correlation among free columns.
    free_cholesky: Square,
    needs_weights: bool,
    /// One per column of the copula.
    outcomes: Vec<Outcome>,
}

/// A fixed column's limits, on the normal score scale.
#[derive(Debug, Clone, Copy)]
enum Bound {
    Point(f64),
    Range(f64, f64),
}

impl<'a> ConditionPlan<'a> {
    fn new(copula: &'a Copula, fixed: &[(usize, Fixed)]) -> Result<Self> {
        let d = copula.marginals.len();
        let mut fixed_columns = Vec::with_capacity(fixed.len());
        let mut fixed_bounds = Vec::with_capacity(fixed.len());
        let mut outcomes = vec![Outcome::Free; d];
        // Exact values come first, so they're conditioned on by every interval.
        let mut ordered: Vec<&(usize, Fixed)> = fixed.iter().collect();
        ordered.sort_by_key(|(_, condition)| matches!(condition, Fixed::Interval(..)));
        for (column, condition) in ordered {
            if *column >= d {
                return Err(SynthError::Config(format!("no column at index {column}")));
            }
            if fixed_columns.contains(column) {
                return Err(SynthError::Config(format!(
                    "column {column} is fixed twice"
                )));
            }
            let marginal = &copula.marginals[*column];
            fixed_bounds.push(match condition {
                Fixed::Value(value) => {
                    outcomes[*column] = Outcome::Exact(*value);
                    Bound::Point(marginal.to_normal(*value))
                }
                Fixed::Interval(low, high) => {
                    outcomes[*column] = Outcome::Within(low.min(*high), low.max(*high));
                    let (low_z, high_z) = (marginal.to_normal(*low), marginal.to_normal(*high));
                    Bound::Range(low_z.min(high_z), low_z.max(high_z))
                }
            });
            fixed_columns.push(*column);
        }
        let free_columns: Vec<usize> = (0..d).filter(|i| !fixed_columns.contains(i)).collect();

        let needs_weights = fixed_bounds
            .iter()
            .filter(|b| matches!(b, Bound::Range(..)))
            .count()
            + usize::from(fixed_bounds.iter().any(|b| matches!(b, Bound::Point(_))))
            > 1;

        let fixed_correlation = copula.correlation.select(&fixed_columns);
        let fixed_cholesky = repair_correlation(&fixed_correlation)
            .cholesky()
            .ok_or_else(|| {
                SynthError::Numeric("couldn't factor the fixed columns' correlation".to_string())
            })?;

        // Thesis 5.2.1: Σ' = Σuu − Σuk Σkk⁻¹ Σku.
        let m = fixed_columns.len();
        let mut regression = Vec::with_capacity(free_columns.len());
        for &free in &free_columns {
            let cross: Vec<f64> = fixed_columns
                .iter()
                .map(|&k| copula.correlation.get(free, k))
                .collect();
            let coefficients =
                fixed_cholesky.solve_lower_transpose(&fixed_cholesky.solve_lower(&cross));
            regression.push(coefficients);
        }
        let mut remaining = Square::zeros(free_columns.len());
        for (i, &free_i) in free_columns.iter().enumerate() {
            for (j, &free_j) in free_columns.iter().enumerate() {
                let adjustment: f64 = (0..m)
                    .map(|k| regression[i][k] * copula.correlation.get(free_j, fixed_columns[k]))
                    .sum();
                remaining.set(i, j, copula.correlation.get(free_i, free_j) - adjustment);
            }
        }
        // Rounding can leave this barely indefinite. A small ridge makes it factor.
        let free_cholesky = factor_with_ridge(&remaining)?;

        Ok(Self {
            copula,
            fixed_columns,
            fixed_bounds,
            fixed_cholesky,
            free_columns,
            regression,
            free_cholesky,
            needs_weights,
            outcomes,
        })
    }

    /// Draws one row of normal scores and its importance weight.
    fn draw(&self, rng: &mut SynthRng) -> (Vec<f64>, f64) {
        let d = self.copula.marginals.len();
        let m = self.fixed_columns.len();
        let mut noise = vec![0.0; m];
        let mut fixed_scores = vec![0.0; m];
        let mut weight = 1.0;
        for i in 0..m {
            let so_far: f64 = (0..i)
                .map(|j| self.fixed_cholesky.get(i, j) * noise[j])
                .sum();
            let diagonal = self.fixed_cholesky.get(i, i);
            match self.fixed_bounds[i] {
                Bound::Point(value) => {
                    let e = (value - so_far) / diagonal;
                    noise[i] = e;
                    // The density of this exact value given the earlier ones.
                    weight *= norm_pdf(e) / diagonal;
                }
                Bound::Range(low, high) => {
                    let lower = norm_cdf((low - so_far) / diagonal);
                    let upper = norm_cdf((high - so_far) / diagonal);
                    let span = (upper - lower).max(0.0);
                    let u = (lower + rng.uniform_open() * span).clamp(1e-300, 1.0 - 1e-16);
                    noise[i] = norm_ppf(u);
                    // The probability this interval has given the earlier draws.
                    weight *= span;
                }
            }
            fixed_scores[i] = so_far + diagonal * noise[i];
        }
        let free = self.free_columns.len();
        let free_noise: Vec<f64> = (0..free).map(|_| rng.normal()).collect();
        let mut free_offsets = vec![0.0; free];
        self.free_cholesky.lower_mul(&free_noise, &mut free_offsets);
        let mut row = vec![0.0; d];
        for (i, &column) in self.fixed_columns.iter().enumerate() {
            row[column] = fixed_scores[i];
        }
        for (i, &column) in self.free_columns.iter().enumerate() {
            let mean: f64 = (0..m)
                .map(|k| self.regression[i][k] * fixed_scores[k])
                .sum();
            row[column] = mean + free_offsets[i];
        }
        (row, weight)
    }
}

/// Factors a nearly positive semidefinite matrix, adding a growing ridge if needed.
fn factor_with_ridge(matrix: &Square) -> Result<Square> {
    let n = matrix.size();
    if n == 0 {
        return Ok(Square::zeros(0));
    }
    let mut ridge = 0.0;
    for _ in 0..12 {
        let mut attempt = matrix.clone();
        for i in 0..n {
            attempt.set(i, i, attempt.get(i, i).max(0.0) + ridge);
        }
        if let Some(factor) = attempt.cholesky() {
            return Ok(factor);
        }
        ridge = if ridge == 0.0 { 1e-10 } else { ridge * 10.0 };
    }
    Err(SynthError::Numeric(
        "couldn't factor the conditional correlation".to_string(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{actual} != {expected} (tolerance {tolerance})"
        );
    }

    fn mean(values: &[f64]) -> f64 {
        values.iter().sum::<f64>() / values.len() as f64
    }

    fn std(values: &[f64]) -> f64 {
        let m = mean(values);
        (values.iter().map(|v| (v - m).powi(2)).sum::<f64>() / values.len() as f64).sqrt()
    }

    fn pearson(a: &[f64], b: &[f64]) -> f64 {
        correlation_matrix(&[a.to_vec(), b.to_vec()]).get(0, 1)
    }

    /// Two standard normals with a planted correlation.
    fn bivariate(n: usize, rho: f64, seed: u64) -> (Vec<f64>, Vec<f64>) {
        let mut rng = SynthRng::new(seed);
        let mut a = Vec::with_capacity(n);
        let mut b = Vec::with_capacity(n);
        for _ in 0..n {
            let (x, y) = (rng.normal(), rng.normal());
            a.push(x);
            b.push(rho * x + (1.0 - rho * rho).sqrt() * y);
        }
        (a, b)
    }

    fn standard_copula(rho: f64) -> Copula {
        Copula::from_parts(
            vec![
                Marginal::Norm {
                    loc: 0.0,
                    scale: 1.0,
                },
                Marginal::Norm {
                    loc: 0.0,
                    scale: 1.0,
                },
            ],
            &Square::from_rows(&[vec![1.0, rho], vec![rho, 1.0]]),
        )
        .unwrap()
    }

    #[test]
    fn fit_recovers_a_planted_correlation_and_sampling_reproduces_it() {
        let (a, b) = bivariate(30_000, 0.8, 1);
        let job = Job::silent();
        let copula = Copula::fit(
            &[a, b],
            &[DistributionKind::Norm, DistributionKind::Norm],
            &job,
        )
        .unwrap();
        close(copula.correlation().get(0, 1), 0.8, 0.01);
        let drawn = copula.sample(30_000, 7, &job).unwrap();
        close(pearson(&drawn[0], &drawn[1]), 0.8, 0.015);
        close(mean(&drawn[0]), 0.0, 0.03);
        close(std(&drawn[0]), 1.0, 0.03);
    }

    #[test]
    fn non_normal_marginals_keep_their_shape_and_their_dependence() {
        let (x, y) = bivariate(30_000, 0.7, 2);
        // Exponentiating gives a skewed marginal without changing the rank correlation.
        let skewed: Vec<f64> = x.iter().map(|v| v.exp()).collect();
        let job = Job::silent();
        let copula = Copula::fit(
            &[skewed.clone(), y],
            &[DistributionKind::GaussianKde, DistributionKind::Norm],
            &job,
        )
        .unwrap();
        close(copula.correlation().get(0, 1), 0.7, 0.03);
        let drawn = copula.sample(30_000, 3, &job).unwrap();
        // Median of a lognormal(0, 1) is 1; the mean is √e.
        let mut sorted = drawn[0].clone();
        sorted.sort_unstable_by(f64::total_cmp);
        close(sorted[sorted.len() / 2], 1.0, 0.06);
        close(mean(&drawn[0]), std::f64::consts::E.sqrt(), 0.1);
    }

    #[test]
    fn sampling_is_reproducible_and_independent_of_thread_count() {
        let copula = standard_copula(0.5);
        let job = Job::silent();
        let run = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| copula.sample(10_000, 5, &job).unwrap())
        };
        assert_eq!(run(1), run(4));
        assert_ne!(
            copula.sample(100, 5, &job).unwrap(),
            copula.sample(100, 6, &job).unwrap()
        );
    }

    #[test]
    fn milestone_gate_conditioning_on_a_value_matches_the_analytic_result() {
        // For a standard bivariate normal, Y | X = x is N(ρx, 1 − ρ²).
        let rho = 0.8;
        let given = 1.5;
        let copula = standard_copula(rho);
        let drawn = copula
            .sample_fixed(50_000, &[(0, Fixed::Value(given))], 11, &Job::silent())
            .unwrap();
        assert!(drawn[0].iter().all(|v| *v == given));
        close(mean(&drawn[1]), rho * given, 0.01);
        close(std(&drawn[1]), (1.0 - rho * rho).sqrt(), 0.01);
    }

    #[test]
    fn conditioning_matches_a_hand_worked_three_column_case() {
        // Fixing the first of three. Regression: Σ21 Σ11⁻¹ = (.5, .3).
        // Remaining covariance: [[1-.25, .2-.15], [.2-.15, 1-.09]] = [[.75, .05], [.05, .91]].
        let correlation = Square::from_rows(&[
            vec![1.0, 0.5, 0.3],
            vec![0.5, 1.0, 0.2],
            vec![0.3, 0.2, 1.0],
        ]);
        let unit = Marginal::Norm {
            loc: 0.0,
            scale: 1.0,
        };
        let copula =
            Copula::from_parts(vec![unit.clone(), unit.clone(), unit], &correlation).unwrap();
        let drawn = copula
            .sample_fixed(100_000, &[(0, Fixed::Value(2.0))], 12, &Job::silent())
            .unwrap();
        close(mean(&drawn[1]), 1.0, 0.01);
        close(mean(&drawn[2]), 0.6, 0.01);
        close(std(&drawn[1]), 0.75f64.sqrt(), 0.01);
        close(std(&drawn[2]), 0.91f64.sqrt(), 0.01);
        let c = pearson(&drawn[1], &drawn[2]);
        close(c, 0.05 / (0.75f64 * 0.91).sqrt(), 0.01);
    }

    #[test]
    fn conditioning_on_an_interval_matches_reject_sampling() {
        let rho = 0.6;
        let copula = standard_copula(rho);
        let job = Job::silent();
        let drawn = copula
            .sample_fixed(50_000, &[(0, Fixed::Interval(1.0, 2.0))], 13, &job)
            .unwrap();
        assert!(
            drawn[0]
                .iter()
                .all(|v| (1.0 - 1e-6..=2.0 + 1e-6).contains(v))
        );
        // The truth, by rejection from a large unconditional sample.
        let many = copula.sample(1_000_000, 14, &job).unwrap();
        let kept: Vec<usize> = (0..many[0].len())
            .filter(|&i| (1.0..=2.0).contains(&many[0][i]))
            .collect();
        let reject_x: Vec<f64> = kept.iter().map(|&i| many[0][i]).collect();
        let reject_y: Vec<f64> = kept.iter().map(|&i| many[1][i]).collect();
        close(mean(&drawn[0]), mean(&reject_x), 0.01);
        close(mean(&drawn[1]), mean(&reject_y), 0.015);
        close(std(&drawn[1]), std(&reject_y), 0.015);
    }

    #[test]
    fn two_intervals_at_once_match_reject_sampling() {
        // With two intervals, drawing sequentially without weights would be biased.
        let correlation = Square::from_rows(&[
            vec![1.0, 0.7, 0.4],
            vec![0.7, 1.0, 0.3],
            vec![0.4, 0.3, 1.0],
        ]);
        let unit = Marginal::Norm {
            loc: 0.0,
            scale: 1.0,
        };
        let copula =
            Copula::from_parts(vec![unit.clone(), unit.clone(), unit], &correlation).unwrap();
        let job = Job::silent();
        let fixed = [
            (0, Fixed::Interval(0.5, 1.5)),
            (1, Fixed::Interval(-1.0, 0.0)),
        ];
        let drawn = copula.sample_fixed(50_000, &fixed, 15, &job).unwrap();
        assert!(
            drawn[0]
                .iter()
                .all(|v| (0.5 - 1e-6..=1.5 + 1e-6).contains(v))
        );
        assert!(drawn[1].iter().all(|v| (-1.0 - 1e-6..=1e-6).contains(v)));

        let many = copula.sample(2_000_000, 16, &job).unwrap();
        let kept: Vec<usize> = (0..many[0].len())
            .filter(|&i| (0.5..=1.5).contains(&many[0][i]) && (-1.0..=0.0).contains(&many[1][i]))
            .collect();
        assert!(kept.len() > 5000);
        let reject =
            |column: usize| -> Vec<f64> { kept.iter().map(|&i| many[column][i]).collect() };
        for (column, values) in drawn.iter().enumerate() {
            close(mean(values), mean(&reject(column)), 0.02);
            close(std(values), std(&reject(column)), 0.02);
        }
    }

    #[test]
    fn a_value_and_an_interval_together_match_reject_sampling() {
        let correlation = Square::from_rows(&[
            vec![1.0, 0.6, 0.5],
            vec![0.6, 1.0, 0.4],
            vec![0.5, 0.4, 1.0],
        ]);
        let unit = Marginal::Norm {
            loc: 0.0,
            scale: 1.0,
        };
        let copula =
            Copula::from_parts(vec![unit.clone(), unit.clone(), unit], &correlation).unwrap();
        let job = Job::silent();
        // Listed interval-first, to test that the value is still applied first.
        let fixed = [(1, Fixed::Interval(0.0, 1.0)), (0, Fixed::Value(1.0))];
        let drawn = copula.sample_fixed(50_000, &fixed, 17, &job).unwrap();
        assert!(drawn[0].iter().all(|v| (v - 1.0).abs() < 1e-6));
        assert!(drawn[1].iter().all(|v| (-1e-6..=1.0 + 1e-6).contains(v)));

        let many = copula.sample(4_000_000, 18, &job).unwrap();
        let kept: Vec<usize> = (0..many[0].len())
            .filter(|&i| (many[0][i] - 1.0).abs() < 0.02 && (0.0..=1.0).contains(&many[1][i]))
            .collect();
        assert!(kept.len() > 5000, "{}", kept.len());
        let reject_z: Vec<f64> = kept.iter().map(|&i| many[2][i]).collect();
        close(mean(&drawn[2]), mean(&reject_z), 0.03);
    }

    #[test]
    fn perfect_correlation_stays_usable_when_conditioning() {
        // A fixed column perfectly tied to a free one leaves no remaining variance.
        let copula = standard_copula(1.0);
        let drawn = copula
            .sample_fixed(1000, &[(0, Fixed::Value(1.0))], 19, &Job::silent())
            .unwrap();
        close(mean(&drawn[1]), 1.0, 0.05);
    }

    #[test]
    fn bad_conditions_are_rejected() {
        let copula = standard_copula(0.1);
        let job = Job::silent();
        assert!(
            copula
                .sample_fixed(1, &[(9, Fixed::Value(0.0))], 1, &job)
                .is_err()
        );
        assert!(
            copula
                .sample_fixed(
                    1,
                    &[(0, Fixed::Value(0.0)), (0, Fixed::Value(1.0))],
                    1,
                    &job
                )
                .is_err()
        );
    }

    #[test]
    fn fit_and_sample_honor_cancellation() {
        let job = Job::silent();
        job.cancel();
        assert!(matches!(
            Copula::fit(&[vec![1.0, 2.0]], &[DistributionKind::Norm], &job),
            Err(SynthError::Cancelled)
        ));
        assert!(matches!(
            standard_copula(0.1).sample(1, 1, &job),
            Err(SynthError::Cancelled)
        ));
    }

    #[test]
    fn mismatched_inputs_are_rejected() {
        let job = Job::silent();
        assert!(Copula::fit(&[vec![1.0]], &[], &job).is_err());
        assert!(Copula::from_parts(vec![], &Square::identity(2)).is_err());
    }

    #[test]
    fn invalid_correlation_gets_repaired_instead_of_failing() {
        let unit = Marginal::Norm {
            loc: 0.0,
            scale: 1.0,
        };
        let impossible = Square::from_rows(&[
            vec![1.0, 0.9, -0.9],
            vec![0.9, 1.0, 0.9],
            vec![-0.9, 0.9, 1.0],
        ]);
        let copula =
            Copula::from_parts(vec![unit.clone(), unit.clone(), unit], &impossible).unwrap();
        assert_eq!(copula.sample(10, 1, &Job::silent()).unwrap()[0].len(), 10);
    }

    #[test]
    fn systematic_resampling_follows_weights() {
        let mut rng = SynthRng::new(20);
        let picks = systematic_resample(&[1.0, 0.0, 3.0], 4000, &mut rng);
        assert_eq!(picks.iter().filter(|p| **p == 1).count(), 0);
        let first = picks.iter().filter(|p| **p == 0).count();
        assert!((first as i64 - 1000).abs() <= 1, "{first}");
    }
}
