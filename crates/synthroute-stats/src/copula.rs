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
    /// A category whose values fall in intervals of [0, 1], sized by these shares.
    /// Its marginal is uniform, and only the interval a value falls in carries meaning.
    Intervals(Vec<f64>),
}

/// How many terms of the Hermite expansion are kept when solving for a correlation.
const HERMITE_TERMS: usize = 24;
/// Bisection steps when solving for a correlation, which is far past f64 use here.
const BISECTIONS: usize = 40;
/// A correlation solved from categories stops short of certainty, which would leave
/// no variance.
const MAX_LATENT_CORRELATION: f64 = 0.999;
/// How many standard errors from zero a correlation must be before it's scaled up to
/// the normal variables behind it. Scaling up noise from rare categories invents links
/// (decision D-024).
const NOISE_GATE: f64 = 3.0;

/// How many times each row's categories are redrawn given the rest of the row. A
/// category linked to another category needs a few passes to settle.
const IMPUTE_PASSES: usize = 5;

/// What a column keeps of the normal variable behind it.
#[derive(Debug, Clone, PartialEq)]
struct LatentShape {
    /// The share of the normal's variance the column keeps. 1 for a number.
    reliability: f64,
    /// The column's expansion in normalized Hermite polynomials, starting at degree 1.
    /// A number has only the first term.
    terms: Vec<f64>,
}

impl LatentShape {
    fn exact() -> Self {
        let mut terms = vec![0.0; HERMITE_TERMS];
        terms[0] = 1.0;
        Self {
            reliability: 1.0,
            terms,
        }
    }
}

/// A category seen as a normal variable cut at fixed points.
#[derive(Debug, Clone, PartialEq)]
struct Intervals {
    /// Each interval's upper end, in [0, 1].
    upper: Vec<f64>,
    /// The normal's mean inside each interval: the best score for a category, since a
    /// random draw inside its interval only adds noise.
    means: Vec<f64>,
    shape: LatentShape,
}

impl Intervals {
    fn new(shares: &[f64]) -> Self {
        let mut upper = Vec::with_capacity(shares.len());
        let mut cuts = Vec::with_capacity(shares.len() + 1);
        let mut total = 0.0;
        cuts.push(f64::NEG_INFINITY);
        for share in shares {
            total += share;
            upper.push(total.min(1.0));
            cuts.push(if total >= 1.0 {
                f64::INFINITY
            } else {
                norm_ppf(total)
            });
        }
        if let (Some(last), Some(cut)) = (upper.last_mut(), cuts.last_mut()) {
            *last = 1.0;
            *cut = f64::INFINITY;
        }
        // The expansion's terms come from the Hermite polynomials at each cut, weighted
        // by the normal's density there. Infinite cuts contribute nothing.
        let mut at_cuts: Vec<(f64, f64, f64)> = cuts
            .iter()
            .map(|cut| {
                let density = if cut.is_finite() { norm_pdf(*cut) } else { 0.0 };
                (*cut, density, 1.0)
            })
            .collect();
        let means: Vec<f64> = shares
            .iter()
            .zip(at_cuts.windows(2))
            .map(|(share, ends)| {
                if *share > 0.0 {
                    (ends[0].1 - ends[1].1) / share
                } else {
                    0.0
                }
            })
            .collect();
        let reliability = shares
            .iter()
            .zip(&means)
            .map(|(share, mean)| share * mean * mean)
            .sum::<f64>()
            .clamp(0.0, 1.0);
        let mut previous = vec![0.0; at_cuts.len()];
        let mut terms = Vec::with_capacity(HERMITE_TERMS);
        for degree in 1..=HERMITE_TERMS {
            let root = (degree as f64).sqrt();
            let term = means
                .iter()
                .zip(at_cuts.windows(2))
                .map(|(mean, ends)| mean * (ends[0].1 * ends[0].2 - ends[1].1 * ends[1].2) / root)
                .sum();
            terms.push(term);
            // Steps each polynomial to the next degree.
            for (cut, last) in at_cuts.iter_mut().zip(&mut previous) {
                if cut.0.is_finite() {
                    let next = (cut.0 * cut.2 - ((degree - 1) as f64).sqrt() * *last) / root;
                    *last = cut.2;
                    cut.2 = next;
                }
            }
        }
        Self {
            upper,
            means,
            shape: LatentShape { reliability, terms },
        }
    }

    /// The score for a value in [0, 1]: the mean of the interval it falls in.
    fn score(&self, value: f64) -> f64 {
        let position = self.upper.partition_point(|upper| *upper <= value);
        self.means[position.min(self.means.len().saturating_sub(1))]
    }
}

/// Solves for the correlation of the normal variables behind two columns, given the
/// correlation seen between their scores.
///
/// Under a correlation ρ, two functions of correlated normals have a covariance of
/// Σ ρᵏ aₖ bₖ, by Mehler's formula, and it grows with ρ when both functions rise with
/// their variable, as interval means do. With a number on one side, only the first
/// term is left, which is the polyserial correlation of Olsson et al. (1982). With
/// categories on both, it's the series behind Pearson's (1900) tetrachoric correlation.
///
/// A link that can't be told apart from noise is kept as it was seen, since scaling it
/// up would turn chance overlap between rare categories into a strong link (D-024).
fn latent_correlation(observed: f64, a: &LatentShape, b: &LatentShape, rows: usize) -> f64 {
    let scale = a.reliability * b.reliability;
    if scale <= 0.0 || rows == 0 {
        return 0.0;
    }
    if observed.abs() < NOISE_GATE / (rows as f64).sqrt() {
        return observed;
    }
    let target = observed * scale.sqrt();
    let covariance = |rho: f64| {
        a.terms
            .iter()
            .zip(&b.terms)
            .rev()
            .fold(0.0, |total, (x, y)| (total + x * y) * rho)
    };
    let (mut low, mut high) = (-MAX_LATENT_CORRELATION, MAX_LATENT_CORRELATION);
    for _ in 0..BISECTIONS {
        let middle = 0.5 * (low + high);
        if covariance(middle) < target {
            low = middle;
        } else {
            high = middle;
        }
    }
    0.5 * (low + high)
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

    /// Like [`Copula::fit`], but a column can be a category cut into intervals. Its
    /// correlations are solved for the normal variable behind it, so a category keeps
    /// the strength of its links (decision D-024).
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
        let fitted: Vec<(Marginal, Vec<f64>, LatentShape)> = columns
            .par_iter()
            .zip(specs.par_iter())
            .map(|(column, spec)| match spec {
                MarginalSpec::Fit(kind) => {
                    let marginal = Marginal::fit(*kind, column);
                    let scores = column
                        .iter()
                        .map(|value| marginal.to_normal(*value))
                        .collect();
                    (marginal, scores, LatentShape::exact())
                }
                MarginalSpec::Intervals(shares) => {
                    let intervals = Intervals::new(shares);
                    let scores = column.iter().map(|value| intervals.score(*value)).collect();
                    let marginal = Marginal::Uniform {
                        low: 0.0,
                        high: 1.0,
                    };
                    (marginal, scores, intervals.shape)
                }
            })
            .collect();
        job.check()?;
        job.stage("Learning correlations");
        let mut marginals = Vec::with_capacity(fitted.len());
        let mut scores = Vec::with_capacity(fitted.len());
        let mut shapes = Vec::with_capacity(fitted.len());
        for (marginal, column_scores, shape) in fitted {
            marginals.push(marginal);
            scores.push(column_scores);
            shapes.push(shape);
        }
        let mut raw = correlation_matrix(&scores);
        let rows = columns.first().map_or(0, Vec::len);
        for i in 0..raw.size() {
            for j in 0..i {
                if shapes[i].reliability < 1.0 || shapes[j].reliability < 1.0 {
                    let latent = latent_correlation(raw.get(i, j), &shapes[i], &shapes[j], rows);
                    raw.set(i, j, latent);
                    raw.set(j, i, latent);
                }
            }
        }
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

    /// Each row's normal scores, column by column. A category says only which interval
    /// its score lies in, so `upper_ends` gives, for such a column, its intervals' upper
    /// ends in [0, 1], and its score is drawn inside the interval given the rest of the
    /// row under the fitted correlation. Drawn without looking at the row, the score
    /// would weaken every link the category has. This is data augmentation for a
    /// truncated normal (Albert and Chib 1993; Hoff 2007).
    pub fn scores_within_intervals(
        &self,
        values: &[Vec<f64>],
        upper_ends: &[Option<&[f64]>],
        seed: u64,
    ) -> Result<Vec<Vec<f64>>> {
        let d = self.marginals.len();
        if values.len() != d || upper_ends.len() != d {
            return Err(SynthError::Numeric(format!(
                "{} marginals but {} columns and {} interval lists",
                d,
                values.len(),
                upper_ends.len()
            )));
        }
        let precision = self.precision();
        // Each category: its column, its upper ends, and its cut points as normal scores.
        let categories: Vec<(usize, &[f64], Vec<f64>)> = upper_ends
            .iter()
            .enumerate()
            .filter_map(|(column, upper)| {
                upper.map(|upper| {
                    let cuts = upper
                        .iter()
                        .map(|end| {
                            if *end >= 1.0 {
                                f64::INFINITY
                            } else {
                                norm_ppf(*end)
                            }
                        })
                        .collect();
                    (column, upper, cuts)
                })
            })
            .collect();
        let rows = values.first().map_or(0, Vec::len);
        let chunks: Vec<Vec<Vec<f64>>> = chunk_ranges(rows)
            .par_iter()
            .enumerate()
            .map(|(chunk, &(start, end))| {
                let mut rng = SynthRng::keyed_path(seed, "copula-scores", &[chunk as u64]);
                let mut columns = vec![Vec::with_capacity(end - start); d];
                let mut row_values = vec![0.0; d];
                let mut row_scores = vec![0.0; d];
                for row in start..end {
                    for (value, column) in row_values.iter_mut().zip(values) {
                        *value = column[row];
                    }
                    for ((score, marginal), value) in
                        row_scores.iter_mut().zip(&self.marginals).zip(&row_values)
                    {
                        *score = marginal.to_normal(*value);
                    }
                    for _ in 0..IMPUTE_PASSES {
                        for (column, upper, cuts) in &categories {
                            let position = upper
                                .partition_point(|end| *end <= row_values[*column])
                                .min(cuts.len().saturating_sub(1));
                            let low = if position == 0 {
                                f64::NEG_INFINITY
                            } else {
                                cuts[position - 1]
                            };
                            let variance = 1.0 / precision.get(*column, *column);
                            let others: f64 = (0..d)
                                .filter(|other| other != column)
                                .map(|other| precision.get(*column, other) * row_scores[other])
                                .sum();
                            row_scores[*column] = truncated_normal(
                                -variance * others,
                                variance.sqrt(),
                                low,
                                cuts[position],
                                &mut rng,
                            );
                        }
                    }
                    for (column, score) in columns.iter_mut().zip(&row_scores) {
                        column.push(*score);
                    }
                }
                columns
            })
            .collect();
        Ok(join_chunks(chunks, d))
    }

    /// The inverse of the correlation matrix.
    fn precision(&self) -> Square {
        let d = self.marginals.len();
        let mut precision = Square::zeros(d);
        for column in 0..d {
            let mut unit = vec![0.0; d];
            unit[column] = 1.0;
            let solved = self
                .cholesky
                .solve_lower_transpose(&self.cholesky.solve_lower(&unit));
            for (row, value) in solved.into_iter().enumerate() {
                precision.set(row, column, value);
            }
        }
        precision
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

/// Draws from a normal limited to `low..high`, by inverting its distribution function.
/// Far out in a tail, where that range has no probability left in f64, it returns the
/// end nearest the mean.
fn truncated_normal(mean: f64, sd: f64, low: f64, high: f64, rng: &mut SynthRng) -> f64 {
    let lower = norm_cdf((low - mean) / sd);
    let upper = norm_cdf((high - mean) / sd);
    if upper - lower < 1e-12 {
        return mean.clamp(low, high);
    }
    let u = (lower + rng.uniform_open() * (upper - lower)).clamp(1e-300, 1.0 - 1e-16);
    (mean + sd * norm_ppf(u)).clamp(low, high)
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

    /// A normal variable cut at `shares`, as an interval value in [0, 1].
    fn cut(latent: &[f64]) -> Vec<f64> {
        latent.iter().map(|z| norm_cdf(*z)).collect()
    }

    fn latent_of(columns: &[Vec<f64>], specs: &[MarginalSpec]) -> f64 {
        Copula::fit_specs(columns, specs, &Job::silent())
            .unwrap()
            .correlation()
            .get(0, 1)
    }

    #[test]
    fn interval_shapes_match_known_values() {
        // One interval says nothing.
        close(Intervals::new(&[1.0]).shape.reliability, 0.0, 1e-12);
        // An even split: the biserial factor, 2/π.
        let even = Intervals::new(&[0.5, 0.5]);
        close(even.shape.reliability, 2.0 / std::f64::consts::PI, 1e-9);
        close(even.means[1], (2.0 / std::f64::consts::PI).sqrt(), 1e-9);
        // Many small intervals keep nearly all the variance.
        assert!(Intervals::new(&vec![0.01; 100]).shape.reliability > 0.97);
        // A category's lowest level is a share with a mean below zero.
        let uneven = Intervals::new(&[0.2, 0.3, 0.5]);
        assert!(uneven.score(0.1) < uneven.score(0.3));
        assert!(uneven.score(0.3) < uneven.score(0.9));
        close(uneven.score(1.0), uneven.means[2], 0.0);
    }

    #[test]
    fn the_expansion_accounts_for_a_category_s_variance() {
        for shares in [vec![0.5, 0.5], vec![0.3, 0.45, 0.25], vec![0.9, 0.1]] {
            let intervals = Intervals::new(&shares);
            let shape = &intervals.shape;
            // The first term is the reliability itself.
            close(shape.terms[0], shape.reliability, 1e-9);
            // Together the terms hold the whole variance, apart from a slow tail.
            let held: f64 = shape.terms.iter().map(|term| term * term).sum();
            assert!(
                held <= shape.reliability + 1e-9 && held > 0.85 * shape.reliability,
                "{shares:?}: {held} of {}",
                shape.reliability
            );
        }
    }

    #[test]
    fn the_series_matches_the_closed_form_for_an_even_split() {
        // Two even splits of correlated normals have correlation (2/π) asin ρ, a
        // result due to Sheppard. Solving must invert exactly that.
        let shape = Intervals::new(&[0.5, 0.5]).shape;
        for rho in [-0.8, -0.3, 0.1, 0.5, 0.8] {
            let observed = 2.0 / std::f64::consts::PI * f64::asin(rho);
            let solved = latent_correlation(observed, &shape, &shape, usize::MAX);
            close(solved, rho, 2e-3);
        }
    }

    #[test]
    fn a_category_and_a_number_recover_their_latent_correlation() {
        for rho in [-0.9, 0.3, 0.6, 0.9] {
            let (number, latent) = bivariate(100_000, rho, 21);
            let shares = vec![0.3, 0.45, 0.25];
            let solved = latent_of(
                &[number, cut(&latent)],
                &[
                    MarginalSpec::Fit(DistributionKind::Norm),
                    MarginalSpec::Intervals(shares),
                ],
            );
            close(solved, rho, 0.015);
        }
    }

    #[test]
    fn two_categories_recover_their_latent_correlation() {
        for rho in [-0.8, 0.3, 0.6, 0.9] {
            for (left, right) in [
                (vec![0.5, 0.5], vec![0.5, 0.5]),
                (vec![0.3, 0.45, 0.25], vec![0.6, 0.4]),
                (vec![0.1, 0.2, 0.3, 0.4], vec![0.25; 4]),
            ] {
                let (a, b) = bivariate(100_000, rho, 23);
                let solved = latent_of(
                    &[cut(&a), cut(&b)],
                    &[
                        MarginalSpec::Intervals(left.clone()),
                        MarginalSpec::Intervals(right.clone()),
                    ],
                );
                close(solved, rho, 0.025);
            }
        }
    }

    #[test]
    fn unrelated_rare_categories_do_not_gain_a_false_link() {
        let shares = vec![0.99, 0.01];
        let number_spec = MarginalSpec::Fit(DistributionKind::Norm);
        let flag_spec = MarginalSpec::Intervals(shares);
        let strong = |values: &[f64]| values.iter().filter(|v| v.abs() > 0.3).count();
        let average =
            |values: &[f64]| values.iter().map(|v| v.abs()).sum::<f64>() / values.len() as f64;
        for rows in [300, 1000, 5000] {
            let (mut with_number, mut with_flag) = (Vec::new(), Vec::new());
            for seed in 0..40 {
                let mut rng = SynthRng::new(1000 + seed);
                let a: Vec<f64> = (0..rows).map(|_| rng.uniform()).collect();
                let b: Vec<f64> = (0..rows).map(|_| rng.uniform()).collect();
                let number: Vec<f64> = (0..rows).map(|_| rng.normal()).collect();
                with_number.push(latent_of(
                    &[number, a.clone()],
                    &[number_spec.clone(), flag_spec.clone()],
                ));
                let flags = latent_of(
                    &[a.clone(), b.clone()],
                    &[flag_spec.clone(), flag_spec.clone()],
                );
                with_flag.push(flags);
                // The flags can look linked only if chance really did put them on the
                // same rows, and then the link is what this sample shows.
                let overlap = a.iter().zip(&b).filter(|(x, y)| **x >= 0.99 && **y >= 0.99);
                assert!(
                    flags.abs() <= 0.3 || overlap.count() > 0,
                    "{rows} rows, seed {seed}: {flags} with no overlap"
                );
            }
            assert!(average(&with_number) < 0.1, "{with_number:?}");
            assert!(strong(&with_number) <= 1, "{with_number:?}");
            assert!(average(&with_flag) < 0.1, "{with_flag:?}");
        }
    }

    #[test]
    fn linked_rare_categories_keep_their_link() {
        // The same rare rows in both columns, at sizes the unrelated case above checks.
        let shares = vec![0.99, 0.01];
        for rows in [300, 1000, 5000] {
            let mut rng = SynthRng::new(40);
            let a: Vec<f64> = (0..rows).map(|_| rng.uniform()).collect();
            let solved = latent_of(
                &[a.clone(), a],
                &[
                    MarginalSpec::Intervals(shares.clone()),
                    MarginalSpec::Intervals(shares.clone()),
                ],
            );
            assert!(solved > 0.9, "{rows} rows: {solved}");
        }
    }

    #[test]
    fn a_weak_link_stays_as_seen_when_it_is_within_noise() {
        // Below the gate, nothing is scaled up.
        let shape = Intervals::new(&[0.99, 0.01]).shape;
        close(latent_correlation(0.05, &shape, &shape, 1000), 0.05, 0.0);
        let rows = 1000;
        let above = 2.0 * NOISE_GATE / f64::sqrt(rows as f64);
        assert!(latent_correlation(above, &shape, &shape, rows) > above);
    }

    /// A number and two categories cut from correlated normals, with a known answer.
    fn linked_columns(rows: usize, seed: u64) -> (Vec<Vec<f64>>, Vec<MarginalSpec>, Vec<Vec<f64>>) {
        let mut rng = SynthRng::new(seed);
        let (mut number, mut first, mut second) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..rows {
            let shared = rng.normal();
            number.push(0.8 * shared + 0.6 * rng.normal());
            first.push(norm_cdf(0.8 * shared + 0.6 * rng.normal()));
            second.push(norm_cdf(0.6 * shared + 0.8 * rng.normal()));
        }
        let columns = vec![number, first, second];
        let specs = vec![
            MarginalSpec::Fit(DistributionKind::Norm),
            MarginalSpec::Intervals(vec![0.3, 0.45, 0.25]),
            MarginalSpec::Intervals(vec![0.6, 0.4]),
        ];
        let upper = vec![vec![], vec![0.3, 0.75, 1.0], vec![0.6, 1.0]];
        (columns, specs, upper)
    }

    fn ends(upper: &[Vec<f64>]) -> Vec<Option<&[f64]>> {
        upper
            .iter()
            .map(|ends| (!ends.is_empty()).then_some(ends.as_slice()))
            .collect()
    }

    #[test]
    fn scores_drawn_within_intervals_have_the_fitted_correlation() {
        let (columns, specs, upper) = linked_columns(40_000, 31);
        let copula = Copula::fit_specs(&columns, &specs, &Job::silent()).unwrap();
        // The planted latent correlations: 0.64, 0.48 and 0.48.
        close(copula.correlation().get(1, 0), 0.64, 0.03);
        close(copula.correlation().get(2, 0), 0.48, 0.03);
        close(copula.correlation().get(2, 1), 0.48, 0.03);
        let scores = copula
            .scores_within_intervals(&columns, &ends(&upper), 5)
            .unwrap();
        close(pearson(&scores[0], &scores[1]), 0.64, 0.03);
        close(pearson(&scores[0], &scores[2]), 0.48, 0.03);
        close(pearson(&scores[1], &scores[2]), 0.48, 0.03);
        for column in &scores {
            close(mean(column), 0.0, 0.03);
            close(std(column), 1.0, 0.03);
        }
    }

    #[test]
    fn scores_stay_inside_their_category_s_interval() {
        let (columns, specs, upper) = linked_columns(5000, 32);
        let copula = Copula::fit_specs(&columns, &specs, &Job::silent()).unwrap();
        let scores = copula
            .scores_within_intervals(&columns, &ends(&upper), 6)
            .unwrap();
        for (position, ends) in upper.iter().enumerate().skip(1) {
            let bin = |u: f64| ends.partition_point(|end| *end <= u);
            for (value, score) in columns[position].iter().zip(&scores[position]) {
                assert_eq!(bin(*value), bin(norm_cdf(*score)), "{value} and {score}");
            }
        }
        // A number's score is exactly what its marginal gives.
        for (value, score) in columns[0].iter().zip(&scores[0]) {
            close(*score, copula.marginals()[0].to_normal(*value), 0.0);
        }
    }

    #[test]
    fn scores_within_intervals_do_not_depend_on_thread_count() {
        let (columns, specs, upper) = linked_columns(10_000, 33);
        let copula = Copula::fit_specs(&columns, &specs, &Job::silent()).unwrap();
        let run = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    copula
                        .scores_within_intervals(&columns, &ends(&upper), 7)
                        .unwrap()
                })
        };
        assert_eq!(run(1), run(4));
    }

    #[test]
    fn truncated_draws_handle_infinite_ends_and_far_tails() {
        let mut rng = SynthRng::new(34);
        // A range far from the mean holds no probability in f64.
        close(truncated_normal(50.0, 1.0, 0.0, 1.0, &mut rng), 1.0, 0.0);
        close(truncated_normal(-50.0, 1.0, 0.0, 1.0, &mut rng), 0.0, 0.0);
        // Open ranges match the half-normal's mean, 2φ(0).
        let draws: Vec<f64> = (0..50_000)
            .map(|_| truncated_normal(0.0, 1.0, 0.0, f64::INFINITY, &mut rng))
            .collect();
        close(mean(&draws), 2.0 * norm_pdf(0.0), 0.02);
        assert!(draws.iter().all(|draw| draw.is_finite() && *draw >= 0.0));
        let draws: Vec<f64> = (0..50_000)
            .map(|_| truncated_normal(0.0, 1.0, f64::NEG_INFINITY, 0.0, &mut rng))
            .collect();
        close(mean(&draws), -2.0 * norm_pdf(0.0), 0.02);
    }

    #[test]
    fn scores_within_intervals_reject_mismatched_inputs() {
        let (columns, specs, upper) = linked_columns(100, 35);
        let copula = Copula::fit_specs(&columns, &specs, &Job::silent()).unwrap();
        assert!(
            copula
                .scores_within_intervals(&columns[..2], &ends(&upper), 1)
                .is_err()
        );
    }

    #[test]
    fn a_constant_category_has_no_correlation() {
        let (number, latent) = bivariate(1000, 0.9, 24);
        let solved = latent_of(
            &[number, cut(&latent)],
            &[
                MarginalSpec::Fit(DistributionKind::Norm),
                MarginalSpec::Intervals(vec![1.0]),
            ],
        );
        close(solved, 0.0, 1e-12);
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
