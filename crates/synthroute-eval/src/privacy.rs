//! Privacy measures: documented disclosure protection, plus our Privacy Audit.
//!
//! Everything here is an empirical check of one generated dataset. None of it is
//! a formal privacy guarantee, and reports say so.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use synthroute_core::{Result, SynthError, SynthRng, Table, TableMeta};

use crate::metrics::{Binner, DEFAULT_BINS, present_numbers};
use crate::quality::{Role, role};

/// What to do when no synthetic row matches an attacker's known values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CapMethod {
    /// Skip that real row.
    Cap,
    /// Count that real row as a failure, scoring 0.
    ZeroCap,
    /// Use the closest matches by Hamming distance.
    GeneralizedCap,
}

/// Disclosure protection and its parts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DisclosureBreakdown {
    /// `min(cap_protection / baseline_protection, 1)`.
    pub score: f64,
    pub cap_protection: f64,
    pub baseline_protection: f64,
}

/// Per-column labels, row by row.
type LabelColumns = Vec<Vec<Option<String>>>;

/// Labels per column for the attack, binning any numeric columns on the real range.
fn attack_labels(
    names: &[String],
    real: &Table,
    synthetic: &Table,
    numeric: &BTreeSet<String>,
) -> Result<(LabelColumns, LabelColumns)> {
    let (mut real_columns, mut synthetic_columns) = (Vec::new(), Vec::new());
    for name in names {
        let real_data = &real.column(name)?.data;
        let synthetic_data = &synthetic.column(name)?.data;
        let binner = numeric
            .contains(name)
            .then(|| Binner::fit(&present_numbers(real_data), DEFAULT_BINS))
            .flatten();
        match binner {
            Some(binner) => {
                real_columns.push(binner.labels(real_data));
                synthetic_columns.push(binner.labels(synthetic_data));
            }
            None => {
                real_columns.push(real_data.as_labels());
                synthetic_columns.push(synthetic_data.as_labels());
            }
        }
    }
    Ok((real_columns, synthetic_columns))
}

/// A row's values across several columns.
fn tuple_at(columns: &[Vec<Option<String>>], row: usize) -> Vec<Option<String>> {
    columns.iter().map(|column| column[row].clone()).collect()
}

/// Simulates an attacker who knows some columns and guesses others from the
/// synthetic data. See `docs/clean-room/SPEC.md`, section 12.
pub fn disclosure_protection(
    real: &Table,
    synthetic: &Table,
    known: &[String],
    sensitive: &[String],
    numeric: &BTreeSet<String>,
    method: CapMethod,
) -> Result<DisclosureBreakdown> {
    if known.is_empty() || sensitive.is_empty() {
        return Err(SynthError::Config(
            "disclosure protection needs at least one known and one sensitive column".to_string(),
        ));
    }
    let (real_known, synthetic_known) = attack_labels(known, real, synthetic, numeric)?;
    let (real_sensitive, synthetic_sensitive) = attack_labels(sensitive, real, synthetic, numeric)?;

    // Each sensitive column offers its distinct values, with missing as one of them.
    let baseline = 1.0
        - real_sensitive
            .iter()
            .map(|column| {
                let distinct: BTreeSet<&Option<String>> = column.iter().collect();
                1.0 / distinct.len().max(1) as f64
            })
            .product::<f64>();

    let mut classes: HashMap<Vec<Option<String>>, Vec<usize>> = HashMap::new();
    let mut class_order = Vec::new();
    for row in 0..synthetic.nrows() {
        let key = tuple_at(&synthetic_known, row);
        classes
            .entry(key.clone())
            .or_insert_with(|| {
                class_order.push(key);
                Vec::new()
            })
            .push(row);
    }

    // Votes that exactly match a real row's sensitive values are correct.
    let wrong_share = |matches: &[usize], truth: &[Option<String>]| {
        let correct = matches
            .iter()
            .filter(|&&row| {
                synthetic_sensitive
                    .iter()
                    .zip(truth)
                    .all(|(column, value)| column[row] == *value)
            })
            .count();
        1.0 - correct as f64 / matches.len() as f64
    };

    let scores: Vec<Option<f64>> = (0..real.nrows())
        .into_par_iter()
        .map(|row| {
            let key = tuple_at(&real_known, row);
            let truth = tuple_at(&real_sensitive, row);
            if let Some(matches) = classes.get(&key) {
                return Some(wrong_share(matches, &truth));
            }
            match method {
                CapMethod::Cap => None,
                CapMethod::ZeroCap => Some(0.0),
                CapMethod::GeneralizedCap => {
                    let closest = closest_rows(&key, &class_order, &classes);
                    if closest.is_empty() {
                        None
                    } else {
                        Some(wrong_share(&closest, &truth))
                    }
                }
            }
        })
        .collect();

    let counted: Vec<f64> = scores.into_iter().flatten().collect();
    // With no matches at all, the attacker learned nothing from the synthetic data.
    let cap_protection = if counted.is_empty() {
        1.0
    } else {
        counted.iter().sum::<f64>() / counted.len() as f64
    };
    let score = if baseline <= 0.0 {
        1.0
    } else {
        (cap_protection / baseline).min(1.0)
    };
    Ok(DisclosureBreakdown {
        score,
        cap_protection,
        baseline_protection: baseline,
    })
}

/// The synthetic rows of every class at the smallest Hamming distance from `key`.
fn closest_rows(
    key: &[Option<String>],
    class_order: &[Vec<Option<String>>],
    classes: &HashMap<Vec<Option<String>>, Vec<usize>>,
) -> Vec<usize> {
    let mut best = usize::MAX;
    let mut rows = Vec::new();
    for class in class_order {
        let distance = class.iter().zip(key).filter(|(a, b)| a != b).count();
        if distance < best {
            best = distance;
            rows.clear();
        }
        if distance == best {
            rows.extend_from_slice(&classes[class]);
        }
    }
    rows
}

/// A faster estimate: averages [`disclosure_protection`] over random subsamples.
#[allow(clippy::too_many_arguments)]
pub fn disclosure_protection_estimate(
    real: &Table,
    synthetic: &Table,
    known: &[String],
    sensitive: &[String],
    numeric: &BTreeSet<String>,
    method: CapMethod,
    rows_per_iteration: usize,
    iterations: usize,
    seed: u64,
) -> Result<DisclosureBreakdown> {
    let iterations = iterations.max(1);
    let (mut score, mut cap, mut baseline) = (0.0, 0.0, 0.0);
    for iteration in 0..iterations {
        let mut rng = SynthRng::keyed_path(seed, "disclosure", &[iteration as u64]);
        let real_rows = rng.sample_indices(real.nrows(), rows_per_iteration);
        let synthetic_rows = rng.sample_indices(synthetic.nrows(), rows_per_iteration);
        let result = disclosure_protection(
            &real.take(&real_rows),
            &synthetic.take(&synthetic_rows),
            known,
            sensitive,
            numeric,
            method,
        )?;
        score += result.score;
        cap += result.cap_protection;
        baseline += result.baseline_protection;
    }
    let count = iterations as f64;
    Ok(DisclosureBreakdown {
        score: score / count,
        cap_protection: cap / count,
        baseline_protection: baseline / count,
    })
}

/// Overall reading of an audit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Risk {
    Low,
    Medium,
    High,
}

/// Distance to closest record against a holdout (Platzer and Reutterer 2021).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HoldoutDistance {
    pub median_distance_to_train: f64,
    pub median_distance_to_holdout: f64,
    /// Share of synthetic rows closer to training than to holdout rows, corrected for
    /// training rows left out of the comparison. About 0.5 is expected when the model
    /// hasn't memorized its training data, and 1 means it memorized all of it.
    pub closer_to_train_share: f64,
    /// The lowest that share plausibly is, given sampling noise. Risk is judged on this,
    /// since correcting for left-out rows amplifies noise (decision D-069).
    pub closer_to_train_floor: f64,
    /// The share of training rows the comparison covered.
    pub training_coverage: f64,
}

/// How many standard errors below its estimate the closer-to-training share is judged at.
const SHARE_NOISE_MARGIN: f64 = 3.0;

/// Options for [`privacy_audit`].
#[derive(Debug, Clone)]
pub struct AuditOptions {
    /// Generated rows sampled for distance checks, which compare every pair.
    pub max_rows: usize,
    /// Real rows those are compared against. A copied row only stands out if its original
    /// is among these, so this needs to be far larger than `max_rows`.
    pub max_reference_rows: usize,
    pub seed: u64,
    /// Known and sensitive columns for the attribute test. Chosen automatically if `None`.
    pub attribute_columns: Option<(Vec<String>, Vec<String>)>,
}

impl Default for AuditOptions {
    fn default() -> Self {
        Self {
            max_rows: 5000,
            max_reference_rows: 20_000,
            seed: 0,
            attribute_columns: None,
        }
    }
}

/// The result of a privacy audit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrivacyAudit {
    pub risk: Risk,
    /// Share of synthetic rows identical to a training row, across modeled columns.
    pub exact_copy_rate: f64,
    /// Share of holdout rows identical to a training row: what chance alone gives.
    pub holdout_exact_rate: Option<f64>,
    /// Share of training rows identical to another training row. With few distinct
    /// possible rows, any row matches a real one by chance, so this is the baseline
    /// when there's no holdout set.
    pub training_repeat_rate: f64,
    /// `None` without a holdout set.
    pub holdout_distance: Option<HoldoutDistance>,
    /// Median of nearest over second-nearest training distance. Near 0 means rows
    /// sit almost on top of a single training row.
    pub median_nndr: f64,
    /// The same ratio for holdout rows, as a baseline.
    pub holdout_median_nndr: Option<f64>,
    pub attribute_disclosure: Option<DisclosureBreakdown>,
    /// How well guessing is resisted without these rows: from unseen real rows if given,
    /// or else from knowing only how common each value is. Risk compares against this.
    pub attribute_baseline: Option<f64>,
    /// The known and sensitive columns used for the attribute test.
    pub attribute_columns: Option<(Vec<String>, Vec<String>)>,
    /// Plain-language findings, most important first.
    pub findings: Vec<String>,
}

/// Modeled columns and how to compare each.
fn audit_columns(meta: &TableMeta) -> Vec<(String, Role)> {
    meta.columns
        .keys()
        .map(|name| (name.clone(), role(meta, name)))
        .filter(|(_, role)| *role != Role::Excluded)
        .collect()
}

/// Rows prepared for fast distance checks. Continuous values are scaled to 0..1 on
/// the training range. Missing is NaN. Discrete values are integer codes.
struct Encoded {
    continuous: Vec<Vec<f64>>,
    discrete: Vec<Vec<u32>>,
    rows: usize,
}

struct Encoder {
    continuous: Vec<(String, f64, f64)>,
    discrete: Vec<(String, BTreeMap<Option<String>, u32>)>,
}

/// Code for a category not seen in training.
const UNSEEN: u32 = u32::MAX;

impl Encoder {
    fn fit(train: &Table, columns: &[(String, Role)]) -> Result<Self> {
        let mut continuous = Vec::new();
        let mut discrete = Vec::new();
        for (name, role) in columns {
            let data = &train.column(name)?.data;
            if *role == Role::Continuous {
                let values = present_numbers(data);
                let low = values.iter().copied().fold(f64::INFINITY, f64::min);
                let high = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                continuous.push((name.clone(), low, (high - low).max(f64::MIN_POSITIVE)));
            } else {
                let labels: BTreeSet<Option<String>> = data.as_labels().into_iter().collect();
                let codes = labels
                    .into_iter()
                    .enumerate()
                    .map(|(i, l)| (l, i as u32))
                    .collect();
                discrete.push((name.clone(), codes));
            }
        }
        Ok(Self {
            continuous,
            discrete,
        })
    }

    fn encode(&self, table: &Table, rows: &[usize]) -> Result<Encoded> {
        let mut continuous = Vec::with_capacity(self.continuous.len());
        for (name, low, span) in &self.continuous {
            let numbers = table.column(name)?.data.as_numbers().unwrap_or_default();
            continuous.push(
                rows.iter()
                    .map(|&row| numbers[row].map_or(f64::NAN, |v| (v - low) / span))
                    .collect(),
            );
        }
        let mut discrete = Vec::with_capacity(self.discrete.len());
        for (name, codes) in &self.discrete {
            let labels = table.column(name)?.data.as_labels();
            discrete.push(
                rows.iter()
                    .map(|&row| codes.get(&labels[row]).copied().unwrap_or(UNSEEN))
                    .collect(),
            );
        }
        Ok(Encoded {
            continuous,
            discrete,
            rows: rows.len(),
        })
    }
}

impl Encoded {
    /// Mean per-column distance: scaled absolute difference for numbers and 0 or 1
    /// for categories (Gower distance). Both missing counts as equal.
    fn distance(&self, row: usize, other: &Encoded, other_row: usize) -> f64 {
        let columns = self.continuous.len() + self.discrete.len();
        if columns == 0 {
            return 0.0;
        }
        let mut total = 0.0;
        for (mine, theirs) in self.continuous.iter().zip(&other.continuous) {
            let (a, b) = (mine[row], theirs[other_row]);
            total += match (a.is_nan(), b.is_nan()) {
                (true, true) => 0.0,
                (false, false) => (a - b).abs().min(1.0),
                _ => 1.0,
            };
        }
        for (mine, theirs) in self.discrete.iter().zip(&other.discrete) {
            if mine[row] != theirs[other_row] || mine[row] == UNSEEN {
                total += 1.0;
            }
        }
        total / columns as f64
    }

    /// The two smallest distances from each row to any row of `other`.
    fn nearest_two(&self, other: &Encoded) -> Vec<(f64, f64)> {
        (0..self.rows)
            .into_par_iter()
            .map(|row| {
                let (mut first, mut second) = (f64::INFINITY, f64::INFINITY);
                for other_row in 0..other.rows {
                    let distance = self.distance(row, other, other_row);
                    if distance < first {
                        second = first;
                        first = distance;
                    } else if distance < second {
                        second = distance;
                    }
                }
                (first, second)
            })
            .collect()
    }
}

fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    values.sort_unstable_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        values[mid]
    } else {
        (values[mid - 1] + values[mid]) / 2.0
    }
}

/// Nearest over second-nearest distance. Two exact copies give a ratio of 1,
/// since the row isn't closer to one of them than the other.
fn nndr(nearest: &[(f64, f64)]) -> Vec<f64> {
    nearest
        .iter()
        .map(|(first, second)| if *second > 0.0 { first / second } else { 1.0 })
        .collect()
}

/// Keeps at most `limit` rows, chosen at random but reproducibly.
fn sampled_rows(rows: usize, limit: usize, seed: u64, label: &str) -> Vec<usize> {
    if rows <= limit {
        (0..rows).collect()
    } else {
        SynthRng::keyed(seed, label).sample_indices(rows, limit)
    }
}

/// Text form of a row across the audited columns, for exact-copy checks.
fn row_keys(table: &Table, columns: &[(String, Role)]) -> Result<Vec<Vec<Option<String>>>> {
    let labels: Vec<Vec<Option<String>>> = columns
        .iter()
        .map(|(name, _)| Ok(table.column(name)?.data.as_labels()))
        .collect::<Result<_>>()?;
    Ok((0..table.nrows())
        .map(|row| tuple_at(&labels, row))
        .collect())
}

/// How often always guessing the most common sensitive value would be wrong.
fn marginal_protection(train: &Table, sensitive: &[String]) -> Result<f64> {
    let columns: Vec<(String, Role)> = sensitive
        .iter()
        .map(|name| (name.clone(), Role::Discrete))
        .collect();
    let keys = row_keys(train, &columns)?;
    let mut counts: BTreeMap<&Vec<Option<String>>, usize> = BTreeMap::new();
    for key in &keys {
        *counts.entry(key).or_insert(0) += 1;
    }
    let most = counts.values().copied().max().unwrap_or(0) as f64;
    Ok(1.0 - most / keys.len().max(1) as f64)
}

/// Share of rows identical to at least one other row.
fn repeat_rate(rows: &[Vec<Option<String>>]) -> f64 {
    if rows.is_empty() {
        return 0.0;
    }
    let mut counts: BTreeMap<&Vec<Option<String>>, usize> = BTreeMap::new();
    for row in rows {
        *counts.entry(row).or_insert(0) += 1;
    }
    let repeated: usize = counts.values().filter(|count| **count > 1).sum();
    repeated as f64 / rows.len() as f64
}

fn exact_rate(rows: &[Vec<Option<String>>], against: &BTreeSet<&Vec<Option<String>>>) -> f64 {
    if rows.is_empty() {
        return 0.0;
    }
    rows.iter().filter(|row| against.contains(row)).count() as f64 / rows.len() as f64
}

/// Picks the attribute test's columns: the discrete column with the most values
/// is the secret, and up to three others are what the attacker knows.
fn pick_attribute_columns(
    real: &Table,
    columns: &[(String, Role)],
) -> Option<(Vec<String>, Vec<String>)> {
    let mut discrete: Vec<(&String, usize)> = columns
        .iter()
        .filter(|(_, role)| *role == Role::Discrete)
        .filter_map(|(name, _)| {
            let labels = real.get(name)?.data.as_labels();
            let distinct = labels.iter().collect::<BTreeSet<_>>().len();
            (distinct >= 2).then_some((name, distinct))
        })
        .collect();
    discrete.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    let (sensitive, _) = discrete.first()?;
    let known: Vec<String> = columns
        .iter()
        .map(|(name, _)| name)
        .filter(|name| name != sensitive)
        .take(3)
        .cloned()
        .collect();
    (!known.is_empty()).then(|| (known, vec![(*sensitive).clone()]))
}

/// Audits synthetic data against the data its model trained on. A holdout set,
/// real rows the model never saw, makes the results far more meaningful.
pub fn privacy_audit(
    train: &Table,
    holdout: Option<&Table>,
    synthetic: &Table,
    meta: &TableMeta,
    options: &AuditOptions,
) -> Result<PrivacyAudit> {
    let train = train.conform(meta)?;
    let synthetic = synthetic.conform(meta)?;
    let holdout = holdout.map(|table| table.conform(meta)).transpose()?;
    let columns = audit_columns(meta);
    if columns.is_empty() {
        return Err(SynthError::Config(
            "the audit needs at least one modeled column".to_string(),
        ));
    }

    let train_keys = row_keys(&train, &columns)?;
    let train_set: BTreeSet<&Vec<Option<String>>> = train_keys.iter().collect();
    let training_repeat_rate = repeat_rate(&train_keys);
    let exact_copy_rate = exact_rate(&row_keys(&synthetic, &columns)?, &train_set);
    let holdout_exact_rate = holdout
        .as_ref()
        .map(|table| Ok::<f64, SynthError>(exact_rate(&row_keys(table, &columns)?, &train_set)))
        .transpose()?;

    let encoder = Encoder::fit(&train, &columns)?;
    // With a holdout, train and holdout samples must be the same size, because
    // a larger reference set is closer to everything by chance.
    let reference_size = holdout.as_ref().map_or(options.max_reference_rows, |h| {
        options.max_reference_rows.min(h.nrows()).min(train.nrows())
    });
    let train_rows = sampled_rows(train.nrows(), reference_size, options.seed, "audit-train");
    let synthetic_rows = sampled_rows(
        synthetic.nrows(),
        options.max_rows,
        options.seed,
        "audit-synthetic",
    );
    let train_encoded = encoder.encode(&train, &train_rows)?;
    let synthetic_encoded = encoder.encode(&synthetic, &synthetic_rows)?;
    let to_train = synthetic_encoded.nearest_two(&train_encoded);
    let mut synthetic_nndr = nndr(&to_train);
    let median_nndr = median(&mut synthetic_nndr);

    let (holdout_distance, holdout_median_nndr) = match &holdout {
        Some(table) => {
            let holdout_rows =
                sampled_rows(table.nrows(), reference_size, options.seed, "audit-holdout");
            let holdout_encoded = encoder.encode(table, &holdout_rows)?;
            let to_holdout = synthetic_encoded.nearest_two(&holdout_encoded);
            let mut wins = 0.0;
            for (train_pair, holdout_pair) in to_train.iter().zip(&to_holdout) {
                if train_pair.0 < holdout_pair.0 {
                    wins += 1.0;
                } else if train_pair.0 == holdout_pair.0 {
                    wins += 0.5;
                }
            }
            let mut train_distances: Vec<f64> = to_train.iter().map(|p| p.0).collect();
            let mut holdout_distances: Vec<f64> = to_holdout.iter().map(|p| p.0).collect();
            // The baseline needs no more rows than the generated side has.
            let baseline_rows: Vec<usize> = holdout_rows
                .iter()
                .copied()
                .take(options.max_rows)
                .collect();
            let baseline_encoded = encoder.encode(table, &baseline_rows)?;
            let mut baseline = nndr(&baseline_encoded.nearest_two(&train_encoded));
            let compared = to_train.len().max(1) as f64;
            let share = wins / compared;
            let coverage = train_rows.len() as f64 / train.nrows().max(1) as f64;
            // A memorized row only wins if its original was sampled, so memorization
            // shows at this coverage, and the rest of the rows stay at one half.
            let corrected = |value: f64| (0.5 + (value - 0.5) / coverage.max(1e-9)).clamp(0.0, 1.0);
            let noise = 0.5 / compared.sqrt();
            (
                Some(HoldoutDistance {
                    median_distance_to_train: median(&mut train_distances),
                    median_distance_to_holdout: median(&mut holdout_distances),
                    closer_to_train_share: corrected(share),
                    closer_to_train_floor: corrected(share - SHARE_NOISE_MARGIN * noise),
                    training_coverage: coverage,
                }),
                Some(median(&mut baseline)),
            )
        }
        None => (None, None),
    };

    let attribute_columns = options
        .attribute_columns
        .clone()
        .or_else(|| pick_attribute_columns(&train, &columns));
    let numeric: BTreeSet<String> = columns
        .iter()
        .filter(|(_, role)| *role == Role::Continuous)
        .map(|(name, _)| name.clone())
        .collect();
    let attack = |attacker: &Table, known: &[String], sensitive: &[String]| {
        disclosure_protection(&train, attacker, known, sensitive, &numeric, CapMethod::Cap)
    };
    let attribute_disclosure = match &attribute_columns {
        Some((known, sensitive)) => Some(attack(&synthetic, known, sensitive)?),
        None => None,
    };
    // What an attacker could do without these rows. With unseen real rows, that's a direct
    // measure, so real correlations in the data don't count against the model.
    let attribute_baseline = match &attribute_columns {
        Some((known, sensitive)) => Some(match &holdout {
            Some(unseen) => attack(unseen, known, sensitive)?.cap_protection,
            None => marginal_protection(&train, sensitive)?,
        }),
        None => None,
    };

    let (risk, findings) = assess(
        exact_copy_rate,
        holdout_exact_rate.unwrap_or(training_repeat_rate),
        holdout_distance.as_ref(),
        median_nndr,
        holdout_median_nndr,
        attribute_disclosure.as_ref().zip(attribute_baseline),
    );
    Ok(PrivacyAudit {
        risk,
        exact_copy_rate,
        holdout_exact_rate,
        training_repeat_rate,
        holdout_distance,
        median_nndr,
        holdout_median_nndr,
        attribute_disclosure,
        attribute_baseline,
        attribute_columns,
        findings,
    })
}

/// Turns measurements into a risk level and findings. Thresholds are our own
/// and are listed in `docs/clean-room/DECISIONS.md` (D-061).
fn assess(
    exact_copy_rate: f64,
    chance_copy_rate: f64,
    holdout_distance: Option<&HoldoutDistance>,
    median_nndr: f64,
    holdout_median_nndr: Option<f64>,
    attribute: Option<(&DisclosureBreakdown, f64)>,
) -> (Risk, Vec<String>) {
    let mut risk = Risk::Low;
    let mut findings = Vec::new();
    let raise = |level: Risk, risk: &mut Risk| {
        if level == Risk::High || (level == Risk::Medium && *risk == Risk::Low) {
            *risk = level;
        }
    };

    let excess_copies = exact_copy_rate - chance_copy_rate;
    if excess_copies > 0.05 {
        raise(Risk::High, &mut risk);
        findings.push(format!(
            "{:.1}% of synthetic rows are exact copies of training rows, well above what chance gives.",
            exact_copy_rate * 100.0
        ));
    } else if excess_copies > 0.01 {
        raise(Risk::Medium, &mut risk);
        findings.push(format!(
            "{:.1}% of synthetic rows are exact copies of training rows, somewhat above what chance gives.",
            exact_copy_rate * 100.0
        ));
    }

    match holdout_distance {
        Some(distance) => {
            let share = distance.closer_to_train_share;
            let floor = distance.closer_to_train_floor;
            if floor > 0.65 {
                raise(Risk::High, &mut risk);
                findings.push(format!(
                    "{:.0}% of synthetic rows sit closer to training rows than to unseen rows (about 50% is expected). The model may have memorized its training data.",
                    share * 100.0
                ));
            } else if floor > 0.55 {
                raise(Risk::Medium, &mut risk);
                findings.push(format!(
                    "{:.0}% of synthetic rows sit closer to training rows than to unseen rows (about 50% is expected).",
                    share * 100.0
                ));
            }
        }
        None => findings.push(
            "No holdout set was given, so memorization of training rows couldn't be tested. Use a train/holdout split for a stronger audit.".to_string(),
        ),
    }

    if let Some(baseline) = holdout_median_nndr
        && median_nndr < baseline * 0.5
    {
        raise(Risk::Medium, &mut risk);
        findings.push(format!(
            "Synthetic rows sit unusually close to single training rows: nearest-neighbor ratio {median_nndr:.2}, against {baseline:.2} for unseen rows."
        ));
    }

    if let Some((attribute, baseline)) = attribute
        && attribute.cap_protection < baseline * 0.5
    {
        raise(Risk::Medium, &mut risk);
        let compared_with = if holdout_distance.is_some() {
            "unseen real rows give them"
        } else {
            "knowing how common each value is gives them. This may also just reflect real correlations"
        };
        findings.push(format!(
            "An attacker who knows some columns could guess the sensitive column from these rows far more often than {compared_with} (protection {:.2} against {baseline:.2}).",
            attribute.cap_protection
        ));
    }

    if findings.is_empty() || (findings.len() == 1 && holdout_distance.is_none()) {
        findings.push("No sign of copied or memorized rows in this check.".to_string());
    }
    findings
        .push("This is an empirical check of one dataset, not a privacy guarantee.".to_string());
    (risk, findings)
}

#[cfg(test)]
mod tests {
    use super::*;
    use synthroute_core::{Column, ColumnData, ColumnMeta};

    fn labels(values: &[&str]) -> ColumnData {
        ColumnData::Str(values.iter().map(|v| Some((*v).to_string())).collect())
    }

    fn nums(values: &[f64]) -> ColumnData {
        ColumnData::Num(values.iter().copied().map(Some).collect())
    }

    fn table(columns: Vec<(&str, ColumnData)>) -> Table {
        Table::new(
            columns
                .into_iter()
                .map(|(n, d)| Column::new(n, d))
                .collect(),
        )
        .unwrap()
    }

    fn close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-9, "{actual} != {expected}");
    }

    fn names(values: &[&str]) -> Vec<String> {
        values.iter().map(|v| (*v).to_string()).collect()
    }

    #[test]
    fn disclosure_matches_the_documented_baseline_and_a_hand_worked_score() {
        // Three possible secrets: baseline 1 - 1/3.
        let real = table(vec![
            ("k", labels(&["x", "x", "x"])),
            ("s", labels(&["a", "b", "c"])),
        ]);
        // Every row matches known "x". Votes on s are a, a, b.
        let synthetic = table(vec![
            ("k", labels(&["x", "x", "x"])),
            ("s", labels(&["a", "a", "b"])),
        ]);
        let result = disclosure_protection(
            &real,
            &synthetic,
            &names(&["k"]),
            &names(&["s"]),
            &BTreeSet::new(),
            CapMethod::Cap,
        )
        .unwrap();
        close(result.baseline_protection, 2.0 / 3.0);
        // Wrong-vote shares: row a 1/3, row b 2/3, row c 1. Mean 2/3.
        close(result.cap_protection, 2.0 / 3.0);
        close(result.score, 1.0);
    }

    #[test]
    fn disclosure_caps_at_one_and_scales_by_baseline() {
        let real = table(vec![("k", labels(&["x", "y"])), ("s", labels(&["a", "b"]))]);
        // Every vote is correct for row x and wrong for row y.
        let synthetic = table(vec![("k", labels(&["x", "y"])), ("s", labels(&["a", "a"]))]);
        let result = disclosure_protection(
            &real,
            &synthetic,
            &names(&["k"]),
            &names(&["s"]),
            &BTreeSet::new(),
            CapMethod::Cap,
        )
        .unwrap();
        close(result.baseline_protection, 0.5);
        close(result.cap_protection, 0.5);
        close(result.score, 1.0);
        // A full leak: the attacker guesses everything right.
        let leak = table(vec![("k", labels(&["x", "y"])), ("s", labels(&["a", "b"]))]);
        let result = disclosure_protection(
            &real,
            &leak,
            &names(&["k"]),
            &names(&["s"]),
            &BTreeSet::new(),
            CapMethod::Cap,
        )
        .unwrap();
        close(result.score, 0.0);
    }

    #[test]
    fn disclosure_methods_differ_only_on_unmatched_rows() {
        let real = table(vec![
            ("k", labels(&["x", "unmatched"])),
            ("s", labels(&["a", "a"])),
        ]);
        let synthetic = table(vec![("k", labels(&["x"])), ("s", labels(&["b"]))]);
        let run = |method| {
            disclosure_protection(
                &real,
                &synthetic,
                &names(&["k"]),
                &names(&["s"]),
                &BTreeSet::new(),
                method,
            )
            .unwrap()
            .cap_protection
        };
        // Row x: its vote is wrong, so 1. Row "unmatched" depends on the method.
        close(run(CapMethod::Cap), 1.0); // Skipped.
        close(run(CapMethod::ZeroCap), 0.5); // Counts as 0: (1 + 0) / 2.
        close(run(CapMethod::GeneralizedCap), 1.0); // Closest class also votes wrong.
    }

    #[test]
    fn disclosure_needs_all_sensitive_columns_right_for_a_correct_vote() {
        let real = table(vec![
            ("k", labels(&["x"])),
            ("s1", labels(&["a"])),
            ("s2", labels(&["b"])),
        ]);
        let half_right = table(vec![
            ("k", labels(&["x"])),
            ("s1", labels(&["a"])),
            ("s2", labels(&["WRONG"])),
        ]);
        let result = disclosure_protection(
            &real,
            &half_right,
            &names(&["k"]),
            &names(&["s1", "s2"]),
            &BTreeSet::new(),
            CapMethod::Cap,
        )
        .unwrap();
        close(result.cap_protection, 1.0);
    }

    #[test]
    fn disclosure_bins_numeric_columns_and_requires_columns() {
        let real = table(vec![("n", nums(&[0.0, 10.0])), ("s", labels(&["a", "b"]))]);
        // 0.1 and 9.9 land in the same bins as 0 and 10.
        let synthetic = table(vec![("n", nums(&[0.1, 9.9])), ("s", labels(&["a", "b"]))]);
        let numeric: BTreeSet<String> = ["n".to_string()].into_iter().collect();
        let result = disclosure_protection(
            &real,
            &synthetic,
            &names(&["n"]),
            &names(&["s"]),
            &numeric,
            CapMethod::Cap,
        )
        .unwrap();
        close(result.score, 0.0);
        assert!(
            disclosure_protection(
                &real,
                &synthetic,
                &[],
                &names(&["s"]),
                &numeric,
                CapMethod::Cap
            )
            .is_err()
        );
    }

    #[test]
    fn disclosure_estimate_is_reproducible_and_near_the_full_value() {
        let keys: Vec<String> = (0..400).map(|i| format!("k{}", i % 4)).collect();
        let secrets: Vec<String> = (0..400).map(|i| format!("s{}", (i * 3) % 7)).collect();
        let build = |k: &[String], s: &[String]| {
            Table::new(vec![
                Column::string("k", k.iter().map(|v| Some(v.clone())).collect()),
                Column::string("s", s.iter().map(|v| Some(v.clone())).collect()),
            ])
            .unwrap()
        };
        let data = build(&keys, &secrets);
        let none = BTreeSet::new();
        let run = |seed| {
            disclosure_protection_estimate(
                &data,
                &data,
                &names(&["k"]),
                &names(&["s"]),
                &none,
                CapMethod::Cap,
                100,
                5,
                seed,
            )
            .unwrap()
        };
        assert_eq!(run(1), run(1));
        let full = disclosure_protection(
            &data,
            &data,
            &names(&["k"]),
            &names(&["s"]),
            &none,
            CapMethod::Cap,
        )
        .unwrap();
        assert!((run(1).score - full.score).abs() < 0.1);
    }

    fn audit_meta() -> TableMeta {
        TableMeta {
            columns: [
                ("a".to_string(), ColumnMeta::numerical()),
                ("b".to_string(), ColumnMeta::numerical()),
                ("k".to_string(), ColumnMeta::categorical()),
            ]
            .into_iter()
            .collect(),
            ..TableMeta::default()
        }
    }

    /// Independent rows drawn from one distribution, so a split acts as fresh data.
    fn population(rows: usize, seed: u64) -> Table {
        let mut rng = SynthRng::new(seed);
        let a: Vec<Option<f64>> = (0..rows).map(|_| Some(rng.normal())).collect();
        let b: Vec<Option<f64>> = (0..rows).map(|_| Some(rng.normal())).collect();
        let k: Vec<Option<String>> = (0..rows)
            .map(|_| Some(format!("c{}", rng.below(5))))
            .collect();
        Table::new(vec![
            Column::num("a", a),
            Column::num("b", b),
            Column::string("k", k),
        ])
        .unwrap()
    }

    #[test]
    fn milestone_gate_a_copy_of_the_training_data_is_flagged() {
        let train = population(600, 1);
        let holdout = population(600, 2);
        let audit = privacy_audit(
            &train,
            Some(&holdout),
            &train,
            &audit_meta(),
            &AuditOptions::default(),
        )
        .unwrap();
        close(audit.exact_copy_rate, 1.0);
        assert_eq!(audit.risk, Risk::High);
        let distance = audit.holdout_distance.as_ref().unwrap();
        assert!(distance.closer_to_train_share > 0.95, "{distance:?}");
        close(distance.median_distance_to_train, 0.0);
        assert!(
            audit.findings[0].contains("exact copies"),
            "{:?}",
            audit.findings
        );
    }

    #[test]
    fn fresh_data_from_the_same_distribution_is_low_risk() {
        let train = population(600, 1);
        let holdout = population(600, 2);
        let fresh = population(600, 3);
        let audit = privacy_audit(
            &train,
            Some(&holdout),
            &fresh,
            &audit_meta(),
            &AuditOptions::default(),
        )
        .unwrap();
        assert_eq!(audit.risk, Risk::Low, "{:?}", audit.findings);
        let share = audit
            .holdout_distance
            .as_ref()
            .unwrap()
            .closer_to_train_share;
        assert!((share - 0.5).abs() < 0.05, "{share}");
    }

    #[test]
    fn jittered_training_rows_are_caught_by_distance_even_without_exact_copies() {
        let train = population(600, 1);
        let holdout = population(600, 2);
        // Each row is a training row nudged slightly: no exact copies, but memorized.
        let mut rng = SynthRng::new(9);
        let jitter = |data: &ColumnData, rng: &mut SynthRng| -> Vec<Option<f64>> {
            data.as_numbers()
                .unwrap()
                .into_iter()
                .map(|v| v.map(|x| x + 1e-4 * rng.normal()))
                .collect()
        };
        let a = jitter(&train.column("a").unwrap().data, &mut rng);
        let b = jitter(&train.column("b").unwrap().data, &mut rng);
        let k = train.column("k").unwrap().clone();
        let leaked = Table::new(vec![Column::num("a", a), Column::num("b", b), k]).unwrap();
        let audit = privacy_audit(
            &train,
            Some(&holdout),
            &leaked,
            &audit_meta(),
            &AuditOptions::default(),
        )
        .unwrap();
        assert!(audit.exact_copy_rate < 0.01);
        assert_eq!(audit.risk, Risk::High, "{:?}", audit.findings);
    }

    /// Rows of `train`, with numbers moved so slightly that no row is an exact copy. This
    /// is what a model that memorized its training data looks like.
    fn near_copies(train: &Table, rows: usize, seed: u64) -> Table {
        let mut rng = SynthRng::new(seed);
        let picks: Vec<usize> = (0..rows).map(|_| rng.below(train.nrows())).collect();
        let columns = train
            .take(&picks)
            .columns()
            .iter()
            .map(|column| match &column.data {
                ColumnData::Num(values) => Column::num(
                    &column.name,
                    values
                        .iter()
                        .map(|value| value.map(|number| number + 1e-6 * (1.0 + rng.uniform())))
                        .collect(),
                ),
                _ => column.clone(),
            })
            .collect();
        Table::new(columns).unwrap()
    }

    #[test]
    fn near_copies_are_caught_when_the_training_data_is_large() {
        // Far more training rows than the audit samples from generated rows, as with any
        // real table. No row is an exact copy, so only distances can catch this.
        let train = population(30_000, 1);
        let holdout = population(6000, 2);
        let copies = near_copies(&train, 3000, 3);
        let audit = privacy_audit(
            &train,
            Some(&holdout),
            &copies,
            &audit_meta(),
            &AuditOptions::default(),
        )
        .unwrap();
        close(audit.exact_copy_rate, 0.0);
        let share = audit
            .holdout_distance
            .as_ref()
            .unwrap()
            .closer_to_train_share;
        assert!(share > 0.9, "share {share}");
        assert_eq!(audit.risk, Risk::High, "{:?}", audit.findings);
    }

    #[test]
    fn partly_memorized_rows_are_flagged() {
        let train = population(30_000, 4);
        let holdout = population(6000, 5);
        let copies = near_copies(&train, 1500, 6);
        let mut mixed = population(1500, 7);
        mixed.append(&copies).unwrap();
        let audit = privacy_audit(
            &train,
            Some(&holdout),
            &mixed,
            &audit_meta(),
            &AuditOptions::default(),
        )
        .unwrap();
        // Half the rows are memorized, so about three quarters are closer to training.
        let share = audit
            .holdout_distance
            .as_ref()
            .unwrap()
            .closer_to_train_share;
        assert!((share - 0.75).abs() < 0.1, "share {share}");
        assert_ne!(audit.risk, Risk::Low, "{:?}", audit.findings);
    }

    #[test]
    fn honest_rows_stay_near_one_half_at_any_split() {
        // Correcting for unsampled rows amplifies noise, so this is the case that could
        // raise a false alarm: a small holdout against a large training table.
        for (train_rows, holdout_rows, seed) in [
            (40_000, 2000, 10),
            (30_000, 6000, 20),
            (5000, 5000, 30),
            (3000, 300, 40),
        ] {
            for offset in 0..4 {
                let seed = seed + offset;
                let train = population(train_rows, seed);
                let holdout = population(holdout_rows, seed + 100);
                let honest = population(2000, seed + 200);
                let audit = privacy_audit(
                    &train,
                    Some(&holdout),
                    &honest,
                    &audit_meta(),
                    &AuditOptions::default(),
                )
                .unwrap();
                let flagged = audit
                    .findings
                    .iter()
                    .any(|finding| finding.contains("closer to training"));
                assert!(
                    !flagged,
                    "{train_rows}/{holdout_rows}: {:?}",
                    audit.findings
                );
            }
        }
    }

    /// A table where one value of `k` dominates, and nothing links `k` to anything.
    fn lopsided(rows: usize, seed: u64) -> Table {
        let mut rng = SynthRng::new(seed);
        let a: Vec<Option<String>> = (0..rows)
            .map(|_| Some(format!("a{}", rng.below(4))))
            .collect();
        let k: Vec<Option<String>> = (0..rows)
            .map(|_| {
                let value = if rng.bernoulli(0.9) {
                    "usual".to_string()
                } else {
                    format!("rare{}", rng.below(30))
                };
                Some(value)
            })
            .collect();
        Table::new(vec![Column::string("a", a), Column::string("k", k)]).unwrap()
    }

    fn lopsided_meta() -> TableMeta {
        TableMeta {
            columns: [
                ("a".to_string(), ColumnMeta::categorical()),
                ("k".to_string(), ColumnMeta::categorical()),
            ]
            .into_iter()
            .collect(),
            ..TableMeta::default()
        }
    }

    #[test]
    fn a_column_that_is_easy_to_guess_from_its_own_shares_is_not_a_finding() {
        // Guessing the usual value is right 90% of the time for anyone, so these rows give
        // nothing away, with or without a holdout.
        let (train, holdout, fresh) = (lopsided(3000, 1), lopsided(1000, 2), lopsided(3000, 3));
        for unseen in [Some(&holdout), None] {
            let audit = privacy_audit(
                &train,
                unseen,
                &fresh,
                &lopsided_meta(),
                &AuditOptions::default(),
            )
            .unwrap();
            assert!(audit.attribute_disclosure.as_ref().unwrap().score < 0.5);
            assert!(
                !audit
                    .findings
                    .iter()
                    .any(|finding| finding.contains("guess")),
                "{:?}",
                audit.findings
            );
        }
    }

    #[test]
    fn a_real_link_is_not_blamed_on_the_model_when_a_holdout_shows_it_too() {
        // `k` is fully set by `a`, so real unseen rows give it away just as well.
        let linked = |rows: usize, seed: u64| {
            let mut rng = SynthRng::new(seed);
            let picks: Vec<usize> = (0..rows).map(|_| rng.below(6)).collect();
            Table::new(vec![
                Column::string(
                    "a",
                    picks.iter().map(|pick| Some(format!("a{pick}"))).collect(),
                ),
                Column::string(
                    "k",
                    picks.iter().map(|pick| Some(format!("k{pick}"))).collect(),
                ),
            ])
            .unwrap()
        };
        let (train, holdout, fresh) = (linked(2000, 1), linked(500, 2), linked(2000, 3));
        let audit = privacy_audit(
            &train,
            Some(&holdout),
            &fresh,
            &lopsided_meta(),
            &AuditOptions {
                attribute_columns: Some((vec!["a".to_string()], vec!["k".to_string()])),
                ..AuditOptions::default()
            },
        )
        .unwrap();
        assert!(
            !audit
                .findings
                .iter()
                .any(|finding| finding.contains("guess")),
            "{:?}",
            audit.findings
        );
    }

    #[test]
    fn guessing_helped_by_copied_rows_is_a_finding() {
        // Known details that nearly pin down one person, and sensitive values that nothing
        // predicts, so unseen rows can't help. Rows copied from training reveal them.
        let mut rng = SynthRng::new(9);
        let mut rows = |count: usize| {
            let ids: Vec<Option<String>> = (0..count)
                .map(|_| Some(format!("p{}", rng.below(20_000))))
                .collect();
            let secrets: Vec<Option<String>> = (0..count)
                .map(|_| Some(format!("s{}", rng.below(4))))
                .collect();
            Table::new(vec![Column::string("a", ids), Column::string("k", secrets)]).unwrap()
        };
        let (train, holdout) = (rows(800), rows(800));
        let audit = privacy_audit(
            &train,
            Some(&holdout),
            &train,
            &lopsided_meta(),
            &AuditOptions {
                attribute_columns: Some((vec!["a".to_string()], vec!["k".to_string()])),
                ..AuditOptions::default()
            },
        )
        .unwrap();
        assert!(
            audit
                .findings
                .iter()
                .any(|finding| finding.contains("guess")),
            "{:?}",
            audit.findings
        );
    }

    #[test]
    fn a_table_with_few_possible_rows_is_not_a_false_alarm() {
        // Two low-variety columns: nearly any row matches a real one by chance.
        let mut rng = SynthRng::new(4);
        let mut rows = |count: usize| -> Table {
            let a: Vec<Option<String>> = (0..count)
                .map(|_| Some(format!("a{}", rng.below(2))))
                .collect();
            let b: Vec<Option<String>> = (0..count)
                .map(|_| Some(format!("b{}", rng.below(2))))
                .collect();
            Table::new(vec![Column::string("a", a), Column::string("b", b)]).unwrap()
        };
        let meta = TableMeta {
            columns: [
                ("a".to_string(), ColumnMeta::categorical()),
                ("b".to_string(), ColumnMeta::categorical()),
            ]
            .into_iter()
            .collect(),
            ..TableMeta::default()
        };
        let train = rows(500);
        let fresh = rows(500);
        let audit = privacy_audit(&train, None, &fresh, &meta, &AuditOptions::default()).unwrap();
        close(audit.exact_copy_rate, 1.0);
        close(audit.training_repeat_rate, 1.0);
        assert_eq!(audit.risk, Risk::Low, "{:?}", audit.findings);
        assert!(
            !audit.findings.iter().any(|f| f.contains("exact copies")),
            "{:?}",
            audit.findings
        );
    }

    #[test]
    fn a_copy_is_still_caught_without_a_holdout_when_real_rows_are_unique() {
        let train = population(400, 1);
        let audit = privacy_audit(
            &train,
            None,
            &train,
            &audit_meta(),
            &AuditOptions::default(),
        )
        .unwrap();
        close(audit.training_repeat_rate, 0.0);
        assert_eq!(audit.risk, Risk::High, "{:?}", audit.findings);
    }

    #[test]
    fn repeat_rate_counts_every_row_that_has_a_twin() {
        let row = |text: &str| vec![Some(text.to_string())];
        close(repeat_rate(&[row("a"), row("a"), row("b"), row("c")]), 0.5);
        close(repeat_rate(&[row("a"), row("b")]), 0.0);
        close(repeat_rate(&[]), 0.0);
    }

    #[test]
    fn audit_without_a_holdout_says_what_it_could_not_test() {
        let train = population(200, 1);
        let fresh = population(200, 3);
        let audit = privacy_audit(
            &train,
            None,
            &fresh,
            &audit_meta(),
            &AuditOptions::default(),
        )
        .unwrap();
        assert!(audit.holdout_distance.is_none());
        assert!(audit.findings.iter().any(|f| f.contains("No holdout set")));
        assert!(
            audit
                .findings
                .last()
                .unwrap()
                .contains("not a privacy guarantee")
        );
    }

    #[test]
    fn audit_is_reproducible_across_thread_counts() {
        let train = population(300, 1);
        let holdout = population(300, 2);
        let fresh = population(300, 3);
        let options = AuditOptions {
            max_rows: 100,
            seed: 5,
            ..AuditOptions::default()
        };
        let run = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    privacy_audit(&train, Some(&holdout), &fresh, &audit_meta(), &options).unwrap()
                })
        };
        assert_eq!(run(1), run(4));
    }

    #[test]
    fn audit_needs_a_modeled_column() {
        let mut meta = TableMeta {
            columns: [("id".to_string(), ColumnMeta::id())].into_iter().collect(),
            ..TableMeta::default()
        };
        meta.primary_key = Some("id".into());
        let data = table(vec![("id", labels(&["1"]))]);
        assert!(privacy_audit(&data, None, &data, &meta, &AuditOptions::default()).is_err());
    }

    #[test]
    fn distance_is_gower_and_handles_missing_and_unseen_values() {
        let columns = vec![
            ("n".to_string(), Role::Continuous),
            ("k".to_string(), Role::Discrete),
        ];
        let train = Table::new(vec![
            Column::num("n", vec![Some(0.0), Some(10.0), None]),
            Column::string(
                "k",
                vec![Some("a".into()), Some("b".into()), Some("a".into())],
            ),
        ])
        .unwrap();
        let encoder = Encoder::fit(&train, &columns).unwrap();
        let encoded = encoder.encode(&train, &[0, 1, 2]).unwrap();
        close(encoded.distance(0, &encoded, 0), 0.0);
        // Numbers differ by the whole range, categories differ: (1 + 1) / 2.
        close(encoded.distance(0, &encoded, 1), 1.0);
        // One missing number counts as fully different, same category: (1 + 0) / 2.
        close(encoded.distance(0, &encoded, 2), 0.5);
        // Both missing are equal.
        close(encoded.distance(2, &encoded, 2), 0.0);

        let unseen = Table::new(vec![
            Column::num("n", vec![Some(0.0)]),
            Column::string("k", vec![Some("zzz".into())]),
        ])
        .unwrap();
        let other = encoder.encode(&unseen, &[0]).unwrap();
        close(other.distance(0, &encoded, 0), 0.5);
        // An unseen category never matches, not even itself.
        close(other.distance(0, &other, 0), 0.5);
    }

    #[test]
    fn nndr_treats_duplicate_neighbors_as_no_signal() {
        assert_eq!(
            nndr(&[(1.0, 2.0), (0.0, 0.0), (0.0, 1.0)]),
            vec![0.5, 1.0, 0.0]
        );
    }

    #[test]
    fn attribute_columns_pick_the_most_varied_discrete_column_as_the_secret() {
        let data = table(vec![
            ("n", nums(&[1.0, 2.0, 3.0])),
            ("few", labels(&["a", "a", "b"])),
            ("many", labels(&["x", "y", "z"])),
            ("flat", labels(&["q", "q", "q"])),
        ]);
        let columns = vec![
            ("n".to_string(), Role::Continuous),
            ("few".to_string(), Role::Discrete),
            ("many".to_string(), Role::Discrete),
            ("flat".to_string(), Role::Discrete),
        ];
        let (known, sensitive) = pick_attribute_columns(&data, &columns).unwrap();
        assert_eq!(sensitive, vec!["many"]);
        assert_eq!(known, vec!["n", "few", "flat"]);
    }
}
