//! Rows as the neural models see them (Xu et al. 2019, section 4.2). A continuous column
//! becomes a position within a mode, plus which mode. A category becomes one-hot.

use ndarray::Array2;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use synthroute_core::{Result, SynthError, SynthRng};
use synthroute_nn::{Tape, Var};
use synthroute_stats::MixtureOptions;

use crate::processor::{Encoded, EncodedColumn, EncodedKind};
use crate::transforms::ClusterNormalizer;

/// Neural models need one output per category, so a column with thousands of them makes
/// the network huge and the training slow, and it would learn little.
const MAX_WIDTH: usize = 20_000;

/// One column's place in a row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) enum Span {
    /// `start` holds the position, and the modes' one-hot follows it.
    Continuous {
        name: String,
        start: usize,
        normalizer: ClusterNormalizer,
    },
    Discrete {
        name: String,
        start: usize,
        categories: usize,
        kind: EncodedKind,
    },
}

/// How columns map to a row's positions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct RowLayout {
    spans: Vec<Span>,
    width: usize,
}

/// One column's generated values.
pub(crate) enum SpanValues {
    /// Each row's position and mode.
    Continuous(Vec<f64>, Vec<usize>),
    /// Each row's category.
    Discrete(Vec<usize>),
}

impl RowLayout {
    /// Learns each continuous column's modes.
    pub(crate) fn fit(encoded: &Encoded) -> Result<Self> {
        let options = MixtureOptions::default();
        let normalizers: Vec<Option<ClusterNormalizer>> = encoded
            .columns
            .par_iter()
            .map(|column| match column.kind {
                EncodedKind::Continuous => Some(ClusterNormalizer::fit(&column.values, &options)),
                EncodedKind::Discrete { .. } => None,
            })
            .collect();
        let mut spans = Vec::with_capacity(encoded.columns.len());
        let mut width = 0;
        for (column, normalizer) in encoded.columns.iter().zip(normalizers) {
            let start = width;
            match normalizer {
                Some(normalizer) => {
                    width += 1 + normalizer.components();
                    spans.push(Span::Continuous {
                        name: column.name.clone(),
                        start,
                        normalizer,
                    });
                }
                None => {
                    let categories = column.kind.categories().unwrap_or(0).max(1);
                    width += categories;
                    spans.push(Span::Discrete {
                        name: column.name.clone(),
                        start,
                        categories,
                        kind: column.kind.clone(),
                    });
                }
            }
        }
        if width > MAX_WIDTH {
            let widest = spans
                .iter()
                .filter_map(|span| match span {
                    Span::Discrete {
                        name, categories, ..
                    } => Some((name.as_str(), *categories)),
                    Span::Continuous { .. } => None,
                })
                .max_by_key(|(_, categories)| *categories);
            let detail = widest.map_or(String::new(), |(name, categories)| {
                format!(" Column '{name}' has {categories} categories.")
            });
            return Err(SynthError::Config(format!(
                "this table needs {width} network inputs, above the limit of {MAX_WIDTH}.{detail} Treat that column as an ID or text, or use the Gaussian copula."
            )));
        }
        Ok(Self { spans, width })
    }

    pub(crate) fn spans(&self) -> &[Span] {
        &self.spans
    }

    pub(crate) fn width(&self) -> usize {
        self.width
    }

    /// Turns encoded columns into rows. Each value's mode is drawn once, here.
    pub(crate) fn encode(&self, encoded: &Encoded, seed: u64) -> Result<Array2<f32>> {
        if encoded.columns.len() != self.spans.len() {
            return Err(SynthError::Data(format!(
                "expected {} columns but got {}",
                self.spans.len(),
                encoded.columns.len()
            )));
        }
        let rows = encoded.rows;
        let filled: Vec<SpanValues> = self
            .spans
            .par_iter()
            .zip(encoded.columns.par_iter())
            .enumerate()
            .map(|(index, (span, column))| {
                let mut rng = SynthRng::keyed_path(seed, "row-modes", &[index as u64]);
                let mut scratch = Vec::new();
                match span {
                    Span::Continuous { normalizer, .. } => {
                        let (alpha, modes) = column
                            .values
                            .iter()
                            .map(|value| normalizer.encode(*value, &mut rng, &mut scratch))
                            .unzip();
                        SpanValues::Continuous(alpha, modes)
                    }
                    Span::Discrete { .. } => SpanValues::Discrete(
                        column.values.iter().map(|v| v.round() as usize).collect(),
                    ),
                }
            })
            .collect();
        let mut matrix = Array2::<f32>::zeros((rows, self.width));
        for (span, values) in self.spans.iter().zip(&filled) {
            match (span, values) {
                (Span::Continuous { start, .. }, SpanValues::Continuous(alpha, modes)) => {
                    for row in 0..rows {
                        matrix[[row, *start]] = alpha[row] as f32;
                        matrix[[row, start + 1 + modes[row]]] = 1.0;
                    }
                }
                (
                    Span::Discrete {
                        start, categories, ..
                    },
                    SpanValues::Discrete(chosen),
                ) => {
                    for (row, category) in chosen.iter().enumerate() {
                        matrix[[row, start + (*category).min(categories - 1)]] = 1.0;
                    }
                }
                _ => unreachable!("values are built from these same spans"),
            }
        }
        Ok(matrix)
    }

    /// Turns generated values back into encoded columns.
    pub(crate) fn decode(&self, values: Vec<SpanValues>, rows: usize) -> Encoded {
        let columns = self
            .spans
            .iter()
            .zip(values)
            .map(|(span, values)| match (span, values) {
                (
                    Span::Continuous {
                        name, normalizer, ..
                    },
                    SpanValues::Continuous(alpha, modes),
                ) => EncodedColumn {
                    name: name.clone(),
                    kind: EncodedKind::Continuous,
                    values: alpha
                        .iter()
                        .zip(&modes)
                        .map(|(alpha, mode)| normalizer.decode(*alpha, *mode))
                        .collect(),
                },
                (Span::Discrete { name, kind, .. }, SpanValues::Discrete(chosen)) => {
                    EncodedColumn {
                        name: name.clone(),
                        kind: kind.clone(),
                        values: chosen.iter().map(|category| *category as f64).collect(),
                    }
                }
                _ => unreachable!("values are built from these same spans"),
            })
            .collect();
        Encoded { columns, rows }
    }
}

/// Generated rows used to calibrate category shares, and the steps to do it.
pub(crate) const CALIBRATION_ROWS: usize = 20_000;
const CALIBRATION_STEPS: usize = 100;
/// Close enough to every target share to stop.
const CALIBRATION_TOLERANCE: f64 = 0.001;
/// The step at which calibration's step size has halved.
const CALIBRATION_HALVING: f64 = 10.0;

/// Finds, for each column, what to add to each category's log probability before choosing
/// the most likely, so that generated shares match the data's. Choosing the most likely
/// keeps a row's columns consistent with each other, but on its own it favors common
/// categories. This is prior correction (Saerens et al. 2002): moving a category's decision
/// threshold changes how often it's chosen, without retraining (decision D-039).
///
/// `output` holds a model's raw outputs for [`CALIBRATION_ROWS`] generated rows.
pub(crate) fn calibrate_offsets(
    layout: &RowLayout,
    data: &Array2<f32>,
    tape: &mut Tape<f32>,
    output: Var,
) -> Vec<Vec<f32>> {
    // Shares in the data, kept above zero so the update stays finite.
    let floor = 0.5 / data.nrows().max(1) as f64;
    layout
        .spans()
        .iter()
        .map(|span| {
            let (start, count) = match span {
                Span::Continuous {
                    start, normalizer, ..
                } => (start + 1, normalizer.components()),
                Span::Discrete {
                    start, categories, ..
                } => (*start, *categories),
            };
            let target: Vec<f64> = (0..count)
                .map(|category| {
                    let total: f64 = data
                        .column(start + category)
                        .iter()
                        .map(|value| f64::from(*value))
                        .sum();
                    (total / data.nrows().max(1) as f64).max(floor)
                })
                .collect();
            let logits = tape.narrow(output, start, count);
            let logs = tape.log_softmax(logits);
            solve_offsets(tape.value(logs), &target)
        })
        .collect()
}

/// The category with the highest adjusted log probability.
pub(crate) fn most_likely(logs: impl Iterator<Item = f32>, offsets: &[f32]) -> usize {
    let mut best = (0, f32::NEG_INFINITY);
    for (index, (log, offset)) in logs.zip(offsets).enumerate() {
        let adjusted = log + offset;
        if adjusted > best.1 {
            best = (index, adjusted);
        }
    }
    best.0
}

/// Finds offsets so that the most likely categories have the target shares. Moves each
/// offset by the log of how far its share is from its target. Steps are bounded and
/// shrink over time, since categories compete for the same rows and larger steps swing
/// between them. It returns the best offsets seen, measured by the largest share error.
fn solve_offsets(logs: &Array2<f32>, target: &[f64]) -> Vec<f32> {
    let rows = logs.nrows().max(1) as f64;
    let mut offsets = vec![0.0f32; target.len()];
    let mut best = (offsets.clone(), f64::INFINITY);
    let mut counts = vec![0usize; target.len()];
    for step in 0..CALIBRATION_STEPS {
        counts.iter_mut().for_each(|count| *count = 0);
        for row in logs.rows() {
            counts[most_likely(row.iter().copied(), &offsets)] += 1;
        }
        let error = counts
            .iter()
            .zip(target)
            .map(|(count, wanted)| (*count as f64 / rows - wanted).abs())
            .fold(0.0, f64::max);
        if error < best.1 {
            best = (offsets.clone(), error);
        }
        if error < CALIBRATION_TOLERANCE {
            break;
        }
        let rate = 1.0 / (1.0 + step as f64 / CALIBRATION_HALVING);
        for ((offset, count), wanted) in offsets.iter_mut().zip(&counts).zip(target) {
            let share = (*count as f64 / rows).max(0.25 / rows);
            *offset += (rate * (wanted / share).ln().clamp(-1.0, 1.0)) as f32;
        }
    }
    best.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_encoded(rows: usize) -> Encoded {
        let mut rng = SynthRng::new(1);
        let values: Vec<f64> = (0..rows)
            .map(|_| {
                if rng.bernoulli(0.5) {
                    rng.normal()
                } else {
                    20.0 + rng.normal()
                }
            })
            .collect();
        let categories: Vec<f64> = (0..rows).map(|row| (row % 3) as f64).collect();
        Encoded {
            columns: vec![
                EncodedColumn {
                    name: "number".to_string(),
                    kind: EncodedKind::Continuous,
                    values,
                },
                EncodedColumn {
                    name: "category".to_string(),
                    kind: EncodedKind::Discrete {
                        shares: vec![1.0 / 3.0; 3],
                        ordered: false,
                    },
                    values: categories,
                },
            ],
            rows,
        }
    }

    #[test]
    fn each_row_has_one_mode_and_one_category_set() {
        let encoded = sample_encoded(1000);
        let layout = RowLayout::fit(&encoded).unwrap();
        let matrix = layout.encode(&encoded, 3).unwrap();
        assert_eq!(matrix.ncols(), layout.width());
        let Span::Continuous {
            normalizer, start, ..
        } = &layout.spans()[0]
        else {
            panic!("the first column is continuous");
        };
        assert_eq!(normalizer.components(), 2, "two planted modes");
        for row in matrix.rows() {
            assert!(row[*start].abs() <= 1.0);
            let modes: f32 = (0..normalizer.components())
                .map(|mode| row[start + 1 + mode])
                .sum();
            assert_eq!(modes, 1.0);
            let categories: f32 = (0..3)
                .map(|category| row[layout.width() - 3 + category])
                .sum();
            assert_eq!(categories, 1.0);
        }
    }

    #[test]
    fn encoding_and_decoding_returns_the_original_values() {
        let encoded = sample_encoded(500);
        let layout = RowLayout::fit(&encoded).unwrap();
        let matrix = layout.encode(&encoded, 3).unwrap();
        let mut alpha = Vec::new();
        let mut modes = Vec::new();
        let mut chosen = Vec::new();
        for row in matrix.rows() {
            alpha.push(f64::from(row[0]));
            modes.push((0..2).find(|mode| row[1 + mode] == 1.0).unwrap());
            chosen.push((0..3).find(|c| row[3 + c] == 1.0).unwrap());
        }
        let decoded = layout.decode(
            vec![
                SpanValues::Continuous(alpha, modes),
                SpanValues::Discrete(chosen),
            ],
            500,
        );
        for (real, back) in encoded.columns[0]
            .values
            .iter()
            .zip(&decoded.columns[0].values)
        {
            assert!((real - back).abs() < 1e-3, "{real} became {back}");
        }
        assert_eq!(encoded.columns[1].values, decoded.columns[1].values);
    }

    #[test]
    fn modes_are_seeded() {
        let encoded = sample_encoded(300);
        let layout = RowLayout::fit(&encoded).unwrap();
        assert_eq!(
            layout.encode(&encoded, 3).unwrap(),
            layout.encode(&encoded, 3).unwrap()
        );
    }

    #[test]
    fn a_huge_category_gets_a_clear_error() {
        let rows = MAX_WIDTH + 1;
        let encoded = Encoded {
            columns: vec![EncodedColumn {
                name: "note".to_string(),
                kind: EncodedKind::Discrete {
                    shares: vec![1.0 / rows as f64; rows],
                    ordered: false,
                },
                values: (0..rows).map(|row| row as f64).collect(),
            }],
            rows,
        };
        let message = RowLayout::fit(&encoded).unwrap_err().to_string();
        assert!(
            message.contains("'note'") && message.contains("Gaussian copula"),
            "{message}"
        );
    }

    /// Log probabilities for rows spread along a line, so categories overlap as they do
    /// in a real decoder's output.
    fn overlapping_logs(rows: usize, categories: usize, seed: u64) -> Array2<f32> {
        let mut rng = SynthRng::new(seed);
        let mut logs = Array2::<f32>::zeros((rows, categories));
        for mut row in logs.rows_mut() {
            let place = rng.uniform() * categories as f64;
            let scores: Vec<f64> = (0..categories)
                .map(|category| -(place - category as f64 - 0.5).powi(2))
                .collect();
            let total: f64 = scores.iter().map(|score| score.exp()).sum();
            for (slot, score) in row.iter_mut().zip(&scores) {
                *slot = (score - total.ln()) as f32;
            }
        }
        logs
    }

    fn shares_of(logs: &Array2<f32>, offsets: &[f32]) -> Vec<f64> {
        let mut counts = vec![0.0; offsets.len()];
        for row in logs.rows() {
            counts[most_likely(row.iter().copied(), offsets)] += 1.0;
        }
        counts
            .iter()
            .map(|count| count / logs.nrows() as f64)
            .collect()
    }

    #[test]
    fn calibration_reaches_target_shares_including_rare_ones() {
        let logs = overlapping_logs(20_000, 4, 3);
        let target = [0.02, 0.48, 0.3, 0.2];
        let offsets = solve_offsets(&logs, &target);
        for (share, wanted) in shares_of(&logs, &offsets).iter().zip(&target) {
            assert!((share - wanted).abs() < 0.005, "{share} against {wanted}");
        }
    }

    #[test]
    fn calibration_keeps_every_level_of_a_many_level_category() {
        // The earlier solver took large steps and knocked levels out for good.
        let logs = overlapping_logs(20_000, 12, 4);
        let target = vec![1.0 / 12.0; 12];
        let offsets = solve_offsets(&logs, &target);
        for share in shares_of(&logs, &offsets) {
            assert!((share - 1.0 / 12.0).abs() < 0.01, "{share}");
        }
    }

    #[test]
    fn calibration_changes_nothing_when_shares_already_match() {
        let logs = overlapping_logs(20_000, 3, 5);
        let current = shares_of(&logs, &[0.0; 3]);
        let offsets = solve_offsets(&logs, &current);
        assert_eq!(offsets, vec![0.0; 3]);
    }

    #[test]
    fn the_most_likely_category_follows_its_offset() {
        let logs = [0.6f32.ln(), 0.4f32.ln()];
        assert_eq!(most_likely(logs.iter().copied(), &[0.0, 0.0]), 0);
        assert_eq!(most_likely(logs.iter().copied(), &[0.0, 1.0]), 1);
    }
}
