//! Rows as the neural models see them (Xu et al. 2019, section 4.2). A continuous column
//! becomes a position within a mode, plus which mode. A category becomes one-hot.

use ndarray::Array2;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use synthroute_core::{Result, SynthError, SynthRng};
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
}
