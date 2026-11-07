//! Report hints: name the weakest results and suggest what to try next.

use serde::{Deserialize, Serialize};

use crate::diagnostic::DiagnosticReport;
use crate::quality::QualityReport;

/// How urgent a hint is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum HintLevel {
    /// The output is invalid in some way.
    Problem,
    /// The output is valid but misses a pattern.
    Improve,
    /// Nothing is wrong.
    Good,
}

/// One suggestion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Hint {
    pub level: HintLevel,
    pub message: String,
}

/// Scores below this are called out individually.
const WEAK_SCORE: f64 = 0.8;
const HINTS_PER_SECTION: usize = 3;

fn location(table: &str, column: &str) -> String {
    if table.is_empty() {
        format!("'{column}'")
    } else {
        format!("'{table}.{column}'")
    }
}

/// What made the rows being scored, so advice can suit it. This says nothing about how a
/// model works, so scoring still shares no code with what it scores.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelFamily {
    /// A model with a distribution per column, and no training epochs.
    Statistical,
    /// A model that trains over epochs.
    Neural,
    /// Rows from somewhere else, such as a file given on the command line.
    Unknown,
}

impl ModelFamily {
    fn number_advice(self) -> &'static str {
        match self {
            ModelFamily::Neural => "try more epochs, or a different model",
            _ => {
                "try a different distribution for this column, such as gaussian_kde, or a neural model if its values have several peaks"
            }
        }
    }

    fn category_advice(self) -> &'static str {
        match self {
            ModelFamily::Neural => "rare categories may need more training rows, or more epochs",
            _ => {
                "rare categories may need more training rows, or a neural model that conditions on categories"
            }
        }
    }

    fn link_advice(self) -> &'static str {
        match self {
            ModelFamily::Neural => {
                "try more epochs, or add a rule if the link is a hard requirement"
            }
            _ => "try a neural model, or add a rule if the link is a hard requirement",
        }
    }
}

/// Hints from a quality report, weakest first, when what made the rows isn't known.
pub fn quality_hints(report: &QualityReport) -> Vec<Hint> {
    quality_hints_for(report, ModelFamily::Unknown)
}

/// Hints from a quality report, weakest first, with advice that suits the model.
pub fn quality_hints_for(report: &QualityReport, family: ModelFamily) -> Vec<Hint> {
    let mut hints = Vec::new();
    let mut shapes: Vec<_> = report
        .column_shapes
        .iter()
        .filter(|s| s.score < WEAK_SCORE)
        .collect();
    shapes.sort_by(|a, b| a.score.total_cmp(&b.score));
    for shape in shapes.iter().take(HINTS_PER_SECTION) {
        let action = if shape.metric == "KSComplement" {
            family.number_advice()
        } else {
            family.category_advice()
        };
        hints.push(Hint {
            level: HintLevel::Improve,
            message: format!(
                "{} doesn't match the real distribution well (score {:.2}): {action}.",
                location(&shape.table, &shape.column),
                shape.score
            ),
        });
    }
    let mut pairs: Vec<_> = report
        .pair_trends
        .iter()
        .filter(|p| p.score < WEAK_SCORE)
        .collect();
    pairs.sort_by(|a, b| a.score.total_cmp(&b.score));
    for pair in pairs.iter().take(HINTS_PER_SECTION) {
        hints.push(Hint {
            level: HintLevel::Improve,
            message: format!(
                "The link between {} and {} is weaker than in the real data (score {:.2}): {}.",
                location(&pair.table, &pair.column_a),
                location(&pair.table, &pair.column_b),
                pair.score,
                family.link_advice()
            ),
        });
    }
    let mut relationships: Vec<_> = report
        .cardinality
        .iter()
        .filter(|c| c.score < WEAK_SCORE)
        .collect();
    relationships.sort_by(|a, b| a.score.total_cmp(&b.score));
    for relationship in relationships.iter().take(HINTS_PER_SECTION) {
        hints.push(Hint {
            level: HintLevel::Improve,
            message: format!(
                "The number of '{}' rows per '{}' row differs from the real data (score {:.2}): check that parents have enough children to learn from.",
                relationship.child, relationship.parent, relationship.score
            ),
        });
    }
    if hints.is_empty() {
        hints.push(Hint {
            level: HintLevel::Good,
            message: "No column or pair stands out as weak.".to_string(),
        });
    }
    hints
}

/// Hints from a diagnostic report, worst first.
pub fn diagnostic_hints(report: &DiagnosticReport) -> Vec<Hint> {
    let mut hints = Vec::new();
    for structure in &report.structure {
        if structure.score < 1.0 {
            hints.push(Hint {
                level: HintLevel::Problem,
                message: format!(
                    "Columns don't match the real table{}. Missing: {:?}. Extra: {:?}.",
                    if structure.table.is_empty() {
                        String::new()
                    } else {
                        format!(" '{}'", structure.table)
                    },
                    structure.missing_from_synthetic,
                    structure.extra_in_synthetic
                ),
            });
        }
    }
    let mut validity: Vec<_> = report
        .data_validity
        .iter()
        .filter(|s| s.score < 1.0)
        .collect();
    validity.sort_by(|a, b| a.score.total_cmp(&b.score));
    for score in validity.iter().take(HINTS_PER_SECTION) {
        let action = match score.metric.as_str() {
            "BoundaryAdherence" => "turn on min/max enforcement to keep values in range",
            "CategoryAdherence" => "check that the column's type and allowed values are right",
            _ => "keys should be unique: check the ID format has room for this many rows",
        };
        hints.push(Hint {
            level: HintLevel::Problem,
            message: format!(
                "{} has invalid values (score {:.2}): {action}.",
                location(&score.table, &score.column),
                score.score
            ),
        });
    }
    for relationship in report
        .relationship_validity
        .iter()
        .filter(|r| r.score < 1.0)
    {
        hints.push(Hint {
            level: HintLevel::Problem,
            message: format!(
                "The link from '{}' to '{}' fails {} (score {:.2}).",
                relationship.child, relationship.parent, relationship.metric, relationship.score
            ),
        });
    }
    if hints.is_empty() {
        hints.push(Hint {
            level: HintLevel::Good,
            message: "All validity checks passed.".to_string(),
        });
    }
    hints
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quality::{ColumnScore, PairScore, RelationshipScore};

    fn quality_report(shapes: &[(&str, f64)], pairs: &[f64]) -> QualityReport {
        QualityReport {
            overall: 0.0,
            properties: Vec::new(),
            column_shapes: shapes
                .iter()
                .map(|(name, score)| ColumnScore {
                    table: String::new(),
                    column: (*name).to_string(),
                    metric: "KSComplement".to_string(),
                    score: *score,
                })
                .collect(),
            pair_trends: pairs
                .iter()
                .map(|score| PairScore {
                    table: String::new(),
                    column_a: "x".to_string(),
                    column_b: "y".to_string(),
                    metric: "CorrelationSimilarity".to_string(),
                    score: *score,
                    real_strength: 0.9,
                })
                .collect(),
            cardinality: Vec::new(),
            intertable_trends: Vec::new(),
        }
    }

    #[test]
    fn strong_reports_say_so() {
        let hints = quality_hints(&quality_report(&[("a", 0.95)], &[0.9]));
        assert_eq!(hints.len(), 1);
        assert_eq!(hints[0].level, HintLevel::Good);
    }

    #[test]
    fn weakest_columns_come_first_and_are_named() {
        let hints = quality_hints(&quality_report(
            &[("ok", 0.9), ("bad", 0.2), ("worse", 0.1)],
            &[],
        ));
        assert_eq!(hints.len(), 2);
        assert!(hints[0].message.contains("'worse'"));
        assert!(hints[1].message.contains("'bad'"));
    }

    #[test]
    fn hints_are_limited_per_section() {
        let shapes: Vec<(&str, f64)> =
            vec![("a", 0.1), ("b", 0.2), ("c", 0.3), ("d", 0.4), ("e", 0.5)];
        assert_eq!(
            quality_hints(&quality_report(&shapes, &[])).len(),
            HINTS_PER_SECTION
        );
    }

    #[test]
    fn weak_pairs_and_cardinality_are_reported() {
        let mut report = quality_report(&[], &[0.3]);
        report.cardinality.push(RelationshipScore {
            parent: "users".to_string(),
            child: "orders".to_string(),
            foreign_key: "user_id".to_string(),
            metric: "CardinalityShapeSimilarity".to_string(),
            score: 0.5,
        });
        let hints = quality_hints(&report);
        assert!(hints.iter().any(|h| h.message.contains("link between")));
        assert!(
            hints
                .iter()
                .any(|h| h.message.contains("'orders' rows per 'users' row"))
        );
    }

    #[test]
    fn multi_table_columns_show_their_table() {
        let mut report = quality_report(&[("v", 0.1)], &[]);
        report.column_shapes[0].table = "t".to_string();
        assert!(quality_hints(&report)[0].message.contains("'t.v'"));
    }

    #[test]
    fn advice_suits_the_model_that_made_the_rows() {
        use crate::quality::{ColumnScore, PairScore};
        let report = QualityReport {
            overall: 0.5,
            properties: Vec::new(),
            column_shapes: vec![
                ColumnScore {
                    table: String::new(),
                    column: "x".to_string(),
                    metric: "KSComplement".to_string(),
                    score: 0.5,
                },
                ColumnScore {
                    table: String::new(),
                    column: "c".to_string(),
                    metric: "TVComplement".to_string(),
                    score: 0.5,
                },
            ],
            pair_trends: vec![PairScore {
                table: String::new(),
                column_a: "x".to_string(),
                column_b: "c".to_string(),
                metric: "ContingencySimilarity".to_string(),
                score: 0.5,
                real_strength: 0.9,
            }],
            cardinality: Vec::new(),
            intertable_trends: Vec::new(),
        };
        let text = |family| {
            quality_hints_for(&report, family)
                .iter()
                .map(|hint| hint.message.clone())
                .collect::<Vec<_>>()
                .join(" ")
        };
        let neural = text(ModelFamily::Neural);
        assert!(neural.contains("more epochs"), "{neural}");
        assert!(!neural.contains("neural model"), "{neural}");
        assert!(!neural.contains("gaussian_kde"), "{neural}");
        let statistical = text(ModelFamily::Statistical);
        assert!(statistical.contains("neural model"), "{statistical}");
        assert!(!statistical.contains("epochs"), "{statistical}");
        assert_eq!(text(ModelFamily::Unknown), statistical);
    }
}
