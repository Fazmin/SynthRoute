//! The diagnostic report: basic validity checks that should score at or near 100%.
//! Specified in `docs/clean-room/SPEC.md`, section 12.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use synthroute_core::{Dataset, Metadata, Result, Table, TableMeta};

use crate::metrics::{
    boundary_adherence, cardinality_boundary_adherence, category_adherence, key_uniqueness,
    referential_integrity,
};
use crate::quality::{ColumnScore, PropertyScore, RelationshipScore, Role, foreign_keys, role};

/// Column name match for one table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StructureScore {
    pub table: String,
    /// Share of column names found in both tables: shared names over all names.
    pub score: f64,
    pub missing_from_synthetic: Vec<String>,
    pub extra_in_synthetic: Vec<String>,
}

/// The full diagnostic report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiagnosticReport {
    /// Average of the property scores.
    pub overall: f64,
    pub properties: Vec<PropertyScore>,
    pub data_validity: Vec<ColumnScore>,
    pub structure: Vec<StructureScore>,
    pub relationship_validity: Vec<RelationshipScore>,
}

/// Compares column names. The real table's names come first in reports.
fn structure_score(name: &str, real: &Table, synthetic: &Table) -> StructureScore {
    let real_names: BTreeSet<&str> = real.column_names().into_iter().collect();
    let synthetic_names: BTreeSet<&str> = synthetic.column_names().into_iter().collect();
    let shared = real_names.intersection(&synthetic_names).count();
    let total = real_names.union(&synthetic_names).count();
    StructureScore {
        table: name.to_string(),
        score: if total == 0 {
            1.0
        } else {
            shared as f64 / total as f64
        },
        missing_from_synthetic: real_names
            .difference(&synthetic_names)
            .map(|s| (*s).to_string())
            .collect(),
        extra_in_synthetic: synthetic_names
            .difference(&real_names)
            .map(|s| (*s).to_string())
            .collect(),
    }
}

/// Validity scores for one table's columns and keys.
fn validity_scores(
    name: &str,
    real: &Table,
    synthetic: &Table,
    meta: &TableMeta,
    foreign: &[&str],
) -> Result<Vec<ColumnScore>> {
    let mut scores = Vec::new();
    let mut push = |column: &str, metric: &str, score: Option<f64>| {
        if let Some(score) = score {
            scores.push(ColumnScore {
                table: name.to_string(),
                column: column.to_string(),
                metric: metric.to_string(),
                score,
            });
        }
    };
    for column in meta.columns.keys() {
        if foreign.contains(&column.as_str()) {
            continue;
        }
        let real_data = &real.column(column)?.data;
        let synthetic_data = &synthetic.column(column)?.data;
        match role(meta, column) {
            Role::Continuous => push(
                column,
                "BoundaryAdherence",
                boundary_adherence(real_data, synthetic_data),
            ),
            Role::Discrete => push(
                column,
                "CategoryAdherence",
                category_adherence(real_data, synthetic_data),
            ),
            Role::Excluded => {}
        }
    }
    for key in meta.primary_key.iter().chain(&meta.alternate_keys) {
        push(
            key,
            "KeyUniqueness",
            key_uniqueness(&synthetic.column(key)?.data),
        );
    }
    Ok(scores)
}

fn average(values: impl Iterator<Item = f64>) -> Option<f64> {
    let (sum, count) = values.fold((0.0, 0usize), |(sum, count), value| {
        (sum + value, count + 1)
    });
    (count > 0).then(|| sum / count as f64)
}

fn build_report(
    data_validity: Vec<ColumnScore>,
    structure: Vec<StructureScore>,
    relationship_validity: Vec<RelationshipScore>,
    multi_table: bool,
) -> DiagnosticReport {
    let mut properties = vec![
        PropertyScore {
            name: "Data Validity".to_string(),
            score: average(data_validity.iter().map(|s| s.score)),
        },
        PropertyScore {
            name: "Data Structure".to_string(),
            score: average(structure.iter().map(|s| s.score)),
        },
    ];
    if multi_table {
        properties.push(PropertyScore {
            name: "Relationship Validity".to_string(),
            score: average(relationship_validity.iter().map(|s| s.score)),
        });
    }
    DiagnosticReport {
        overall: average(properties.iter().filter_map(|p| p.score)).unwrap_or(0.0),
        properties,
        data_validity,
        structure,
        relationship_validity,
    }
}

/// Checks one table on its own.
pub fn diagnostic_single(
    real: &Table,
    synthetic: &Table,
    meta: &TableMeta,
) -> Result<DiagnosticReport> {
    // Structure is compared before conforming, which would reject a mismatch outright.
    let structure = vec![structure_score("", real, synthetic)];
    let shared_meta = meta_for_shared_columns(meta, synthetic);
    let real = real.conform(meta)?.select(&shared_names(&shared_meta))?;
    let synthetic = synthetic
        .select(&shared_names(&shared_meta))?
        .conform(&shared_meta)?;
    let validity = validity_scores("", &real, &synthetic, &shared_meta, &[])?;
    Ok(build_report(validity, structure, Vec::new(), false))
}

fn shared_names(meta: &TableMeta) -> Vec<&str> {
    meta.columns.keys().map(String::as_str).collect()
}

/// Metadata limited to the columns the synthetic table actually has, so a missing
/// column lowers the structure score instead of stopping the whole report.
fn meta_for_shared_columns(meta: &TableMeta, synthetic: &Table) -> TableMeta {
    let mut shared = meta.clone();
    shared
        .columns
        .retain(|name, _| synthetic.get(name).is_some());
    shared.primary_key = meta
        .primary_key
        .clone()
        .filter(|key| synthetic.get(key).is_some());
    shared.sequence_key = meta
        .sequence_key
        .clone()
        .filter(|key| synthetic.get(key).is_some());
    shared
        .alternate_keys
        .retain(|key| synthetic.get(key).is_some());
    shared
}

/// Checks a whole dataset, including keys and links between tables.
pub fn diagnostic(
    real: &Dataset,
    synthetic: &Dataset,
    metadata: &Metadata,
) -> Result<DiagnosticReport> {
    let mut validity = Vec::new();
    let mut structure = Vec::new();
    let mut conformed_real = Dataset::new();
    let mut conformed_synthetic = Dataset::new();
    for (name, meta) in &metadata.tables {
        let real_table = real
            .get(name)
            .ok_or_else(|| synthroute_core::SynthError::UnknownTable(name.clone()))?;
        let synthetic_table = synthetic
            .get(name)
            .ok_or_else(|| synthroute_core::SynthError::UnknownTable(name.clone()))?;
        structure.push(structure_score(name, real_table, synthetic_table));
        let shared_meta = meta_for_shared_columns(meta, synthetic_table);
        let real_shared = real_table
            .conform(meta)?
            .select(&shared_names(&shared_meta))?;
        let synthetic_shared = synthetic_table
            .select(&shared_names(&shared_meta))?
            .conform(&shared_meta)?;
        validity.extend(validity_scores(
            name,
            &real_shared,
            &synthetic_shared,
            &shared_meta,
            &foreign_keys(metadata, name),
        )?);
        conformed_real.insert(name.clone(), real_shared);
        conformed_synthetic.insert(name.clone(), synthetic_shared);
    }
    let mut relationships = Vec::new();
    for relationship in &metadata.relationships {
        let parent = &relationship.parent_table_name;
        let child = &relationship.child_table_name;
        let parent_key = &relationship.parent_primary_key;
        let foreign_key = &relationship.child_foreign_key;
        let (Some(synthetic_parent_key), Some(synthetic_foreign_key)) = (
            conformed_synthetic[parent].get(parent_key),
            conformed_synthetic[child].get(foreign_key),
        ) else {
            continue;
        };
        let (Some(real_parent_key), Some(real_foreign_key)) = (
            conformed_real[parent].get(parent_key),
            conformed_real[child].get(foreign_key),
        ) else {
            continue;
        };
        let mut push = |metric: &str, score: Option<f64>| {
            if let Some(score) = score {
                relationships.push(RelationshipScore {
                    parent: parent.clone(),
                    child: child.clone(),
                    foreign_key: foreign_key.clone(),
                    metric: metric.to_string(),
                    score,
                });
            }
        };
        push(
            "ReferentialIntegrity",
            referential_integrity(&synthetic_parent_key.data, &synthetic_foreign_key.data),
        );
        push(
            "CardinalityBoundaryAdherence",
            cardinality_boundary_adherence(
                (&real_parent_key.data, &real_foreign_key.data),
                (&synthetic_parent_key.data, &synthetic_foreign_key.data),
            ),
        );
    }
    let multi_table = !metadata.relationships.is_empty();
    Ok(build_report(
        validity,
        structure,
        relationships,
        multi_table,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use synthroute_core::{Column, ColumnData, ColumnMeta, Relationship};

    fn nums(values: &[f64]) -> ColumnData {
        ColumnData::Num(values.iter().copied().map(Some).collect())
    }

    fn labels(values: &[&str]) -> ColumnData {
        ColumnData::Str(values.iter().map(|v| Some((*v).to_string())).collect())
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

    fn meta(columns: Vec<(&str, ColumnMeta)>) -> TableMeta {
        TableMeta {
            columns: columns
                .into_iter()
                .map(|(n, m)| (n.to_string(), m))
                .collect(),
            ..TableMeta::default()
        }
    }

    fn close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-9, "{actual} != {expected}");
    }

    #[test]
    fn valid_data_scores_one() {
        let real = table(vec![("n", nums(&[0.0, 10.0])), ("k", labels(&["a", "b"]))]);
        let synthetic = table(vec![("n", nums(&[5.0, 5.0])), ("k", labels(&["b", "b"]))]);
        let meta = meta(vec![
            ("n", ColumnMeta::numerical()),
            ("k", ColumnMeta::categorical()),
        ]);
        close(
            diagnostic_single(&real, &synthetic, &meta).unwrap().overall,
            1.0,
        );
    }

    #[test]
    fn out_of_range_and_invented_categories_lower_validity() {
        let real = table(vec![("n", nums(&[0.0, 10.0])), ("k", labels(&["a", "b"]))]);
        let synthetic = table(vec![
            ("n", nums(&[5.0, 50.0])),
            ("k", labels(&["a", "zzz"])),
        ]);
        let meta = meta(vec![
            ("n", ColumnMeta::numerical()),
            ("k", ColumnMeta::categorical()),
        ]);
        let report = diagnostic_single(&real, &synthetic, &meta).unwrap();
        // Each column: 1 of 2 valid. Validity .5, structure 1, overall .75.
        close(report.properties[0].score.unwrap(), 0.5);
        close(report.overall, 0.75);
    }

    #[test]
    fn repeated_keys_lower_validity() {
        let mut table_meta = meta(vec![("id", ColumnMeta::id())]);
        table_meta.primary_key = Some("id".into());
        let real = table(vec![("id", labels(&["a", "b"]))]);
        let synthetic = table(vec![("id", labels(&["x", "x"]))]);
        let report = diagnostic_single(&real, &synthetic, &table_meta).unwrap();
        assert_eq!(report.data_validity[0].metric, "KeyUniqueness");
        close(report.data_validity[0].score, 0.5);
    }

    #[test]
    fn column_mismatches_lower_structure_instead_of_failing() {
        let real = table(vec![("a", nums(&[1.0])), ("b", nums(&[1.0]))]);
        let synthetic = table(vec![("a", nums(&[1.0])), ("c", nums(&[1.0]))]);
        let table_meta = meta(vec![
            ("a", ColumnMeta::numerical()),
            ("b", ColumnMeta::numerical()),
        ]);
        // conform rejects the extra column, so select the shared ones first.
        let report = diagnostic_single(&real, &synthetic, &table_meta).unwrap();
        // Shared {a} of all {a, b, c}.
        close(report.structure[0].score, 1.0 / 3.0);
        assert_eq!(report.structure[0].missing_from_synthetic, vec!["b"]);
        assert_eq!(report.structure[0].extra_in_synthetic, vec!["c"]);
        close(report.properties[0].score.unwrap(), 1.0);
    }

    fn two_tables() -> (Metadata, Dataset) {
        let mut metadata = Metadata::new();
        let mut parent = meta(vec![("pid", ColumnMeta::id())]);
        parent.primary_key = Some("pid".into());
        let child = meta(vec![
            ("pid", ColumnMeta::id()),
            ("v", ColumnMeta::numerical()),
        ]);
        metadata.tables.insert("parent".into(), parent);
        metadata.tables.insert("child".into(), child);
        metadata.relationships.push(Relationship {
            parent_table_name: "parent".into(),
            parent_primary_key: "pid".into(),
            child_table_name: "child".into(),
            child_foreign_key: "pid".into(),
        });
        let mut data = Dataset::new();
        data.insert("parent".into(), table(vec![("pid", labels(&["a", "b"]))]));
        data.insert(
            "child".into(),
            table(vec![("pid", labels(&["a", "b"])), ("v", nums(&[1.0, 2.0]))]),
        );
        (metadata, data)
    }

    #[test]
    fn valid_links_score_one() {
        let (metadata, data) = two_tables();
        let report = diagnostic(&data, &data, &metadata).unwrap();
        close(report.overall, 1.0);
        assert_eq!(report.relationship_validity.len(), 2);
    }

    #[test]
    fn orphans_and_bad_cardinality_lower_relationship_validity() {
        let (metadata, real) = two_tables();
        let mut synthetic = real.clone();
        synthetic.insert(
            "child".into(),
            table(vec![
                ("pid", labels(&["a", "a", "a", "zzz"])),
                ("v", nums(&[1.0, 1.0, 1.0, 1.0])),
            ]),
        );
        let report = diagnostic(&real, &synthetic, &metadata).unwrap();
        let integrity = report
            .relationship_validity
            .iter()
            .find(|r| r.metric == "ReferentialIntegrity")
            .unwrap();
        // 3 of 4 foreign keys match.
        close(integrity.score, 0.75);
        let bounds = report
            .relationship_validity
            .iter()
            .find(|r| r.metric == "CardinalityBoundaryAdherence")
            .unwrap();
        // Real counts are all 1. Synthetic: a has 3, b has 0. Neither is in [1, 1].
        close(bounds.score, 0.0);
    }

    #[test]
    fn foreign_keys_are_not_checked_as_categories() {
        // Synthetic foreign keys legitimately take new values, so they must not count.
        let (metadata, real) = two_tables();
        let mut synthetic = Dataset::new();
        synthetic.insert("parent".into(), table(vec![("pid", labels(&["x", "y"]))]));
        synthetic.insert(
            "child".into(),
            table(vec![("pid", labels(&["x", "y"])), ("v", nums(&[1.0, 2.0]))]),
        );
        close(
            diagnostic(&real, &synthetic, &metadata).unwrap().overall,
            1.0,
        );
    }
}
