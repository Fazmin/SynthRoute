//! The quality report: how closely synthetic data matches real data's patterns.
//! Specified in `docs/clean-room/SPEC.md`, section 12.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use synthroute_core::{Column, ColumnData, Dataset, Metadata, Result, Sdtype, Table, TableMeta};

use crate::metrics::{
    Binner, Coefficient, DEFAULT_BINS, cardinality_shape_similarity, complete_pairs,
    contingency_similarity_labels, correlation_similarity, cramers_v, ks_complement, pearson,
    present_numbers, tv_complement,
};

/// Which group a column belongs to for scoring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Role {
    Continuous,
    Discrete,
    /// Keys and fake PII: there's no real pattern to compare.
    Excluded,
}

/// A column's scoring role. Semantic columns with `pii: false` keep their real
/// values, so they compare as categories.
pub(crate) fn role(meta: &TableMeta, name: &str) -> Role {
    if meta.is_key(name) {
        return Role::Excluded;
    }
    match meta.columns.get(name) {
        Some(column) if column.sdtype.is_continuous() => Role::Continuous,
        Some(column) if column.sdtype.is_discrete() => Role::Discrete,
        Some(column) if matches!(column.sdtype, Sdtype::Semantic(_)) && !column.is_sensitive() => {
            Role::Discrete
        }
        _ => Role::Excluded,
    }
}

/// Column names that are foreign keys in `table`.
pub(crate) fn foreign_keys<'a>(metadata: &'a Metadata, table: &str) -> Vec<&'a str> {
    metadata
        .parents_of(table)
        .into_iter()
        .map(|relationship| relationship.child_foreign_key.as_str())
        .collect()
}

/// Score for one column.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColumnScore {
    pub table: String,
    pub column: String,
    /// The metric used, such as `KSComplement`.
    pub metric: String,
    pub score: f64,
}

/// Score for a pair of columns.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairScore {
    pub table: String,
    pub column_a: String,
    pub column_b: String,
    pub metric: String,
    pub score: f64,
    /// How strong the pattern is in the real data: |correlation| or Cramér's V.
    pub real_strength: f64,
}

/// Score for a parent-child relationship.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RelationshipScore {
    pub parent: String,
    pub child: String,
    pub foreign_key: String,
    pub metric: String,
    pub score: f64,
}

/// A named top-level score.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PropertyScore {
    pub name: String,
    /// `None` when nothing could be scored, such as no strong pairs.
    pub score: Option<f64>,
}

/// The full quality report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QualityReport {
    /// Average of the property scores.
    pub overall: f64,
    pub properties: Vec<PropertyScore>,
    pub column_shapes: Vec<ColumnScore>,
    pub pair_trends: Vec<PairScore>,
    pub cardinality: Vec<RelationshipScore>,
    pub intertable_trends: Vec<PairScore>,
}

/// A plain-language band for a score.
pub fn score_band(score: f64) -> &'static str {
    match score {
        s if s >= 0.9 => "Excellent",
        s if s >= 0.8 => "Good",
        s if s >= 0.6 => "Fair",
        _ => "Poor",
    }
}

fn average(values: impl Iterator<Item = f64>) -> Option<f64> {
    let (sum, count) = values.fold((0.0, 0usize), |(sum, count), value| {
        (sum + value, count + 1)
    });
    (count > 0).then(|| sum / count as f64)
}

/// Thresholds for dropping pairs without a strong real pattern.
const STRONG_CORRELATION: f64 = 0.5;
const STRONG_ASSOCIATION: f64 = 0.3;

/// The scoreable columns of a table, in table order.
fn scored_columns(meta: &TableMeta, foreign: &[&str]) -> Vec<(String, Role)> {
    meta.columns
        .keys()
        .filter(|name| !foreign.contains(&name.as_str()))
        .map(|name| (name.clone(), role(meta, name)))
        .filter(|(_, role)| *role != Role::Excluded)
        .collect()
}

fn column_shapes(
    table: &str,
    real: &Table,
    synthetic: &Table,
    columns: &[(String, Role)],
) -> Result<Vec<ColumnScore>> {
    let mut scores = Vec::new();
    for (name, role) in columns {
        let real_data = &real.column(name)?.data;
        let synthetic_data = &synthetic.column(name)?.data;
        let (metric, score) = match role {
            Role::Continuous => ("KSComplement", ks_complement(real_data, synthetic_data)),
            _ => ("TVComplement", tv_complement(real_data, synthetic_data)),
        };
        if let Some(score) = score {
            scores.push(ColumnScore {
                table: table.to_string(),
                column: name.clone(),
                metric: metric.to_string(),
                score,
            });
        }
    }
    Ok(scores)
}

/// Labels for a column in a mixed comparison: bins for numbers, categories otherwise.
fn pair_labels(
    real: &ColumnData,
    synthetic: &ColumnData,
    role: Role,
) -> (Vec<Option<String>>, Vec<Option<String>>) {
    if role == Role::Continuous
        && let Some(binner) = Binner::fit(&present_numbers(real), DEFAULT_BINS)
    {
        return (binner.labels(real), binner.labels(synthetic));
    }
    (real.as_labels(), synthetic.as_labels())
}

/// Scores one pair, or `None` if the real data shows no strong pattern for it.
fn score_pair(
    table: &str,
    names: (&str, &str),
    roles: (Role, Role),
    real: (&ColumnData, &ColumnData),
    synthetic: (&ColumnData, &ColumnData),
) -> Option<PairScore> {
    let (metric, score, strength) = if roles == (Role::Continuous, Role::Continuous) {
        let strength = pearson(&complete_pairs(real.0, real.1))?.abs();
        if strength <= STRONG_CORRELATION {
            return None;
        }
        (
            "CorrelationSimilarity",
            correlation_similarity(real, synthetic, Coefficient::Pearson)?,
            strength,
        )
    } else {
        let (real_a, synthetic_a) = pair_labels(real.0, synthetic.0, roles.0);
        let (real_b, synthetic_b) = pair_labels(real.1, synthetic.1, roles.1);
        let strength = cramers_v(&real_a, &real_b)?;
        if strength <= STRONG_ASSOCIATION {
            return None;
        }
        (
            "ContingencySimilarity",
            contingency_similarity_labels((&real_a, &real_b), (&synthetic_a, &synthetic_b))?,
            strength,
        )
    };
    Some(PairScore {
        table: table.to_string(),
        column_a: names.0.to_string(),
        column_b: names.1.to_string(),
        metric: metric.to_string(),
        score,
        real_strength: strength,
    })
}

fn pair_trends(
    table: &str,
    real: &Table,
    synthetic: &Table,
    columns: &[(String, Role)],
) -> Result<Vec<PairScore>> {
    for (name, _) in columns {
        real.column(name)?;
        synthetic.column(name)?;
    }
    let mut pairs = Vec::new();
    for i in 0..columns.len() {
        for j in (i + 1)..columns.len() {
            pairs.push((i, j));
        }
    }
    // Indexed parallel collect keeps pair order, independent of thread count.
    Ok(pairs
        .par_iter()
        .filter_map(|&(i, j)| {
            let (name_a, role_a) = &columns[i];
            let (name_b, role_b) = &columns[j];
            score_pair(
                table,
                (name_a, name_b),
                (*role_a, *role_b),
                (&real.get(name_a)?.data, &real.get(name_b)?.data),
                (&synthetic.get(name_a)?.data, &synthetic.get(name_b)?.data),
            )
        })
        .collect())
}

/// Scores one table on its own.
pub fn quality_single(real: &Table, synthetic: &Table, meta: &TableMeta) -> Result<QualityReport> {
    let real = real.conform(meta)?;
    let synthetic = synthetic.conform(meta)?;
    let columns = scored_columns(meta, &[]);
    let column_shapes = column_shapes("", &real, &synthetic, &columns)?;
    let pair_trends = pair_trends("", &real, &synthetic, &columns)?;
    Ok(build_report(
        column_shapes,
        pair_trends,
        Vec::new(),
        Vec::new(),
        false,
    ))
}

/// Scores a whole dataset, including relationships between tables.
pub fn quality(real: &Dataset, synthetic: &Dataset, metadata: &Metadata) -> Result<QualityReport> {
    let (real, synthetic) = crate::conform_all(real, synthetic, metadata)?;
    let mut shapes = Vec::new();
    let mut pairs = Vec::new();
    for (name, meta) in &metadata.tables {
        let foreign = foreign_keys(metadata, name);
        let columns = scored_columns(meta, &foreign);
        shapes.extend(column_shapes(
            name,
            &real[name],
            &synthetic[name],
            &columns,
        )?);
        pairs.extend(pair_trends(name, &real[name], &synthetic[name], &columns)?);
    }
    let mut cardinality = Vec::new();
    let mut intertable = Vec::new();
    for relationship in &metadata.relationships {
        let parent_key = &relationship.parent_primary_key;
        let foreign_key = &relationship.child_foreign_key;
        let real_parent = &real[&relationship.parent_table_name];
        let real_child = &real[&relationship.child_table_name];
        let synthetic_parent = &synthetic[&relationship.parent_table_name];
        let synthetic_child = &synthetic[&relationship.child_table_name];
        if let Some(score) = cardinality_shape_similarity(
            (
                &real_parent.column(parent_key)?.data,
                &real_child.column(foreign_key)?.data,
            ),
            (
                &synthetic_parent.column(parent_key)?.data,
                &synthetic_child.column(foreign_key)?.data,
            ),
        ) {
            cardinality.push(RelationshipScore {
                parent: relationship.parent_table_name.clone(),
                child: relationship.child_table_name.clone(),
                foreign_key: foreign_key.clone(),
                metric: "CardinalityShapeSimilarity".to_string(),
                score,
            });
        }
        intertable.extend(intertable_pairs(metadata, relationship, &real, &synthetic)?);
    }
    let multi_table = !metadata.relationships.is_empty();
    Ok(build_report(
        shapes,
        pairs,
        cardinality,
        intertable,
        multi_table,
    ))
}

/// Joins each child row to its parent row. Children without a parent are skipped.
pub(crate) fn denormalize(
    parent: &Table,
    child: &Table,
    parent_key: &str,
    foreign_key: &str,
    parent_columns: &[&str],
    child_columns: &[&str],
) -> Result<Table> {
    let parent_labels = parent.column(parent_key)?.data.as_labels();
    let mut parent_row = std::collections::BTreeMap::new();
    for (row, key) in parent_labels.iter().enumerate() {
        if let Some(key) = key {
            parent_row.entry(key.clone()).or_insert(row);
        }
    }
    let foreign_labels = child.column(foreign_key)?.data.as_labels();
    let (mut parent_rows, mut child_rows) = (Vec::new(), Vec::new());
    for (row, key) in foreign_labels.iter().enumerate() {
        if let Some(parent) = key.as_ref().and_then(|k| parent_row.get(k)) {
            parent_rows.push(*parent);
            child_rows.push(row);
        }
    }
    let mut columns = Vec::new();
    for name in parent_columns {
        columns.push(Column::new(
            format!("p:{name}"),
            parent.column(name)?.data.take(&parent_rows),
        ));
    }
    for name in child_columns {
        columns.push(Column::new(
            format!("c:{name}"),
            child.column(name)?.data.take(&child_rows),
        ));
    }
    Table::new(columns)
}

fn intertable_pairs(
    metadata: &Metadata,
    relationship: &synthroute_core::Relationship,
    real: &Dataset,
    synthetic: &Dataset,
) -> Result<Vec<PairScore>> {
    let parent_name = &relationship.parent_table_name;
    let child_name = &relationship.child_table_name;
    let parent_columns = scored_columns(
        metadata.table(parent_name)?,
        &foreign_keys(metadata, parent_name),
    );
    let child_columns = scored_columns(
        metadata.table(child_name)?,
        &foreign_keys(metadata, child_name),
    );
    let parent_names: Vec<&str> = parent_columns.iter().map(|(n, _)| n.as_str()).collect();
    let child_names: Vec<&str> = child_columns.iter().map(|(n, _)| n.as_str()).collect();
    let join = |data: &Dataset| {
        denormalize(
            &data[parent_name],
            &data[child_name],
            &relationship.parent_primary_key,
            &relationship.child_foreign_key,
            &parent_names,
            &child_names,
        )
    };
    let real_joined = join(real)?;
    let synthetic_joined = join(synthetic)?;
    let label = format!("{parent_name}->{child_name}");
    let mut scores = Vec::new();
    for (parent_column, parent_role) in &parent_columns {
        for (child_column, child_role) in &child_columns {
            let a = format!("p:{parent_column}");
            let b = format!("c:{child_column}");
            if let Some(mut score) = score_pair(
                &label,
                (parent_column, child_column),
                (*parent_role, *child_role),
                (&real_joined.column(&a)?.data, &real_joined.column(&b)?.data),
                (
                    &synthetic_joined.column(&a)?.data,
                    &synthetic_joined.column(&b)?.data,
                ),
            ) {
                score.column_a = format!("{parent_name}.{parent_column}");
                score.column_b = format!("{child_name}.{child_column}");
                scores.push(score);
            }
        }
    }
    Ok(scores)
}

fn build_report(
    column_shapes: Vec<ColumnScore>,
    pair_trends: Vec<PairScore>,
    cardinality: Vec<RelationshipScore>,
    intertable_trends: Vec<PairScore>,
    multi_table: bool,
) -> QualityReport {
    let mut properties = vec![
        PropertyScore {
            name: "Column Shapes".to_string(),
            score: average(column_shapes.iter().map(|s| s.score)),
        },
        PropertyScore {
            name: "Column Pair Trends".to_string(),
            score: average(pair_trends.iter().map(|s| s.score)),
        },
    ];
    if multi_table {
        properties.push(PropertyScore {
            name: "Cardinality".to_string(),
            score: average(cardinality.iter().map(|s| s.score)),
        });
        properties.push(PropertyScore {
            name: "Intertable Trends".to_string(),
            score: average(intertable_trends.iter().map(|s| s.score)),
        });
    }
    QualityReport {
        overall: average(properties.iter().filter_map(|p| p.score)).unwrap_or(0.0),
        properties,
        column_shapes,
        pair_trends,
        cardinality,
        intertable_trends,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use synthroute_core::{ColumnMeta, Relationship};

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
    fn identical_tables_score_one() {
        let data = table(vec![
            ("x", nums(&[1.0, 2.0, 3.0, 4.0])),
            ("y", nums(&[2.0, 4.0, 6.0, 8.0])),
            ("k", labels(&["a", "a", "b", "b"])),
        ]);
        let meta = meta(vec![
            ("x", ColumnMeta::numerical()),
            ("y", ColumnMeta::numerical()),
            ("k", ColumnMeta::categorical()),
        ]);
        let report = quality_single(&data, &data, &meta).unwrap();
        close(report.overall, 1.0);
        assert_eq!(report.column_shapes.len(), 3);
        assert!(
            report
                .pair_trends
                .iter()
                .all(|p| (p.score - 1.0).abs() < 1e-9)
        );
    }

    #[test]
    fn overall_is_the_average_of_hand_worked_properties() {
        let real = table(vec![
            ("x", nums(&[1.0, 2.0, 3.0, 4.0])),
            ("y", nums(&[1.0, 2.0, 3.0, 4.0])),
        ]);
        // x's values shift so half the CDF separates: KS .5.
        // y is unchanged but reversed against x, so the correlation is -1 where real is 1.
        let synthetic = table(vec![
            ("x", nums(&[3.0, 4.0, 5.0, 6.0])),
            ("y", nums(&[4.0, 3.0, 2.0, 1.0])),
        ]);
        let meta = meta(vec![
            ("x", ColumnMeta::numerical()),
            ("y", ColumnMeta::numerical()),
        ]);
        let report = quality_single(&real, &synthetic, &meta).unwrap();
        // Shapes: (.5 + 1) / 2 = .75. Pairs: 1 - |-1 - 1| / 2 = 0. Overall: .375.
        close(report.properties[0].score.unwrap(), 0.75);
        close(report.properties[1].score.unwrap(), 0.0);
        close(report.overall, 0.375);
    }

    #[test]
    fn weak_pairs_are_dropped_and_the_property_is_left_out() {
        // x and y are uncorrelated: r = 0.
        let real = table(vec![
            ("x", nums(&[1.0, 1.0, 2.0, 2.0])),
            ("y", nums(&[1.0, 2.0, 1.0, 2.0])),
        ]);
        let meta = meta(vec![
            ("x", ColumnMeta::numerical()),
            ("y", ColumnMeta::numerical()),
        ]);
        let report = quality_single(&real, &real, &meta).unwrap();
        assert!(report.pair_trends.is_empty());
        assert_eq!(report.properties[1].score, None);
        // The overall score comes from Column Shapes alone.
        close(report.overall, 1.0);
    }

    #[test]
    fn mixed_pairs_bin_the_number_then_use_contingency() {
        let real = table(vec![
            ("n", nums(&[0.0, 0.0, 10.0, 10.0])),
            ("k", labels(&["a", "a", "b", "b"])),
        ]);
        let swapped = table(vec![
            ("n", nums(&[0.0, 0.0, 10.0, 10.0])),
            ("k", labels(&["b", "b", "a", "a"])),
        ]);
        let meta = meta(vec![
            ("n", ColumnMeta::numerical()),
            ("k", ColumnMeta::categorical()),
        ]);
        let report = quality_single(&real, &swapped, &meta).unwrap();
        assert_eq!(report.pair_trends.len(), 1);
        let pair = &report.pair_trends[0];
        assert_eq!(pair.metric, "ContingencySimilarity");
        close(pair.real_strength, 1.0);
        // The joint distributions don't overlap at all.
        close(pair.score, 0.0);
    }

    #[test]
    fn keys_and_pii_are_not_scored_but_non_pii_semantic_columns_are() {
        let data = table(vec![
            ("id", labels(&["1", "2"])),
            ("email", labels(&["a@b.io", "c@d.io"])),
            ("city", labels(&["Lima", "Oslo"])),
        ]);
        let mut meta = meta(vec![
            ("id", ColumnMeta::id()),
            ("email", ColumnMeta::semantic("email")),
            ("city", {
                let mut city = ColumnMeta::semantic("city");
                city.pii = Some(false);
                city
            }),
        ]);
        meta.primary_key = Some("id".into());
        let report = quality_single(&data, &data, &meta).unwrap();
        let scored: Vec<&str> = report
            .column_shapes
            .iter()
            .map(|s| s.column.as_str())
            .collect();
        assert_eq!(scored, vec!["city"]);
    }

    #[test]
    fn raw_text_tables_conform_before_scoring() {
        let raw_real = table(vec![("n", labels(&["1", "2"]))]);
        let typed = table(vec![("n", nums(&[1.0, 2.0]))]);
        let meta = meta(vec![("n", ColumnMeta::numerical())]);
        close(
            quality_single(&raw_real, &typed, &meta).unwrap().overall,
            1.0,
        );
    }

    #[test]
    fn missing_columns_are_an_error() {
        let real = table(vec![("a", nums(&[1.0]))]);
        let synthetic = table(vec![("b", nums(&[1.0]))]);
        let meta = meta(vec![("a", ColumnMeta::numerical())]);
        assert!(quality_single(&real, &synthetic, &meta).is_err());
    }

    fn two_table_metadata() -> Metadata {
        let mut metadata = Metadata::new();
        let mut parent = meta(vec![
            ("pid", ColumnMeta::id()),
            ("size", ColumnMeta::numerical()),
        ]);
        parent.primary_key = Some("pid".into());
        let mut child = meta(vec![
            ("cid", ColumnMeta::id()),
            ("pid", ColumnMeta::id()),
            ("value", ColumnMeta::numerical()),
        ]);
        child.primary_key = Some("cid".into());
        metadata.tables.insert("parent".into(), parent);
        metadata.tables.insert("child".into(), child);
        metadata.relationships.push(Relationship {
            parent_table_name: "parent".into(),
            parent_primary_key: "pid".into(),
            child_table_name: "child".into(),
            child_foreign_key: "pid".into(),
        });
        metadata
    }

    fn two_table_data() -> Dataset {
        let mut data = Dataset::new();
        data.insert(
            "parent".into(),
            table(vec![
                ("pid", labels(&["p1", "p2"])),
                ("size", nums(&[1.0, 2.0])),
            ]),
        );
        data.insert(
            "child".into(),
            table(vec![
                ("cid", labels(&["c1", "c2", "c3"])),
                ("pid", labels(&["p1", "p2", "p2"])),
                ("value", nums(&[10.0, 20.0, 20.0])),
            ]),
        );
        data
    }

    #[test]
    fn multi_table_report_scores_cardinality_and_intertable_trends() {
        let metadata = two_table_metadata();
        let data = two_table_data();
        let report = quality(&data, &data, &metadata).unwrap();
        close(report.overall, 1.0);
        assert_eq!(report.properties.len(), 4);
        assert_eq!(report.cardinality.len(), 1);
        close(report.cardinality[0].score, 1.0);
        // size and value correlate perfectly once joined.
        assert_eq!(report.intertable_trends.len(), 1);
        assert_eq!(report.intertable_trends[0].column_a, "parent.size");
        assert_eq!(report.intertable_trends[0].column_b, "child.value");
    }

    #[test]
    fn multi_table_report_does_not_score_foreign_keys_as_columns() {
        let report = quality(&two_table_data(), &two_table_data(), &two_table_metadata()).unwrap();
        assert!(report.column_shapes.iter().all(|s| s.column != "pid"));
    }

    #[test]
    fn broken_cardinality_lowers_the_score() {
        let metadata = two_table_metadata();
        let real = two_table_data();
        let mut synthetic = two_table_data();
        // All children move to p1: counts become 3 and 0 instead of 1 and 2.
        synthetic.insert(
            "child".into(),
            table(vec![
                ("cid", labels(&["c1", "c2", "c3"])),
                ("pid", labels(&["p1", "p1", "p1"])),
                ("value", nums(&[10.0, 20.0, 20.0])),
            ]),
        );
        let report = quality(&real, &synthetic, &metadata).unwrap();
        // Real counts {1,2}, synthetic {0,3}. CDF gap at 0 is .5, at 1 is 0, at 2 is .5.
        close(report.cardinality[0].score, 0.5);
    }

    #[test]
    fn denormalize_skips_orphans_and_repeats_parent_values() {
        let parent = table(vec![("id", labels(&["a", "b"])), ("v", nums(&[1.0, 2.0]))]);
        let child = table(vec![
            ("fk", labels(&["b", "b", "zzz"])),
            ("w", nums(&[5.0, 6.0, 7.0])),
        ]);
        let joined = denormalize(&parent, &child, "id", "fk", &["v"], &["w"]).unwrap();
        assert_eq!(joined.nrows(), 2);
        assert_eq!(joined.column("p:v").unwrap().data, nums(&[2.0, 2.0]));
        assert_eq!(joined.column("c:w").unwrap().data, nums(&[5.0, 6.0]));
    }

    #[test]
    fn score_bands_are_ordered() {
        assert_eq!(score_band(0.95), "Excellent");
        assert_eq!(score_band(0.85), "Good");
        assert_eq!(score_band(0.65), "Fair");
        assert_eq!(score_band(0.1), "Poor");
    }

    #[test]
    fn results_do_not_depend_on_thread_count() {
        let columns: Vec<(String, ColumnData)> = (0..8)
            .map(|c| {
                let values: Vec<f64> = (0..200)
                    .map(|i| f64::from(i) * (f64::from(c) + 1.0) + f64::from((i * 7 + c) % 13))
                    .collect();
                (format!("c{c}"), nums(&values))
            })
            .collect();
        let data = Table::new(
            columns
                .iter()
                .map(|(n, d)| Column::new(n, d.clone()))
                .collect(),
        )
        .unwrap();
        let table_meta = TableMeta {
            columns: columns
                .iter()
                .map(|(n, _)| (n.clone(), ColumnMeta::numerical()))
                .collect(),
            ..TableMeta::default()
        };
        let run = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| quality_single(&data, &data, &table_meta).unwrap())
        };
        assert_eq!(run(1), run(4));
    }
}
