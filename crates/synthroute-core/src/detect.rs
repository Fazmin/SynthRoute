//! Basic metadata detection from data: column types, primary keys and
//! foreign keys. Results are a starting point for the user to review.
//!
//! Detection doesn't decide what is PII. That is PII Radar's job, and it only
//! suggests changes. See [`crate::pii_radar`].

use std::collections::BTreeSet;

use indexmap::IndexMap;

use crate::error::Result;
use crate::metadata::{ColumnMeta, Metadata, Relationship, Sdtype, TableMeta};
use crate::table::{ColumnData, Dataset, Table, parse_bool, parse_datetime, parse_number};

/// Categorical columns above this many distinct values are flagged, following
/// the documented guidance for `high_cardinality`.
const HIGH_CARDINALITY_ABOVE: usize = 500;

/// Text columns this unique, with enough rows, are treated as identifiers rather
/// than categories, so their values never reach the output as category labels.
const NEARLY_UNIQUE_RATIO: f64 = 0.9;
const NEARLY_UNIQUE_MIN_DISTINCT: usize = 50;

/// Datetime formats tried during detection. A format without fractional seconds
/// comes before its fractional form, since `%.f` also accepts no fraction.
const DATETIME_FORMATS: &[&str] = &[
    "%Y-%m-%dT%H:%M:%SZ",
    "%Y-%m-%dT%H:%M:%S%.fZ",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%dT%H:%M:%S%.f",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M:%S%.f",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%d",
    "%Y/%m/%d %H:%M:%S",
    "%Y/%m/%d",
    "%m/%d/%Y %H:%M:%S",
    "%m/%d/%Y",
    "%d/%m/%Y",
    "%d-%m-%Y",
    "%d %b %Y",
    "%d %B %Y",
    "%b %d %Y",
    "%b %d, %Y",
    "%B %d, %Y",
];

impl Metadata {
    /// Detects metadata for a whole dataset, including relationships.
    pub fn detect(data: &Dataset) -> Result<Metadata> {
        let mut metadata = Metadata::new();
        for (name, table) in data {
            metadata
                .tables
                .insert(name.clone(), detect_table(name, table));
        }
        metadata.relationships = detect_relationships(&metadata, data);
        Ok(metadata)
    }

    /// Detects metadata for one table.
    pub fn detect_single(name: &str, table: &Table) -> Result<Metadata> {
        Ok(Metadata::single(name, detect_table(name, table)))
    }
}

fn detect_table(table_name: &str, table: &Table) -> TableMeta {
    let mut columns = IndexMap::new();
    for column in table.columns() {
        columns.insert(
            column.name.clone(),
            detect_column(&column.name, &column.data),
        );
    }
    let primary_key = pick_primary_key(table_name, table, &columns);
    TableMeta {
        primary_key,
        columns,
        ..TableMeta::default()
    }
}

/// True if a column name reads like an identifier.
fn name_looks_like_id(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower == "id"
        || lower == "uuid"
        || lower == "guid"
        || lower.ends_with("_id")
        || lower.ends_with("-id")
        || lower.ends_with(" id")
        || lower.ends_with("_uuid")
        || lower.ends_with("_key")
        || (name.ends_with("Id") && name.len() > 2)
        || (name.ends_with("ID") && name.len() > 2)
}

fn detect_column(name: &str, data: &ColumnData) -> ColumnMeta {
    match data {
        ColumnData::Num(_) if !name_looks_like_id(name) => numeric_meta(data),
        ColumnData::Bool(_) => ColumnMeta::boolean(),
        ColumnData::Time(_) => ColumnMeta::datetime(crate::table::DEFAULT_DATETIME_FORMAT),
        _ => detect_from_text(name, data),
    }
}

fn detect_from_text(name: &str, data: &ColumnData) -> ColumnMeta {
    let values: Vec<String> = data.as_labels().into_iter().flatten().collect();
    if values.is_empty() {
        return ColumnMeta::categorical();
    }
    if name_looks_like_id(name) {
        return ColumnMeta::id();
    }
    let distinct: BTreeSet<&str> = values.iter().map(String::as_str).collect();
    if is_boolean_text(&distinct) {
        return ColumnMeta::boolean();
    }
    if values.iter().all(|value| parse_number(value).is_some()) {
        return numeric_meta(data);
    }
    if let Some(format) = detect_datetime_format(&values) {
        return ColumnMeta::datetime(format);
    }
    let ratio = distinct.len() as f64 / values.len() as f64;
    if ratio >= NEARLY_UNIQUE_RATIO && distinct.len() >= NEARLY_UNIQUE_MIN_DISTINCT {
        return ColumnMeta::id();
    }
    let mut meta = ColumnMeta::categorical();
    if distinct.len() > HIGH_CARDINALITY_ABOVE {
        meta.high_cardinality = Some(true);
    }
    meta
}

/// Whole numbers get `decimal_places: 0`, so output stays whole.
fn numeric_meta(data: &ColumnData) -> ColumnMeta {
    let mut meta = ColumnMeta::numerical();
    let whole = match data {
        ColumnData::Num(values) => values.iter().flatten().all(|v| v.fract() == 0.0),
        other => other.as_labels().iter().flatten().all(|text| {
            parse_number(text).is_some_and(|v| v.fract() == 0.0) && !text.contains('.')
        }),
    };
    if whole {
        meta.decimal_places = Some(0);
    }
    meta
}

/// True when the values are two boolean words. Requires word spellings, because
/// a column of just 0 and 1 is usually a number, and of just `y` is ambiguous.
fn is_boolean_text(distinct: &BTreeSet<&str>) -> bool {
    !distinct.is_empty()
        && distinct.len() <= 2
        && distinct
            .iter()
            .all(|value| parse_bool(value).is_some() && !matches!(*value, "0" | "1"))
        && distinct.iter().any(|value| value.len() > 1)
}

/// Picks the first format that reads every value. Slash dates are ambiguous, so
/// month-first wins unless values rule it out, which matches the format order.
fn detect_datetime_format(values: &[String]) -> Option<String> {
    // Numbers read as dates by loose formats, so require a separator or letter.
    if values
        .iter()
        .any(|value| value.chars().all(|c| c.is_ascii_digit()))
    {
        return None;
    }
    DATETIME_FORMATS
        .iter()
        .find(|format| {
            values
                .iter()
                .all(|value| parse_datetime(value, format).is_some())
        })
        .map(|format| (*format).to_string())
}

fn pick_primary_key(
    table_name: &str,
    table: &Table,
    columns: &IndexMap<String, ColumnMeta>,
) -> Option<String> {
    let singular = table_name
        .strip_suffix('s')
        .unwrap_or(table_name)
        .to_ascii_lowercase();
    let is_candidate = |name: &str| {
        columns.get(name).is_some_and(|c| c.sdtype == Sdtype::Id)
            && table
                .get(name)
                .is_some_and(|c| is_unique_and_complete(&c.data))
    };
    let preferred = [
        "id".to_string(),
        format!("{singular}_id"),
        format!("{}_id", table_name.to_ascii_lowercase()),
    ];
    let names: Vec<&str> = table.column_names();
    preferred
        .iter()
        .find_map(|wanted| {
            names
                .iter()
                .find(|name| name.to_ascii_lowercase() == *wanted && is_candidate(name))
        })
        .or_else(|| names.iter().find(|name| is_candidate(name)))
        .map(|name| (*name).to_string())
}

fn is_unique_and_complete(data: &ColumnData) -> bool {
    let labels = data.as_labels();
    if labels.is_empty() || labels.iter().any(Option::is_none) {
        return false;
    }
    let distinct: BTreeSet<&Option<String>> = labels.iter().collect();
    distinct.len() == labels.len()
}

/// Links a child column to a parent's primary key when it has the same name and
/// all its values appear in the parent. A column that is its child table's own
/// primary key isn't linked, since two tables often both call theirs `id`.
fn detect_relationships(metadata: &Metadata, data: &Dataset) -> Vec<Relationship> {
    let mut found = metadata.clone();
    for (parent_name, parent_meta) in &metadata.tables {
        let Some(parent_key) = &parent_meta.primary_key else {
            continue;
        };
        let Some(parent_values) = data
            .get(parent_name)
            .and_then(|table| table.get(parent_key))
            .map(|column| column.data.as_labels())
        else {
            continue;
        };
        let known: BTreeSet<&Option<String>> = parent_values.iter().collect();
        for (child_name, child_meta) in &metadata.tables {
            if child_name == parent_name
                || child_meta.primary_key.as_deref() == Some(parent_key)
                || child_meta
                    .columns
                    .get(parent_key)
                    .is_none_or(|c| !c.sdtype.can_be_key())
            {
                continue;
            }
            let Some(child_column) = data.get(child_name).and_then(|t| t.get(parent_key)) else {
                continue;
            };
            let labels = child_column.data.as_labels();
            let all_known = labels
                .iter()
                .filter(|value| value.is_some())
                .all(|value| known.contains(value));
            if !all_known || labels.iter().all(Option::is_none) {
                continue;
            }
            found.relationships.push(Relationship {
                parent_table_name: parent_name.clone(),
                parent_primary_key: parent_key.clone(),
                child_table_name: child_name.clone(),
                child_foreign_key: parent_key.clone(),
            });
            // A relationship that would close a cycle is dropped.
            if found.parents_first_order().is_err() {
                found.relationships.pop();
            }
        }
    }
    found.relationships
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::table::Column;

    fn raw(name: &str, values: &[&str]) -> Column {
        Column::string(
            name,
            values
                .iter()
                .map(|v| {
                    if v.is_empty() {
                        None
                    } else {
                        Some((*v).to_string())
                    }
                })
                .collect(),
        )
    }

    fn detect_one(name: &str, values: &[&str]) -> ColumnMeta {
        let table = Table::new(vec![raw(name, values)]).unwrap();
        detect_table("t", &table).columns[name].clone()
    }

    #[test]
    fn numbers_are_numerical_and_whole_numbers_get_zero_decimals() {
        let whole = detect_one("age", &["30", "41", ""]);
        assert_eq!(whole.sdtype, Sdtype::Numerical);
        assert_eq!(whole.decimal_places, Some(0));
        let fractional = detect_one("price", &["1.5", "2.25"]);
        assert_eq!(fractional.sdtype, Sdtype::Numerical);
        assert_eq!(fractional.decimal_places, None);
    }

    #[test]
    fn typed_numeric_columns_are_detected() {
        let table = Table::new(vec![Column::num("x", vec![Some(1.0), Some(2.0)])]).unwrap();
        let meta = detect_table("t", &table);
        assert_eq!(meta.columns["x"].sdtype, Sdtype::Numerical);
    }

    #[test]
    fn boolean_words_are_boolean_but_digits_are_not() {
        assert_eq!(
            detect_one("active", &["true", "false", "TRUE"]).sdtype,
            Sdtype::Categorical
        );
        assert_eq!(
            detect_one("active", &["true", "false"]).sdtype,
            Sdtype::Boolean
        );
        assert_eq!(detect_one("active", &["yes", "no"]).sdtype, Sdtype::Boolean);
        assert_eq!(detect_one("flag", &["1", "0"]).sdtype, Sdtype::Numerical);
        assert_eq!(detect_one("flag", &["y"]).sdtype, Sdtype::Categorical);
    }

    #[test]
    fn datetimes_get_their_format() {
        let iso = detect_one("day", &["2021-01-01", "2021-12-31"]);
        assert_eq!(iso.sdtype, Sdtype::Datetime);
        assert_eq!(iso.datetime_format.as_deref(), Some("%Y-%m-%d"));
        let stamped = detect_one("at", &["2021-01-01 10:00:00"]);
        assert_eq!(
            stamped.datetime_format.as_deref(),
            Some("%Y-%m-%d %H:%M:%S")
        );
        let named = detect_one("at", &["01 Jan 2021"]);
        assert_eq!(named.datetime_format.as_deref(), Some("%d %b %Y"));
    }

    #[test]
    fn slash_dates_default_to_month_first_unless_values_rule_it_out() {
        let month_first = detect_one("at", &["01/02/2021"]);
        assert_eq!(month_first.datetime_format.as_deref(), Some("%m/%d/%Y"));
        let day_first = detect_one("at", &["31/12/2021"]);
        assert_eq!(day_first.datetime_format.as_deref(), Some("%d/%m/%Y"));
    }

    #[test]
    fn id_names_become_ids_even_when_numeric() {
        assert_eq!(detect_one("customer_id", &["1", "2"]).sdtype, Sdtype::Id);
        assert_eq!(detect_one("customerId", &["1", "2"]).sdtype, Sdtype::Id);
        assert_eq!(detect_one("id", &["a"]).sdtype, Sdtype::Id);
        assert_eq!(detect_one("paid", &["x", "y"]).sdtype, Sdtype::Categorical);
    }

    #[test]
    fn nearly_unique_text_is_treated_as_id_so_values_are_not_reused() {
        let values: Vec<String> = (0..100).map(|i| format!("note {i}")).collect();
        let refs: Vec<&str> = values.iter().map(String::as_str).collect();
        assert_eq!(detect_one("notes", &refs).sdtype, Sdtype::Id);
    }

    #[test]
    fn small_unique_columns_stay_categorical() {
        assert_eq!(
            detect_one("color", &["red", "blue", "green"]).sdtype,
            Sdtype::Categorical
        );
    }

    #[test]
    fn empty_columns_are_categorical() {
        assert_eq!(detect_one("x", &["", ""]).sdtype, Sdtype::Categorical);
    }

    #[test]
    fn high_cardinality_is_flagged_above_the_documented_level() {
        // Each value appears twice, so the column isn't nearly unique.
        let values: Vec<String> = (0..1100).map(|i| format!("v{}", i / 2)).collect();
        let refs: Vec<&str> = values.iter().map(String::as_str).collect();
        let meta = detect_one("code", &refs);
        assert_eq!(meta.sdtype, Sdtype::Categorical);
        assert_eq!(meta.high_cardinality, Some(true));
    }

    #[test]
    fn primary_key_prefers_conventional_names_and_requires_uniqueness() {
        let table = Table::new(vec![
            raw("other_id", &["1", "2", "3"]),
            raw("user_id", &["a", "b", "c"]),
            raw("value", &["x", "y", "z"]),
        ])
        .unwrap();
        let meta = detect_table("users", &table);
        assert_eq!(meta.primary_key.as_deref(), Some("user_id"));

        let repeated = Table::new(vec![raw("user_id", &["a", "a"])]).unwrap();
        assert_eq!(detect_table("users", &repeated).primary_key, None);

        let incomplete = Table::new(vec![raw("user_id", &["a", ""])]).unwrap();
        assert_eq!(detect_table("users", &incomplete).primary_key, None);
    }

    #[test]
    fn relationships_are_found_by_name_and_value_containment() {
        let mut data = Dataset::new();
        data.insert(
            "users".into(),
            Table::new(vec![raw("user_id", &["a", "b"]), raw("age", &["30", "40"])]).unwrap(),
        );
        data.insert(
            "orders".into(),
            Table::new(vec![
                raw("order_id", &["1", "2", "3"]),
                raw("user_id", &["a", "a", ""]),
            ])
            .unwrap(),
        );
        let metadata = Metadata::detect(&data).unwrap();
        metadata.validate().unwrap();
        assert_eq!(metadata.relationships.len(), 1);
        let link = &metadata.relationships[0];
        assert_eq!(link.parent_table_name, "users");
        assert_eq!(link.child_table_name, "orders");
        assert_eq!(link.child_foreign_key, "user_id");
    }

    #[test]
    fn values_missing_from_the_parent_block_a_relationship() {
        let mut data = Dataset::new();
        data.insert(
            "users".into(),
            Table::new(vec![raw("user_id", &["a"])]).unwrap(),
        );
        data.insert(
            "orders".into(),
            Table::new(vec![raw("order_id", &["1"]), raw("user_id", &["zzz"])]).unwrap(),
        );
        assert!(Metadata::detect(&data).unwrap().relationships.is_empty());
    }

    #[test]
    fn tables_that_both_use_id_are_not_linked() {
        let mut data = Dataset::new();
        data.insert(
            "a".into(),
            Table::new(vec![raw("id", &["1", "2"])]).unwrap(),
        );
        data.insert(
            "b".into(),
            Table::new(vec![raw("id", &["1", "2"])]).unwrap(),
        );
        assert!(Metadata::detect(&data).unwrap().relationships.is_empty());
    }

    #[test]
    fn detected_metadata_conforms_its_own_data() {
        let table = Table::read_csv_from(
            "user_id,age,joined,tier,active\n1,30,2021-01-01,gold,true\n2,,2021-02-01,silver,false\n"
                .as_bytes(),
            "t",
        )
        .unwrap();
        let metadata = Metadata::detect_single("users", &table).unwrap();
        metadata.validate().unwrap();
        let conformed = table.conform(metadata.table("users").unwrap()).unwrap();
        assert_eq!(conformed.nrows(), 2);
        assert!(matches!(
            conformed.column("joined").unwrap().data,
            ColumnData::Time(_)
        ));
        assert!(matches!(
            conformed.column("active").unwrap().data,
            ColumnData::Bool(_)
        ));
    }
}
