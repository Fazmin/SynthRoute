//! Dataset metadata in the V2 JSON layout: tables, column types, keys and
//! relationships. Specified in `docs/clean-room/SPEC.md`, section 1.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use indexmap::IndexMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value as JsonValue;

use crate::error::{Result, SynthError};
use crate::table::{ColumnData, Dataset, Table, parse_number};

/// The metadata format version this library reads and writes.
pub const SPEC_VERSION: &str = "V2";

/// A column's semantic type.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Sdtype {
    Numerical,
    Categorical,
    Ordinal,
    Boolean,
    Datetime,
    Id,
    /// A semantic or PII kind such as `email` or `city`.
    Semantic(String),
}

impl Sdtype {
    /// Reads a type name. Anything unrecognized is a semantic kind.
    pub fn parse(name: &str) -> Self {
        match name {
            "numerical" => Sdtype::Numerical,
            "categorical" => Sdtype::Categorical,
            "ordinal" => Sdtype::Ordinal,
            "boolean" => Sdtype::Boolean,
            "datetime" => Sdtype::Datetime,
            "id" => Sdtype::Id,
            other => Sdtype::Semantic(other.to_string()),
        }
    }

    pub fn as_str(&self) -> &str {
        match self {
            Sdtype::Numerical => "numerical",
            Sdtype::Categorical => "categorical",
            Sdtype::Ordinal => "ordinal",
            Sdtype::Boolean => "boolean",
            Sdtype::Datetime => "datetime",
            Sdtype::Id => "id",
            Sdtype::Semantic(kind) => kind,
        }
    }

    /// True for values compared as numbers: numerical and datetime.
    pub fn is_continuous(&self) -> bool {
        matches!(self, Sdtype::Numerical | Sdtype::Datetime)
    }

    /// True for values compared as categories: boolean, categorical and ordinal.
    pub fn is_discrete(&self) -> bool {
        matches!(
            self,
            Sdtype::Boolean | Sdtype::Categorical | Sdtype::Ordinal
        )
    }

    /// True for columns that may serve as keys.
    pub fn can_be_key(&self) -> bool {
        matches!(self, Sdtype::Id | Sdtype::Semantic(_))
    }
}

impl Serialize for Sdtype {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for Sdtype {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        Ok(Sdtype::parse(&String::deserialize(deserializer)?))
    }
}

/// Properties of one column. Unknown properties are kept so that a file
/// survives a load and save unchanged.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColumnMeta {
    pub sdtype: Sdtype,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub range_values: Option<Vec<JsonValue>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub high_cardinality: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub range_is_nullable: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub range_min: Option<JsonValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub range_max: Option<JsonValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decimal_places: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub datetime_format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub regex_format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pii: Option<bool>,
    #[serde(flatten)]
    pub extra: IndexMap<String, JsonValue>,
}

impl ColumnMeta {
    pub fn new(sdtype: Sdtype) -> Self {
        Self {
            sdtype,
            range_values: None,
            high_cardinality: None,
            range_is_nullable: None,
            range_min: None,
            range_max: None,
            decimal_places: None,
            datetime_format: None,
            regex_format: None,
            pii: None,
            extra: IndexMap::new(),
        }
    }

    pub fn numerical() -> Self {
        Self::new(Sdtype::Numerical)
    }

    pub fn categorical() -> Self {
        Self::new(Sdtype::Categorical)
    }

    pub fn boolean() -> Self {
        Self::new(Sdtype::Boolean)
    }

    pub fn id() -> Self {
        Self::new(Sdtype::Id)
    }

    pub fn datetime(format: impl Into<String>) -> Self {
        let mut meta = Self::new(Sdtype::Datetime);
        meta.datetime_format = Some(format.into());
        meta
    }

    pub fn ordinal(order: Vec<String>) -> Self {
        let mut meta = Self::new(Sdtype::Ordinal);
        meta.range_values = Some(order.into_iter().map(JsonValue::String).collect());
        meta
    }

    pub fn semantic(kind: impl Into<String>) -> Self {
        Self::new(Sdtype::Semantic(kind.into()))
    }

    /// True for a semantic column whose values must be replaced with fakes.
    /// `pii` defaults to true.
    pub fn is_sensitive(&self) -> bool {
        matches!(self.sdtype, Sdtype::Semantic(_)) && self.pii != Some(false)
    }

    /// Allowed values as text, when the metadata lists them.
    pub fn range_value_labels(&self) -> Option<Vec<String>> {
        self.range_values
            .as_ref()
            .map(|values| values.iter().map(json_label).collect())
    }
}

/// The text a JSON value represents, as it would appear in a data file.
fn json_label(value: &JsonValue) -> String {
    match value {
        JsonValue::String(text) => text.clone(),
        other => other.to_string(),
    }
}

/// Reads a key that must be a single column name. A list means a composite key,
/// a paid SDV feature that's out of scope, so it gets a clear error.
fn single_key<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Option<String>, D::Error> {
    match Option::<JsonValue>::deserialize(deserializer)? {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::String(name)) => Ok(Some(name)),
        Some(JsonValue::Array(_)) => Err(serde::de::Error::custom(
            "composite keys are not supported: use a single column as the key",
        )),
        Some(other) => Err(serde::de::Error::custom(format!(
            "a key must be a column name, found {other}"
        ))),
    }
}

/// A set of columns that form a real-world concept, such as an address.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColumnRelationship {
    #[serde(rename = "type")]
    pub kind: String,
    pub column_names: Vec<String>,
}

/// Metadata for one table.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct TableMeta {
    #[serde(
        default,
        deserialize_with = "single_key",
        skip_serializing_if = "Option::is_none"
    )]
    pub primary_key: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub alternate_keys: Vec<String>,
    #[serde(
        default,
        deserialize_with = "single_key",
        skip_serializing_if = "Option::is_none"
    )]
    pub sequence_key: Option<String>,
    #[serde(
        default,
        deserialize_with = "single_key",
        skip_serializing_if = "Option::is_none"
    )]
    pub sequence_index: Option<String>,
    pub columns: IndexMap<String, ColumnMeta>,
    #[serde(default)]
    pub column_relationships: Vec<ColumnRelationship>,
}

impl TableMeta {
    /// True if the column is any kind of key in this table.
    pub fn is_key(&self, name: &str) -> bool {
        self.primary_key.as_deref() == Some(name)
            || self.sequence_key.as_deref() == Some(name)
            || self.alternate_keys.iter().any(|key| key == name)
    }
}

/// A foreign key link between two tables.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Relationship {
    pub parent_table_name: String,
    pub parent_primary_key: String,
    pub child_table_name: String,
    pub child_foreign_key: String,
}

/// Metadata for a whole dataset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Metadata {
    #[serde(rename = "METADATA_SPEC_VERSION")]
    pub spec_version: String,
    pub tables: IndexMap<String, TableMeta>,
    pub relationships: Vec<Relationship>,
}

impl Default for Metadata {
    fn default() -> Self {
        Self::new()
    }
}

impl Metadata {
    /// Empty metadata.
    pub fn new() -> Self {
        Self {
            spec_version: SPEC_VERSION.to_string(),
            tables: IndexMap::new(),
            relationships: Vec::new(),
        }
    }

    /// Metadata holding one table.
    pub fn single(name: impl Into<String>, table: TableMeta) -> Self {
        let mut metadata = Self::new();
        metadata.tables.insert(name.into(), table);
        metadata
    }

    pub fn from_json(text: &str) -> Result<Self> {
        Ok(serde_json::from_str(text)?)
    }

    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)
            .map_err(|e| SynthError::io(path.display().to_string(), e))?;
        Self::from_json(&text)
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        std::fs::write(path, self.to_json()?)
            .map_err(|e| SynthError::io(path.display().to_string(), e))
    }

    /// The named table's metadata, or an error naming it.
    pub fn table(&self, name: &str) -> Result<&TableMeta> {
        self.tables
            .get(name)
            .ok_or_else(|| SynthError::UnknownTable(name.to_string()))
    }

    /// The only table's name and metadata. Fails unless there's exactly one.
    pub fn only_table(&self) -> Result<(&str, &TableMeta)> {
        let mut tables = self.tables.iter();
        match (tables.next(), tables.next()) {
            (Some((name, table)), None) => Ok((name, table)),
            _ => Err(SynthError::Metadata(format!(
                "expected exactly one table, found {}",
                self.tables.len()
            ))),
        }
    }

    /// Replaces a column's properties.
    pub fn update_column(&mut self, table: &str, column: &str, meta: ColumnMeta) -> Result<()> {
        let table_meta = self
            .tables
            .get_mut(table)
            .ok_or_else(|| SynthError::UnknownTable(table.to_string()))?;
        let slot = table_meta
            .columns
            .get_mut(column)
            .ok_or_else(|| SynthError::UnknownColumn(column.to_string()))?;
        *slot = meta;
        Ok(())
    }

    /// The relationships where `table` is the parent.
    pub fn children_of(&self, table: &str) -> Vec<&Relationship> {
        self.relationships
            .iter()
            .filter(|r| r.parent_table_name == table)
            .collect()
    }

    /// The relationships where `table` is the child.
    pub fn parents_of(&self, table: &str) -> Vec<&Relationship> {
        self.relationships
            .iter()
            .filter(|r| r.child_table_name == table)
            .collect()
    }

    /// Table names ordered so parents come before their children. Fails on a cycle.
    pub fn parents_first_order(&self) -> Result<Vec<String>> {
        let mut pending_parents: BTreeMap<&str, BTreeSet<&str>> = self
            .tables
            .keys()
            .map(|name| (name.as_str(), BTreeSet::new()))
            .collect();
        for relationship in &self.relationships {
            if let Some(parents) = pending_parents.get_mut(relationship.child_table_name.as_str()) {
                parents.insert(relationship.parent_table_name.as_str());
            }
        }
        let mut order = Vec::with_capacity(self.tables.len());
        // Follows the file's table order among those ready, so results are stable.
        while order.len() < self.tables.len() {
            let ready = self.tables.keys().find(|name| {
                !order.contains(*name)
                    && pending_parents
                        .get(name.as_str())
                        .is_some_and(BTreeSet::is_empty)
            });
            let Some(ready) = ready else {
                return Err(SynthError::Metadata(
                    "relationships form a cycle: a table can't be its own ancestor".to_string(),
                ));
            };
            for parents in pending_parents.values_mut() {
                parents.remove(ready.as_str());
            }
            order.push(ready.clone());
        }
        Ok(order)
    }

    /// Checks the metadata on its own. Reports every problem found, not just the first.
    pub fn validate(&self) -> Result<()> {
        let mut problems = Vec::new();
        if self.spec_version != SPEC_VERSION {
            problems.push(format!(
                "METADATA_SPEC_VERSION is '{}', expected '{SPEC_VERSION}'",
                self.spec_version
            ));
        }
        for (name, table) in &self.tables {
            validate_table(name, table, &mut problems);
        }
        for relationship in &self.relationships {
            self.validate_relationship(relationship, &mut problems);
        }
        if problems.is_empty()
            && let Err(cycle) = self.parents_first_order()
        {
            problems.push(cycle.to_string());
        }
        if problems.is_empty() {
            Ok(())
        } else {
            Err(SynthError::Metadata(problems.join("; ")))
        }
    }

    fn validate_relationship(&self, relationship: &Relationship, problems: &mut Vec<String>) {
        let Relationship {
            parent_table_name: parent,
            parent_primary_key: parent_key,
            child_table_name: child,
            child_foreign_key: foreign_key,
        } = relationship;
        if parent == child {
            problems.push(format!(
                "relationship on table '{parent}' refers to itself, which isn't supported"
            ));
        }
        match self.tables.get(parent) {
            None => problems.push(format!(
                "relationship names unknown parent table '{parent}'"
            )),
            Some(table) => {
                if table.primary_key.as_deref() != Some(parent_key) {
                    problems.push(format!(
                        "relationship uses '{parent_key}', which isn't the primary key of '{parent}'"
                    ));
                }
            }
        }
        match self.tables.get(child) {
            None => problems.push(format!("relationship names unknown child table '{child}'")),
            Some(table) => match table.columns.get(foreign_key) {
                None => problems.push(format!(
                    "relationship names unknown foreign key '{foreign_key}' in '{child}'"
                )),
                Some(column) if !column.sdtype.can_be_key() => problems.push(format!(
                    "foreign key '{child}.{foreign_key}' has sdtype '{}', expected id or a semantic type",
                    column.sdtype.as_str()
                )),
                Some(_) => {}
            },
        }
    }

    /// Checks data against the metadata: columns, types, unique keys and
    /// foreign key references. Reports every problem found.
    pub fn validate_data(&self, data: &Dataset) -> Result<()> {
        self.validate()?;
        let mut problems = Vec::new();
        let mut conformed: BTreeMap<&str, Table> = BTreeMap::new();
        for (name, meta) in &self.tables {
            let Some(table) = data.get(name) else {
                problems.push(format!(
                    "table '{name}' is in the metadata but not in the data"
                ));
                continue;
            };
            match table.conform(meta) {
                Ok(table) => {
                    check_keys(name, meta, &table, &mut problems);
                    conformed.insert(name, table);
                }
                Err(error) => problems.push(format!("table '{name}': {error}")),
            }
        }
        for name in data.keys() {
            if !self.tables.contains_key(name) {
                problems.push(format!(
                    "table '{name}' is in the data but not in the metadata"
                ));
            }
        }
        for relationship in &self.relationships {
            check_references(relationship, &conformed, &mut problems);
        }
        if problems.is_empty() {
            Ok(())
        } else {
            Err(SynthError::Data(problems.join("; ")))
        }
    }
}

fn validate_table(name: &str, table: &TableMeta, problems: &mut Vec<String>) {
    if table.columns.is_empty() {
        problems.push(format!("table '{name}' has no columns"));
    }
    let key_check = |role: &str, key: &str, problems: &mut Vec<String>| match table.columns.get(key)
    {
        None => problems.push(format!("table '{name}': {role} '{key}' is not a column")),
        Some(column) if !column.sdtype.can_be_key() => problems.push(format!(
            "table '{name}': {role} '{key}' has sdtype '{}', expected id or a semantic type",
            column.sdtype.as_str()
        )),
        Some(_) => {}
    };
    if let Some(key) = &table.primary_key {
        key_check("primary key", key, problems);
    }
    for key in &table.alternate_keys {
        key_check("alternate key", key, problems);
    }
    if let Some(key) = &table.sequence_key {
        key_check("sequence key", key, problems);
    }
    if let Some(index) = &table.sequence_index {
        match table.columns.get(index) {
            None => problems.push(format!(
                "table '{name}': sequence index '{index}' is not a column"
            )),
            Some(column) if !column.sdtype.is_continuous() => problems.push(format!(
                "table '{name}': sequence index '{index}' must be numerical or datetime"
            )),
            Some(_) => {}
        }
        if table.sequence_key.as_deref() == Some(index) {
            problems.push(format!(
                "table '{name}': '{index}' can't be both sequence key and sequence index"
            ));
        }
        if table.primary_key.as_deref() == Some(index) {
            problems.push(format!(
                "table '{name}': '{index}' can't be both primary key and sequence index"
            ));
        }
    }
    for (column_name, column) in &table.columns {
        validate_column(name, column_name, column, problems);
    }
    for relationship in &table.column_relationships {
        validate_column_relationship(name, table, relationship, problems);
    }
}

fn validate_column(table: &str, name: &str, column: &ColumnMeta, problems: &mut Vec<String>) {
    let location = format!("{table}.{name}");
    match column.sdtype {
        Sdtype::Datetime => {
            if column.datetime_format.is_none() {
                problems.push(format!(
                    "datetime column '{location}' needs a datetime_format"
                ));
            }
        }
        Sdtype::Numerical => {
            let bound = |value: &Option<JsonValue>| {
                value.as_ref().and_then(|v| match v {
                    JsonValue::Number(n) => n.as_f64(),
                    JsonValue::String(s) => parse_number(s),
                    _ => None,
                })
            };
            if let (Some(low), Some(high)) = (bound(&column.range_min), bound(&column.range_max))
                && low > high
            {
                problems.push(format!("'{location}': range_min is above range_max"));
            }
            if column.decimal_places.is_some_and(|places| places < 0) {
                problems.push(format!("'{location}': decimal_places can't be negative"));
            }
        }
        Sdtype::Id => {
            if let Some(pattern) = &column.regex_format
                && let Err(error) = regex::Regex::new(pattern)
            {
                problems.push(format!("'{location}': regex_format is invalid: {error}"));
            }
        }
        Sdtype::Ordinal | Sdtype::Categorical => {
            if column.high_cardinality == Some(true) && column.range_values.is_some() {
                problems.push(format!(
                    "'{location}': omit range_values when high_cardinality is true"
                ));
            }
        }
        Sdtype::Boolean | Sdtype::Semantic(_) => {}
    }
}

fn validate_column_relationship(
    table: &str,
    meta: &TableMeta,
    relationship: &ColumnRelationship,
    problems: &mut Vec<String>,
) {
    for name in &relationship.column_names {
        if !meta.columns.contains_key(name) {
            problems.push(format!(
                "table '{table}': column relationship names unknown column '{name}'"
            ));
        }
    }
    let kinds: Vec<&str> = relationship
        .column_names
        .iter()
        .filter_map(|name| meta.columns.get(name))
        .map(|column| column.sdtype.as_str())
        .collect();
    match relationship.kind.as_str() {
        "gps" => {
            let latitudes = kinds.iter().filter(|kind| **kind == "latitude").count();
            let longitudes = kinds.iter().filter(|kind| **kind == "longitude").count();
            if latitudes != 1 || longitudes != 1 || kinds.len() != 2 {
                problems.push(format!(
                    "table '{table}': a gps relationship needs one latitude and one longitude"
                ));
            }
        }
        "address" => {
            if kinds.len() < 2 {
                problems.push(format!(
                    "table '{table}': an address relationship needs at least two columns"
                ));
            }
        }
        other => problems.push(format!(
            "table '{table}': unknown column relationship type '{other}'"
        )),
    }
}

/// Text form of each value in a key column.
fn key_labels(data: &ColumnData) -> Vec<Option<String>> {
    data.as_labels()
}

fn check_keys(name: &str, meta: &TableMeta, table: &Table, problems: &mut Vec<String>) {
    let unique_keys = meta.primary_key.iter().chain(&meta.alternate_keys);
    for key in unique_keys {
        let Some(column) = table.get(key) else {
            continue;
        };
        let labels = key_labels(&column.data);
        if labels.iter().any(Option::is_none) {
            problems.push(format!("table '{name}': key '{key}' has missing values"));
        }
        let distinct: BTreeSet<&Option<String>> = labels.iter().collect();
        if distinct.len() != labels.len() {
            problems.push(format!("table '{name}': key '{key}' has repeated values"));
        }
    }
}

fn check_references(
    relationship: &Relationship,
    tables: &BTreeMap<&str, Table>,
    problems: &mut Vec<String>,
) {
    let (Some(parent), Some(child)) = (
        tables.get(relationship.parent_table_name.as_str()),
        tables.get(relationship.child_table_name.as_str()),
    ) else {
        return;
    };
    let (Some(parent_key), Some(foreign_key)) = (
        parent.get(&relationship.parent_primary_key),
        child.get(&relationship.child_foreign_key),
    ) else {
        return;
    };
    let known: BTreeSet<Option<String>> = key_labels(&parent_key.data).into_iter().collect();
    let orphans = key_labels(&foreign_key.data)
        .into_iter()
        .flatten()
        .filter(|value| !known.contains(&Some(value.clone())))
        .count();
    if orphans > 0 {
        problems.push(format!(
            "{orphans} value(s) in '{}.{}' have no matching row in '{}'",
            relationship.child_table_name,
            relationship.child_foreign_key,
            relationship.parent_table_name
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::table::Column;
    use serde_json::json;

    /// A multi-table example written for these tests, following the documented layout.
    const EXAMPLE: &str = r#"{
        "METADATA_SPEC_VERSION": "V2",
        "tables": {
            "shops": {
                "primary_key": "shop_id",
                "columns": {
                    "shop_id": { "sdtype": "id", "regex_format": "S_[0-9]{3}" },
                    "owner_email": { "sdtype": "email", "pii": true },
                    "opened": { "sdtype": "datetime", "datetime_format": "%Y-%m-%d" },
                    "size": { "sdtype": "ordinal", "range_values": ["small", "large"] },
                    "custom_property": { "sdtype": "categorical", "future_field": 7 }
                },
                "column_relationships": []
            },
            "sales": {
                "primary_key": "sale_id",
                "columns": {
                    "sale_id": { "sdtype": "id" },
                    "shop_id": { "sdtype": "id" },
                    "amount": { "sdtype": "numerical", "range_min": 0, "decimal_places": 2 }
                }
            },
            "pings": {
                "sequence_key": "sale_id",
                "sequence_index": "at",
                "columns": {
                    "sale_id": { "sdtype": "id" },
                    "at": { "sdtype": "datetime", "datetime_format": "%H:%M" },
                    "lat": { "sdtype": "latitude" },
                    "lon": { "sdtype": "longitude" }
                },
                "column_relationships": [
                    { "type": "gps", "column_names": ["lat", "lon"] }
                ]
            }
        },
        "relationships": [
            { "parent_table_name": "shops", "parent_primary_key": "shop_id",
              "child_table_name": "sales", "child_foreign_key": "shop_id" },
            { "parent_table_name": "sales", "parent_primary_key": "sale_id",
              "child_table_name": "pings", "child_foreign_key": "sale_id" }
        ]
    }"#;

    fn example() -> Metadata {
        Metadata::from_json(EXAMPLE).unwrap()
    }

    fn problem_text(metadata: &Metadata) -> String {
        metadata.validate().unwrap_err().to_string()
    }

    #[test]
    fn example_parses_and_validates() {
        let metadata = example();
        metadata.validate().unwrap();
        let shops = metadata.table("shops").unwrap();
        assert_eq!(shops.primary_key.as_deref(), Some("shop_id"));
        assert_eq!(
            shops.columns["owner_email"].sdtype,
            Sdtype::Semantic("email".into())
        );
        assert_eq!(
            shops.columns["size"].range_value_labels(),
            Some(vec!["small".to_string(), "large".to_string()])
        );
        let pings = metadata.table("pings").unwrap();
        assert_eq!(pings.sequence_key.as_deref(), Some("sale_id"));
        assert_eq!(pings.column_relationships[0].kind, "gps");
    }

    #[test]
    fn json_round_trip_is_lossless_including_unknown_properties() {
        let metadata = example();
        let back = Metadata::from_json(&metadata.to_json().unwrap()).unwrap();
        assert_eq!(metadata, back);
        let written: JsonValue = serde_json::from_str(&metadata.to_json().unwrap()).unwrap();
        let original: JsonValue = serde_json::from_str(EXAMPLE).unwrap();
        assert_eq!(
            written["tables"]["shops"]["columns"]["custom_property"]["future_field"],
            original["tables"]["shops"]["columns"]["custom_property"]["future_field"]
        );
        assert_eq!(written["METADATA_SPEC_VERSION"], "V2");
    }

    #[test]
    fn json_round_trip_keeps_table_and_column_order() {
        let metadata = example();
        let back = Metadata::from_json(&metadata.to_json().unwrap()).unwrap();
        let names: Vec<&String> = back.tables.keys().collect();
        assert_eq!(names, vec!["shops", "sales", "pings"]);
        let columns: Vec<&String> = back.tables["shops"].columns.keys().collect();
        assert_eq!(columns[0], "shop_id");
        assert_eq!(columns[1], "owner_email");
    }

    #[test]
    fn composite_keys_get_a_clear_error() {
        let text = r#"{"METADATA_SPEC_VERSION":"V2","relationships":[],
            "tables":{"t":{"primary_key":["a","b"],"columns":{"a":{"sdtype":"id"},"b":{"sdtype":"id"}}}}}"#;
        let error = Metadata::from_json(text).unwrap_err().to_string();
        assert!(error.contains("composite keys"), "{error}");
    }

    #[test]
    fn wrong_version_is_reported() {
        let mut metadata = example();
        metadata.spec_version = "V1".into();
        assert!(problem_text(&metadata).contains("METADATA_SPEC_VERSION"));
    }

    #[test]
    fn validate_reports_every_problem_at_once() {
        let mut metadata = example();
        let shops = metadata.tables.get_mut("shops").unwrap();
        shops.primary_key = Some("nope".into());
        shops
            .columns
            .insert("when".into(), ColumnMeta::new(Sdtype::Datetime));
        let text = problem_text(&metadata);
        assert!(text.contains("primary key 'nope'"), "{text}");
        assert!(text.contains("needs a datetime_format"), "{text}");
    }

    #[test]
    fn primary_key_must_be_id_or_semantic() {
        let mut metadata = example();
        metadata.tables.get_mut("sales").unwrap().primary_key = Some("amount".into());
        assert!(problem_text(&metadata).contains("expected id or a semantic type"));
    }

    #[test]
    fn sequence_index_must_be_continuous_and_distinct() {
        let mut metadata = example();
        metadata.tables.get_mut("pings").unwrap().sequence_index = Some("lat".into());
        assert!(problem_text(&metadata).contains("must be numerical or datetime"));

        let mut metadata = example();
        let pings = metadata.tables.get_mut("pings").unwrap();
        pings.columns.insert("at".into(), ColumnMeta::numerical());
        pings.primary_key = Some("at".into());
        assert!(problem_text(&metadata).contains("both primary key and sequence index"));
    }

    #[test]
    fn numeric_properties_are_checked() {
        let mut metadata = example();
        let mut amount = ColumnMeta::numerical();
        amount.range_min = Some(json!(5));
        amount.range_max = Some(json!(1));
        amount.decimal_places = Some(-1);
        metadata.update_column("sales", "amount", amount).unwrap();
        let text = problem_text(&metadata);
        assert!(text.contains("range_min is above range_max"), "{text}");
        assert!(text.contains("decimal_places"), "{text}");
    }

    #[test]
    fn invalid_regex_and_high_cardinality_conflict_are_reported() {
        let mut metadata = example();
        let mut id = ColumnMeta::id();
        id.regex_format = Some("[".into());
        metadata.update_column("sales", "sale_id", id).unwrap();
        let mut size = ColumnMeta::ordinal(vec!["a".into()]);
        size.high_cardinality = Some(true);
        metadata.update_column("shops", "size", size).unwrap();
        let text = problem_text(&metadata);
        assert!(text.contains("regex_format is invalid"), "{text}");
        assert!(text.contains("high_cardinality"), "{text}");
    }

    #[test]
    fn column_relationships_are_checked() {
        let mut metadata = example();
        let pings = metadata.tables.get_mut("pings").unwrap();
        pings.column_relationships[0].column_names = vec!["lat".into()];
        pings.column_relationships.push(ColumnRelationship {
            kind: "mystery".into(),
            column_names: vec!["ghost".into()],
        });
        let text = problem_text(&metadata);
        assert!(text.contains("one latitude and one longitude"), "{text}");
        assert!(text.contains("unknown column relationship type"), "{text}");
        assert!(text.contains("unknown column 'ghost'"), "{text}");
    }

    #[test]
    fn relationships_are_checked() {
        let mut metadata = example();
        metadata.relationships.push(Relationship {
            parent_table_name: "ghost".into(),
            parent_primary_key: "x".into(),
            child_table_name: "sales".into(),
            child_foreign_key: "missing".into(),
        });
        let text = problem_text(&metadata);
        assert!(text.contains("unknown parent table 'ghost'"), "{text}");
        assert!(text.contains("unknown foreign key 'missing'"), "{text}");
    }

    #[test]
    fn relationship_key_must_be_the_parent_primary_key() {
        let mut metadata = example();
        metadata.relationships[0].parent_primary_key = "owner_email".into();
        assert!(problem_text(&metadata).contains("isn't the primary key"));
    }

    #[test]
    fn self_reference_and_cycles_are_rejected() {
        let mut metadata = example();
        metadata.relationships.push(Relationship {
            parent_table_name: "sales".into(),
            parent_primary_key: "sale_id".into(),
            child_table_name: "sales".into(),
            child_foreign_key: "shop_id".into(),
        });
        assert!(problem_text(&metadata).contains("refers to itself"));

        let mut metadata = example();
        metadata
            .tables
            .get_mut("shops")
            .unwrap()
            .columns
            .insert("best_sale".into(), ColumnMeta::id());
        metadata.relationships.push(Relationship {
            parent_table_name: "sales".into(),
            parent_primary_key: "sale_id".into(),
            child_table_name: "shops".into(),
            child_foreign_key: "best_sale".into(),
        });
        assert!(problem_text(&metadata).contains("cycle"));
    }

    #[test]
    fn parents_come_first() {
        let metadata = example();
        assert_eq!(
            metadata.parents_first_order().unwrap(),
            vec!["shops", "sales", "pings"]
        );
        assert_eq!(metadata.children_of("shops").len(), 1);
        assert_eq!(metadata.parents_of("pings").len(), 1);
        assert!(metadata.parents_of("shops").is_empty());
    }

    #[test]
    fn only_table_requires_exactly_one() {
        assert!(example().only_table().is_err());
        let single = Metadata::single(
            "t",
            TableMeta {
                columns: [("a".to_string(), ColumnMeta::numerical())]
                    .into_iter()
                    .collect(),
                ..TableMeta::default()
            },
        );
        assert_eq!(single.only_table().unwrap().0, "t");
    }

    #[test]
    fn sensitivity_defaults_to_true_for_semantic_columns() {
        assert!(ColumnMeta::semantic("email").is_sensitive());
        let mut city = ColumnMeta::semantic("city");
        city.pii = Some(false);
        assert!(!city.is_sensitive());
        assert!(!ColumnMeta::numerical().is_sensitive());
    }

    fn small_dataset() -> (Metadata, Dataset) {
        let metadata = Metadata::from_json(
            r#"{"METADATA_SPEC_VERSION":"V2",
            "tables":{
              "p":{"primary_key":"id","columns":{"id":{"sdtype":"id"},"n":{"sdtype":"numerical"}}},
              "c":{"primary_key":"cid","columns":{"cid":{"sdtype":"id"},"id":{"sdtype":"id"}}}
            },
            "relationships":[{"parent_table_name":"p","parent_primary_key":"id",
                              "child_table_name":"c","child_foreign_key":"id"}]}"#,
        )
        .unwrap();
        let mut data = Dataset::new();
        data.insert(
            "p".into(),
            Table::new(vec![
                Column::string("id", vec![Some("a".into()), Some("b".into())]),
                Column::string("n", vec![Some("1".into()), Some("2".into())]),
            ])
            .unwrap(),
        );
        data.insert(
            "c".into(),
            Table::new(vec![
                Column::string("cid", vec![Some("x".into()), Some("y".into())]),
                Column::string("id", vec![Some("a".into()), None]),
            ])
            .unwrap(),
        );
        (metadata, data)
    }

    #[test]
    fn valid_data_passes_and_null_foreign_keys_are_allowed() {
        let (metadata, data) = small_dataset();
        metadata.validate_data(&data).unwrap();
    }

    #[test]
    fn repeated_primary_keys_and_orphans_are_reported() {
        let (metadata, mut data) = small_dataset();
        data.insert(
            "p".into(),
            Table::new(vec![
                Column::string("id", vec![Some("a".into()), Some("a".into())]),
                Column::string("n", vec![Some("1".into()), Some("2".into())]),
            ])
            .unwrap(),
        );
        data.insert(
            "c".into(),
            Table::new(vec![
                Column::string("cid", vec![Some("x".into()), None]),
                Column::string("id", vec![Some("zzz".into()), None]),
            ])
            .unwrap(),
        );
        let text = metadata.validate_data(&data).unwrap_err().to_string();
        assert!(text.contains("key 'id' has repeated values"), "{text}");
        assert!(text.contains("key 'cid' has missing values"), "{text}");
        assert!(
            text.contains("1 value(s) in 'c.id' have no matching row"),
            "{text}"
        );
    }

    #[test]
    fn bad_values_and_mismatched_tables_are_reported() {
        let (metadata, mut data) = small_dataset();
        data.insert(
            "p".into(),
            Table::new(vec![
                Column::string("id", vec![Some("a".into())]),
                Column::string("n", vec![Some("many".into())]),
            ])
            .unwrap(),
        );
        data.insert("extra".into(), Table::default());
        data.shift_remove("c");
        let text = metadata.validate_data(&data).unwrap_err().to_string();
        assert!(text.contains("'many' is not a valid number"), "{text}");
        assert!(
            text.contains("'extra' is in the data but not in the metadata"),
            "{text}"
        );
        assert!(
            text.contains("'c' is in the metadata but not in the data"),
            "{text}"
        );
    }

    #[test]
    fn conform_converts_each_type_and_checks_columns() {
        let meta = Metadata::from_json(
            r#"{"METADATA_SPEC_VERSION":"V2","relationships":[],"tables":{"t":{"columns":{
                "n":{"sdtype":"numerical"},"b":{"sdtype":"boolean"},
                "d":{"sdtype":"datetime","datetime_format":"%Y-%m-%d"},
                "c":{"sdtype":"categorical"},"i":{"sdtype":"id"}}}}}"#,
        )
        .unwrap();
        let meta = meta.table("t").unwrap();
        let raw = Table::read_csv_from(
            "n,b,d,c,i\n1.5,yes,2021-01-01,x,007\n,,,,\n".as_bytes(),
            "t",
        )
        .unwrap();
        let table = raw.conform(meta).unwrap();
        assert_eq!(
            table.column("n").unwrap().data,
            ColumnData::Num(vec![Some(1.5), None])
        );
        assert_eq!(
            table.column("b").unwrap().data,
            ColumnData::Bool(vec![Some(true), None])
        );
        assert_eq!(
            table.column("d").unwrap().data,
            ColumnData::Time(vec![Some(1_609_459_200_000_000), None])
        );
        assert_eq!(
            table.column("i").unwrap().data,
            ColumnData::Str(vec![Some("007".into()), None])
        );

        let missing = raw.select(&["n"]).unwrap();
        assert!(missing.conform(meta).is_err());
        let extra =
            Table::read_csv_from("n,b,d,c,i,z\n1,yes,2021-01-01,x,1,q\n".as_bytes(), "t").unwrap();
        assert!(extra.conform(meta).is_err());
    }
}
