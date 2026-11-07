//! A small columnar table type with CSV input and output.
//!
//! CSV files load as raw text, so values like `007` survive until the metadata
//! says how to read them. [`Table::conform`] then gives each column its type.

use std::io::{Read, Write};
use std::path::Path;

use chrono::format::{Parsed, StrftimeItems};
use chrono::{DateTime, NaiveDate, NaiveDateTime, NaiveTime};
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{Result, SynthError};
use crate::metadata::{ColumnMeta, Sdtype, TableMeta};

/// A set of named tables.
pub type Dataset = IndexMap<String, Table>;

/// Default format for datetime values when the metadata doesn't give one.
pub const DEFAULT_DATETIME_FORMAT: &str = "%Y-%m-%d %H:%M:%S";

/// A single cell value.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Value {
    Null,
    Num(f64),
    Bool(bool),
    Str(String),
    /// Microseconds since the Unix epoch.
    Time(i64),
}

/// The values of one column.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ColumnData {
    Num(Vec<Option<f64>>),
    Bool(Vec<Option<bool>>),
    Str(Vec<Option<String>>),
    /// Microseconds since the Unix epoch.
    Time(Vec<Option<i64>>),
}

impl ColumnData {
    pub fn len(&self) -> usize {
        match self {
            ColumnData::Num(v) => v.len(),
            ColumnData::Bool(v) => v.len(),
            ColumnData::Str(v) => v.len(),
            ColumnData::Time(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// True if the value at `row` is missing.
    pub fn is_null(&self, row: usize) -> bool {
        match self {
            ColumnData::Num(v) => v[row].is_none(),
            ColumnData::Bool(v) => v[row].is_none(),
            ColumnData::Str(v) => v[row].is_none(),
            ColumnData::Time(v) => v[row].is_none(),
        }
    }

    /// The number of missing values.
    pub fn null_count(&self) -> usize {
        (0..self.len()).filter(|&row| self.is_null(row)).count()
    }

    /// The value at `row`.
    pub fn get(&self, row: usize) -> Value {
        match self {
            ColumnData::Num(v) => v[row].map_or(Value::Null, Value::Num),
            ColumnData::Bool(v) => v[row].map_or(Value::Null, Value::Bool),
            ColumnData::Str(v) => v[row].clone().map_or(Value::Null, Value::Str),
            ColumnData::Time(v) => v[row].map_or(Value::Null, Value::Time),
        }
    }

    /// A column holding only the given rows, in the given order.
    pub fn take(&self, rows: &[usize]) -> ColumnData {
        match self {
            ColumnData::Num(v) => ColumnData::Num(rows.iter().map(|&r| v[r]).collect()),
            ColumnData::Bool(v) => ColumnData::Bool(rows.iter().map(|&r| v[r]).collect()),
            ColumnData::Str(v) => ColumnData::Str(rows.iter().map(|&r| v[r].clone()).collect()),
            ColumnData::Time(v) => ColumnData::Time(rows.iter().map(|&r| v[r]).collect()),
        }
    }

    /// Text form of the value at `row`, or `None` if missing. Datetimes use `format`.
    pub fn text(&self, row: usize, format: Option<&str>) -> Option<String> {
        match self {
            ColumnData::Num(v) => v[row].map(format_number),
            ColumnData::Bool(v) => v[row].map(|b| b.to_string()),
            ColumnData::Str(v) => v[row].clone(),
            ColumnData::Time(v) => {
                v[row].map(|t| format_datetime(t, format.unwrap_or(DEFAULT_DATETIME_FORMAT)))
            }
        }
    }

    /// The values as numbers. Datetimes become seconds since the epoch and
    /// booleans become 0 or 1. Returns `None` for text columns.
    pub fn as_numbers(&self) -> Option<Vec<Option<f64>>> {
        match self {
            ColumnData::Num(v) => Some(v.clone()),
            ColumnData::Bool(v) => Some(
                v.iter()
                    .map(|o| o.map(|b| f64::from(u8::from(b))))
                    .collect(),
            ),
            ColumnData::Time(v) => Some(v.iter().map(|o| o.map(micros_to_seconds)).collect()),
            ColumnData::Str(_) => None,
        }
    }

    /// Discrete labels for each row, with `None` for missing values. Works for
    /// every column type, so numbers can be treated as categories.
    pub fn as_labels(&self) -> Vec<Option<String>> {
        (0..self.len()).map(|row| self.text(row, None)).collect()
    }
}

/// Converts microseconds since the epoch to seconds.
pub fn micros_to_seconds(micros: i64) -> f64 {
    micros as f64 / 1_000_000.0
}

/// Converts seconds since the epoch to microseconds.
pub fn seconds_to_micros(seconds: f64) -> i64 {
    (seconds * 1_000_000.0).round() as i64
}

/// A named column.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Column {
    pub name: String,
    pub data: ColumnData,
}

impl Column {
    pub fn new(name: impl Into<String>, data: ColumnData) -> Self {
        Self {
            name: name.into(),
            data,
        }
    }

    pub fn num(name: impl Into<String>, values: Vec<Option<f64>>) -> Self {
        Self::new(name, ColumnData::Num(values))
    }

    pub fn string(name: impl Into<String>, values: Vec<Option<String>>) -> Self {
        Self::new(name, ColumnData::Str(values))
    }

    pub fn boolean(name: impl Into<String>, values: Vec<Option<bool>>) -> Self {
        Self::new(name, ColumnData::Bool(values))
    }

    pub fn time(name: impl Into<String>, values: Vec<Option<i64>>) -> Self {
        Self::new(name, ColumnData::Time(values))
    }
}

/// A table of equal-length columns.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Table {
    columns: Vec<Column>,
    rows: usize,
}

impl Table {
    /// Builds a table, checking that columns have equal lengths and unique names.
    pub fn new(columns: Vec<Column>) -> Result<Self> {
        let rows = columns.first().map_or(0, |c| c.data.len());
        for column in &columns {
            if column.data.len() != rows {
                return Err(SynthError::Data(format!(
                    "column '{}' has {} rows, expected {rows}",
                    column.name,
                    column.data.len()
                )));
            }
        }
        for (index, column) in columns.iter().enumerate() {
            if columns[..index].iter().any(|c| c.name == column.name) {
                return Err(SynthError::Data(format!(
                    "column name '{}' appears more than once",
                    column.name
                )));
            }
        }
        Ok(Self { columns, rows })
    }

    pub fn nrows(&self) -> usize {
        self.rows
    }

    pub fn ncols(&self) -> usize {
        self.columns.len()
    }

    pub fn columns(&self) -> &[Column] {
        &self.columns
    }

    pub fn column_names(&self) -> Vec<&str> {
        self.columns.iter().map(|c| c.name.as_str()).collect()
    }

    /// The named column, if present.
    pub fn get(&self, name: &str) -> Option<&Column> {
        self.columns.iter().find(|c| c.name == name)
    }

    /// The named column, or an error naming it.
    pub fn column(&self, name: &str) -> Result<&Column> {
        self.get(name)
            .ok_or_else(|| SynthError::UnknownColumn(name.to_string()))
    }

    /// Adds a column, or replaces the column with the same name.
    pub fn set_column(&mut self, column: Column) -> Result<()> {
        if !self.columns.is_empty() && column.data.len() != self.rows {
            return Err(SynthError::Data(format!(
                "column '{}' has {} rows, expected {}",
                column.name,
                column.data.len(),
                self.rows
            )));
        }
        self.rows = column.data.len();
        if let Some(existing) = self.columns.iter_mut().find(|c| c.name == column.name) {
            *existing = column;
        } else {
            self.columns.push(column);
        }
        Ok(())
    }

    /// Removes a column and returns it.
    pub fn remove_column(&mut self, name: &str) -> Result<Column> {
        let index = self
            .columns
            .iter()
            .position(|c| c.name == name)
            .ok_or_else(|| SynthError::UnknownColumn(name.to_string()))?;
        Ok(self.columns.remove(index))
    }

    /// A table holding only the named columns, in the given order.
    pub fn select(&self, names: &[&str]) -> Result<Table> {
        let columns = names
            .iter()
            .map(|name| self.column(name).cloned())
            .collect::<Result<Vec<_>>>()?;
        Table::new(columns)
    }

    /// A table holding only the given rows, in the given order.
    pub fn take(&self, rows: &[usize]) -> Table {
        Table {
            columns: self
                .columns
                .iter()
                .map(|c| Column::new(c.name.clone(), c.data.take(rows)))
                .collect(),
            rows: rows.len(),
        }
    }

    /// Appends the rows of `other`, which must have the same columns and types.
    pub fn append(&mut self, other: &Table) -> Result<()> {
        if other.columns.is_empty() {
            return Ok(());
        }
        if self.columns.is_empty() {
            *self = other.clone();
            return Ok(());
        }
        for column in &mut self.columns {
            let incoming = other.column(&column.name)?;
            match (&mut column.data, &incoming.data) {
                (ColumnData::Num(a), ColumnData::Num(b)) => a.extend_from_slice(b),
                (ColumnData::Bool(a), ColumnData::Bool(b)) => a.extend_from_slice(b),
                (ColumnData::Str(a), ColumnData::Str(b)) => a.extend_from_slice(b),
                (ColumnData::Time(a), ColumnData::Time(b)) => a.extend_from_slice(b),
                _ => {
                    return Err(SynthError::Data(format!(
                        "column '{}' has a different type in the appended table",
                        column.name
                    )));
                }
            }
        }
        self.rows += other.rows;
        Ok(())
    }

    /// Reads a CSV file. Every column loads as raw text. See [`Table::conform`].
    pub fn read_csv(path: impl AsRef<Path>) -> Result<Table> {
        let path = path.as_ref();
        let display = path.display().to_string();
        let file = std::fs::File::open(path).map_err(|e| SynthError::io(&display, e))?;
        Self::read_csv_from(file, &display)
    }

    /// Reads CSV text from any reader. `label` names the source in error messages.
    pub fn read_csv_from(reader: impl Read, label: &str) -> Result<Table> {
        let csv_error = |message: String| SynthError::Csv {
            path: label.to_string(),
            message,
        };
        let mut csv_reader = csv::ReaderBuilder::new()
            .flexible(false)
            .from_reader(reader);
        let headers = csv_reader
            .headers()
            .map_err(|e| csv_error(e.to_string()))?
            .iter()
            .map(|h| h.trim_start_matches('\u{feff}').to_string())
            .collect::<Vec<_>>();
        if headers.is_empty() {
            return Err(csv_error("the file has no header row".to_string()));
        }
        let mut values: Vec<Vec<Option<String>>> = vec![Vec::new(); headers.len()];
        for record in csv_reader.records() {
            let record = record.map_err(|e| csv_error(e.to_string()))?;
            for (index, field) in record.iter().enumerate() {
                values[index].push(if is_missing_token(field) {
                    None
                } else {
                    Some(field.to_string())
                });
            }
        }
        let columns = headers
            .into_iter()
            .zip(values)
            .map(|(name, data)| Column::string(name, data))
            .collect();
        Table::new(columns).map_err(|e| csv_error(e.to_string()))
    }

    /// Writes a CSV file, formatting datetimes with the metadata when given.
    pub fn write_csv(&self, path: impl AsRef<Path>, meta: Option<&TableMeta>) -> Result<()> {
        let path = path.as_ref();
        let display = path.display().to_string();
        let file = std::fs::File::create(path).map_err(|e| SynthError::io(&display, e))?;
        self.write_csv_to(file, meta, &display)
    }

    /// Writes CSV text to any writer. `label` names the target in error messages.
    pub fn write_csv_to(
        &self,
        writer: impl Write,
        meta: Option<&TableMeta>,
        label: &str,
    ) -> Result<()> {
        let csv_error = |message: String| SynthError::Csv {
            path: label.to_string(),
            message,
        };
        let mut csv_writer = csv::Writer::from_writer(writer);
        csv_writer
            .write_record(self.columns.iter().map(|c| c.name.as_str()))
            .map_err(|e| csv_error(e.to_string()))?;
        let formats: Vec<Option<&str>> = self
            .columns
            .iter()
            .map(|c| {
                meta.and_then(|m| m.columns.get(&c.name))
                    .and_then(|m| m.datetime_format.as_deref())
            })
            .collect();
        for row in 0..self.rows {
            let record = self
                .columns
                .iter()
                .zip(&formats)
                .map(|(c, format)| c.data.text(row, *format).unwrap_or_default());
            csv_writer
                .write_record(record)
                .map_err(|e| csv_error(e.to_string()))?;
        }
        csv_writer.flush().map_err(|e| SynthError::io(label, e))?;
        Ok(())
    }

    /// Returns a copy with each column converted to the type its metadata
    /// requires. Fails if a metadata column is missing, a table column has no
    /// metadata, or a value can't be read as the required type.
    pub fn conform(&self, meta: &TableMeta) -> Result<Table> {
        for column in &self.columns {
            if !meta.columns.contains_key(&column.name) {
                return Err(SynthError::Data(format!(
                    "column '{}' is in the data but not in the metadata",
                    column.name
                )));
            }
        }
        let mut columns = Vec::with_capacity(meta.columns.len());
        for (name, column_meta) in &meta.columns {
            let column = self.get(name).ok_or_else(|| {
                SynthError::Data(format!(
                    "column '{name}' is in the metadata but not in the data"
                ))
            })?;
            columns.push(Column::new(
                name,
                conform_column(name, &column.data, column_meta)?,
            ));
        }
        Table::new(columns)
    }

    /// A SHA-256 fingerprint of the table's names and values. Equal tables give
    /// equal fingerprints across runs and machines.
    pub fn fingerprint(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update((self.rows as u64).to_le_bytes());
        for column in &self.columns {
            hasher.update(column.name.as_bytes());
            hasher.update([0xFF]);
            for row in 0..self.rows {
                match column.data.get(row) {
                    Value::Null => hasher.update([0u8]),
                    Value::Num(v) => {
                        hasher.update([1u8]);
                        hasher.update(v.to_bits().to_le_bytes());
                    }
                    Value::Bool(v) => hasher.update([2u8, u8::from(v)]),
                    Value::Str(v) => {
                        hasher.update([3u8]);
                        hasher.update((v.len() as u64).to_le_bytes());
                        hasher.update(v.as_bytes());
                    }
                    Value::Time(v) => {
                        hasher.update([4u8]);
                        hasher.update(v.to_le_bytes());
                    }
                }
            }
        }
        hasher
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }
}

/// Tokens treated as missing when reading a CSV. `NA` isn't included because it
/// is a real value in some columns, such as country codes.
fn is_missing_token(field: &str) -> bool {
    matches!(field, "" | "NaN" | "nan" | "NULL" | "null")
}

fn conform_column(name: &str, data: &ColumnData, meta: &ColumnMeta) -> Result<ColumnData> {
    let bad_value = |value: &str, wanted: &str| {
        SynthError::Data(format!(
            "column '{name}': '{value}' is not a valid {wanted}"
        ))
    };
    match &meta.sdtype {
        Sdtype::Numerical => match data {
            ColumnData::Num(_) => Ok(data.clone()),
            ColumnData::Str(values) => values
                .iter()
                .map(|value| match value {
                    None => Ok(None),
                    Some(text) => parse_number(text)
                        .map(Some)
                        .ok_or_else(|| bad_value(text, "number")),
                })
                .collect::<Result<Vec<_>>>()
                .map(ColumnData::Num),
            other => other.as_numbers().map(ColumnData::Num).ok_or_else(|| {
                SynthError::Data(format!("column '{name}' can't be read as numbers"))
            }),
        },
        Sdtype::Boolean => match data {
            ColumnData::Bool(_) => Ok(data.clone()),
            other => other
                .as_labels()
                .iter()
                .map(|value| match value {
                    None => Ok(None),
                    Some(text) => parse_bool(text)
                        .map(Some)
                        .ok_or_else(|| bad_value(text, "boolean")),
                })
                .collect::<Result<Vec<_>>>()
                .map(ColumnData::Bool),
        },
        Sdtype::Datetime => {
            let format = meta.datetime_format.as_deref().ok_or_else(|| {
                SynthError::Metadata(format!("datetime column '{name}' needs a datetime_format"))
            })?;
            match data {
                ColumnData::Time(_) => Ok(data.clone()),
                other => other
                    .as_labels()
                    .iter()
                    .map(|value| match value {
                        None => Ok(None),
                        Some(text) => parse_datetime(text, format).map(Some).ok_or_else(|| {
                            bad_value(text, &format!("datetime in format {format}"))
                        }),
                    })
                    .collect::<Result<Vec<_>>>()
                    .map(ColumnData::Time),
            }
        }
        // Categories, keys and PII are kept as text so nothing like 007 is lost.
        _ => Ok(ColumnData::Str(data.as_labels())),
    }
}

/// A stable SHA-256 hex digest of text.
pub fn stable_hash(text: &str) -> String {
    Sha256::digest(text.as_bytes())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// Rounds microseconds to what a datetime format can represent, by formatting
/// and reading back. Values the format can't read back are returned unchanged.
pub fn normalize_datetime(micros: i64, format: &str) -> i64 {
    parse_datetime(&format_datetime(micros, format), format).unwrap_or(micros)
}

/// Reads a finite number, or `None`. Rejects text like `inf` and `nan`.
pub fn parse_number(text: &str) -> Option<f64> {
    text.trim().parse::<f64>().ok().filter(|v| v.is_finite())
}

/// Reads a boolean from common spellings, or `None`.
pub fn parse_bool(text: &str) -> Option<bool> {
    match text.trim().to_ascii_lowercase().as_str() {
        "true" | "t" | "yes" | "y" | "1" => Some(true),
        "false" | "f" | "no" | "n" | "0" => Some(false),
        _ => None,
    }
}

/// Formats a number, writing whole numbers without a decimal point.
pub fn format_number(value: f64) -> String {
    if value.fract() == 0.0 && value.abs() < 1e15 {
        format!("{}", value as i64)
    } else {
        format!("{value}")
    }
}

/// Python's `%f` means 6-digit microseconds; chrono's plain `%f` means 9 digits.
fn chrono_format(format: &str) -> String {
    format.replace("%f", "%6f")
}

/// Reads a datetime as microseconds since the epoch. Formats may omit parts:
/// a missing month or day defaults to 1, a missing time to midnight and a
/// missing date to 1970-01-01.
pub fn parse_datetime(text: &str, format: &str) -> Option<i64> {
    let format = chrono_format(format);
    let text = text.trim();
    if let Ok(full) = NaiveDateTime::parse_from_str(text, &format) {
        return Some(full.and_utc().timestamp_micros());
    }
    let mut parsed = Parsed::new();
    chrono::format::parse(&mut parsed, text, StrftimeItems::new(&format)).ok()?;
    let has_date_part = parsed.year().is_some()
        || parsed.month().is_some()
        || parsed.day().is_some()
        || parsed.ordinal().is_some();
    let date = if has_date_part {
        if parsed.year().is_none() {
            parsed.set_year(1970).ok()?;
        }
        if parsed.ordinal().is_none() {
            if parsed.month().is_none() {
                parsed.set_month(1).ok()?;
            }
            if parsed.day().is_none() {
                parsed.set_day(1).ok()?;
            }
        }
        parsed.to_naive_date().ok()?
    } else {
        NaiveDate::from_ymd_opt(1970, 1, 1)?
    };
    let time = parsed
        .to_naive_time()
        .ok()
        .or_else(|| NaiveTime::from_hms_opt(0, 0, 0))?;
    Some(date.and_time(time).and_utc().timestamp_micros())
}

/// Formats microseconds since the epoch. Out-of-range values format as empty text.
pub fn format_datetime(micros: i64, format: &str) -> String {
    match DateTime::from_timestamp_micros(micros) {
        Some(when) => when.naive_utc().format(&chrono_format(format)).to_string(),
        None => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn csv(text: &str) -> Table {
        Table::read_csv_from(text.as_bytes(), "test").unwrap()
    }

    fn string_values(table: &Table, name: &str) -> Vec<Option<String>> {
        table.column(name).unwrap().data.as_labels()
    }

    #[test]
    fn csv_keeps_raw_text_and_reads_missing_values() {
        let table = csv("id,score\n007,1.5\n008,\n009,NaN\n");
        assert_eq!(table.nrows(), 3);
        assert_eq!(string_values(&table, "id")[0], Some("007".to_string()));
        assert_eq!(table.column("score").unwrap().data.null_count(), 2);
    }

    #[test]
    fn na_is_a_real_value_not_missing() {
        let table = csv("country\nNA\nUS\n");
        assert_eq!(table.column("country").unwrap().data.null_count(), 0);
    }

    #[test]
    fn csv_strips_a_byte_order_mark_from_headers() {
        let table = csv("\u{feff}name\nx\n");
        assert_eq!(table.column_names(), vec!["name"]);
    }

    #[test]
    fn csv_rejects_uneven_rows_and_duplicate_headers() {
        assert!(Table::read_csv_from("a,b\n1\n".as_bytes(), "t").is_err());
        assert!(Table::read_csv_from("a,a\n1,2\n".as_bytes(), "t").is_err());
    }

    #[test]
    fn csv_round_trip_preserves_values_including_quotes() {
        let table = Table::new(vec![
            Column::string("text", vec![Some("a,b \"c\"\nd".into()), None]),
            Column::num("value", vec![Some(2.0), Some(2.5)]),
            Column::boolean("flag", vec![Some(true), None]),
        ])
        .unwrap();
        let mut buffer = Vec::new();
        table.write_csv_to(&mut buffer, None, "mem").unwrap();
        let back = Table::read_csv_from(buffer.as_slice(), "mem").unwrap();
        assert_eq!(string_values(&back, "text"), string_values(&table, "text"));
        assert_eq!(
            string_values(&back, "value"),
            vec![Some("2".to_string()), Some("2.5".to_string())]
        );
        assert_eq!(
            string_values(&back, "flag"),
            vec![Some("true".to_string()), None]
        );
    }

    #[test]
    fn new_rejects_uneven_columns_and_duplicate_names() {
        assert!(
            Table::new(vec![
                Column::num("a", vec![Some(1.0)]),
                Column::num("b", vec![]),
            ])
            .is_err()
        );
        assert!(
            Table::new(vec![
                Column::num("a", vec![Some(1.0)]),
                Column::num("a", vec![Some(1.0)]),
            ])
            .is_err()
        );
    }

    #[test]
    fn take_select_set_and_remove() {
        let mut table = Table::new(vec![
            Column::num("a", vec![Some(1.0), Some(2.0), Some(3.0)]),
            Column::string("b", vec![Some("x".into()), None, Some("z".into())]),
        ])
        .unwrap();
        let picked = table.take(&[2, 0]);
        assert_eq!(picked.nrows(), 2);
        assert_eq!(picked.column("a").unwrap().data.get(0), Value::Num(3.0));

        let only_b = table.select(&["b"]).unwrap();
        assert_eq!(only_b.column_names(), vec!["b"]);
        assert!(table.select(&["missing"]).is_err());

        assert!(table.set_column(Column::num("c", vec![None])).is_err());
        table
            .set_column(Column::num("a", vec![None, None, None]))
            .unwrap();
        assert_eq!(table.ncols(), 2);
        assert_eq!(table.column("a").unwrap().data.null_count(), 3);

        table.remove_column("a").unwrap();
        assert!(table.get("a").is_none());
        assert!(table.remove_column("a").is_err());
    }

    #[test]
    fn append_requires_matching_types() {
        let mut a = Table::new(vec![Column::num("x", vec![Some(1.0)])]).unwrap();
        let b = Table::new(vec![Column::num("x", vec![Some(2.0)])]).unwrap();
        a.append(&b).unwrap();
        assert_eq!(a.nrows(), 2);
        let c = Table::new(vec![Column::string("x", vec![None])]).unwrap();
        assert!(a.append(&c).is_err());
        let mut empty = Table::default();
        empty.append(&b).unwrap();
        assert_eq!(empty.nrows(), 1);
        // Appending a table with no columns at all changes nothing.
        empty.append(&Table::default()).unwrap();
        assert_eq!(empty.nrows(), 1);
    }

    #[test]
    fn parse_number_rejects_non_finite_text() {
        assert_eq!(parse_number(" 1.5 "), Some(1.5));
        assert_eq!(parse_number("-2e3"), Some(-2000.0));
        assert_eq!(parse_number("inf"), None);
        assert_eq!(parse_number("nan"), None);
        assert_eq!(parse_number("1,000"), None);
    }

    #[test]
    fn format_number_writes_whole_numbers_plainly() {
        assert_eq!(format_number(3.0), "3");
        assert_eq!(format_number(-3.5), "-3.5");
        assert_eq!(format_number(1e20), "100000000000000000000");
    }

    #[test]
    fn datetime_parses_common_formats() {
        let day = 1_609_459_200_000_000; // 2021-01-01 UTC
        assert_eq!(parse_datetime("2021-01-01", "%Y-%m-%d"), Some(day));
        assert_eq!(
            parse_datetime("2021-01-01 00:00:10", "%Y-%m-%d %H:%M:%S"),
            Some(day + 10_000_000)
        );
        assert_eq!(parse_datetime("01 Jan 2021", "%d %b %Y"), Some(day));
        assert_eq!(parse_datetime("2021-01", "%Y-%m"), Some(day));
        assert_eq!(parse_datetime("2021", "%Y"), Some(day));
        assert_eq!(parse_datetime("not a date", "%Y-%m-%d"), None);
    }

    #[test]
    fn datetime_supports_time_only_and_microseconds() {
        assert_eq!(parse_datetime("00:00:01", "%H:%M:%S"), Some(1_000_000));
        assert_eq!(
            parse_datetime("00:00:01.500000", "%H:%M:%S.%f"),
            Some(1_500_000)
        );
        assert_eq!(format_datetime(1_500_000, "%H:%M:%S.%f"), "00:00:01.500000");
    }

    #[test]
    fn datetime_handles_dates_before_the_epoch() {
        let micros = parse_datetime("1969-12-31", "%Y-%m-%d").unwrap();
        assert_eq!(micros, -86_400_000_000);
        assert_eq!(format_datetime(micros, "%Y-%m-%d"), "1969-12-31");
    }

    #[test]
    fn normalizing_rounds_to_the_format() {
        let day = parse_datetime("2021-06-15", "%Y-%m-%d").unwrap();
        assert_eq!(normalize_datetime(day + 3_600_000_000, "%Y-%m-%d"), day);
        let stamp = 1_500_000;
        assert_eq!(normalize_datetime(stamp, "%H:%M:%S.%f"), stamp);
    }

    #[test]
    fn stable_hash_matches_a_published_vector() {
        assert_eq!(
            stable_hash("abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn datetime_round_trips() {
        let format = "%Y-%m-%d %H:%M:%S";
        let micros = parse_datetime("2024-02-29 13:14:15", format).unwrap();
        assert_eq!(format_datetime(micros, format), "2024-02-29 13:14:15");
    }

    #[test]
    fn fingerprint_is_stable_and_sensitive() {
        let a = Table::new(vec![Column::num("x", vec![Some(1.0), None])]).unwrap();
        let b = Table::new(vec![Column::num("x", vec![Some(1.0), None])]).unwrap();
        let different_value = Table::new(vec![Column::num("x", vec![Some(2.0), None])]).unwrap();
        let different_name = Table::new(vec![Column::num("y", vec![Some(1.0), None])]).unwrap();
        assert_eq!(a.fingerprint(), b.fingerprint());
        assert_eq!(a.fingerprint().len(), 64);
        assert_ne!(a.fingerprint(), different_value.fingerprint());
        assert_ne!(a.fingerprint(), different_name.fingerprint());
    }

    #[test]
    fn fingerprint_separates_string_boundaries() {
        let a = Table::new(vec![Column::string(
            "x",
            vec![Some("ab".into()), Some("c".into())],
        )])
        .unwrap();
        let b = Table::new(vec![Column::string(
            "x",
            vec![Some("a".into()), Some("bc".into())],
        )])
        .unwrap();
        assert_ne!(a.fingerprint(), b.fingerprint());
    }
}
