//! Turns a table into numeric columns for a model, and back.
//!
//! Modeled columns become [`EncodedColumn`]s. Keys and sensitive columns aren't
//! modeled: they're generated at the end, once the final row count is known.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;
use synthroute_core::table::{
    micros_to_seconds, normalize_datetime, parse_datetime, seconds_to_micros, stable_hash,
};
use synthroute_core::{
    Column, ColumnData, ColumnMeta, Result, Sdtype, SynthError, SynthRng, Table, TableMeta, Value,
};

use crate::transforms::{
    CategoryIndex, DeclaredFormat, FormatOptions, IdGenerator, NumericFormatter, PiiGenerator,
    fill_missing,
};

/// Prefix for an indicator column that records a column's missing values. The
/// spelling follows the 2016 thesis's naming scheme, section 4.4.
const MISSING_PREFIX: &str = "?";

/// Options for building a processor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProcessorOptions {
    pub format: FormatOptions,
    pub locales: Vec<String>,
    /// Sensitive columns to replace with a stable one-to-one mapping of fake
    /// values, which keeps their frequencies and links to other columns.
    pub pseudo_anonymized: BTreeSet<String>,
    /// Columns set by the caller rather than modeled or generated: foreign keys and
    /// sequence keys.
    pub external: BTreeSet<String>,
}

impl Default for ProcessorOptions {
    fn default() -> Self {
        Self {
            format: FormatOptions::default(),
            locales: vec!["en_US".to_string()],
            pseudo_anonymized: BTreeSet::new(),
            external: BTreeSet::new(),
        }
    }
}

/// What a numeric column of a model represents.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum EncodedKind {
    Continuous,
    /// Values are category positions. `shares` gives each category's share of the data.
    /// `ordered` means positions have a meaningful order that must be kept.
    Discrete {
        shares: Vec<f64>,
        ordered: bool,
    },
}

impl EncodedKind {
    /// The number of categories of a discrete column.
    pub fn categories(&self) -> Option<usize> {
        match self {
            EncodedKind::Continuous => None,
            EncodedKind::Discrete { shares, .. } => Some(shares.len()),
        }
    }
}

/// A numeric column for a model.
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedColumn {
    pub name: String,
    pub kind: EncodedKind,
    pub values: Vec<f64>,
}

/// All numeric columns for a model.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Encoded {
    pub columns: Vec<EncodedColumn>,
    pub rows: usize,
}

/// A requested value for an encoded column.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EncodedCondition {
    /// An exact number.
    Point(f64),
    /// A category position.
    Category(usize),
}

/// The original type of a discrete column.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
enum LabelType {
    Text,
    Boolean,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
enum ColumnPlan {
    Continuous {
        name: String,
        /// The format, for a datetime column.
        datetime_format: Option<String>,
        formatter: NumericFormatter,
        /// Shares of present and missing rows, if any are missing.
        missing_shares: Option<Vec<f64>>,
    },
    Discrete {
        name: String,
        index: CategoryIndex,
        label_type: LabelType,
        /// True for an ordinal column, whose order must be kept.
        ordered: bool,
        /// For a pseudo-anonymized column: hash of each real value to its fake value.
        /// Real values aren't stored.
        pseudo_map: Option<BTreeMap<String, String>>,
    },
    Key {
        name: String,
        generator: IdGenerator,
        unique: bool,
        null_share: f64,
    },
    Fake {
        name: String,
        generator: PiiGenerator,
        unique: bool,
        null_share: f64,
    },
    External {
        name: String,
    },
}

/// Fitted encoding for one table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TableProcessor {
    plans: Vec<ColumnPlan>,
}

fn json_number(value: &Option<JsonValue>) -> Option<f64> {
    match value.as_ref()? {
        JsonValue::Number(number) => number.as_f64(),
        JsonValue::String(text) => text.trim().parse().ok(),
        _ => None,
    }
}

fn null_share(data: &ColumnData) -> f64 {
    if data.is_empty() {
        0.0
    } else {
        data.null_count() as f64 / data.len() as f64
    }
}

/// The bounds and precision a column's metadata declares. Datetime bounds are in
/// seconds, read in the column's own format.
pub(crate) fn declared_format(meta: &ColumnMeta) -> DeclaredFormat {
    match &meta.datetime_format {
        Some(format) => DeclaredFormat {
            min: declared_seconds(&meta.range_min, format),
            max: declared_seconds(&meta.range_max, format),
            decimals: None,
        },
        None => DeclaredFormat {
            min: json_number(&meta.range_min),
            max: json_number(&meta.range_max),
            decimals: meta.decimal_places.map(|places| places.max(0) as u32),
        },
    }
}

/// Reads a declared datetime bound in the column's format, as seconds.
fn declared_seconds(value: &Option<JsonValue>, format: &str) -> Option<f64> {
    match value.as_ref()? {
        JsonValue::String(text) => parse_datetime(text, format).map(micros_to_seconds),
        JsonValue::Number(number) => number.as_f64(),
        _ => None,
    }
}

impl TableProcessor {
    /// Learns an encoding. `table` must already conform to `meta`.
    pub fn fit(
        table: &Table,
        meta: &TableMeta,
        options: &ProcessorOptions,
        seed: u64,
    ) -> Result<Self> {
        let mut plans = Vec::with_capacity(meta.columns.len());
        for (name, column_meta) in &meta.columns {
            let data = &table.column(name)?.data;
            let is_primary = meta.primary_key.as_deref() == Some(name);
            let is_unique_key = is_primary || meta.alternate_keys.iter().any(|key| key == name);
            let plan = if options.external.contains(name) {
                ColumnPlan::External { name: name.clone() }
            } else {
                plan_column(name, data, column_meta, is_unique_key, options, seed)?
            };
            plans.push(plan);
        }
        Ok(Self { plans })
    }

    /// Encodes the modeled columns of a table. Missing numbers are filled from the
    /// column's present values, with an indicator column recording where they were.
    pub fn encode(&self, table: &Table, seed: u64) -> Result<Encoded> {
        let mut columns = Vec::new();
        for (position, plan) in self.plans.iter().enumerate() {
            match plan {
                ColumnPlan::Continuous {
                    name,
                    missing_shares,
                    ..
                } => {
                    let numbers = table.column(name)?.data.as_numbers().ok_or_else(|| {
                        SynthError::Data(format!("column '{name}' isn't numeric"))
                    })?;
                    if let Some(shares) = missing_shares {
                        columns.push(EncodedColumn {
                            name: format!("{MISSING_PREFIX}{name}"),
                            kind: EncodedKind::Discrete {
                                shares: shares.clone(),
                                ordered: false,
                            },
                            values: missing_indicator_values(&numbers),
                        });
                    }
                    let mut rng = SynthRng::keyed_path(seed, "encode-missing", &[position as u64]);
                    columns.push(EncodedColumn {
                        name: name.clone(),
                        kind: EncodedKind::Continuous,
                        values: fill_missing(&numbers, &mut rng),
                    });
                }
                ColumnPlan::Discrete {
                    name,
                    index,
                    pseudo_map,
                    ordered,
                    ..
                } => {
                    let labels = table.column(name)?.data.as_labels();
                    let values = labels
                        .iter()
                        .map(|label| {
                            let mapped = match (pseudo_map, label) {
                                (Some(map), Some(text)) => map.get(&stable_hash(text)).cloned(),
                                _ => label.clone(),
                            };
                            index.position_or_common(&mapped) as f64
                        })
                        .collect();
                    columns.push(EncodedColumn {
                        name: name.clone(),
                        kind: EncodedKind::Discrete {
                            shares: index.shares().to_vec(),
                            ordered: *ordered,
                        },
                        values,
                    });
                }
                ColumnPlan::Key { .. } | ColumnPlan::Fake { .. } | ColumnPlan::External { .. } => {}
            }
        }
        Ok(Encoded {
            columns,
            rows: table.nrows(),
        })
    }

    /// Names and kinds of the encoded columns, without needing any data.
    pub fn encoded_schema(&self) -> Vec<(String, EncodedKind)> {
        let mut schema = Vec::new();
        for plan in &self.plans {
            match plan {
                ColumnPlan::Continuous {
                    name,
                    missing_shares,
                    ..
                } => {
                    if let Some(shares) = missing_shares {
                        schema.push((
                            format!("{MISSING_PREFIX}{name}"),
                            EncodedKind::Discrete {
                                shares: shares.clone(),
                                ordered: false,
                            },
                        ));
                    }
                    schema.push((name.clone(), EncodedKind::Continuous));
                }
                ColumnPlan::Discrete {
                    name,
                    index,
                    ordered,
                    ..
                } => {
                    schema.push((
                        name.clone(),
                        EncodedKind::Discrete {
                            shares: index.shares().to_vec(),
                            ordered: *ordered,
                        },
                    ));
                }
                _ => {}
            }
        }
        schema
    }

    /// Reverses [`TableProcessor::encode`]. Output holds only the modeled columns.
    pub fn decode(&self, encoded: &Encoded) -> Result<Table> {
        let by_name: BTreeMap<&str, &EncodedColumn> = encoded
            .columns
            .iter()
            .map(|c| (c.name.as_str(), c))
            .collect();
        let lookup = |name: &str| {
            by_name.get(name).copied().ok_or_else(|| {
                SynthError::Data(format!("the model didn't produce column '{name}'"))
            })
        };
        let mut columns = Vec::new();
        for plan in &self.plans {
            match plan {
                ColumnPlan::Continuous {
                    name,
                    datetime_format,
                    formatter,
                    missing_shares,
                } => {
                    let values = &lookup(name)?.values;
                    let missing = match missing_shares {
                        Some(_) => Some(&lookup(&format!("{MISSING_PREFIX}{name}"))?.values),
                        None => None,
                    };
                    let present =
                        |row: usize| missing.is_none_or(|m| m[row].round() != MISSING_POSITION);
                    columns.push(match datetime_format {
                        Some(format) => Column::time(
                            name,
                            values
                                .iter()
                                .enumerate()
                                .map(|(row, value)| {
                                    present(row).then(|| {
                                        normalize_datetime(
                                            seconds_to_micros(formatter.apply(*value)),
                                            format,
                                        )
                                    })
                                })
                                .collect(),
                        ),
                        None => Column::num(
                            name,
                            values
                                .iter()
                                .enumerate()
                                .map(|(row, value)| present(row).then(|| formatter.apply(*value)))
                                .collect(),
                        ),
                    });
                }
                ColumnPlan::Discrete {
                    name,
                    index,
                    label_type,
                    ..
                } => {
                    let labels = lookup(name)?
                        .values
                        .iter()
                        .map(|value| index.label(value.round().max(0.0) as usize));
                    columns.push(match label_type {
                        LabelType::Text => Column::string(name, labels.collect()),
                        LabelType::Boolean => Column::boolean(
                            name,
                            labels
                                .map(|label| {
                                    label.and_then(|text| synthroute_core::table::parse_bool(&text))
                                })
                                .collect(),
                        ),
                    });
                }
                _ => {}
            }
        }
        if columns.is_empty() {
            return Ok(Table::default());
        }
        Table::new(columns)
    }

    /// Generates the columns that aren't modeled: keys and sensitive columns, plus
    /// empty external columns for the caller to fill.
    pub fn generated_columns(&self, rows: usize, seed: u64) -> Result<Vec<Column>> {
        let mut columns = Vec::new();
        for (position, plan) in self.plans.iter().enumerate() {
            let mut rng = SynthRng::keyed_path(seed, "generate-column", &[position as u64]);
            match plan {
                ColumnPlan::Key {
                    name,
                    generator,
                    unique,
                    null_share,
                } => {
                    let values = generator.generate(0, rows, *unique, rng.next_u64())?;
                    columns.push(Column::string(
                        name,
                        with_nulls(values, *null_share, &mut rng),
                    ));
                }
                ColumnPlan::Fake {
                    name,
                    generator,
                    unique,
                    null_share,
                } => {
                    let values = generator.generate(rows, *unique, &mut rng);
                    columns.push(Column::string(
                        name,
                        with_nulls(values, *null_share, &mut rng),
                    ));
                }
                ColumnPlan::External { name } => {
                    columns.push(Column::string(name, vec![None; rows]));
                }
                ColumnPlan::Continuous { .. } | ColumnPlan::Discrete { .. } => {}
            }
        }
        Ok(columns)
    }

    /// Completes a table of modeled columns with its generated columns, in this
    /// processor's column order.
    pub fn finish(&self, modeled: &Table, rows: usize, seed: u64) -> Result<Table> {
        let generated = self.generated_columns(rows, seed)?;
        let mut columns = Vec::with_capacity(self.plans.len());
        for plan in &self.plans {
            let column = match plan {
                ColumnPlan::Continuous { name, .. } | ColumnPlan::Discrete { name, .. } => {
                    modeled.column(name)?.clone()
                }
                ColumnPlan::Key { name, .. }
                | ColumnPlan::Fake { name, .. }
                | ColumnPlan::External { name } => generated
                    .iter()
                    .find(|column| column.name == *name)
                    .cloned()
                    .ok_or_else(|| SynthError::UnknownColumn(name.clone()))?,
            };
            columns.push(column);
        }
        Table::new(columns)
    }

    /// Maps a requested value to conditions on encoded columns. `None` means the
    /// column isn't encoded here, so the condition must be checked after sampling.
    pub fn conditions_for(
        &self,
        column: &str,
        value: &Value,
    ) -> Result<Option<Vec<(String, EncodedCondition)>>> {
        for plan in &self.plans {
            match plan {
                ColumnPlan::Continuous {
                    name,
                    missing_shares,
                    ..
                } if name == column => {
                    let indicator = format!("{MISSING_PREFIX}{name}");
                    return match value {
                        Value::Null => match missing_shares {
                            Some(_) => Ok(Some(vec![(
                                indicator,
                                EncodedCondition::Category(MISSING_POSITION as usize),
                            )])),
                            None => Err(SynthError::Sampling(format!(
                                "column '{name}' has no missing values to generate"
                            ))),
                        },
                        other => {
                            let number = value_as_number(other).ok_or_else(|| {
                                SynthError::Config(format!(
                                    "'{other:?}' isn't a valid value for numeric column '{name}'"
                                ))
                            })?;
                            let mut conditions =
                                vec![(name.clone(), EncodedCondition::Point(number))];
                            if missing_shares.is_some() {
                                conditions.push((
                                    indicator,
                                    EncodedCondition::Category(PRESENT_POSITION as usize),
                                ));
                            }
                            Ok(Some(conditions))
                        }
                    };
                }
                ColumnPlan::Discrete { name, index, .. } if name == column => {
                    let label = value_as_label(value);
                    let position = index.position(&label).ok_or_else(|| {
                        SynthError::Sampling(format!(
                            "column '{name}' never has the value {value:?} in the real data"
                        ))
                    })?;
                    return Ok(Some(vec![(
                        name.clone(),
                        EncodedCondition::Category(position),
                    )]));
                }
                ColumnPlan::Key { name, .. }
                | ColumnPlan::Fake { name, .. }
                | ColumnPlan::External { name }
                    if name == column =>
                {
                    return Err(SynthError::Config(format!(
                        "column '{name}' is generated, so it can't be fixed when sampling"
                    )));
                }
                _ => {}
            }
        }
        Ok(None)
    }

    /// The modeled columns in plan order, for reports.
    pub fn modeled_column_names(&self) -> Vec<String> {
        self.plans
            .iter()
            .filter_map(|plan| match plan {
                ColumnPlan::Continuous { name, .. } | ColumnPlan::Discrete { name, .. } => {
                    Some(name.clone())
                }
                _ => None,
            })
            .collect()
    }
}

/// Positions in a missing-indicator column.
const PRESENT_POSITION: f64 = 0.0;
const MISSING_POSITION: f64 = 1.0;

/// Reads a condition value as a number. Datetimes use seconds.
pub(crate) fn value_as_number(value: &Value) -> Option<f64> {
    match value {
        Value::Num(number) => Some(*number),
        Value::Time(micros) => Some(micros_to_seconds(*micros)),
        Value::Bool(flag) => Some(f64::from(u8::from(*flag))),
        Value::Str(text) => text.trim().parse().ok(),
        Value::Null => None,
    }
}

fn value_as_label(value: &Value) -> Option<String> {
    match value {
        Value::Null => None,
        Value::Str(text) => Some(text.clone()),
        Value::Bool(flag) => Some(flag.to_string()),
        Value::Num(number) => Some(synthroute_core::table::format_number(*number)),
        Value::Time(micros) => Some(micros.to_string()),
    }
}

fn missing_indicator_values(numbers: &[Option<f64>]) -> Vec<f64> {
    numbers
        .iter()
        .map(|value| {
            if value.is_some() {
                PRESENT_POSITION
            } else {
                MISSING_POSITION
            }
        })
        .collect()
}

fn with_nulls(values: Vec<String>, null_share: f64, rng: &mut SynthRng) -> Vec<Option<String>> {
    values
        .into_iter()
        .map(|value| (!rng.bernoulli(null_share)).then_some(value))
        .collect()
}

fn plan_column(
    name: &str,
    data: &ColumnData,
    meta: &ColumnMeta,
    is_unique_key: bool,
    options: &ProcessorOptions,
    seed: u64,
) -> Result<ColumnPlan> {
    match &meta.sdtype {
        Sdtype::Numerical => {
            let numbers: Vec<f64> = data
                .as_numbers()
                .unwrap_or_default()
                .into_iter()
                .flatten()
                .collect();
            Ok(ColumnPlan::Continuous {
                name: name.to_string(),
                datetime_format: None,
                formatter: NumericFormatter::fit(&numbers, options.format, declared_format(meta)),
                missing_shares: missing_shares(data),
            })
        }
        Sdtype::Datetime => {
            let format = meta.datetime_format.clone().ok_or_else(|| {
                SynthError::Metadata(format!("datetime column '{name}' needs a datetime_format"))
            })?;
            let numbers: Vec<f64> = data
                .as_numbers()
                .unwrap_or_default()
                .into_iter()
                .flatten()
                .collect();
            // Seconds carry float noise. The format itself rounds on the way out.
            let datetime_options = FormatOptions {
                enforce_rounding: false,
                ..options.format
            };
            Ok(ColumnPlan::Continuous {
                name: name.to_string(),
                datetime_format: Some(format),
                formatter: NumericFormatter::fit(&numbers, datetime_options, declared_format(meta)),
                missing_shares: missing_shares(data),
            })
        }
        Sdtype::Categorical | Sdtype::Boolean | Sdtype::Ordinal => {
            let order = if meta.sdtype == Sdtype::Ordinal {
                meta.range_value_labels()
            } else {
                None
            };
            Ok(ColumnPlan::Discrete {
                name: name.to_string(),
                index: CategoryIndex::fit(&data.as_labels(), order.as_deref()),
                label_type: if meta.sdtype == Sdtype::Boolean {
                    LabelType::Boolean
                } else {
                    LabelType::Text
                },
                ordered: meta.sdtype == Sdtype::Ordinal,
                pseudo_map: None,
            })
        }
        Sdtype::Id => Ok(ColumnPlan::Key {
            name: name.to_string(),
            generator: IdGenerator::fit(meta.regex_format.as_deref(), &data.as_labels())?,
            unique: is_unique_key,
            null_share: null_share(data),
        }),
        Sdtype::Semantic(kind) => {
            if !meta.is_sensitive() {
                return Ok(ColumnPlan::Discrete {
                    name: name.to_string(),
                    index: CategoryIndex::fit(&data.as_labels(), None),
                    label_type: LabelType::Text,
                    ordered: false,
                    pseudo_map: None,
                });
            }
            let generator = PiiGenerator::new(kind, &options.locales)?;
            if options.pseudo_anonymized.contains(name) {
                return plan_pseudo_anonymized(name, data, &generator, seed);
            }
            Ok(ColumnPlan::Fake {
                name: name.to_string(),
                generator,
                unique: is_unique_key,
                null_share: null_share(data),
            })
        }
    }
}

fn missing_shares(data: &ColumnData) -> Option<Vec<f64>> {
    let share = null_share(data);
    (share > 0.0).then(|| vec![1.0 - share, share])
}

/// Replaces each distinct real value with one fake value. The stored map uses
/// hashes of the real values, so the model file doesn't hold them in plain text.
fn plan_pseudo_anonymized(
    name: &str,
    data: &ColumnData,
    generator: &PiiGenerator,
    seed: u64,
) -> Result<ColumnPlan> {
    let labels = data.as_labels();
    let distinct: BTreeSet<&String> = labels.iter().flatten().collect();
    let mut rng = SynthRng::keyed(seed, &format!("pseudo-{name}"));
    let fakes = generator.generate(distinct.len(), true, &mut rng);
    let map: BTreeMap<String, String> = distinct
        .iter()
        .zip(&fakes)
        .map(|(real, fake)| (stable_hash(real), fake.clone()))
        .collect();
    let mapped: Vec<Option<String>> = labels
        .iter()
        .map(|label| {
            label
                .as_ref()
                .and_then(|text| map.get(&stable_hash(text)).cloned())
        })
        .collect();
    Ok(ColumnPlan::Discrete {
        name: name.to_string(),
        index: CategoryIndex::fit(&mapped, None),
        label_type: LabelType::Text,
        ordered: false,
        pseudo_map: Some(map),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use synthroute_core::Metadata;

    const META: &str = r#"{"METADATA_SPEC_VERSION":"V2","relationships":[],"tables":{"t":{
        "primary_key":"id",
        "columns":{
            "id":{"sdtype":"id","regex_format":"ID_[0-9]{5}"},
            "age":{"sdtype":"numerical","decimal_places":0},
            "score":{"sdtype":"numerical"},
            "joined":{"sdtype":"datetime","datetime_format":"%Y-%m-%d"},
            "tier":{"sdtype":"ordinal","range_values":["low","mid","high"]},
            "city":{"sdtype":"categorical"},
            "active":{"sdtype":"boolean"},
            "email":{"sdtype":"email"},
            "fk":{"sdtype":"id"}
        }}}}"#;

    const CSV: &str = "id,age,score,joined,tier,city,active,email,fk\n\
        a,30,1.5,2021-01-01,low,Lima,true,x@y.io,k1\n\
        b,41,,2021-06-15,high,Oslo,false,z@y.io,k2\n\
        c,25,2.25,,mid,,true,,k3\n\
        d,50,3.75,2022-03-03,high,Lima,,w@y.io,k4\n";

    fn fixture() -> (Table, TableMeta) {
        let metadata = Metadata::from_json(META).unwrap();
        let meta = metadata.table("t").unwrap().clone();
        let table = Table::read_csv_from(CSV.as_bytes(), "t")
            .unwrap()
            .conform(&meta)
            .unwrap();
        (table, meta)
    }

    fn processor(options: &ProcessorOptions) -> (Table, TableProcessor) {
        let (table, meta) = fixture();
        let processor = TableProcessor::fit(&table, &meta, options, 1).unwrap();
        (table, processor)
    }

    fn encoded_column<'a>(encoded: &'a Encoded, name: &str) -> &'a EncodedColumn {
        encoded.columns.iter().find(|c| c.name == name).unwrap()
    }

    #[test]
    fn keys_and_pii_are_not_encoded_but_missing_indicators_are() {
        let (table, processor) = processor(&ProcessorOptions::default());
        let encoded = processor.encode(&table, 2).unwrap();
        let names: Vec<&str> = encoded.columns.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "age", "?score", "score", "?joined", "joined", "tier", "city", "active"
            ]
        );
        assert_eq!(encoded.rows, 4);
        let schema: Vec<String> = processor
            .encoded_schema()
            .into_iter()
            .map(|(n, _)| n)
            .collect();
        assert_eq!(schema, names);
    }

    #[test]
    fn modeled_columns_round_trip_exactly_including_missing_values() {
        let (table, processor) = processor(&ProcessorOptions::default());
        let encoded = processor.encode(&table, 3).unwrap();
        let decoded = processor.decode(&encoded).unwrap();
        for name in ["age", "score", "joined", "tier", "city", "active"] {
            assert_eq!(
                decoded.column(name).unwrap().data,
                table.column(name).unwrap().data,
                "{name}"
            );
        }
    }

    #[test]
    fn datetimes_are_encoded_as_seconds() {
        let (table, processor) = processor(&ProcessorOptions::default());
        let encoded = processor.encode(&table, 3).unwrap();
        // 2021-01-01 UTC.
        assert_eq!(
            encoded_column(&encoded, "joined").values[0],
            1_609_459_200.0
        );
    }

    #[test]
    fn decoding_enforces_range_rounding_and_datetime_format() {
        let (table, processor) = processor(&ProcessorOptions::default());
        let mut encoded = processor.encode(&table, 3).unwrap();
        for column in &mut encoded.columns {
            match column.name.as_str() {
                "age" => column.values[0] = 33.7,
                "score" => column.values[0] = 99.0,
                "joined" => column.values[0] = 1_609_459_200.0 + 3700.0,
                _ => {}
            }
        }
        let decoded = processor.decode(&encoded).unwrap();
        assert_eq!(decoded.column("age").unwrap().data.get(0), Value::Num(34.0));
        // Above the column's learned maximum of 3.75.
        assert_eq!(
            decoded.column("score").unwrap().data.get(0),
            Value::Num(3.75)
        );
        // The format has no time part, so an hour's drift rounds away.
        assert_eq!(
            decoded.column("joined").unwrap().data.get(0),
            table.column("joined").unwrap().data.get(0)
        );
    }

    #[test]
    fn enforcement_can_be_turned_off() {
        let options = ProcessorOptions {
            format: FormatOptions {
                enforce_min_max: false,
                enforce_rounding: false,
            },
            ..ProcessorOptions::default()
        };
        let (table, meta) = fixture();
        let mut meta = meta;
        meta.columns.get_mut("age").unwrap().decimal_places = None;
        let processor = TableProcessor::fit(&table, &meta, &options, 1).unwrap();
        let mut encoded = processor.encode(&table, 3).unwrap();
        for column in &mut encoded.columns {
            if column.name == "age" {
                column.values[0] = 123.456;
            }
        }
        let decoded = processor.decode(&encoded).unwrap();
        assert_eq!(
            decoded.column("age").unwrap().data.get(0),
            Value::Num(123.456)
        );
    }

    #[test]
    fn declared_ranges_override_learned_ones() {
        let (table, mut meta) = fixture();
        meta.columns.get_mut("score").unwrap().range_max = Some(serde_json::json!(10));
        meta.columns.get_mut("joined").unwrap().range_max = Some(serde_json::json!("2030-01-01"));
        let processor =
            TableProcessor::fit(&table, &meta, &ProcessorOptions::default(), 1).unwrap();
        let mut encoded = processor.encode(&table, 3).unwrap();
        for column in &mut encoded.columns {
            match column.name.as_str() {
                "score" => column.values[0] = 9.0,
                "joined" => column.values[0] = 4_000_000_000.0,
                _ => {}
            }
        }
        let decoded = processor.decode(&encoded).unwrap();
        assert_eq!(
            decoded.column("score").unwrap().data.get(0),
            Value::Num(9.0)
        );
        let limit = parse_datetime("2030-01-01", "%Y-%m-%d").unwrap();
        assert_eq!(
            decoded.column("joined").unwrap().data.get(0),
            Value::Time(limit)
        );
    }

    #[test]
    fn ordinal_columns_keep_their_declared_order() {
        let (table, processor) = processor(&ProcessorOptions::default());
        let encoded = processor.encode(&table, 3).unwrap();
        // low = 0, mid = 1, high = 2, regardless of frequency.
        assert_eq!(
            encoded_column(&encoded, "tier").values,
            vec![0.0, 2.0, 1.0, 2.0]
        );
    }

    #[test]
    fn finish_generates_keys_and_pii_in_metadata_order() {
        let (table, processor) = processor(&ProcessorOptions::default());
        let decoded = processor
            .decode(&processor.encode(&table, 3).unwrap())
            .unwrap();
        let finished = processor.finish(&decoded, 4, 4).unwrap();
        assert_eq!(
            finished.column_names(),
            vec![
                "id", "age", "score", "joined", "tier", "city", "active", "email", "fk"
            ]
        );
        let ids = finished.column("id").unwrap().data.as_labels();
        let check = regex::Regex::new("^ID_[0-9]{5}$").unwrap();
        assert!(ids.iter().flatten().all(|id| check.is_match(id)));
        assert_eq!(ids.iter().collect::<BTreeSet<_>>().len(), 4);
    }

    #[test]
    fn real_sensitive_values_and_keys_never_appear_in_output() {
        let (table, processor) = processor(&ProcessorOptions::default());
        let decoded = processor
            .decode(&processor.encode(&table, 3).unwrap())
            .unwrap();
        let finished = processor.finish(&decoded, 4, 4).unwrap();
        let real_emails = table.column("email").unwrap().data.as_labels();
        for email in finished
            .column("email")
            .unwrap()
            .data
            .as_labels()
            .into_iter()
            .flatten()
        {
            assert!(!real_emails.contains(&Some(email.clone())), "{email}");
        }
        let real_keys = table.column("fk").unwrap().data.as_labels();
        for key in finished
            .column("fk")
            .unwrap()
            .data
            .as_labels()
            .into_iter()
            .flatten()
        {
            assert!(!real_keys.contains(&Some(key.clone())), "{key}");
        }
    }

    #[test]
    fn missing_rate_of_pii_columns_is_kept() {
        let rows = 2000;
        let table = Table::new(vec![Column::string(
            "email",
            (0..rows)
                .map(|i| (i % 4 != 0).then(|| format!("u{i}@y.io")))
                .collect(),
        )])
        .unwrap();
        let mut columns = indexmap_one("email", ColumnMeta::semantic("email"));
        columns.primary_key = None;
        let processor =
            TableProcessor::fit(&table, &columns, &ProcessorOptions::default(), 1).unwrap();
        let finished = processor.finish(&Table::default(), rows, 5).unwrap();
        let missing = finished.column("email").unwrap().data.null_count() as f64 / rows as f64;
        assert!((missing - 0.25).abs() < 0.04, "{missing}");
    }

    fn indexmap_one(name: &str, meta: ColumnMeta) -> TableMeta {
        TableMeta {
            columns: [(name.to_string(), meta)].into_iter().collect(),
            ..TableMeta::default()
        }
    }

    #[test]
    fn non_pii_semantic_columns_reuse_real_values() {
        let table = Table::new(vec![Column::string(
            "city",
            vec![Some("Lima".into()), Some("Oslo".into())],
        )])
        .unwrap();
        let mut meta_column = ColumnMeta::semantic("city");
        meta_column.pii = Some(false);
        let meta = indexmap_one("city", meta_column);
        let processor =
            TableProcessor::fit(&table, &meta, &ProcessorOptions::default(), 1).unwrap();
        let encoded = processor.encode(&table, 1).unwrap();
        assert_eq!(
            processor
                .decode(&encoded)
                .unwrap()
                .column("city")
                .unwrap()
                .data,
            table.column("city").unwrap().data
        );
    }

    #[test]
    fn unsupported_semantic_kinds_fail_at_fit_with_guidance() {
        let table = Table::new(vec![Column::string("p", vec![Some("A1".into())])]).unwrap();
        let meta = indexmap_one("p", ColumnMeta::semantic("passport_number"));
        let error = TableProcessor::fit(&table, &meta, &ProcessorOptions::default(), 1)
            .unwrap_err()
            .to_string();
        assert!(error.contains("passport_number"), "{error}");
    }

    #[test]
    fn pseudo_anonymized_columns_keep_frequencies_and_never_show_real_values() {
        let emails: Vec<Option<String>> = ["a@x.io", "a@x.io", "a@x.io", "b@x.io"]
            .iter()
            .map(|v| Some((*v).to_string()))
            .collect();
        let table = Table::new(vec![Column::string("email", emails)]).unwrap();
        let meta = indexmap_one("email", ColumnMeta::semantic("email"));
        let options = ProcessorOptions {
            pseudo_anonymized: ["email".to_string()].into_iter().collect(),
            ..ProcessorOptions::default()
        };
        let processor = TableProcessor::fit(&table, &meta, &options, 1).unwrap();
        let encoded = processor.encode(&table, 1).unwrap();
        // The same real value always maps to the same position.
        assert_eq!(encoded.columns[0].values, vec![0.0, 0.0, 0.0, 1.0]);
        let decoded = processor.decode(&encoded).unwrap();
        let labels = decoded.column("email").unwrap().data.as_labels();
        assert_eq!(labels[0], labels[1]);
        assert_ne!(labels[0], labels[3]);
        assert!(!labels.iter().flatten().any(|label| label.contains("@x.io")));
        // Neither real value is stored in the model.
        let saved = format!("{processor:?}");
        assert!(!saved.contains("a@x.io"), "{saved}");
    }

    #[test]
    fn external_columns_are_left_for_the_caller() {
        let (table, meta) = fixture();
        let options = ProcessorOptions {
            external: ["fk".to_string()].into_iter().collect(),
            ..ProcessorOptions::default()
        };
        let processor = TableProcessor::fit(&table, &meta, &options, 1).unwrap();
        let decoded = processor
            .decode(&processor.encode(&table, 1).unwrap())
            .unwrap();
        let finished = processor.finish(&decoded, 4, 1).unwrap();
        assert_eq!(finished.column("fk").unwrap().data.null_count(), 4);
    }

    #[test]
    fn conditions_map_to_encoded_columns() {
        let (_, processor) = processor(&ProcessorOptions::default());
        // A plain numeric column.
        assert_eq!(
            processor
                .conditions_for("age", &Value::Num(30.0))
                .unwrap()
                .unwrap(),
            vec![("age".to_string(), EncodedCondition::Point(30.0))]
        );
        // A column with missing values also fixes its indicator.
        assert_eq!(
            processor
                .conditions_for("score", &Value::Num(2.0))
                .unwrap()
                .unwrap(),
            vec![
                ("score".to_string(), EncodedCondition::Point(2.0)),
                ("?score".to_string(), EncodedCondition::Category(0)),
            ]
        );
        assert_eq!(
            processor
                .conditions_for("score", &Value::Null)
                .unwrap()
                .unwrap(),
            vec![("?score".to_string(), EncodedCondition::Category(1))]
        );
        // A category.
        let conditions = processor
            .conditions_for("city", &Value::Str("Oslo".into()))
            .unwrap()
            .unwrap();
        assert_eq!(conditions[0].0, "city");
        assert!(matches!(conditions[0].1, EncodedCondition::Category(_)));
        // A boolean.
        assert!(
            processor
                .conditions_for("active", &Value::Bool(true))
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn impossible_conditions_get_clear_errors() {
        let (_, processor) = processor(&ProcessorOptions::default());
        assert!(
            processor
                .conditions_for("city", &Value::Str("Atlantis".into()))
                .is_err()
        );
        assert!(processor.conditions_for("age", &Value::Null).is_err());
        assert!(
            processor
                .conditions_for("id", &Value::Str("x".into()))
                .is_err()
        );
        assert!(
            processor
                .conditions_for("email", &Value::Str("x".into()))
                .is_err()
        );
        assert!(
            processor
                .conditions_for("age", &Value::Str("old".into()))
                .is_err()
        );
        // Unknown columns aren't an error here: a constraint may have transformed them.
        assert_eq!(
            processor
                .conditions_for("not_a_column", &Value::Num(1.0))
                .unwrap(),
            None
        );
    }
}
