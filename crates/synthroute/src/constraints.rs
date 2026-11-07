//! Business rules that every generated row must follow.
//!
//! Each rule has a check. Most also have a reversible transform, so the model can't
//! produce an invalid row in the first place (decision D-040). Generated rows are
//! always checked after reversal, and any invalid row is rejected.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use synthroute_core::table::{normalize_datetime, seconds_to_micros};
use synthroute_core::{
    Column, ColumnData, ColumnMeta, Result, SynthError, Table, TableMeta, Value,
};

use crate::processor::declared_format;
use crate::transforms::{FormatOptions, NumericFormatter, round_to};

/// A rule, as a user states it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Constraint {
    /// Only combinations of values seen in the data may appear.
    FixedCombinations { columns: Vec<String> },
    /// Values are whole multiples of `increment`.
    FixedIncrements { column: String, increment: f64 },
    /// `low` is never above `high`, or is always below it when `strict`.
    Inequality {
        low: String,
        high: String,
        strict: bool,
    },
    /// Exactly one of these columns is 1 in each row.
    OneHotEncoding { columns: Vec<String> },
    /// `middle` lies between `low` and `high`.
    Range {
        low: String,
        middle: String,
        high: String,
        strict: bool,
    },
    /// A column compared with a fixed number, such as `quantity > 0`.
    Compare {
        column: String,
        op: CompareOp,
        value: f64,
    },
    /// A rule registered in code under this name.
    Custom { name: String },
}

/// A comparison for [`Constraint::Compare`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompareOp {
    Less,
    LessOrEqual,
    Greater,
    GreaterOrEqual,
    Equal,
    NotEqual,
}

impl CompareOp {
    pub const ALL: [CompareOp; 6] = [
        CompareOp::Less,
        CompareOp::LessOrEqual,
        CompareOp::Greater,
        CompareOp::GreaterOrEqual,
        CompareOp::Equal,
        CompareOp::NotEqual,
    ];

    pub fn symbol(self) -> &'static str {
        match self {
            CompareOp::Less => "<",
            CompareOp::LessOrEqual => "<=",
            CompareOp::Greater => ">",
            CompareOp::GreaterOrEqual => ">=",
            CompareOp::Equal => "=",
            CompareOp::NotEqual => "!=",
        }
    }

    fn holds(self, left: f64, right: f64) -> bool {
        match self {
            CompareOp::Less => left < right,
            CompareOp::LessOrEqual => left <= right,
            CompareOp::Greater => left > right,
            CompareOp::GreaterOrEqual => left >= right,
            CompareOp::Equal => left == right,
            CompareOp::NotEqual => left != right,
        }
    }
}

impl Constraint {
    /// A plain-language description, for reports and the app.
    pub fn describe(&self) -> String {
        match self {
            Constraint::FixedCombinations { columns } => {
                format!(
                    "Only real combinations of {} may appear",
                    columns.join(", ")
                )
            }
            Constraint::FixedIncrements { column, increment } => {
                format!("{column} is always a multiple of {increment}")
            }
            Constraint::Inequality { low, high, strict } => {
                format!(
                    "{low} is {} {high}",
                    if *strict {
                        "always below"
                    } else {
                        "never above"
                    }
                )
            }
            Constraint::OneHotEncoding { columns } => {
                format!("Exactly one of {} is 1 in each row", columns.join(", "))
            }
            Constraint::Range {
                low,
                middle,
                high,
                strict: _,
            } => {
                format!("{middle} lies between {low} and {high}")
            }
            Constraint::Compare { column, op, value } => {
                format!("{column} {} {value}", op.symbol())
            }
            Constraint::Custom { name } => format!("Custom rule: {name}"),
        }
    }

    /// The columns this rule reads.
    pub fn columns(&self) -> Vec<&str> {
        match self {
            Constraint::FixedCombinations { columns } | Constraint::OneHotEncoding { columns } => {
                columns.iter().map(String::as_str).collect()
            }
            Constraint::FixedIncrements { column, .. } | Constraint::Compare { column, .. } => {
                vec![column]
            }
            Constraint::Inequality { low, high, .. } => vec![low, high],
            Constraint::Range {
                low, middle, high, ..
            } => vec![low, middle, high],
            Constraint::Custom { .. } => Vec::new(),
        }
    }
}

/// A rule written in code. Implement `transform` and `reverse` together when a
/// reversible form can make the rule hold by construction. Otherwise, the default
/// identity transforms mean invalid rows are simply rejected after sampling.
pub trait CustomConstraint: Send + Sync {
    /// One entry per row: true if the row follows the rule.
    fn is_valid(&self, table: &Table) -> Result<Vec<bool>>;

    /// Rewrites the data before modeling.
    fn transform(&self, table: Table) -> Result<Table> {
        Ok(table)
    }

    /// Reverses `transform` on generated data.
    fn reverse(&self, table: Table) -> Result<Table> {
        Ok(table)
    }

    /// Metadata for the transformed data.
    fn transformed_metadata(&self, meta: TableMeta) -> Result<TableMeta> {
        Ok(meta)
    }
}

/// Custom rules by name, since code can't be saved in a model file. Register them
/// again after loading a model.
pub type CustomRegistry = BTreeMap<String, Arc<dyn CustomConstraint>>;

/// A rule after fitting, with what it learned from the data.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FittedConstraint {
    rule: Constraint,
    state: FittedState,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
enum FittedState {
    None,
    Combinations {
        new_column: String,
        combos: Vec<Vec<Value>>,
        was_boolean: Vec<bool>,
    },
    Inequality {
        new_column: String,
        high_finish: ColumnFinish,
    },
    OneHot {
        new_column: String,
        was_boolean: Vec<bool>,
    },
    Range {
        ratio_column: String,
        span_column: String,
        high_finish: ColumnFinish,
        middle_finish: ColumnFinish,
    },
}

/// How a column a rule rebuilt gets its final form: the same range, rounding and
/// datetime format as any other column.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct ColumnFinish {
    formatter: NumericFormatter,
    datetime_format: Option<String>,
}

impl ColumnFinish {
    fn fit(table: &Table, meta: &TableMeta, column: &str, options: FormatOptions) -> Result<Self> {
        let values: Vec<f64> = numbers(table, column)?.into_iter().flatten().collect();
        let column_meta = meta
            .columns
            .get(column)
            .ok_or_else(|| SynthError::UnknownColumn(column.to_string()))?;
        let is_datetime = column_meta.datetime_format.is_some();
        // Seconds carry float noise. The datetime format itself rounds on the way out.
        let options = FormatOptions {
            enforce_rounding: options.enforce_rounding && !is_datetime,
            ..options
        };
        Ok(Self {
            formatter: NumericFormatter::fit(&values, options, declared_format(column_meta)),
            datetime_format: column_meta.datetime_format.clone(),
        })
    }

    /// Builds the finished column from seconds or numbers.
    fn column(&self, name: &str, values: Vec<Option<f64>>, as_time: bool) -> Column {
        let formatted = values
            .into_iter()
            .map(|value| value.map(|v| self.formatter.apply(v)));
        if as_time {
            Column::time(
                name,
                formatted
                    .map(|value| {
                        value.map(|seconds| {
                            let micros = seconds_to_micros(seconds);
                            self.datetime_format
                                .as_deref()
                                .map_or(micros, |format| normalize_datetime(micros, format))
                        })
                    })
                    .collect(),
            )
        } else {
            Column::num(name, formatted.collect())
        }
    }
}

/// Gives a transformed column a name the data can't already have.
fn joined_name(parts: &[&str], tag: &str) -> String {
    format!("{}#{tag}", parts.join("#"))
}

/// Reads a column as numbers. Datetimes use seconds.
fn numbers(table: &Table, name: &str) -> Result<Vec<Option<f64>>> {
    table.column(name)?.data.as_numbers().ok_or_else(|| {
        SynthError::Constraint(format!(
            "column '{name}' must be numeric or datetime for this rule"
        ))
    })
}

fn is_time(table: &Table, name: &str) -> Result<bool> {
    Ok(matches!(table.column(name)?.data, ColumnData::Time(_)))
}

/// True for rows whose values aren't all present. A rule can't judge missing values,
/// so it treats them as valid.
fn has_missing(values: &[&Option<f64>]) -> bool {
    values.iter().any(|value| value.is_none())
}

/// Tolerance for whole-multiple checks, relative to the increment.
const INCREMENT_TOLERANCE: f64 = 1e-6;

/// Checks one rule against every row.
fn check(rule: &Constraint, table: &Table, custom: &CustomRegistry) -> Result<Vec<bool>> {
    match rule {
        Constraint::FixedCombinations { .. } => Ok(vec![true; table.nrows()]),
        Constraint::FixedIncrements { column, increment } => {
            let values = numbers(table, column)?;
            Ok(values
                .iter()
                .map(|value| {
                    value.is_none_or(|v| {
                        let ratio = v / increment;
                        (ratio - ratio.round()).abs() <= INCREMENT_TOLERANCE
                    })
                })
                .collect())
        }
        Constraint::Inequality { low, high, strict } => {
            let lows = numbers(table, low)?;
            let highs = numbers(table, high)?;
            Ok(lows
                .iter()
                .zip(&highs)
                .map(|(l, h)| match (l, h) {
                    (Some(l), Some(h)) => {
                        if *strict {
                            l < h
                        } else {
                            l <= h
                        }
                    }
                    _ => true,
                })
                .collect())
        }
        Constraint::OneHotEncoding { columns } => {
            let series = columns
                .iter()
                .map(|name| numbers(table, name))
                .collect::<Result<Vec<_>>>()?;
            Ok((0..table.nrows())
                .map(|row| {
                    let mut ones = 0;
                    for column in &series {
                        match column[row] {
                            Some(1.0) => ones += 1,
                            Some(0.0) => {}
                            _ => return false,
                        }
                    }
                    ones == 1
                })
                .collect())
        }
        Constraint::Range {
            low,
            middle,
            high,
            strict,
        } => {
            let lows = numbers(table, low)?;
            let middles = numbers(table, middle)?;
            let highs = numbers(table, high)?;
            Ok((0..table.nrows())
                .map(|row| {
                    if has_missing(&[&lows[row], &middles[row], &highs[row]]) {
                        return true;
                    }
                    let (l, m, h) = (
                        lows[row].unwrap_or(0.0),
                        middles[row].unwrap_or(0.0),
                        highs[row].unwrap_or(0.0),
                    );
                    if *strict {
                        l < m && m < h
                    } else {
                        l <= m && m <= h
                    }
                })
                .collect())
        }
        Constraint::Compare { column, op, value } => {
            let values = numbers(table, column)?;
            Ok(values
                .iter()
                .map(|v| v.is_none_or(|v| op.holds(v, *value)))
                .collect())
        }
        Constraint::Custom { name } => {
            let rule = custom.get(name).ok_or_else(|| missing_custom(name))?;
            let result = rule.is_valid(table)?;
            if result.len() != table.nrows() {
                return Err(SynthError::Constraint(format!(
                    "custom rule '{name}' returned {} results for {} rows",
                    result.len(),
                    table.nrows()
                )));
            }
            Ok(result)
        }
    }
}

fn missing_custom(name: &str) -> SynthError {
    SynthError::Constraint(format!(
        "custom rule '{name}' isn't registered. Register it again after loading a model."
    ))
}

/// A row's values across several columns.
fn tuple_at(columns: &[&ColumnData], row: usize) -> Vec<Value> {
    columns.iter().map(|data| data.get(row)).collect()
}

/// A sort key for values. `Value` has floats, so it can't be ordered directly.
fn value_key(values: &[Value]) -> String {
    format!("{values:?}")
}

impl FittedConstraint {
    pub fn rule(&self) -> &Constraint {
        &self.rule
    }

    /// Checks the data against the rule, learns what it needs, and rewrites the
    /// table and its metadata into the form the model will see.
    fn fit(
        rule: &Constraint,
        table: Table,
        meta: TableMeta,
        custom: &CustomRegistry,
        options: FormatOptions,
    ) -> Result<(Self, Table, TableMeta)> {
        for name in rule.columns() {
            if meta.is_key(name) {
                return Err(SynthError::Constraint(format!(
                    "rules can't use key column '{name}'"
                )));
            }
            if table.get(name).is_none() {
                return Err(SynthError::Constraint(format!(
                    "the rule \"{}\" needs column '{name}', which is missing. Another rule may already use it, and rules can't share columns.",
                    rule.describe()
                )));
            }
        }
        let valid = check(rule, &table, custom)?;
        let violations = valid.iter().filter(|ok| !**ok).count();
        if violations > 0 {
            return Err(SynthError::Constraint(format!(
                "{violations} of {} real rows break the rule \"{}\". A rule must hold for every row: fix the data or remove the rule.",
                table.nrows(),
                rule.describe()
            )));
        }
        let (state, table, meta) = match rule {
            Constraint::FixedCombinations { columns } => fit_combinations(columns, table, meta)?,
            Constraint::FixedIncrements { column, increment } => {
                fit_increments(column, *increment, table, meta)?
            }
            Constraint::Inequality { low, high, .. } => {
                fit_inequality(low, high, table, meta, options)?
            }
            Constraint::OneHotEncoding { columns } => fit_one_hot(columns, table, meta)?,
            Constraint::Range {
                low, middle, high, ..
            } => fit_range(low, middle, high, table, meta, options)?,
            Constraint::Compare { .. } => (FittedState::None, table, meta),
            Constraint::Custom { name } => {
                let rule = custom.get(name).ok_or_else(|| missing_custom(name))?;
                let meta = rule.transformed_metadata(meta)?;
                (FittedState::None, rule.transform(table)?, meta)
            }
        };
        Ok((
            Self {
                rule: rule.clone(),
                state,
            },
            table,
            meta,
        ))
    }

    /// Rewrites new data into the form the model sees, using what was learned.
    fn transform(&self, table: Table, custom: &CustomRegistry) -> Result<Table> {
        match (&self.rule, &self.state) {
            (Constraint::Custom { name }, _) => custom
                .get(name)
                .ok_or_else(|| missing_custom(name))?
                .transform(table),
            (
                Constraint::FixedCombinations { columns },
                FittedState::Combinations {
                    new_column, combos, ..
                },
            ) => transform_combinations(columns, new_column, combos, table),
            (Constraint::FixedIncrements { column, increment }, _) => {
                transform_increments(column, *increment, table)
            }
            (
                Constraint::Inequality { low, high, .. },
                FittedState::Inequality { new_column, .. },
            ) => transform_inequality(low, high, new_column, table),
            (Constraint::OneHotEncoding { columns }, FittedState::OneHot { new_column, .. }) => {
                transform_one_hot(columns, new_column, table)
            }
            (
                Constraint::Range {
                    low, middle, high, ..
                },
                FittedState::Range {
                    ratio_column,
                    span_column,
                    ..
                },
            ) => transform_range(low, middle, high, ratio_column, span_column, table),
            _ => Ok(table),
        }
    }

    /// Turns the model's form back into the original columns.
    fn reverse(&self, mut table: Table, custom: &CustomRegistry) -> Result<Table> {
        match (&self.rule, &self.state) {
            (Constraint::Custom { name }, _) => custom
                .get(name)
                .ok_or_else(|| missing_custom(name))?
                .reverse(table),
            (
                Constraint::FixedCombinations { columns },
                FittedState::Combinations {
                    new_column,
                    combos,
                    was_boolean,
                },
            ) => {
                let positions = table.remove_column(new_column)?.data.as_labels();
                for (index, name) in columns.iter().enumerate() {
                    let values: Vec<Value> = positions
                        .iter()
                        .map(|label| {
                            label
                                .as_ref()
                                .and_then(|text| text.parse::<usize>().ok())
                                .and_then(|position| combos.get(position))
                                .map_or(Value::Null, |combo| combo[index].clone())
                        })
                        .collect();
                    table.set_column(Column::new(
                        name,
                        values_to_column(&values, was_boolean[index]),
                    ))?;
                }
                Ok(table)
            }
            (Constraint::FixedIncrements { column, increment }, _) => {
                let values = numbers(&table, column)?
                    .into_iter()
                    .map(|value| value.map(|v| round_to(v.round() * increment, 10)))
                    .collect();
                table.set_column(Column::num(column, values))?;
                Ok(table)
            }
            (
                Constraint::Inequality { low, high, .. },
                FittedState::Inequality {
                    new_column,
                    high_finish,
                },
            ) => {
                let lows = numbers(&table, low)?;
                let gaps = numbers(&table, new_column)?;
                let highs = lows
                    .iter()
                    .zip(&gaps)
                    .map(|(l, gap)| Some(l.as_ref()? + gap.as_ref()?.exp_m1().max(0.0)))
                    .collect();
                let as_time = is_time(&table, low)?;
                table.remove_column(new_column)?;
                table.set_column(high_finish.column(high, highs, as_time))?;
                Ok(table)
            }
            (
                Constraint::OneHotEncoding { columns },
                FittedState::OneHot {
                    new_column,
                    was_boolean,
                },
            ) => {
                let labels = table.remove_column(new_column)?.data.as_labels();
                for (index, name) in columns.iter().enumerate() {
                    let hits = labels
                        .iter()
                        .map(|label| label.as_deref() == Some(name.as_str()));
                    let column = if was_boolean[index] {
                        Column::boolean(name, hits.map(Some).collect())
                    } else {
                        Column::num(
                            name,
                            hits.map(|hit| Some(f64::from(u8::from(hit)))).collect(),
                        )
                    };
                    table.set_column(column)?;
                }
                Ok(table)
            }
            (
                Constraint::Range {
                    low, middle, high, ..
                },
                FittedState::Range {
                    ratio_column,
                    span_column,
                    high_finish,
                    middle_finish,
                },
            ) => {
                let lows = numbers(&table, low)?;
                let spans = numbers(&table, span_column)?;
                let ratios = numbers(&table, ratio_column)?;
                let mut highs = Vec::with_capacity(lows.len());
                let mut middles = Vec::with_capacity(lows.len());
                for row in 0..lows.len() {
                    match (lows[row], spans[row], ratios[row]) {
                        (Some(l), Some(span), Some(ratio)) => {
                            let width = span.exp_m1().max(0.0);
                            highs.push(Some(l + width));
                            middles.push(Some(l + width * logistic(ratio)));
                        }
                        _ => {
                            highs.push(None);
                            middles.push(None);
                        }
                    }
                }
                let as_time = is_time(&table, low)?;
                table.remove_column(span_column)?;
                table.remove_column(ratio_column)?;
                table.set_column(high_finish.column(high, highs, as_time))?;
                table.set_column(middle_finish.column(middle, middles, as_time))?;
                Ok(table)
            }
            _ => Ok(table),
        }
    }
}

fn logistic(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn logit(p: f64) -> f64 {
    let p = p.clamp(1e-9, 1.0 - 1e-9);
    (p / (1.0 - p)).ln()
}

/// Rebuilds a column from values of one type.
fn values_to_column(values: &[Value], was_boolean: bool) -> ColumnData {
    if was_boolean {
        return ColumnData::Bool(
            values
                .iter()
                .map(|v| {
                    if let Value::Bool(b) = v {
                        Some(*b)
                    } else {
                        None
                    }
                })
                .collect(),
        );
    }
    if values.iter().any(|v| matches!(v, Value::Num(_))) {
        return ColumnData::Num(
            values
                .iter()
                .map(|v| {
                    if let Value::Num(n) = v {
                        Some(*n)
                    } else {
                        None
                    }
                })
                .collect(),
        );
    }
    if values.iter().any(|v| matches!(v, Value::Time(_))) {
        return ColumnData::Time(
            values
                .iter()
                .map(|v| {
                    if let Value::Time(t) = v {
                        Some(*t)
                    } else {
                        None
                    }
                })
                .collect(),
        );
    }
    ColumnData::Str(
        values
            .iter()
            .map(|v| {
                if let Value::Str(s) = v {
                    Some(s.clone())
                } else {
                    None
                }
            })
            .collect(),
    )
}

fn replace_meta(meta: &mut TableMeta, removed: &[&str], added: Vec<(String, ColumnMeta)>) {
    let mut rebuilt: IndexMap<String, ColumnMeta> = IndexMap::new();
    for (name, column) in &meta.columns {
        if !removed.contains(&name.as_str()) {
            rebuilt.insert(name.clone(), column.clone());
        }
    }
    rebuilt.extend(added);
    meta.columns = rebuilt;
}

fn fit_combinations(
    columns: &[String],
    table: Table,
    mut meta: TableMeta,
) -> Result<(FittedState, Table, TableMeta)> {
    if columns.len() < 2 {
        return Err(SynthError::Constraint(
            "fixed combinations need at least two columns".to_string(),
        ));
    }
    let names: Vec<&str> = columns.iter().map(String::as_str).collect();
    let new_column = joined_name(&names, "combo");
    let sources: Vec<&ColumnData> = columns
        .iter()
        .map(|n| Ok(&table.column(n)?.data))
        .collect::<Result<_>>()?;
    let mut seen: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    for row in 0..table.nrows() {
        let combo = tuple_at(&sources, row);
        seen.entry(value_key(&combo)).or_insert(combo);
    }
    let combos: Vec<Vec<Value>> = seen.into_values().collect();
    let was_boolean = sources
        .iter()
        .map(|data| matches!(data, ColumnData::Bool(_)))
        .collect();
    let table = transform_combinations(columns, &new_column, &combos, table)?;
    replace_meta(
        &mut meta,
        &names,
        vec![(new_column.clone(), ColumnMeta::categorical())],
    );
    Ok((
        FittedState::Combinations {
            new_column,
            combos,
            was_boolean,
        },
        table,
        meta,
    ))
}

fn transform_combinations(
    columns: &[String],
    new_column: &str,
    combos: &[Vec<Value>],
    mut table: Table,
) -> Result<Table> {
    let positions: BTreeMap<String, usize> = combos
        .iter()
        .enumerate()
        .map(|(i, combo)| (value_key(combo), i))
        .collect();
    let labels: Vec<Option<String>> = {
        let sources: Vec<&ColumnData> = columns
            .iter()
            .map(|n| Ok(&table.column(n)?.data))
            .collect::<Result<_>>()?;
        (0..table.nrows())
            .map(|row| {
                positions
                    .get(&value_key(&tuple_at(&sources, row)))
                    .map(usize::to_string)
            })
            .collect()
    };
    for name in columns {
        table.remove_column(name)?;
    }
    table.set_column(Column::string(new_column, labels))?;
    Ok(table)
}

fn fit_increments(
    column: &str,
    increment: f64,
    table: Table,
    mut meta: TableMeta,
) -> Result<(FittedState, Table, TableMeta)> {
    if !(increment.is_finite() && increment > 0.0) {
        return Err(SynthError::Constraint(format!(
            "the increment for '{column}' must be above 0"
        )));
    }
    let table = transform_increments(column, increment, table)?;
    // Counts of increments are whole numbers. Declared bounds no longer apply.
    let mut scaled = ColumnMeta::numerical();
    scaled.decimal_places = Some(0);
    meta.columns.insert(column.to_string(), scaled);
    Ok((FittedState::None, table, meta))
}

fn transform_increments(column: &str, increment: f64, mut table: Table) -> Result<Table> {
    let values = numbers(&table, column)?
        .into_iter()
        .map(|value| value.map(|v| (v / increment).round()))
        .collect();
    table.set_column(Column::num(column, values))?;
    Ok(table)
}

fn fit_inequality(
    low: &str,
    high: &str,
    table: Table,
    mut meta: TableMeta,
    options: FormatOptions,
) -> Result<(FittedState, Table, TableMeta)> {
    let new_column = joined_name(&[low, high], "gap");
    if is_time(&table, low)? != is_time(&table, high)? {
        return Err(SynthError::Constraint(format!(
            "'{low}' and '{high}' must have the same type"
        )));
    }
    let high_finish = ColumnFinish::fit(&table, &meta, high, options)?;
    let table = transform_inequality(low, high, &new_column, table)?;
    replace_meta(
        &mut meta,
        &[high],
        vec![(new_column.clone(), ColumnMeta::numerical())],
    );
    Ok((
        FittedState::Inequality {
            new_column,
            high_finish,
        },
        table,
        meta,
    ))
}

/// Replaces `high` with `ln(1 + high − low)`, which can't reverse to below `low`.
fn transform_inequality(
    low: &str,
    high: &str,
    new_column: &str,
    mut table: Table,
) -> Result<Table> {
    let lows = numbers(&table, low)?;
    let highs = numbers(&table, high)?;
    let gaps = lows
        .iter()
        .zip(&highs)
        .map(|(l, h)| Some((h.as_ref()? - l.as_ref()?).max(0.0).ln_1p()))
        .collect();
    table.remove_column(high)?;
    table.set_column(Column::num(new_column, gaps))?;
    Ok(table)
}

fn fit_one_hot(
    columns: &[String],
    table: Table,
    mut meta: TableMeta,
) -> Result<(FittedState, Table, TableMeta)> {
    if columns.len() < 2 {
        return Err(SynthError::Constraint(
            "a one-hot group needs at least two columns".to_string(),
        ));
    }
    let names: Vec<&str> = columns.iter().map(String::as_str).collect();
    let new_column = joined_name(&names, "onehot");
    let was_boolean = columns
        .iter()
        .map(|name| Ok(matches!(table.column(name)?.data, ColumnData::Bool(_))))
        .collect::<Result<Vec<_>>>()?;
    let table = transform_one_hot(columns, &new_column, table)?;
    replace_meta(
        &mut meta,
        &names,
        vec![(new_column.clone(), ColumnMeta::categorical())],
    );
    Ok((
        FittedState::OneHot {
            new_column,
            was_boolean,
        },
        table,
        meta,
    ))
}

/// Replaces the group with one column naming which member is set.
fn transform_one_hot(columns: &[String], new_column: &str, mut table: Table) -> Result<Table> {
    let series = columns
        .iter()
        .map(|name| numbers(&table, name))
        .collect::<Result<Vec<_>>>()?;
    let labels = (0..table.nrows())
        .map(|row| {
            columns
                .iter()
                .zip(&series)
                .find(|(_, values)| values[row] == Some(1.0))
                .map(|(name, _)| name.clone())
        })
        .collect();
    for name in columns {
        table.remove_column(name)?;
    }
    table.set_column(Column::string(new_column, labels))?;
    Ok(table)
}

fn fit_range(
    low: &str,
    middle: &str,
    high: &str,
    table: Table,
    mut meta: TableMeta,
    options: FormatOptions,
) -> Result<(FittedState, Table, TableMeta)> {
    let time_kinds = [
        is_time(&table, low)?,
        is_time(&table, middle)?,
        is_time(&table, high)?,
    ];
    if time_kinds.iter().any(|kind| *kind != time_kinds[0]) {
        return Err(SynthError::Constraint(format!(
            "'{low}', '{middle}' and '{high}' must have the same type"
        )));
    }
    let ratio_column = joined_name(&[low, middle, high], "ratio");
    let span_column = joined_name(&[low, high], "span");
    let high_finish = ColumnFinish::fit(&table, &meta, high, options)?;
    let middle_finish = ColumnFinish::fit(&table, &meta, middle, options)?;
    let table = transform_range(low, middle, high, &ratio_column, &span_column, table)?;
    replace_meta(
        &mut meta,
        &[middle, high],
        vec![
            (ratio_column.clone(), ColumnMeta::numerical()),
            (span_column.clone(), ColumnMeta::numerical()),
        ],
    );
    Ok((
        FittedState::Range {
            ratio_column,
            span_column,
            high_finish,
            middle_finish,
        },
        table,
        meta,
    ))
}

/// Replaces `high` with `ln(1 + high − low)`, and `middle` with the logit of its
/// position between them. Any values reverse to a valid range.
fn transform_range(
    low: &str,
    middle: &str,
    high: &str,
    ratio_column: &str,
    span_column: &str,
    mut table: Table,
) -> Result<Table> {
    let lows = numbers(&table, low)?;
    let middles = numbers(&table, middle)?;
    let highs = numbers(&table, high)?;
    let mut spans = Vec::with_capacity(lows.len());
    let mut ratios = Vec::with_capacity(lows.len());
    for row in 0..lows.len() {
        match (lows[row], middles[row], highs[row]) {
            (Some(l), Some(m), Some(h)) => {
                let width = (h - l).max(0.0);
                spans.push(Some(width.ln_1p()));
                ratios.push(Some(if width > 0.0 {
                    logit((m - l) / width)
                } else {
                    0.0
                }));
            }
            _ => {
                spans.push(None);
                ratios.push(None);
            }
        }
    }
    table.remove_column(middle)?;
    table.remove_column(high)?;
    table.set_column(Column::num(ratio_column, ratios))?;
    table.set_column(Column::num(span_column, spans))?;
    Ok(table)
}

/// All of a synthesizer's rules, after fitting.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ConstraintSet {
    fitted: Vec<FittedConstraint>,
}

impl ConstraintSet {
    /// Fits every rule in order, with range and rounding enforced on rebuilt columns.
    pub fn fit(
        rules: &[Constraint],
        table: &Table,
        meta: &TableMeta,
        custom: &CustomRegistry,
    ) -> Result<(Self, Table, TableMeta)> {
        Self::fit_with(rules, table, meta, custom, FormatOptions::default())
    }

    /// Fits every rule in order. Returns the rewritten table and metadata for the model.
    pub fn fit_with(
        rules: &[Constraint],
        table: &Table,
        meta: &TableMeta,
        custom: &CustomRegistry,
        options: FormatOptions,
    ) -> Result<(Self, Table, TableMeta)> {
        let mut fitted = Vec::with_capacity(rules.len());
        let mut current_table = table.clone();
        let mut current_meta = meta.clone();
        for rule in rules {
            let (constraint, next_table, next_meta) =
                FittedConstraint::fit(rule, current_table, current_meta, custom, options)?;
            fitted.push(constraint);
            current_table = next_table;
            current_meta = next_meta;
        }
        Ok((Self { fitted }, current_table, current_meta))
    }

    /// Rewrites data into the model's form.
    pub fn transform(&self, table: &Table, custom: &CustomRegistry) -> Result<Table> {
        let mut current = table.clone();
        for constraint in &self.fitted {
            current = constraint.transform(current, custom)?;
        }
        Ok(current)
    }

    /// Turns generated data back into the original columns, reversing in the
    /// opposite order of fitting.
    pub fn reverse(&self, table: Table, custom: &CustomRegistry) -> Result<Table> {
        let mut current = table;
        for constraint in self.fitted.iter().rev() {
            current = constraint.reverse(current, custom)?;
        }
        Ok(current)
    }

    /// One entry per row: true if every rule holds. `table` must have the original columns.
    pub fn is_valid(&self, table: &Table, custom: &CustomRegistry) -> Result<Vec<bool>> {
        let mut valid = vec![true; table.nrows()];
        for constraint in &self.fitted {
            for (slot, ok) in valid
                .iter_mut()
                .zip(check(&constraint.rule, table, custom)?)
            {
                *slot &= ok;
            }
        }
        Ok(valid)
    }

    /// The names of custom rules, which must be registered after a model loads.
    pub fn custom_names(&self) -> BTreeSet<String> {
        self.fitted
            .iter()
            .filter_map(|constraint| match &constraint.rule {
                Constraint::Custom { name } => Some(name.clone()),
                _ => None,
            })
            .collect()
    }

    pub fn rules(&self) -> Vec<&Constraint> {
        self.fitted.iter().map(FittedConstraint::rule).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use synthroute_core::{Sdtype, SynthRng};

    fn nums(name: &str, values: &[f64]) -> Column {
        Column::num(name, values.iter().copied().map(Some).collect())
    }

    fn labels(name: &str, values: &[&str]) -> Column {
        Column::string(
            name,
            values.iter().map(|v| Some((*v).to_string())).collect(),
        )
    }

    fn numeric_meta(names: &[&str]) -> TableMeta {
        TableMeta {
            columns: names
                .iter()
                .map(|n| ((*n).to_string(), ColumnMeta::numerical()))
                .collect(),
            ..TableMeta::default()
        }
    }

    fn registry() -> CustomRegistry {
        CustomRegistry::new()
    }

    fn fit(
        rules: &[Constraint],
        table: &Table,
        meta: &TableMeta,
    ) -> (ConstraintSet, Table, TableMeta) {
        ConstraintSet::fit(rules, table, meta, &registry()).unwrap()
    }

    fn inequality(low: &str, high: &str) -> Constraint {
        Constraint::Inequality {
            low: low.into(),
            high: high.into(),
            strict: false,
        }
    }

    #[test]
    fn inequality_round_trips_and_cannot_reverse_to_a_violation() {
        let table = Table::new(vec![nums("a", &[1.0, 5.0]), nums("b", &[2.0, 5.0])]).unwrap();
        let meta = numeric_meta(&["a", "b"]);
        let rule = inequality("a", "b");
        let (set, transformed, new_meta) = fit(&[rule], &table, &meta);
        assert_eq!(transformed.column_names(), vec!["a", "a#b#gap"]);
        assert!(new_meta.columns.contains_key("a#b#gap"));
        assert!(!new_meta.columns.contains_key("b"));

        let back = set.reverse(transformed.clone(), &registry()).unwrap();
        for (x, y) in back
            .column("b")
            .unwrap()
            .data
            .as_numbers()
            .unwrap()
            .iter()
            .zip([2.0, 5.0])
        {
            assert!((x.unwrap() - y).abs() < 1e-9);
        }
        // Any gap at all, even a wild one, reverses to a valid row.
        let mut wild = transformed;
        wild.set_column(nums("a#b#gap", &[-50.0, 3.0])).unwrap();
        let reversed = set.reverse(wild, &registry()).unwrap();
        assert!(
            set.is_valid(&reversed, &registry())
                .unwrap()
                .iter()
                .all(|ok| *ok)
        );
    }

    #[test]
    fn a_rebuilt_column_keeps_its_range_and_rounding() {
        let table = Table::new(vec![nums("a", &[1.0, 5.0]), nums("b", &[2.5, 9.5])]).unwrap();
        let (set, mut transformed, _) =
            fit(&[inequality("a", "b")], &table, &numeric_meta(&["a", "b"]));
        // A gap that would land far above b's real maximum, and one with stray decimals.
        transformed
            .set_column(nums("a#b#gap", &[50.0, 0.61]))
            .unwrap();
        let reversed = set.reverse(transformed, &registry()).unwrap();
        let values = reversed.column("b").unwrap().data.as_numbers().unwrap();
        assert_eq!(values[0], Some(9.5));
        // 5 + e^0.61 - 1 = 5.84..., rounded to b's one decimal place.
        assert_eq!(values[1], Some(5.8));
    }

    #[test]
    fn enforcement_on_rebuilt_columns_can_be_turned_off() {
        let table = Table::new(vec![nums("a", &[1.0]), nums("b", &[2.5])]).unwrap();
        let options = FormatOptions {
            enforce_min_max: false,
            enforce_rounding: false,
        };
        let (set, mut transformed, _) = ConstraintSet::fit_with(
            &[inequality("a", "b")],
            &table,
            &numeric_meta(&["a", "b"]),
            &registry(),
            options,
        )
        .unwrap();
        transformed.set_column(nums("a#b#gap", &[5.0])).unwrap();
        let reversed = set.reverse(transformed, &registry()).unwrap();
        let value = reversed.column("b").unwrap().data.as_numbers().unwrap()[0].unwrap();
        assert!((value - (1.0 + 5f64.exp_m1())).abs() < 1e-9, "{value}");
    }

    #[test]
    fn strict_inequality_rejects_equal_values() {
        let rule = Constraint::Inequality {
            low: "a".into(),
            high: "b".into(),
            strict: true,
        };
        let equal = Table::new(vec![nums("a", &[1.0]), nums("b", &[1.0])]).unwrap();
        let error = ConstraintSet::fit(
            std::slice::from_ref(&rule),
            &equal,
            &numeric_meta(&["a", "b"]),
            &registry(),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("break the rule"), "{error}");
        let table = Table::new(vec![nums("a", &[1.0]), nums("b", &[2.0])]).unwrap();
        let (set, _, _) = fit(&[rule], &table, &numeric_meta(&["a", "b"]));
        assert_eq!(set.is_valid(&equal, &registry()).unwrap(), vec![false]);
    }

    #[test]
    fn inequality_works_on_datetimes() {
        let meta = TableMeta {
            columns: [
                ("start".to_string(), ColumnMeta::datetime("%Y-%m-%d")),
                ("end".to_string(), ColumnMeta::datetime("%Y-%m-%d")),
            ]
            .into_iter()
            .collect(),
            ..TableMeta::default()
        };
        let day = 86_400_000_000i64;
        let table = Table::new(vec![
            Column::time("start", vec![Some(0), Some(day)]),
            Column::time("end", vec![Some(day), Some(5 * day)]),
        ])
        .unwrap();
        let (set, transformed, _) = fit(&[inequality("start", "end")], &table, &meta);
        let back = set.reverse(transformed, &registry()).unwrap();
        assert_eq!(
            back.column("end").unwrap().data,
            table.column("end").unwrap().data
        );
    }

    #[test]
    fn inequality_rejects_mixed_types() {
        let meta = TableMeta {
            columns: [
                ("a".to_string(), ColumnMeta::datetime("%Y")),
                ("b".to_string(), ColumnMeta::numerical()),
            ]
            .into_iter()
            .collect(),
            ..TableMeta::default()
        };
        let table = Table::new(vec![Column::time("a", vec![Some(0)]), nums("b", &[1.0])]).unwrap();
        assert!(ConstraintSet::fit(&[inequality("a", "b")], &table, &meta, &registry()).is_err());
    }

    #[test]
    fn missing_values_pass_inequality_checks_and_stay_missing_on_reversal() {
        let table = Table::new(vec![
            Column::num("a", vec![Some(1.0), None]),
            Column::num("b", vec![None, Some(2.0)]),
        ])
        .unwrap();
        let (set, transformed, _) =
            fit(&[inequality("a", "b")], &table, &numeric_meta(&["a", "b"]));
        let back = set.reverse(transformed, &registry()).unwrap();
        assert_eq!(
            back.column("b").unwrap().data,
            ColumnData::Num(vec![None, None])
        );
    }

    #[test]
    fn range_round_trips_and_cannot_reverse_to_a_violation() {
        let table = Table::new(vec![
            nums("a", &[0.0, 10.0]),
            nums("m", &[5.0, 12.0]),
            nums("b", &[10.0, 20.0]),
        ])
        .unwrap();
        let rule = Constraint::Range {
            low: "a".into(),
            middle: "m".into(),
            high: "b".into(),
            strict: false,
        };
        let (set, transformed, _) = fit(&[rule], &table, &numeric_meta(&["a", "m", "b"]));
        assert_eq!(transformed.ncols(), 3);
        let back = set.reverse(transformed.clone(), &registry()).unwrap();
        for (x, y) in back
            .column("m")
            .unwrap()
            .data
            .as_numbers()
            .unwrap()
            .iter()
            .zip([5.0, 12.0])
        {
            assert!((x.unwrap() - y).abs() < 1e-6, "{x:?}");
        }
        let mut wild = transformed;
        wild.set_column(nums("a#m#b#ratio", &[40.0, -40.0]))
            .unwrap();
        wild.set_column(nums("a#b#span", &[9.0, -3.0])).unwrap();
        let reversed = set.reverse(wild, &registry()).unwrap();
        assert!(
            set.is_valid(&reversed, &registry())
                .unwrap()
                .iter()
                .all(|ok| *ok)
        );
    }

    #[test]
    fn fixed_combinations_never_invent_a_new_pairing() {
        let table = Table::new(vec![
            labels("city", &["Paris", "Lyon", "Boston"]),
            labels("country", &["FR", "FR", "US"]),
        ])
        .unwrap();
        let meta = TableMeta {
            columns: [
                ("city".to_string(), ColumnMeta::categorical()),
                ("country".to_string(), ColumnMeta::categorical()),
            ]
            .into_iter()
            .collect(),
            ..TableMeta::default()
        };
        let rule = Constraint::FixedCombinations {
            columns: vec!["city".into(), "country".into()],
        };
        let (set, transformed, new_meta) = fit(&[rule], &table, &meta);
        assert_eq!(transformed.column_names(), vec!["city#country#combo"]);
        assert_eq!(
            new_meta.columns["city#country#combo"].sdtype,
            Sdtype::Categorical
        );

        let back = set.reverse(transformed, &registry()).unwrap();
        assert_eq!(
            back.column("city").unwrap().data,
            table.column("city").unwrap().data
        );
        assert_eq!(
            back.column("country").unwrap().data,
            table.column("country").unwrap().data
        );
        // The labels are positions, so real values don't leak into the model's labels.
        let combo_text = format!("{:?}", set.transform(&table, &registry()).unwrap());
        assert!(!combo_text.contains("Paris"), "{combo_text}");
    }

    #[test]
    fn fixed_combinations_keep_column_types() {
        let table = Table::new(vec![
            nums("n", &[1.0, 2.0]),
            Column::boolean("b", vec![Some(true), None]),
        ])
        .unwrap();
        let meta = TableMeta {
            columns: [
                ("n".to_string(), ColumnMeta::numerical()),
                ("b".to_string(), ColumnMeta::boolean()),
            ]
            .into_iter()
            .collect(),
            ..TableMeta::default()
        };
        let rule = Constraint::FixedCombinations {
            columns: vec!["n".into(), "b".into()],
        };
        let (set, transformed, _) = fit(&[rule], &table, &meta);
        let back = set.reverse(transformed, &registry()).unwrap();
        assert_eq!(
            back.column("n").unwrap().data,
            table.column("n").unwrap().data
        );
        assert_eq!(
            back.column("b").unwrap().data,
            table.column("b").unwrap().data
        );
    }

    #[test]
    fn fixed_increments_stay_multiples() {
        let table = Table::new(vec![nums("salary", &[1000.0, 5000.0, 2500.0])]).unwrap();
        let rule = Constraint::FixedIncrements {
            column: "salary".into(),
            increment: 500.0,
        };
        let (set, transformed, new_meta) = fit(&[rule], &table, &numeric_meta(&["salary"]));
        assert_eq!(
            transformed.column("salary").unwrap().data,
            nums("x", &[2.0, 10.0, 5.0]).data
        );
        assert_eq!(new_meta.columns["salary"].decimal_places, Some(0));
        let mut noisy = transformed;
        noisy.set_column(nums("salary", &[2.4, 9.8, -1.6])).unwrap();
        let back = set.reverse(noisy, &registry()).unwrap();
        assert_eq!(
            back.column("salary").unwrap().data,
            nums("x", &[1000.0, 5000.0, -1000.0]).data
        );
        assert!(
            set.is_valid(&back, &registry())
                .unwrap()
                .iter()
                .all(|ok| *ok)
        );
    }

    #[test]
    fn fixed_increments_handle_fractions_and_reject_bad_steps() {
        let table = Table::new(vec![nums("x", &[0.1, 0.3])]).unwrap();
        let rule = Constraint::FixedIncrements {
            column: "x".into(),
            increment: 0.1,
        };
        let (set, transformed, _) = fit(&[rule], &table, &numeric_meta(&["x"]));
        let back = set.reverse(transformed, &registry()).unwrap();
        assert_eq!(back.column("x").unwrap().data, nums("x", &[0.1, 0.3]).data);

        for increment in [0.0, -1.0, f64::NAN] {
            let bad = Constraint::FixedIncrements {
                column: "x".into(),
                increment,
            };
            assert!(
                ConstraintSet::fit(&[bad], &table, &numeric_meta(&["x"]), &registry()).is_err()
            );
        }
    }

    #[test]
    fn one_hot_groups_stay_one_hot_and_keep_their_type() {
        let table = Table::new(vec![
            nums("a", &[1.0, 0.0]),
            nums("b", &[0.0, 1.0]),
            Column::boolean("c", vec![Some(false), Some(false)]),
        ])
        .unwrap();
        let mut meta = numeric_meta(&["a", "b"]);
        meta.columns.insert("c".into(), ColumnMeta::boolean());
        let rule = Constraint::OneHotEncoding {
            columns: vec!["a".into(), "b".into(), "c".into()],
        };
        let (set, transformed, _) = fit(&[rule], &table, &meta);
        assert_eq!(transformed.ncols(), 1);
        let back = set.reverse(transformed, &registry()).unwrap();
        for name in ["a", "b", "c"] {
            assert_eq!(
                back.column(name).unwrap().data,
                table.column(name).unwrap().data,
                "{name}"
            );
        }
    }

    #[test]
    fn one_hot_check_rejects_zero_or_two_set() {
        let rule = Constraint::OneHotEncoding {
            columns: vec!["a".into(), "b".into()],
        };
        let table = Table::new(vec![
            nums("a", &[1.0, 1.0, 0.0]),
            nums("b", &[0.0, 1.0, 0.0]),
        ])
        .unwrap();
        assert_eq!(
            check(&rule, &table, &registry()).unwrap(),
            vec![true, false, false]
        );
    }

    #[test]
    fn compare_rules_check_without_rewriting() {
        let rule = Constraint::Compare {
            column: "q".into(),
            op: CompareOp::Greater,
            value: 0.0,
        };
        let table = Table::new(vec![nums("q", &[1.0, 2.0])]).unwrap();
        let (set, transformed, _) = fit(&[rule], &table, &numeric_meta(&["q"]));
        assert_eq!(transformed, table);
        let generated =
            Table::new(vec![Column::num("q", vec![Some(5.0), Some(-1.0), None])]).unwrap();
        assert_eq!(
            set.is_valid(&generated, &registry()).unwrap(),
            vec![true, false, true]
        );
        for op in CompareOp::ALL {
            assert!(!op.symbol().is_empty());
        }
    }

    #[test]
    fn real_rows_breaking_a_rule_are_reported_with_a_count() {
        let table = Table::new(vec![
            nums("a", &[1.0, 9.0, 9.0]),
            nums("b", &[2.0, 1.0, 1.0]),
        ])
        .unwrap();
        let error = ConstraintSet::fit(
            &[inequality("a", "b")],
            &table,
            &numeric_meta(&["a", "b"]),
            &registry(),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("2 of 3 real rows"), "{error}");
    }

    #[test]
    fn rules_cannot_use_keys_or_share_columns() {
        let table = Table::new(vec![
            nums("a", &[1.0]),
            nums("b", &[2.0]),
            nums("c", &[3.0]),
        ])
        .unwrap();
        let mut meta = numeric_meta(&["a", "b", "c"]);
        meta.primary_key = Some("a".into());
        let error = ConstraintSet::fit(&[inequality("a", "b")], &table, &meta, &registry())
            .unwrap_err()
            .to_string();
        assert!(error.contains("key column 'a'"), "{error}");

        let meta = numeric_meta(&["a", "b", "c"]);
        let overlapping = [inequality("a", "b"), inequality("b", "c")];
        let error = ConstraintSet::fit(&overlapping, &table, &meta, &registry())
            .unwrap_err()
            .to_string();
        assert!(error.contains("rules can't share columns"), "{error}");
    }

    #[test]
    fn several_rules_compose_and_reverse_in_order() {
        let table = Table::new(vec![
            nums("a", &[1.0, 2.0]),
            nums("b", &[3.0, 4.0]),
            nums("s", &[100.0, 200.0]),
            nums("h1", &[1.0, 0.0]),
            nums("h2", &[0.0, 1.0]),
        ])
        .unwrap();
        let meta = numeric_meta(&["a", "b", "s", "h1", "h2"]);
        let rules = [
            inequality("a", "b"),
            Constraint::FixedIncrements {
                column: "s".into(),
                increment: 100.0,
            },
            Constraint::OneHotEncoding {
                columns: vec!["h1".into(), "h2".into()],
            },
        ];
        let (set, transformed, _) = fit(&rules, &table, &meta);
        assert_eq!(set.rules().len(), 3);
        let back = set.reverse(transformed, &registry()).unwrap();
        for name in ["a", "s", "h1", "h2"] {
            assert_eq!(
                back.column(name).unwrap().data,
                table.column(name).unwrap().data,
                "{name}"
            );
        }
    }

    struct EvenOnly;

    impl CustomConstraint for EvenOnly {
        fn is_valid(&self, table: &Table) -> Result<Vec<bool>> {
            Ok(numbers(table, "x")?
                .iter()
                .map(|value| value.is_none_or(|v| v % 2.0 == 0.0))
                .collect())
        }
        fn transform(&self, table: Table) -> Result<Table> {
            let mut table = table;
            let halved = numbers(&table, "x")?
                .into_iter()
                .map(|v| v.map(|x| x / 2.0))
                .collect();
            table.set_column(Column::num("x", halved))?;
            Ok(table)
        }
        fn reverse(&self, table: Table) -> Result<Table> {
            let mut table = table;
            let doubled = numbers(&table, "x")?
                .into_iter()
                .map(|v| v.map(|x| x.round() * 2.0))
                .collect();
            table.set_column(Column::num("x", doubled))?;
            Ok(table)
        }
    }

    struct RejectOnly;

    impl CustomConstraint for RejectOnly {
        fn is_valid(&self, table: &Table) -> Result<Vec<bool>> {
            Ok(vec![true; table.nrows()])
        }
    }

    struct WrongLength;

    impl CustomConstraint for WrongLength {
        fn is_valid(&self, _table: &Table) -> Result<Vec<bool>> {
            Ok(vec![true])
        }
    }

    #[test]
    fn custom_rules_participate_like_built_in_ones() {
        let mut custom = CustomRegistry::new();
        custom.insert("even".to_string(), Arc::new(EvenOnly));
        let table = Table::new(vec![nums("x", &[2.0, 8.0])]).unwrap();
        let rule = Constraint::Custom {
            name: "even".into(),
        };
        let (set, transformed, _) =
            ConstraintSet::fit(&[rule], &table, &numeric_meta(&["x"]), &custom).unwrap();
        assert_eq!(
            transformed.column("x").unwrap().data,
            nums("x", &[1.0, 4.0]).data
        );
        assert_eq!(
            set.custom_names().into_iter().collect::<Vec<_>>(),
            vec!["even"]
        );
        let back = set.reverse(transformed, &custom).unwrap();
        assert_eq!(
            back.column("x").unwrap().data,
            table.column("x").unwrap().data
        );
        let bad = Table::new(vec![nums("x", &[3.0])]).unwrap();
        assert_eq!(set.is_valid(&bad, &custom).unwrap(), vec![false]);
    }

    #[test]
    fn custom_rules_have_optional_transforms_and_are_checked_for_correct_output() {
        let table = Table::new(vec![nums("x", &[1.0, 2.0])]).unwrap();
        let meta = numeric_meta(&["x"]);
        let mut custom = CustomRegistry::new();
        custom.insert("reject".to_string(), Arc::new(RejectOnly));
        custom.insert("wrong".to_string(), Arc::new(WrongLength));
        let rule = Constraint::Custom {
            name: "reject".into(),
        };
        let (_, transformed, _) = ConstraintSet::fit(&[rule], &table, &meta, &custom).unwrap();
        assert_eq!(transformed, table);
        let rule = Constraint::Custom {
            name: "wrong".into(),
        };
        let error = ConstraintSet::fit(&[rule], &table, &meta, &custom)
            .unwrap_err()
            .to_string();
        assert!(error.contains("returned 1 results for 2 rows"), "{error}");
    }

    #[test]
    fn unregistered_custom_rules_say_how_to_fix_it() {
        let table = Table::new(vec![nums("x", &[1.0])]).unwrap();
        let rule = Constraint::Custom {
            name: "gone".into(),
        };
        let error = ConstraintSet::fit(&[rule], &table, &numeric_meta(&["x"]), &registry())
            .unwrap_err()
            .to_string();
        assert!(error.contains("isn't registered"), "{error}");
    }

    #[test]
    fn descriptions_read_plainly() {
        assert_eq!(inequality("a", "b").describe(), "a is never above b");
        assert_eq!(
            Constraint::Compare {
                column: "q".into(),
                op: CompareOp::GreaterOrEqual,
                value: 1.0
            }
            .describe(),
            "q >= 1"
        );
    }

    proptest! {
        // The gate for this milestone: whatever a model emits, reversal yields valid rows.
        #[test]
        fn any_model_output_reverses_to_valid_rows(
            a in prop::collection::vec(-1e4f64..1e4, 5),
            gaps in prop::collection::vec(0f64..1e3, 5),
            wild_gap in prop::collection::vec(-50f64..50.0, 5),
            wild_ratio in prop::collection::vec(-50f64..50.0, 5),
            seed in any::<u64>(),
        ) {
            let mut rng = SynthRng::new(seed);
            let b: Vec<f64> = a.iter().zip(&gaps).map(|(x, g)| x + g).collect();
            let middle: Vec<f64> = a.iter().zip(&b).map(|(x, y)| x + (y - x) * rng.uniform()).collect();
            let table = Table::new(vec![nums("a", &a), nums("m", &middle), nums("b", &b)]).unwrap();
            let rule = Constraint::Range { low: "a".into(), middle: "m".into(), high: "b".into(), strict: false };
            // With enforcement off, the transform alone must guarantee validity. With it
            // on, a value clipped to its range can break a rule, and sampling rejects it.
            let options = FormatOptions { enforce_min_max: false, enforce_rounding: false };
            let (set, mut transformed, _) = ConstraintSet::fit_with(
                &[rule], &table, &numeric_meta(&["a", "m", "b"]), &registry(), options,
            ).unwrap();
            transformed.set_column(nums("a#m#b#ratio", &wild_ratio)).unwrap();
            transformed.set_column(nums("a#b#span", &wild_gap)).unwrap();
            let reversed = set.reverse(transformed, &registry()).unwrap();
            prop_assert!(set.is_valid(&reversed, &registry()).unwrap().iter().all(|ok| *ok));
        }
    }
}
