//! Rule Finder: discovers likely rules in real data.
//!
//! It only suggests. Each rule is found on one part of the data and must hold on a
//! held-out part, which removes many patterns that arose by chance. A rule that
//! holds on every available row can still be false in general, so people approve
//! each one.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use synthroute_core::{Result, Sdtype, SynthRng, Table, TableMeta};

use crate::constraints::Constraint;

/// Options for [`find_rules`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RuleFinderOptions {
    /// Share of rows used to find rules. The rest confirm them.
    pub discovery_share: f64,
    /// With fewer rows than this, nothing is suggested.
    pub min_rows: usize,
    pub seed: u64,
}

impl Default for RuleFinderOptions {
    fn default() -> Self {
        Self {
            discovery_share: 0.7,
            min_rows: 20,
            seed: 0,
        }
    }
}

/// A suggested rule.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RuleSuggestion {
    pub rule: Constraint,
    /// Rows that confirmed the rule on the held-out part.
    pub confirmed_rows: usize,
    /// With no violations in `n` rows, the true violation rate is below about `3/n`
    /// with 95% confidence (the "rule of three").
    pub max_violation_rate: f64,
    /// Why this was suggested, without any data values.
    pub evidence: String,
}

/// Numeric columns only: pairs of rows must reach this count for a rule to mean anything.
const MIN_FUNCTIONAL_SUPPORT: f64 = 2.0;
/// Combinations must rule out at least this share of possible pairs.
const MIN_COMBINATION_SAVINGS: f64 = 0.5;
/// Largest category count considered for combinations.
const MAX_COMBINATION_CATEGORIES: usize = 2000;
/// Largest increment search: values are checked up to this many decimal places.
const MAX_INCREMENT_DECIMALS: i32 = 4;

struct NumericColumn {
    name: String,
    values: Vec<Option<f64>>,
}

/// The columns rules may use, by what they hold.
struct RuleColumns {
    numeric: Vec<NumericColumn>,
    discrete: Vec<(String, Vec<Option<String>>)>,
    binary: Vec<NumericColumn>,
}

/// Picks out the columns rules may use: anything but keys and sensitive columns.
fn rule_columns(table: &Table, meta: &TableMeta) -> RuleColumns {
    let mut numeric = Vec::new();
    let mut discrete = Vec::new();
    let mut binary = Vec::new();
    for (name, column_meta) in &meta.columns {
        if meta.is_key(name) || column_meta.is_sensitive() || column_meta.sdtype == Sdtype::Id {
            continue;
        }
        let Some(column) = table.get(name) else {
            continue;
        };
        if column_meta.sdtype.is_continuous() {
            let values = column.data.as_numbers().unwrap_or_default();
            if is_binary(&values) {
                binary.push(NumericColumn {
                    name: name.clone(),
                    values: values.clone(),
                });
            }
            numeric.push(NumericColumn {
                name: name.clone(),
                values,
            });
        } else if column_meta.sdtype == Sdtype::Boolean {
            let values = column.data.as_numbers().unwrap_or_default();
            binary.push(NumericColumn {
                name: name.clone(),
                values,
            });
            discrete.push((name.clone(), column.data.as_labels()));
        } else {
            discrete.push((name.clone(), column.data.as_labels()));
        }
    }
    RuleColumns {
        numeric,
        discrete,
        binary,
    }
}

fn is_binary(values: &[Option<f64>]) -> bool {
    values
        .iter()
        .all(|value| matches!(value, Some(0.0) | Some(1.0)))
}

fn rule_of_three(rows: usize) -> f64 {
    if rows == 0 {
        1.0
    } else {
        (3.0 / rows as f64).min(1.0)
    }
}

/// Finds rules that hold across the data. `table` must conform to `meta`.
pub fn find_rules(
    table: &Table,
    meta: &TableMeta,
    options: &RuleFinderOptions,
) -> Result<Vec<RuleSuggestion>> {
    if table.nrows() < options.min_rows {
        return Ok(Vec::new());
    }
    let mut order: Vec<usize> = (0..table.nrows()).collect();
    SynthRng::keyed(options.seed, "rule-finder").shuffle(&mut order);
    let split = ((table.nrows() as f64 * options.discovery_share).round() as usize)
        .clamp(1, table.nrows() - 1);
    let (discovery_rows, holdout_rows) = order.split_at(split);

    let RuleColumns {
        numeric,
        discrete,
        binary,
    } = rule_columns(table, meta);
    let mut suggestions = Vec::new();
    suggestions.extend(find_range_and_inequality(
        &numeric,
        discovery_rows,
        holdout_rows,
    ));
    suggestions.extend(find_one_hot(&binary, discovery_rows, holdout_rows));
    suggestions.extend(find_combinations(&discrete, discovery_rows, holdout_rows));
    suggestions.extend(find_increments(
        &numeric,
        meta,
        discovery_rows,
        holdout_rows,
    ));
    Ok(suggestions)
}

/// True if `a[row] <= b[row]` on every row where both are present, and at least
/// one row has both. Returns how many rows were compared and whether any tied.
fn ordered_on(a: &[Option<f64>], b: &[Option<f64>], rows: &[usize]) -> Option<(usize, bool)> {
    let mut compared = 0;
    let mut tied = false;
    for &row in rows {
        if let (Some(x), Some(y)) = (a[row], b[row]) {
            if x > y {
                return None;
            }
            tied |= x == y;
            compared += 1;
        }
    }
    (compared > 0).then_some((compared, tied))
}

/// True if the columns' value ranges overlap. Without overlap an ordering is
/// trivially true, like "age is below salary", and isn't worth a rule.
fn ranges_overlap(a: &[Option<f64>], b: &[Option<f64>]) -> bool {
    let range = |values: &[Option<f64>]| {
        let present = values.iter().flatten().copied();
        let low = present.clone().reduce(f64::min)?;
        let high = present.reduce(f64::max)?;
        Some((low, high))
    };
    match (range(a), range(b)) {
        (Some((a_low, a_high)), Some((b_low, b_high))) => {
            a_low <= b_high && b_low <= a_high && a_low < a_high && b_low < b_high
        }
        _ => false,
    }
}

fn find_range_and_inequality(
    columns: &[NumericColumn],
    discovery: &[usize],
    holdout: &[usize],
) -> Vec<RuleSuggestion> {
    // Every ordered pair that holds in both parts: (low, high) with confirmation data.
    let mut holds: BTreeMap<(usize, usize), (usize, bool)> = BTreeMap::new();
    for (i, a) in columns.iter().enumerate() {
        for (j, b) in columns.iter().enumerate() {
            if i == j || !ranges_overlap(&a.values, &b.values) {
                continue;
            }
            let Some((_, tied_before)) = ordered_on(&a.values, &b.values, discovery) else {
                continue;
            };
            let Some((confirmed, tied_after)) = ordered_on(&a.values, &b.values, holdout) else {
                continue;
            };
            holds.insert((i, j), (confirmed, tied_before || tied_after));
        }
    }
    // Equal columns order both ways, which says nothing about direction.
    let both_ways: Vec<(usize, usize)> = holds
        .keys()
        .copied()
        .filter(|(i, j)| holds.contains_key(&(*j, *i)))
        .collect();
    for pair in both_ways {
        holds.remove(&pair);
    }

    let mut suggestions = Vec::new();
    let mut used: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut used_columns: BTreeSet<usize> = BTreeSet::new();
    // Chains of three become one range rule, since rules can't share columns.
    let pairs: Vec<(usize, usize)> = holds.keys().copied().collect();
    for &(low, middle) in &pairs {
        for &(middle_again, high) in &pairs {
            if middle != middle_again || !holds.contains_key(&(low, high)) {
                continue;
            }
            if [low, middle, high].iter().any(|c| used_columns.contains(c)) {
                continue;
            }
            let confirmed = holds[&(low, middle)].0.min(holds[&(middle, high)].0);
            let strict = !holds[&(low, middle)].1 && !holds[&(middle, high)].1;
            suggestions.push(RuleSuggestion {
                rule: Constraint::Range {
                    low: columns[low].name.clone(),
                    middle: columns[middle].name.clone(),
                    high: columns[high].name.clone(),
                    strict,
                },
                confirmed_rows: confirmed,
                max_violation_rate: rule_of_three(confirmed),
                evidence: format!(
                    "'{}' fell between '{}' and '{}' in every row, including {confirmed} held-out rows",
                    columns[middle].name, columns[low].name, columns[high].name
                ),
            });
            used.extend([(low, middle), (middle, high), (low, high)]);
            used_columns.extend([low, middle, high]);
        }
    }
    for (&(low, high), &(confirmed, tied)) in &holds {
        if used.contains(&(low, high))
            || used_columns.contains(&low)
            || used_columns.contains(&high)
        {
            continue;
        }
        suggestions.push(RuleSuggestion {
            rule: Constraint::Inequality {
                low: columns[low].name.clone(),
                high: columns[high].name.clone(),
                strict: !tied,
            },
            confirmed_rows: confirmed,
            max_violation_rate: rule_of_three(confirmed),
            evidence: format!(
                "'{}' never went above '{}', including in {confirmed} held-out rows",
                columns[low].name, columns[high].name
            ),
        });
        used_columns.extend([low, high]);
    }
    suggestions
}

fn find_one_hot(
    columns: &[NumericColumn],
    discovery: &[usize],
    holdout: &[usize],
) -> Vec<RuleSuggestion> {
    if columns.len() < 2 {
        return Vec::new();
    }
    // Groups by the idea that members of a one-hot group never overlap.
    let overlaps = |a: &NumericColumn, b: &NumericColumn, rows: &[usize]| {
        rows.iter()
            .any(|&row| a.values[row] == Some(1.0) && b.values[row] == Some(1.0))
    };
    let mut assigned = vec![false; columns.len()];
    let mut suggestions = Vec::new();
    for start in 0..columns.len() {
        if assigned[start] {
            continue;
        }
        let mut group = vec![start];
        for candidate in (start + 1)..columns.len() {
            if !assigned[candidate]
                && group
                    .iter()
                    .all(|&member| !overlaps(&columns[member], &columns[candidate], discovery))
            {
                group.push(candidate);
            }
        }
        if group.len() < 2 {
            continue;
        }
        let exactly_one = |rows: &[usize]| {
            rows.iter().all(|&row| {
                group
                    .iter()
                    .filter(|&&member| columns[member].values[row] == Some(1.0))
                    .count()
                    == 1
            })
        };
        if exactly_one(discovery) && exactly_one(holdout) {
            for &member in &group {
                assigned[member] = true;
            }
            let names: Vec<String> = group
                .iter()
                .map(|&member| columns[member].name.clone())
                .collect();
            suggestions.push(RuleSuggestion {
                evidence: format!(
                    "Exactly one of {} columns was set in every row, including {} held-out rows",
                    names.len(),
                    holdout.len()
                ),
                rule: Constraint::OneHotEncoding { columns: names },
                confirmed_rows: holdout.len(),
                max_violation_rate: rule_of_three(holdout.len()),
            });
        }
    }
    suggestions
}

/// Distinct combinations on the given rows.
fn combination_set<'a>(
    a: &'a [Option<String>],
    b: &'a [Option<String>],
    rows: &[usize],
) -> BTreeSet<(&'a Option<String>, &'a Option<String>)> {
    rows.iter().map(|&row| (&a[row], &b[row])).collect()
}

fn find_combinations(
    columns: &[(String, Vec<Option<String>>)],
    discovery: &[usize],
    holdout: &[usize],
) -> Vec<RuleSuggestion> {
    let mut parents: Vec<usize> = (0..columns.len()).collect();
    fn root(parents: &mut [usize], mut node: usize) -> usize {
        while parents[node] != node {
            parents[node] = parents[parents[node]];
            node = parents[node];
        }
        node
    }
    let distinct = |values: &[Option<String>], rows: &[usize]| {
        rows.iter()
            .map(|&row| &values[row])
            .collect::<BTreeSet<_>>()
            .len()
    };
    let mut confirmations: BTreeMap<usize, usize> = BTreeMap::new();
    for i in 0..columns.len() {
        for j in (i + 1)..columns.len() {
            let (a, b) = (&columns[i].1, &columns[j].1);
            let (distinct_a, distinct_b) = (distinct(a, discovery), distinct(b, discovery));
            if distinct_a < 2
                || distinct_b < 2
                || distinct_a > MAX_COMBINATION_CATEGORIES
                || distinct_b > MAX_COMBINATION_CATEGORIES
            {
                continue;
            }
            let seen = combination_set(a, b, discovery);
            let possible = (distinct_a * distinct_b) as f64;
            let savings = 1.0 - seen.len() as f64 / possible;
            // Each combination must repeat, or scarce data alone would explain the gaps.
            let enough_support =
                discovery.len() as f64 >= MIN_FUNCTIONAL_SUPPORT * seen.len() as f64;
            if savings < MIN_COMBINATION_SAVINGS || !enough_support {
                continue;
            }
            // A functional link: one column determines the other.
            let determined = seen.len() == distinct_a || seen.len() == distinct_b;
            if !determined {
                continue;
            }
            let confirmed = holdout
                .iter()
                .all(|&row| seen.contains(&(&a[row], &b[row])));
            if confirmed {
                let (root_i, root_j) = (root(&mut parents, i), root(&mut parents, j));
                parents[root_j] = root_i;
                confirmations.insert(root_i, holdout.len());
            }
        }
    }
    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for index in 0..columns.len() {
        let group_root = root(&mut parents, index);
        groups.entry(group_root).or_default().push(index);
    }
    groups
        .into_values()
        .filter(|group| group.len() >= 2)
        .map(|group| {
            let names: Vec<String> = group.iter().map(|&index| columns[index].0.clone()).collect();
            RuleSuggestion {
                evidence: format!(
                    "{} are tied together: each value of one goes with one value of another, including in {} held-out rows",
                    names.join(", "),
                    holdout.len()
                ),
                rule: Constraint::FixedCombinations { columns: names },
                confirmed_rows: holdout.len(),
                max_violation_rate: rule_of_three(holdout.len()),
            }
        })
        .collect()
}

fn integer_gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// The largest step that divides every value, or `None` if values aren't exact
/// multiples of anything worth stating.
fn common_increment(values: &[f64]) -> Option<f64> {
    for decimals in 0..=MAX_INCREMENT_DECIMALS {
        let scale = 10f64.powi(decimals);
        let scaled: Vec<f64> = values.iter().map(|v| v * scale).collect();
        if scaled
            .iter()
            .all(|v| (v - v.round()).abs() < 1e-7 && v.abs() < 1e15)
        {
            let divisor = scaled
                .iter()
                .map(|v| v.round().abs() as u64)
                .fold(0, integer_gcd);
            if divisor == 0 {
                return None;
            }
            let increment = divisor as f64 / scale;
            // A step of exactly one unit of the last decimal place only restates rounding.
            return (divisor > 1).then_some(increment);
        }
    }
    None
}

fn find_increments(
    columns: &[NumericColumn],
    meta: &TableMeta,
    discovery: &[usize],
    holdout: &[usize],
) -> Vec<RuleSuggestion> {
    let mut suggestions = Vec::new();
    for column in columns {
        // Datetimes are seconds, and a date column being multiples of a day isn't a rule worth stating.
        if meta
            .columns
            .get(&column.name)
            .is_some_and(|c| c.sdtype == Sdtype::Datetime)
        {
            continue;
        }
        let pick = |rows: &[usize]| {
            rows.iter()
                .filter_map(|&row| column.values[row])
                .collect::<Vec<f64>>()
        };
        let (found, check) = (pick(discovery), pick(holdout));
        if found.iter().collect_distinct_len() < 3 {
            continue;
        }
        let Some(increment) = common_increment(&found) else {
            continue;
        };
        let confirmed = check.iter().all(|value| {
            let ratio = value / increment;
            (ratio - ratio.round()).abs() < 1e-6
        });
        if confirmed && !check.is_empty() {
            suggestions.push(RuleSuggestion {
                rule: Constraint::FixedIncrements {
                    column: column.name.clone(),
                    increment,
                },
                confirmed_rows: check.len(),
                max_violation_rate: rule_of_three(check.len()),
                evidence: format!(
                    "Every value of '{}' was a multiple of {increment}, including {} held-out values",
                    column.name,
                    check.len()
                ),
            });
        }
    }
    suggestions
}

/// Counts distinct numbers, which can't go in a `BTreeSet` directly.
trait CollectDistinct {
    fn collect_distinct_len(self) -> usize;
}

impl<'a, I: Iterator<Item = &'a f64>> CollectDistinct for I {
    fn collect_distinct_len(self) -> usize {
        self.map(|value| value.to_bits())
            .collect::<BTreeSet<u64>>()
            .len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use synthroute_core::{Column, ColumnMeta};

    fn meta(columns: &[(&str, ColumnMeta)]) -> TableMeta {
        TableMeta {
            columns: columns
                .iter()
                .map(|(n, m)| ((*n).to_string(), m.clone()))
                .collect(),
            ..TableMeta::default()
        }
    }

    fn rules_of(table: &Table, table_meta: &TableMeta) -> Vec<Constraint> {
        find_rules(table, table_meta, &RuleFinderOptions::default())
            .unwrap()
            .into_iter()
            .map(|suggestion| suggestion.rule)
            .collect()
    }

    fn numeric_table(columns: Vec<(&str, Vec<f64>)>) -> (Table, TableMeta) {
        let names: Vec<(&str, ColumnMeta)> = columns
            .iter()
            .map(|(n, _)| (*n, ColumnMeta::numerical()))
            .collect();
        let table = Table::new(
            columns
                .iter()
                .map(|(n, v)| Column::num(*n, v.iter().copied().map(Some).collect()))
                .collect(),
        )
        .unwrap();
        (table, meta(&names))
    }

    fn noise(rows: usize, seed: u64) -> Vec<f64> {
        let mut rng = SynthRng::new(seed);
        (0..rows).map(|_| rng.normal()).collect()
    }

    #[test]
    fn finds_a_real_inequality_and_skips_unordered_columns() {
        let a = noise(300, 1);
        let gaps = noise(300, 2);
        let b: Vec<f64> = a
            .iter()
            .zip(&gaps)
            .map(|(x, g)| x + 0.1 + g.abs())
            .collect();
        let (table, table_meta) = numeric_table(vec![("a", a), ("b", b), ("other", noise(300, 3))]);
        let rules = rules_of(&table, &table_meta);
        assert_eq!(
            rules,
            vec![Constraint::Inequality {
                low: "a".into(),
                high: "b".into(),
                strict: true
            }]
        );
    }

    #[test]
    fn ties_make_an_inequality_non_strict() {
        let a = noise(300, 1);
        let gaps = noise(300, 2);
        let b: Vec<f64> = a
            .iter()
            .zip(&gaps)
            .enumerate()
            .map(|(i, (x, g))| if i % 5 == 0 { *x } else { x + g.abs() })
            .collect();
        let (table, table_meta) = numeric_table(vec![("a", a), ("b", b)]);
        assert_eq!(
            rules_of(&table, &table_meta),
            vec![Constraint::Inequality {
                low: "a".into(),
                high: "b".into(),
                strict: false
            }]
        );
    }

    #[test]
    fn trivial_orderings_of_unrelated_scales_are_not_suggested() {
        // Age is always below salary, but their ranges don't overlap.
        let age: Vec<f64> = (0..200).map(|i| 20.0 + f64::from(i % 40)).collect();
        let salary: Vec<f64> = (0..200)
            .map(|i| 30_000.0 + f64::from(i * 37 % 1000))
            .collect();
        let (table, table_meta) = numeric_table(vec![("age", age), ("salary", salary)]);
        assert!(
            rules_of(&table, &table_meta)
                .iter()
                .all(|rule| !matches!(rule, Constraint::Inequality { .. }))
        );
    }

    #[test]
    fn identical_columns_do_not_become_an_ordering() {
        let a = noise(100, 4);
        let (table, table_meta) = numeric_table(vec![("a", a.clone()), ("b", a)]);
        assert!(rules_of(&table, &table_meta).is_empty());
    }

    #[test]
    fn a_rule_broken_only_in_held_out_rows_is_rejected() {
        let a = noise(400, 5);
        let mut b: Vec<f64> = a.iter().map(|x| x + 1.0).collect();
        // Breaks the ordering on a handful of rows: some will land in the held-out part.
        let mut rng = SynthRng::new(6);
        for row in rng.sample_indices(400, 30) {
            b[row] = a[row] - 1.0;
        }
        let (table, table_meta) = numeric_table(vec![("a", a), ("b", b)]);
        assert!(rules_of(&table, &table_meta).is_empty());
    }

    #[test]
    fn a_chain_of_three_becomes_one_range_rule() {
        let low = noise(300, 7);
        let middle: Vec<f64> = low
            .iter()
            .zip(noise(300, 8))
            .map(|(l, g)| l + 0.1 + g.abs())
            .collect();
        let high: Vec<f64> = middle
            .iter()
            .zip(noise(300, 9))
            .map(|(m, g)| m + 0.1 + g.abs())
            .collect();
        let (table, table_meta) =
            numeric_table(vec![("low", low), ("mid", middle), ("high", high)]);
        assert_eq!(
            rules_of(&table, &table_meta),
            vec![Constraint::Range {
                low: "low".into(),
                middle: "mid".into(),
                high: "high".into(),
                strict: true
            }]
        );
    }

    #[test]
    fn finds_one_hot_groups() {
        let picks: Vec<usize> = (0..300).map(|i| i % 3).collect();
        let one_hot = |k: usize| {
            picks
                .iter()
                .map(|p| f64::from(u8::from(*p == k)))
                .collect::<Vec<f64>>()
        };
        let (table, table_meta) = numeric_table(vec![
            ("x", one_hot(0)),
            ("y", one_hot(1)),
            ("z", one_hot(2)),
            ("v", noise(300, 10)),
        ]);
        let rules = rules_of(&table, &table_meta);
        assert!(
            rules.contains(&Constraint::OneHotEncoding {
                columns: vec!["x".into(), "y".into(), "z".into()]
            }),
            "{rules:?}"
        );
    }

    #[test]
    fn independent_flags_are_not_one_hot() {
        let mut rng = SynthRng::new(11);
        let a: Vec<f64> = (0..300)
            .map(|_| f64::from(u8::from(rng.bernoulli(0.5))))
            .collect();
        let b: Vec<f64> = (0..300)
            .map(|_| f64::from(u8::from(rng.bernoulli(0.5))))
            .collect();
        let (table, table_meta) = numeric_table(vec![("a", a), ("b", b)]);
        assert!(rules_of(&table, &table_meta).is_empty());
    }

    fn category_table(columns: Vec<(&str, Vec<String>)>) -> (Table, TableMeta) {
        let names: Vec<(&str, ColumnMeta)> = columns
            .iter()
            .map(|(n, _)| (*n, ColumnMeta::categorical()))
            .collect();
        let table = Table::new(
            columns
                .iter()
                .map(|(n, v)| Column::string(*n, v.iter().cloned().map(Some).collect()))
                .collect(),
        )
        .unwrap();
        (table, meta(&names))
    }

    #[test]
    fn finds_columns_tied_together_and_merges_them_into_one_group() {
        let cities = ["Paris", "Lyon", "Boston", "Austin", "Kyoto", "Osaka"];
        let countries = ["FR", "FR", "US", "US", "JP", "JP"];
        let continents = ["EU", "EU", "NA", "NA", "AS", "AS"];
        let rows: Vec<usize> = (0..600).map(|i| i % 6).collect();
        let pick = |values: &[&str]| {
            rows.iter()
                .map(|&i| values[i].to_string())
                .collect::<Vec<_>>()
        };
        let (table, table_meta) = category_table(vec![
            ("city", pick(&cities)),
            ("country", pick(&countries)),
            ("continent", pick(&continents)),
        ]);
        let rules = rules_of(&table, &table_meta);
        assert_eq!(
            rules,
            vec![Constraint::FixedCombinations {
                columns: vec!["city".into(), "country".into(), "continent".into()]
            }]
        );
    }

    #[test]
    fn independent_categories_are_not_tied() {
        let mut rng = SynthRng::new(12);
        let draw = |rng: &mut SynthRng, options: &[&str]| -> Vec<String> {
            (0..500)
                .map(|_| options[rng.below(options.len())].to_string())
                .collect()
        };
        let a = draw(&mut rng, &["a", "b", "c"]);
        let b = draw(&mut rng, &["x", "y", "z"]);
        let (table, table_meta) = category_table(vec![("a", a), ("b", b)]);
        assert!(rules_of(&table, &table_meta).is_empty());
    }

    #[test]
    fn a_unique_column_is_not_tied_to_everything() {
        // Every value is new, so any column looks "determined" by this one.
        let unique: Vec<String> = (0..300).map(|i| format!("u{i}")).collect();
        let few: Vec<String> = (0..300).map(|i| format!("c{}", i % 3)).collect();
        let (table, table_meta) = category_table(vec![("unique", unique), ("few", few)]);
        assert!(rules_of(&table, &table_meta).is_empty());
    }

    #[test]
    fn finds_increments() {
        let salary: Vec<f64> = (0..300).map(|i| f64::from(1 + i % 20) * 500.0).collect();
        let (table, table_meta) = numeric_table(vec![("salary", salary)]);
        assert_eq!(
            rules_of(&table, &table_meta),
            vec![Constraint::FixedIncrements {
                column: "salary".into(),
                increment: 500.0
            }]
        );
    }

    #[test]
    fn finds_fractional_increments() {
        let prices: Vec<f64> = (0..300).map(|i| f64::from(1 + i % 20) * 0.25).collect();
        let (table, table_meta) = numeric_table(vec![("price", prices)]);
        assert_eq!(
            rules_of(&table, &table_meta),
            vec![Constraint::FixedIncrements {
                column: "price".into(),
                increment: 0.25
            }]
        );
    }

    #[test]
    fn plain_rounding_is_not_an_increment() {
        let whole: Vec<f64> = (0..300).map(|i| f64::from(i * 7 % 101)).collect();
        let cents: Vec<f64> = (0..300).map(|i| f64::from(i * 7 % 1013) / 100.0).collect();
        let (table, table_meta) = numeric_table(vec![("whole", whole), ("cents", cents)]);
        assert!(rules_of(&table, &table_meta).is_empty());
    }

    #[test]
    fn increment_helper_matches_hand_worked_values() {
        assert_eq!(common_increment(&[10.0, 25.0, 40.0]), Some(5.0));
        assert_eq!(common_increment(&[0.5, 1.5, 2.5]), Some(0.5));
        assert_eq!(common_increment(&[7.0, 11.0]), None);
        assert_eq!(common_increment(&[0.0, 0.0]), None);
        assert_eq!(common_increment(&[std::f64::consts::PI]), None);
    }

    #[test]
    fn keys_and_sensitive_columns_are_never_used() {
        let a = noise(100, 13);
        let b: Vec<f64> = a.iter().map(|x| x + 1.0).collect();
        let table = Table::new(vec![
            Column::num("a", a.iter().copied().map(Some).collect()),
            Column::num("b", b.iter().copied().map(Some).collect()),
        ])
        .unwrap();
        let mut table_meta = meta(&[
            ("a", ColumnMeta::numerical()),
            ("b", ColumnMeta::semantic("latitude")),
        ]);
        assert!(rules_of(&table, &table_meta).is_empty());
        table_meta
            .columns
            .insert("b".into(), ColumnMeta::numerical());
        table_meta.primary_key = Some("a".into());
        assert!(rules_of(&table, &table_meta).is_empty());
    }

    #[test]
    fn too_few_rows_give_no_suggestions() {
        let (table, table_meta) = numeric_table(vec![("a", vec![1.0, 2.0]), ("b", vec![3.0, 4.0])]);
        assert!(rules_of(&table, &table_meta).is_empty());
    }

    #[test]
    fn suggestions_report_their_confirmation_without_data_values() {
        let a = noise(300, 14);
        let b: Vec<f64> = a.iter().map(|x| x + 1.0).collect();
        let (table, table_meta) = numeric_table(vec![("a", a), ("b", b)]);
        let found = find_rules(&table, &table_meta, &RuleFinderOptions::default()).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].confirmed_rows, 90);
        assert!((found[0].max_violation_rate - 3.0 / 90.0).abs() < 1e-12);
        assert!(found[0].evidence.contains("90 held-out rows"));
    }

    #[test]
    fn found_rules_are_accepted_by_a_synthesizer_as_valid_rules() {
        // Rules that Rule Finder suggests must hold on the data it read.
        use crate::constraints::{ConstraintSet, CustomRegistry};
        let low = noise(200, 15);
        let high: Vec<f64> = low.iter().map(|x| x + 1.0).collect();
        let (table, table_meta) = numeric_table(vec![("low", low), ("high", high)]);
        let rules = rules_of(&table, &table_meta);
        assert!(!rules.is_empty());
        ConstraintSet::fit(&rules, &table, &table_meta, &CustomRegistry::new()).unwrap();
    }
}
