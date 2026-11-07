//! Rebalance: generate rows with chosen category shares. Built on conditional sampling, so
//! each category's rows keep the patterns the model learned for it.

use std::collections::BTreeMap;

use synthroute_core::{Job, Result, SynthError, SynthRng, Table, Value};

use crate::single::synthesizer::{Condition, SampleOptions, Synthesizer};

/// Splits `rows` among categories in proportion to `targets`, which needn't add up to 1.
/// Uses largest remainders, so the counts always add up to `rows`.
pub fn allocate_rows(rows: usize, targets: &BTreeMap<String, f64>) -> Result<Vec<(String, usize)>> {
    if targets.is_empty() {
        return Err(SynthError::Config(
            "choose at least one category and its share".to_string(),
        ));
    }
    if let Some((name, _)) = targets
        .iter()
        .find(|(_, share)| !share.is_finite() || **share < 0.0)
    {
        return Err(SynthError::Config(format!(
            "the share for '{name}' must be a number that isn't negative"
        )));
    }
    let total: f64 = targets.values().sum();
    if total <= 0.0 {
        return Err(SynthError::Config(
            "at least one share must be above 0".to_string(),
        ));
    }
    let mut counts: Vec<(String, usize, f64)> = targets
        .iter()
        .map(|(name, share)| {
            let exact = rows as f64 * share / total;
            (name.clone(), exact.floor() as usize, exact - exact.floor())
        })
        .collect();
    let assigned: usize = counts.iter().map(|(_, count, _)| count).sum();
    let mut order: Vec<usize> = (0..counts.len()).collect();
    // Largest remainder first. Ties go in name order, since `targets` is sorted.
    order.sort_by(|a, b| counts[*b].2.total_cmp(&counts[*a].2).then(a.cmp(b)));
    for index in order.into_iter().take(rows - assigned) {
        counts[index].1 += 1;
    }
    Ok(counts
        .into_iter()
        .map(|(name, count, _)| (name, count))
        .collect())
}

impl Synthesizer {
    /// Generates rows with these shares of `column`'s categories, in random order.
    pub fn sample_rebalanced(
        &self,
        rows: usize,
        column: &str,
        targets: &BTreeMap<String, f64>,
        options: &SampleOptions,
        job: &Job,
    ) -> Result<Table> {
        let conditions: Vec<Condition> = allocate_rows(rows, targets)?
            .into_iter()
            .filter(|(_, count)| *count > 0)
            .map(|(category, count)| Condition {
                rows: count,
                values: [(column.to_string(), Value::Str(category))]
                    .into_iter()
                    .collect(),
            })
            .collect();
        let table = self.sample_conditions(&conditions, options, job)?;
        let mut order: Vec<usize> = (0..table.nrows()).collect();
        SynthRng::keyed(options.seed, "rebalance-order").shuffle(&mut order);
        Ok(table.take(&order))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn targets(shares: &[(&str, f64)]) -> BTreeMap<String, f64> {
        shares
            .iter()
            .map(|(name, share)| (name.to_string(), *share))
            .collect()
    }

    #[test]
    fn counts_always_add_up_and_follow_the_shares() {
        let counts = allocate_rows(100, &targets(&[("a", 0.5), ("b", 0.3), ("c", 0.2)])).unwrap();
        assert_eq!(
            counts,
            vec![
                ("a".to_string(), 50),
                ("b".to_string(), 30),
                ("c".to_string(), 20)
            ]
        );
        for rows in [0, 1, 7, 101, 9999] {
            let counts =
                allocate_rows(rows, &targets(&[("a", 1.0), ("b", 1.0), ("c", 1.0)])).unwrap();
            assert_eq!(counts.iter().map(|(_, c)| c).sum::<usize>(), rows);
        }
    }

    #[test]
    fn shares_needn_t_add_up_to_one() {
        let counts = allocate_rows(10, &targets(&[("a", 60.0), ("b", 40.0)])).unwrap();
        assert_eq!(counts, vec![("a".to_string(), 6), ("b".to_string(), 4)]);
    }

    #[test]
    fn bad_shares_get_clear_errors() {
        assert!(allocate_rows(10, &BTreeMap::new()).is_err());
        assert!(allocate_rows(10, &targets(&[("a", 0.0)])).is_err());
        assert!(allocate_rows(10, &targets(&[("a", -1.0), ("b", 2.0)])).is_err());
        assert!(allocate_rows(10, &targets(&[("a", f64::NAN)])).is_err());
    }
}
