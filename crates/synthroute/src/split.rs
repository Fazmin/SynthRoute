//! Splitting real data into rows to train on and rows held back. Held-back rows let
//! the Privacy Audit test whether a model memorized its training data.

use synthroute_core::{SynthRng, Table};

/// Splits rows at random. `holdout_share` is the share held back, and each part
/// always gets at least one row when the table has two or more.
pub fn train_holdout(table: &Table, holdout_share: f64, seed: u64) -> (Table, Table) {
    let mut rows: Vec<usize> = (0..table.nrows()).collect();
    SynthRng::keyed(seed, "train-holdout").shuffle(&mut rows);
    let wanted = (table.nrows() as f64 * holdout_share.clamp(0.0, 1.0)).round() as usize;
    let holdout = if table.nrows() >= 2 {
        wanted.clamp(1, table.nrows() - 1)
    } else {
        0
    };
    let (held, trained) = rows.split_at(holdout);
    (table.take(trained), table.take(held))
}

#[cfg(test)]
mod tests {
    use super::*;
    use synthroute_core::Column;

    fn numbered(rows: usize) -> Table {
        Table::new(vec![Column::num(
            "x",
            (0..rows).map(|i| Some(i as f64)).collect(),
        )])
        .unwrap()
    }

    #[test]
    fn parts_have_the_right_sizes_and_cover_every_row_once() {
        let (train, holdout) = train_holdout(&numbered(100), 0.2, 1);
        assert_eq!(train.nrows(), 80);
        assert_eq!(holdout.nrows(), 20);
        let mut all: Vec<f64> = train
            .column("x")
            .unwrap()
            .data
            .as_numbers()
            .unwrap()
            .into_iter()
            .chain(holdout.column("x").unwrap().data.as_numbers().unwrap())
            .flatten()
            .collect();
        all.sort_unstable_by(f64::total_cmp);
        assert_eq!(all, (0..100).map(f64::from).collect::<Vec<_>>());
    }

    #[test]
    fn the_split_depends_only_on_the_seed() {
        let table = numbered(50);
        assert_eq!(train_holdout(&table, 0.3, 7), train_holdout(&table, 0.3, 7));
        assert_ne!(train_holdout(&table, 0.3, 7), train_holdout(&table, 0.3, 8));
    }

    #[test]
    fn small_tables_keep_a_row_on_each_side() {
        let (train, holdout) = train_holdout(&numbered(2), 0.01, 1);
        assert_eq!((train.nrows(), holdout.nrows()), (1, 1));
        let (train, holdout) = train_holdout(&numbered(2), 0.99, 1);
        assert_eq!((train.nrows(), holdout.nrows()), (1, 1));
        let (train, holdout) = train_holdout(&numbered(1), 0.5, 1);
        assert_eq!((train.nrows(), holdout.nrows()), (1, 0));
    }
}
