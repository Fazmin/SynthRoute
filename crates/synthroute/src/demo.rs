//! Built-in sample data, so anyone can try the library with nothing to hand. Every
//! value is generated here: these rows describe no real people or companies.

use synthroute_core::table::{DEFAULT_DATETIME_FORMAT, parse_datetime};
use synthroute_core::{Column, ColumnMeta, Metadata, SynthRng, Table, TableMeta};

use crate::constraints::Constraint;

/// The sample table's name.
pub const BIKE_RENTALS: &str = "bike_rentals";

/// Fictional bike share rentals. Patterns a model should find: riders on a plan take
/// shorter trips, electric bikes cost more, price follows duration and bike type,
/// and each trip ends after it starts.
pub fn bike_rentals(rows: usize, seed: u64) -> (Table, Metadata) {
    let mut rng = SynthRng::keyed(seed, "demo-bike-rentals");
    let mut plan = Vec::with_capacity(rows);
    let mut bike = Vec::with_capacity(rows);
    let mut started = Vec::with_capacity(rows);
    let mut ended = Vec::with_capacity(rows);
    let mut minutes = Vec::with_capacity(rows);
    let mut price = Vec::with_capacity(rows);
    let mut rating = Vec::with_capacity(rows);
    let mut helmet = Vec::with_capacity(rows);
    let first_day = parse_datetime("2024-04-01 00:00:00", DEFAULT_DATETIME_FORMAT).unwrap_or(0);
    for _ in 0..rows {
        let member = rng.bernoulli(0.6);
        let electric = rng.bernoulli(if member { 0.25 } else { 0.45 });
        // Trip length follows a gamma shape, longer for casual riders.
        let duration = (2.0 + rng.gamma(2.0) * if member { 6.0 } else { 16.0 }).round();
        let base = if electric { 1.0 } else { 0.0 };
        let per_minute = if electric { 0.30 } else { 0.15 };
        let cost = if member {
            base + 0.5 * per_minute * duration
        } else {
            1.5 + base + per_minute * duration
        };
        let day = rng.below(60) as i64;
        let hour = if member {
            // Members ride at commute times.
            if rng.bernoulli(0.5) { 8 } else { 17 }
        } else {
            11 + rng.below(6) as i64
        };
        let minute = rng.below(60) as i64;
        let start = first_day + (day * 86_400 + hour * 3600 + minute * 60) * 1_000_000;
        plan.push(Some(if member { "member" } else { "casual" }.to_string()));
        bike.push(Some(
            if electric { "electric" } else { "classic" }.to_string(),
        ));
        started.push(Some(start));
        ended.push(Some(start + duration as i64 * 60 * 1_000_000));
        minutes.push(Some(duration));
        price.push(Some((cost * 100.0).round() / 100.0));
        // Some riders skip the rating. Long trips rate a little lower.
        rating.push((!rng.bernoulli(0.25)).then(|| {
            let score = 4.4 - duration / 80.0 + 0.6 * rng.normal();
            score.round().clamp(1.0, 5.0)
        }));
        helmet.push(Some(rng.bernoulli(if electric { 0.8 } else { 0.5 })));
    }
    let table = Table::new(vec![
        Column::string(
            "rental_id",
            (0..rows)
                .map(|i| Some(format!("BK-{:06}", i + 1)))
                .collect(),
        ),
        Column::string(
            "rider_email",
            (0..rows)
                .map(|i| Some(format!("rider{i}@bikes.example")))
                .collect(),
        ),
        Column::string("plan", plan),
        Column::string("bike_type", bike),
        Column::time("started_at", started),
        Column::time("ended_at", ended),
        Column::num("minutes", minutes),
        Column::num("price", price),
        Column::num("rating", rating),
        Column::boolean("helmet", helmet),
    ])
    .expect("the columns above have equal lengths");
    let mut minutes_meta = ColumnMeta::numerical();
    minutes_meta.decimal_places = Some(0);
    let mut rating_meta = ColumnMeta::numerical();
    rating_meta.decimal_places = Some(0);
    let meta = TableMeta {
        primary_key: Some("rental_id".to_string()),
        columns: [
            ("rental_id", ColumnMeta::id()),
            ("rider_email", ColumnMeta::semantic("email")),
            ("plan", ColumnMeta::categorical()),
            ("bike_type", ColumnMeta::categorical()),
            ("started_at", ColumnMeta::datetime(DEFAULT_DATETIME_FORMAT)),
            ("ended_at", ColumnMeta::datetime(DEFAULT_DATETIME_FORMAT)),
            ("minutes", minutes_meta),
            ("price", ColumnMeta::numerical()),
            ("rating", rating_meta),
            ("helmet", ColumnMeta::boolean()),
        ]
        .into_iter()
        .map(|(name, column)| (name.to_string(), column))
        .collect(),
        ..TableMeta::default()
    };
    (table, Metadata::single(BIKE_RENTALS, meta))
}

/// The rules that hold in [`bike_rentals`] by construction.
pub fn bike_rental_rules() -> Vec<Constraint> {
    vec![Constraint::Inequality {
        low: "started_at".to_string(),
        high: "ended_at".to_string(),
        strict: true,
    }]
}

#[cfg(test)]
mod tests {
    use super::*;
    use synthroute_core::Dataset;

    #[test]
    fn sample_data_is_valid_and_repeatable() {
        let (table, metadata) = bike_rentals(500, 1);
        let mut dataset = Dataset::new();
        dataset.insert(BIKE_RENTALS.to_string(), table.clone());
        metadata.validate_data(&dataset).unwrap();
        assert_eq!(bike_rentals(500, 1).0, table);
        assert_ne!(bike_rentals(500, 2).0, table);
    }

    #[test]
    fn stated_rules_hold_on_the_sample_data() {
        use crate::constraints::{ConstraintSet, CustomRegistry};
        let (table, metadata) = bike_rentals(500, 3);
        let (_, meta) = metadata.only_table().unwrap();
        ConstraintSet::fit(&bike_rental_rules(), &table, meta, &CustomRegistry::new()).unwrap();
    }

    #[test]
    fn sample_data_has_the_stated_patterns() {
        let (table, _) = bike_rentals(4000, 4);
        let plans = table.column("plan").unwrap().data.as_labels();
        let minutes = table.column("minutes").unwrap().data.as_numbers().unwrap();
        let mean_for = |plan: &str| {
            let picked: Vec<f64> = plans
                .iter()
                .zip(&minutes)
                .filter(|(p, _)| p.as_deref() == Some(plan))
                .filter_map(|(_, m)| *m)
                .collect();
            picked.iter().sum::<f64>() / picked.len() as f64
        };
        assert!(mean_for("casual") > 1.5 * mean_for("member"));
        assert!(table.column("rating").unwrap().data.null_count() > 500);
    }

    #[test]
    fn sample_values_are_visibly_fictional() {
        let (table, _) = bike_rentals(10, 5);
        let emails = table.column("rider_email").unwrap().data.as_labels();
        assert!(
            emails
                .iter()
                .flatten()
                .all(|e| e.ends_with("@bikes.example"))
        );
    }
}
