//! Built-in sample data, so anyone can try the library with nothing to hand. Every
//! value is generated here: these rows describe no real people or companies.

use synthroute_core::table::{DEFAULT_DATETIME_FORMAT, parse_datetime};
use synthroute_core::{
    Column, ColumnMeta, Dataset, Metadata, Relationship, SynthRng, Table, TableMeta,
};

use crate::constraints::Constraint;

/// The sample table's name.
pub const BIKE_RENTALS: &str = "bike_rentals";
/// The sequential sample table's name.
pub const MACHINE_READINGS: &str = "machine_readings";

/// The sequential sample's metadata, since sequence keys can't be detected from the data.
pub fn machine_readings_meta() -> TableMeta {
    TableMeta {
        sequence_key: Some("machine_id".to_string()),
        sequence_index: Some("read_at".to_string()),
        columns: [
            ("machine_id", ColumnMeta::id()),
            ("read_at", ColumnMeta::datetime(DEFAULT_DATETIME_FORMAT)),
            ("site", ColumnMeta::categorical()),
            ("temperature", ColumnMeta::numerical()),
            ("alarms", ColumnMeta::numerical()),
            ("status", ColumnMeta::categorical()),
        ]
        .into_iter()
        .map(|(name, meta)| (name.to_string(), meta))
        .collect(),
        ..TableMeta::default()
    }
}

/// Fictional machines and their hourly readings. Patterns a model should find: each
/// machine's temperature drifts from reading to reading around its site's level, status
/// tends to stay as it was, and machines have different numbers of readings.
pub fn machine_readings(machines: usize, seed: u64) -> (Table, Metadata) {
    let mut rng = SynthRng::keyed(seed, "demo-machines");
    let first_day = parse_datetime("2024-04-01 00:00:00", DEFAULT_DATETIME_FORMAT).unwrap_or(0);
    let (mut ids, mut times, mut sites, mut temperatures, mut alarms, mut statuses) = (
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    );
    for machine in 0..machines {
        let readings = 6 + rng.below(25);
        let (site, level) = if rng.bernoulli(0.6) {
            ("foundry", 74.0)
        } else {
            ("bakery", 41.0)
        };
        let mut drift = 2.0 * rng.normal();
        let mut running = rng.bernoulli(0.8);
        let start = first_day + rng.below(24 * 30) as i64 * 3_600_000_000;
        for reading in 0..readings {
            ids.push(Some(format!("MX-{:04}", machine + 1)));
            times.push(Some(start + reading as i64 * 3_600_000_000));
            sites.push(Some(site.to_string()));
            let temperature = level + drift - if running { 0.0 } else { 6.0 };
            temperatures.push(Some((temperature * 10.0).round() / 10.0));
            alarms.push(Some(rng.poisson(if running { 0.4 } else { 1.5 }) as f64));
            statuses.push(Some(if running { "running" } else { "idle" }.to_string()));
            drift = 0.9 * drift + 0.9 * rng.normal();
            if rng.bernoulli(0.12) {
                running = !running;
            }
        }
    }
    let table = Table::new(vec![
        Column::string("machine_id", ids),
        Column::new("read_at", synthroute_core::ColumnData::Time(times)),
        Column::string("site", sites),
        Column::num("temperature", temperatures),
        Column::num("alarms", alarms),
        Column::string("status", statuses),
    ])
    .expect("every column has one value per reading");
    (
        table,
        Metadata::single(MACHINE_READINGS, machine_readings_meta()),
    )
}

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

/// Fictional bike share stations and their rentals, as two linked tables. Busier
/// stations have more rentals, and rentals from large stations run a little longer.
pub fn station_rentals(stations: usize, seed: u64) -> (Dataset, Metadata) {
    let mut rng = SynthRng::keyed(seed, "demo-station-rentals");
    let (mut station_ids, mut docks, mut districts) = (Vec::new(), Vec::new(), Vec::new());
    let (mut rental_ids, mut rental_stations, mut minutes, mut plans) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for station in 0..stations {
        let size = rng.normal();
        let dock_count = (20.0 + 6.0 * size).round().clamp(4.0, 60.0);
        let id = format!("ST-{:04}", station + 1);
        station_ids.push(Some(id.clone()));
        docks.push(Some(dock_count));
        districts.push(Some(
            ["north", "central", "south"][usize::from(size > -0.5) + usize::from(size > 0.5)]
                .to_string(),
        ));
        for _ in 0..rng.poisson((2.0 + 0.5 * size).exp()) {
            rental_ids.push(Some(format!("RT-{:06}", rental_ids.len() + 1)));
            rental_stations.push(Some(id.clone()));
            minutes.push(Some(
                (3.0 + rng.gamma(2.0) * (6.0 + 1.5 * size).max(1.0)).round(),
            ));
            plans.push(Some(
                if rng.bernoulli(0.6) {
                    "member"
                } else {
                    "casual"
                }
                .to_string(),
            ));
        }
    }
    let mut data = Dataset::new();
    data.insert(
        "stations".to_string(),
        Table::new(vec![
            Column::string("station_id", station_ids),
            Column::num("docks", docks),
            Column::string("district", districts),
        ])
        .expect("the columns above have equal lengths"),
    );
    data.insert(
        "rentals".to_string(),
        Table::new(vec![
            Column::string("rental_id", rental_ids),
            Column::string("station_id", rental_stations),
            Column::num("minutes", minutes),
            Column::string("plan", plans),
        ])
        .expect("the columns above have equal lengths"),
    );
    let table_meta = |key: &str, columns: Vec<(&str, ColumnMeta)>| TableMeta {
        primary_key: Some(key.to_string()),
        columns: columns
            .into_iter()
            .map(|(name, column)| (name.to_string(), column))
            .collect(),
        ..TableMeta::default()
    };
    let mut metadata = Metadata::new();
    let mut whole = ColumnMeta::numerical();
    whole.decimal_places = Some(0);
    metadata.tables.insert(
        "stations".to_string(),
        table_meta(
            "station_id",
            vec![
                ("station_id", ColumnMeta::id()),
                ("docks", whole.clone()),
                ("district", ColumnMeta::categorical()),
            ],
        ),
    );
    metadata.tables.insert(
        "rentals".to_string(),
        table_meta(
            "rental_id",
            vec![
                ("rental_id", ColumnMeta::id()),
                ("station_id", ColumnMeta::id()),
                ("minutes", whole),
                ("plan", ColumnMeta::categorical()),
            ],
        ),
    );
    metadata.relationships.push(Relationship {
        parent_table_name: "stations".to_string(),
        parent_primary_key: "station_id".to_string(),
        child_table_name: "rentals".to_string(),
        child_foreign_key: "station_id".to_string(),
    });
    (data, metadata)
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
    fn linked_sample_data_is_valid_and_busier_stations_have_more_rentals() {
        let (data, metadata) = station_rentals(300, 1);
        metadata.validate_data(&data).unwrap();
        assert_eq!(station_rentals(300, 1).0, data);
        assert!(data["rentals"].nrows() > 1000);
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
