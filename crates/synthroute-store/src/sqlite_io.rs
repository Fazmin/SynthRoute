//! Reads a SQLite database's tables, keys and foreign keys, and writes tables to a new
//! database. This is separate from the app's own store, which never holds user data.

use std::path::Path;

use rusqlite::types::ValueRef;
use rusqlite::{Connection, OpenFlags, params_from_iter};
use synthroute_core::table::{format_datetime, format_number};
use synthroute_core::{
    Column, ColumnData, ColumnMeta, Dataset, Metadata, Relationship, Result, SynthError, Table,
};

/// What was read from a database.
#[derive(Debug, Clone, PartialEq)]
pub struct ImportedDatabase {
    pub data: Dataset,
    pub metadata: Metadata,
    /// Things that couldn't be carried over, in plain words.
    pub notes: Vec<String>,
}

fn error(context: &str, cause: rusqlite::Error) -> SynthError {
    SynthError::Store(format!("{context}: {cause}"))
}

/// Quotes a name for SQL, since a table or column can be called anything.
fn quoted(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

/// One column as it was read.
enum Cells {
    Numbers(Vec<Option<f64>>),
    Texts(Vec<Option<String>>),
}

/// Reads one table into columns, leaving out any that hold binary data.
fn read_table(
    connection: &Connection,
    table: &str,
    columns: &[String],
    notes: &mut Vec<String>,
) -> Result<Table> {
    let context = format!("couldn't read table '{table}'");
    let list = columns
        .iter()
        .map(|column| quoted(column))
        .collect::<Vec<_>>()
        .join(", ");
    let mut statement = connection
        .prepare(&format!("SELECT {list} FROM {}", quoted(table)))
        .map_err(|cause| error(&context, cause))?;
    let mut rows = statement
        .query([])
        .map_err(|cause| error(&context, cause))?;
    let mut cells: Vec<Cells> = columns.iter().map(|_| Cells::Numbers(Vec::new())).collect();
    let mut binary = vec![false; columns.len()];
    while let Some(row) = rows.next().map_err(|cause| error(&context, cause))? {
        for (index, cell) in cells.iter_mut().enumerate() {
            let value = row.get_ref(index).map_err(|cause| error(&context, cause))?;
            match value {
                ValueRef::Blob(_) => binary[index] = true,
                ValueRef::Null => match cell {
                    Cells::Numbers(values) => values.push(None),
                    Cells::Texts(values) => values.push(None),
                },
                ValueRef::Integer(number) => push_number(cell, number as f64),
                ValueRef::Real(number) => push_number(cell, number),
                ValueRef::Text(text) => {
                    let text = String::from_utf8_lossy(text).into_owned();
                    if let Cells::Numbers(values) = cell {
                        // A number column that turns out to hold text becomes text.
                        let converted = values
                            .iter()
                            .map(|value| value.map(format_number))
                            .collect();
                        *cell = Cells::Texts(converted);
                    }
                    if let Cells::Texts(values) = cell {
                        values.push(Some(text));
                    }
                }
            }
        }
    }
    let mut out = Vec::with_capacity(columns.len());
    for ((name, cell), is_binary) in columns.iter().zip(cells).zip(&binary) {
        if *is_binary {
            notes.push(format!(
                "Column '{name}' of table '{table}' holds binary data, so it was left out."
            ));
            continue;
        }
        out.push(match cell {
            Cells::Numbers(values) => Column::num(name, values),
            Cells::Texts(values) => Column::string(name, values),
        });
    }
    Table::new(out)
}

fn push_number(cell: &mut Cells, number: f64) {
    match cell {
        Cells::Numbers(values) => values.push(Some(number)),
        Cells::Texts(values) => values.push(Some(format_number(number))),
    }
}

/// What a table's schema says about its keys.
struct TableKeys {
    columns: Vec<String>,
    primary: Vec<String>,
    /// Each foreign key's id, parent table, this table's column, and the parent's column.
    foreign: Vec<(i64, String, String, Option<String>)>,
}

fn table_keys(connection: &Connection, table: &str) -> Result<TableKeys> {
    let context = format!("couldn't read the schema of '{table}'");
    let mut info = connection
        .prepare(&format!("PRAGMA table_info({})", quoted(table)))
        .map_err(|cause| error(&context, cause))?;
    let rows = info
        .query_map([], |row| {
            Ok((row.get::<_, String>(1)?, row.get::<_, i64>(5)?))
        })
        .map_err(|cause| error(&context, cause))?
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|cause| error(&context, cause))?;
    let columns = rows.iter().map(|(name, _)| name.clone()).collect();
    let mut keyed: Vec<(i64, String)> = rows
        .into_iter()
        .filter(|(_, position)| *position > 0)
        .map(|(name, position)| (position, name))
        .collect();
    keyed.sort();
    let primary = keyed.into_iter().map(|(_, name)| name).collect();
    let mut list = connection
        .prepare(&format!("PRAGMA foreign_key_list({})", quoted(table)))
        .map_err(|cause| error(&context, cause))?;
    let foreign = list
        .query_map([], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, Option<String>>(4)?,
            ))
        })
        .map_err(|cause| error(&context, cause))?
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|cause| error(&context, cause))?;
    Ok(TableKeys {
        columns,
        primary,
        foreign,
    })
}

/// Reads every table of a database, with its keys and foreign keys. The file is opened
/// read-only, so reading can't change it.
pub fn read_database(path: impl AsRef<Path>) -> Result<ImportedDatabase> {
    let path = path.as_ref();
    let shown = path.display().to_string();
    let connection = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)
        .map_err(|cause| error(&format!("couldn't open {shown}"), cause))?;
    let context = format!("{shown} couldn't be read as a SQLite database");
    let names: Vec<String> = connection
        .prepare(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name",
        )
        .map_err(|cause| error(&context, cause))?
        .query_map([], |row| row.get(0))
        .map_err(|cause| error(&context, cause))?
        .collect::<std::result::Result<_, _>>()
        .map_err(|cause| error(&context, cause))?;
    if names.is_empty() {
        return Err(SynthError::Data(format!("{shown} has no tables")));
    }
    let mut notes = Vec::new();
    let mut data = Dataset::new();
    let mut keys = Vec::with_capacity(names.len());
    for name in &names {
        let table_keys = table_keys(&connection, name)?;
        data.insert(
            name.clone(),
            read_table(&connection, name, &table_keys.columns, &mut notes)?,
        );
        keys.push((name.clone(), table_keys));
    }
    let mut metadata = Metadata::detect(&data)?;
    apply_keys(&mut metadata, &keys, &mut notes);
    Ok(ImportedDatabase {
        data,
        metadata,
        notes,
    })
}

/// Reads one table from a database, for reopening a project.
pub fn read_database_table(path: impl AsRef<Path>, table: &str) -> Result<Table> {
    let path = path.as_ref();
    let shown = path.display().to_string();
    let connection = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)
        .map_err(|cause| error(&format!("couldn't open {shown}"), cause))?;
    let keys = table_keys(&connection, table)?;
    if keys.columns.is_empty() {
        return Err(SynthError::UnknownTable(table.to_string()));
    }
    read_table(&connection, table, &keys.columns, &mut Vec::new())
}

/// Replaces what detection guessed with what the schema states.
fn apply_keys(metadata: &mut Metadata, keys: &[(String, TableKeys)], notes: &mut Vec<String>) {
    let mut any_declared = false;
    for (name, table_keys) in keys {
        match table_keys.primary.as_slice() {
            [] => {}
            [only] => {
                if let Some(meta) = metadata.tables.get_mut(name)
                    && meta.columns.contains_key(only)
                {
                    meta.primary_key = Some(only.clone());
                    meta.columns.insert(only.clone(), ColumnMeta::id());
                }
            }
            several => notes.push(format!(
                "Table '{name}' has a primary key over {} columns, which isn't supported, so it was left out.",
                several.len()
            )),
        }
    }
    let mut relationships = Vec::new();
    for (name, table_keys) in keys {
        let parts_of = |id: i64| {
            table_keys
                .foreign
                .iter()
                .filter(|foreign| foreign.0 == id)
                .count()
        };
        for (id, parent, column, parent_column) in &table_keys.foreign {
            any_declared = true;
            if parts_of(*id) > 1 {
                notes.push(format!(
                    "Table '{name}' has a foreign key over several columns, which isn't supported, so it was left out."
                ));
                continue;
            }
            let parent_key = metadata
                .tables
                .get(parent)
                .and_then(|meta| meta.primary_key.clone());
            let wanted = parent_column.clone().or_else(|| parent_key.clone());
            if wanted.is_none() || wanted != parent_key {
                notes.push(format!(
                    "The foreign key from '{name}.{column}' to '{parent}' doesn't point at that table's primary key, so it was left out."
                ));
                continue;
            }
            let Some(parent_key) = parent_key else {
                continue;
            };
            if let Some(meta) = metadata.tables.get_mut(name) {
                meta.columns.insert(column.clone(), ColumnMeta::id());
            }
            relationships.push(Relationship {
                parent_table_name: parent.clone(),
                parent_primary_key: parent_key,
                child_table_name: name.clone(),
                child_foreign_key: column.clone(),
            });
        }
    }
    // A schema that states its links is the authority. Without any, what detection found
    // from the data is all there is.
    if any_declared {
        metadata.relationships = relationships;
    }
}

/// One column's SQL type.
fn column_type(data: &ColumnData) -> &'static str {
    match data {
        ColumnData::Num(_) => "REAL",
        ColumnData::Bool(_) => "INTEGER",
        ColumnData::Str(_) | ColumnData::Time(_) => "TEXT",
    }
}

fn create_statement(name: &str, table: &Table, metadata: &Metadata) -> Result<String> {
    let meta = metadata.table(name)?;
    let mut parts = Vec::with_capacity(table.ncols() + 2);
    for column in table.columns() {
        parts.push(format!(
            "{} {}",
            quoted(&column.name),
            column_type(&column.data)
        ));
    }
    if let Some(key) = &meta.primary_key {
        parts.push(format!("PRIMARY KEY ({})", quoted(key)));
    }
    for relationship in &metadata.relationships {
        if relationship.child_table_name == name {
            parts.push(format!(
                "FOREIGN KEY ({}) REFERENCES {} ({})",
                quoted(&relationship.child_foreign_key),
                quoted(&relationship.parent_table_name),
                quoted(&relationship.parent_primary_key)
            ));
        }
    }
    Ok(format!(
        "CREATE TABLE {} ({})",
        quoted(name),
        parts.join(", ")
    ))
}

/// One cell as a SQL value.
fn cell(column: &Column, row: usize, format: Option<&str>) -> rusqlite::types::Value {
    use rusqlite::types::Value;
    match &column.data {
        ColumnData::Num(values) => values[row].map_or(Value::Null, Value::Real),
        ColumnData::Bool(values) => {
            values[row].map_or(Value::Null, |value| Value::Integer(i64::from(value)))
        }
        ColumnData::Str(values) => values[row].clone().map_or(Value::Null, Value::Text),
        ColumnData::Time(values) => values[row].map_or(Value::Null, |micros| {
            Value::Text(format_datetime(
                micros,
                format.unwrap_or(synthroute_core::table::DEFAULT_DATETIME_FORMAT),
            ))
        }),
    }
}

/// Writes tables to a new database, with their keys and foreign keys enforced. It won't
/// overwrite a file, and it leaves nothing behind if it fails.
pub fn write_database(path: impl AsRef<Path>, data: &Dataset, metadata: &Metadata) -> Result<()> {
    let path = path.as_ref();
    if path.exists() {
        return Err(SynthError::Config(format!(
            "{} already exists. Choose a new file.",
            path.display()
        )));
    }
    let outcome = write_new_database(path, data, metadata);
    if outcome.is_err() {
        // Only ever a file this call just created, since it refused any existing one.
        let _ = std::fs::remove_file(path);
    }
    outcome
}

fn write_new_database(path: &Path, data: &Dataset, metadata: &Metadata) -> Result<()> {
    let shown = path.display().to_string();
    let mut connection = Connection::open(path)
        .map_err(|cause| error(&format!("couldn't create {shown}"), cause))?;
    let context = format!("couldn't write {shown}");
    connection
        .execute_batch("PRAGMA foreign_keys = ON;")
        .map_err(|cause| error(&context, cause))?;
    let transaction = connection
        .transaction()
        .map_err(|cause| error(&context, cause))?;
    // Parents first, so each row's foreign key has something to point at.
    for name in metadata.parents_first_order()? {
        let table = data
            .get(&name)
            .ok_or_else(|| SynthError::UnknownTable(name.clone()))?;
        let meta = metadata.table(&name)?;
        transaction
            .execute(&create_statement(&name, table, metadata)?, [])
            .map_err(|cause| error(&context, cause))?;
        let marks = vec!["?"; table.ncols()].join(", ");
        let mut insert = transaction
            .prepare(&format!("INSERT INTO {} VALUES ({marks})", quoted(&name)))
            .map_err(|cause| error(&context, cause))?;
        for row in 0..table.nrows() {
            let values = table.columns().iter().map(|column| {
                let format = meta
                    .columns
                    .get(&column.name)
                    .and_then(|column_meta| column_meta.datetime_format.as_deref());
                cell(column, row, format)
            });
            insert
                .execute(params_from_iter(values))
                .map_err(|cause| error(&format!("couldn't write a row of '{name}'"), cause))?;
        }
    }
    transaction.commit().map_err(|cause| error(&context, cause))
}

#[cfg(test)]
mod tests {
    use super::*;
    use synthroute_core::Sdtype;

    struct Folder(std::path::PathBuf);

    impl Folder {
        fn new(name: &str) -> Self {
            let path = std::env::temp_dir()
                .join(format!("synthroute-sqlite-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn file(&self, name: &str) -> std::path::PathBuf {
            self.0.join(name)
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn shop(path: &Path) {
        let connection = Connection::open(path).unwrap();
        connection
            .execute_batch(
                r#"
                CREATE TABLE customers (id TEXT PRIMARY KEY, name TEXT, age INTEGER);
                CREATE TABLE orders (
                    order_id TEXT PRIMARY KEY,
                    customer TEXT REFERENCES customers(id),
                    total REAL,
                    note TEXT
                );
                INSERT INTO customers VALUES ('c1', 'Ann', 30), ('c2', 'Ben', NULL), ('c3', 'Cy', 41);
                INSERT INTO orders VALUES
                    ('o1', 'c1', 10.5, 'first'),
                    ('o2', 'c1', 20.0, NULL),
                    ('o3', 'c3', 7.25, 'last');
                "#,
            )
            .unwrap();
    }

    #[test]
    fn keys_and_foreign_keys_are_read_from_the_schema() {
        let folder = Folder::new("read");
        let path = folder.file("shop.sqlite");
        shop(&path);
        let imported = read_database(&path).unwrap();
        assert_eq!(imported.data.len(), 2);
        assert_eq!(imported.data["orders"].nrows(), 3);
        let customers = imported.metadata.table("customers").unwrap();
        assert_eq!(customers.primary_key.as_deref(), Some("id"));
        assert_eq!(customers.columns["id"].sdtype, Sdtype::Id);
        assert_eq!(
            imported.metadata.relationships,
            vec![Relationship {
                parent_table_name: "customers".to_string(),
                parent_primary_key: "id".to_string(),
                child_table_name: "orders".to_string(),
                child_foreign_key: "customer".to_string(),
            }]
        );
        imported.metadata.validate().unwrap();
        assert!(imported.notes.is_empty(), "{:?}", imported.notes);
        // Numbers and missing values come through.
        let ages = imported.data["customers"].column("age").unwrap();
        assert_eq!(
            ages.data.as_numbers().unwrap(),
            vec![Some(30.0), None, Some(41.0)]
        );
    }

    #[test]
    fn milestone_gate_a_round_trip_preserves_rows_keys_and_foreign_keys() {
        let folder = Folder::new("round");
        let source = folder.file("in.sqlite");
        shop(&source);
        let first = read_database(&source).unwrap();
        let target = folder.file("out.sqlite");
        write_database(&target, &first.data, &first.metadata).unwrap();
        let second = read_database(&target).unwrap();
        assert_eq!(first.metadata.relationships, second.metadata.relationships);
        for name in ["customers", "orders"] {
            assert_eq!(
                first.metadata.table(name).unwrap().primary_key,
                second.metadata.table(name).unwrap().primary_key
            );
            let (a, b) = (&first.data[name], &second.data[name]);
            assert_eq!(a.nrows(), b.nrows());
            for column in a.columns() {
                assert_eq!(
                    column.data.as_labels(),
                    b.column(&column.name).unwrap().data.as_labels(),
                    "{name}.{}",
                    column.name
                );
            }
        }
        // The written database itself enforces its foreign key.
        let connection = Connection::open(&target).unwrap();
        connection
            .execute_batch("PRAGMA foreign_keys = ON;")
            .unwrap();
        let bad = connection.execute("INSERT INTO orders VALUES ('o9', 'nobody', 1.0, NULL)", []);
        assert!(bad.is_err());
    }

    #[test]
    fn one_table_can_be_read_alone() {
        let folder = Folder::new("one");
        let path = folder.file("shop.sqlite");
        shop(&path);
        let whole = read_database(&path).unwrap();
        let alone = read_database_table(&path, "orders").unwrap();
        assert_eq!(alone.fingerprint(), whole.data["orders"].fingerprint());
        assert!(read_database_table(&path, "nothing").is_err());
    }

    #[test]
    fn broken_foreign_keys_stop_the_write_and_leave_no_file() {
        let folder = Folder::new("broken");
        let source = folder.file("in.sqlite");
        shop(&source);
        let mut imported = read_database(&source).unwrap();
        let orders = imported.data.get_mut("orders").unwrap();
        orders
            .set_column(Column::string(
                "customer",
                vec![Some("nobody".to_string()); 3],
            ))
            .unwrap();
        let target = folder.file("out.sqlite");
        let message = write_database(&target, &imported.data, &imported.metadata)
            .unwrap_err()
            .to_string();
        assert!(message.contains("couldn't"), "{message}");
        assert!(!target.exists());
    }

    #[test]
    fn writing_refuses_to_overwrite_a_file() {
        let folder = Folder::new("overwrite");
        let source = folder.file("in.sqlite");
        shop(&source);
        let imported = read_database(&source).unwrap();
        let before = std::fs::read(&source).unwrap();
        let message = write_database(&source, &imported.data, &imported.metadata)
            .unwrap_err()
            .to_string();
        assert!(message.contains("already exists"), "{message}");
        assert_eq!(before, std::fs::read(&source).unwrap());
    }

    #[test]
    fn reading_never_changes_the_file() {
        let folder = Folder::new("readonly");
        let source = folder.file("in.sqlite");
        shop(&source);
        let before = std::fs::read(&source).unwrap();
        read_database(&source).unwrap();
        assert_eq!(before, std::fs::read(&source).unwrap());
    }

    #[test]
    fn unusual_names_can_t_break_out_of_the_sql() {
        let folder = Folder::new("names");
        let path = folder.file("odd.sqlite");
        let connection = Connection::open(&path).unwrap();
        connection
            .execute_batch(
                r#"CREATE TABLE "my ""table""; --" ("a b" TEXT, "c""d" REAL);
                   INSERT INTO "my ""table""; --" VALUES ('x', 1.5);"#,
            )
            .unwrap();
        drop(connection);
        let imported = read_database(&path).unwrap();
        let name = "my \"table\"; --";
        assert_eq!(imported.data[name].nrows(), 1);
        let target = folder.file("out.sqlite");
        write_database(&target, &imported.data, &imported.metadata).unwrap();
        assert_eq!(read_database(&target).unwrap().data[name].nrows(), 1);
    }

    #[test]
    fn what_can_t_be_carried_over_is_reported() {
        let folder = Folder::new("notes");
        let path = folder.file("odd.sqlite");
        let connection = Connection::open(&path).unwrap();
        connection
            .execute_batch(
                r#"
                CREATE TABLE pairs (a TEXT, b TEXT, PRIMARY KEY (a, b));
                CREATE TABLE files (id TEXT PRIMARY KEY, bytes BLOB);
                INSERT INTO pairs VALUES ('x', 'y');
                INSERT INTO files VALUES ('f1', x'00ff');
                "#,
            )
            .unwrap();
        drop(connection);
        let imported = read_database(&path).unwrap();
        let notes = imported.notes.join(" ");
        assert!(notes.contains("binary data"), "{notes}");
        assert!(notes.contains("over 2 columns"), "{notes}");
        assert!(imported.data["files"].get("bytes").is_none());
    }

    #[test]
    fn a_mixed_column_becomes_text_and_an_empty_database_says_so() {
        let folder = Folder::new("mixed");
        let path = folder.file("mixed.sqlite");
        let connection = Connection::open(&path).unwrap();
        connection
            .execute_batch("CREATE TABLE t (v); INSERT INTO t VALUES (1), ('two'), (3.5), (NULL);")
            .unwrap();
        drop(connection);
        let imported = read_database(&path).unwrap();
        assert_eq!(
            imported.data["t"].column("v").unwrap().data.as_labels(),
            vec![
                Some("1".to_string()),
                Some("two".to_string()),
                Some("3.5".to_string()),
                None
            ]
        );
        let empty = folder.file("empty.sqlite");
        Connection::open(&empty)
            .unwrap()
            .execute_batch("VACUUM;")
            .unwrap();
        let message = read_database(&empty).unwrap_err().to_string();
        assert!(message.contains("no tables"), "{message}");
    }

    #[test]
    fn a_file_that_isn_t_a_database_gets_a_clear_error() {
        let folder = Folder::new("notdb");
        let path = folder.file("fake.sqlite");
        std::fs::write(&path, "this is not a database, just some text").unwrap();
        assert!(read_database(&path).is_err());
    }
}
