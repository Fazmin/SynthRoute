//! The desktop app's database: projects, settings and run history.
//!
//! This holds app state only. Data stays in its own files, referenced by path and
//! fingerprint, so a project never copies a real table into the database.
//!
//! This crate compiles the C SQLite library through `rusqlite`, the only C code
//! allowed in the workspace.

pub mod sqlite_io;

use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use synthroute_core::{Result, SynthError};

/// Each entry upgrades the database by one version, in order. Never edit an entry
/// that has shipped: add a new one.
const MIGRATIONS: &[&str] = &[r"
    CREATE TABLE settings (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    );
    CREATE TABLE projects (
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL,
        state_json TEXT NOT NULL DEFAULT '{}'
    );
    CREATE TABLE runs (
        id INTEGER PRIMARY KEY,
        project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
        kind TEXT NOT NULL,
        status TEXT NOT NULL,
        summary TEXT NOT NULL DEFAULT '',
        params_json TEXT NOT NULL DEFAULT '{}',
        result_json TEXT NOT NULL DEFAULT '{}',
        started_at INTEGER NOT NULL,
        finished_at INTEGER
    );
    CREATE INDEX runs_by_project ON runs(project_id, started_at);
"];

fn store_error(error: rusqlite::Error) -> SynthError {
    SynthError::Store(error.to_string())
}

fn now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs() as i64)
}

/// A project's listing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectRow {
    pub id: i64,
    pub name: String,
    pub created_at: i64,
    pub updated_at: i64,
}

/// How a run ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RunStatus {
    Running,
    Succeeded,
    Failed,
    Cancelled,
}

impl RunStatus {
    fn as_str(self) -> &'static str {
        match self {
            RunStatus::Running => "running",
            RunStatus::Succeeded => "succeeded",
            RunStatus::Failed => "failed",
            RunStatus::Cancelled => "cancelled",
        }
    }

    fn parse(text: &str) -> Self {
        match text {
            "succeeded" => RunStatus::Succeeded,
            "failed" => RunStatus::Failed,
            "cancelled" => RunStatus::Cancelled,
            _ => RunStatus::Running,
        }
    }

    /// Plain wording for the app.
    pub fn label(self) -> &'static str {
        match self {
            RunStatus::Running => "Running",
            RunStatus::Succeeded => "Finished",
            RunStatus::Failed => "Failed",
            RunStatus::Cancelled => "Cancelled",
        }
    }
}

/// One recorded piece of work, such as training a model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunRow {
    pub id: i64,
    pub project_id: i64,
    pub kind: String,
    pub status: RunStatus,
    pub summary: String,
    pub params_json: String,
    pub result_json: String,
    pub started_at: i64,
    pub finished_at: Option<i64>,
}

/// An open database.
pub struct Store {
    connection: Connection,
}

impl std::fmt::Debug for Store {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Store").finish_non_exhaustive()
    }
}

impl Store {
    /// Opens a database file, creating and upgrading it as needed.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::prepare(Connection::open(path).map_err(store_error)?)
    }

    /// Opens a temporary database, for tests.
    pub fn open_in_memory() -> Result<Self> {
        Self::prepare(Connection::open_in_memory().map_err(store_error)?)
    }

    fn prepare(mut connection: Connection) -> Result<Self> {
        connection
            .execute_batch("PRAGMA foreign_keys = ON;")
            .map_err(store_error)?;
        Self::migrate(&mut connection)?;
        Ok(Self { connection })
    }

    fn migrate(connection: &mut Connection) -> Result<()> {
        let version: i64 = connection
            .query_row("PRAGMA user_version", [], |row| row.get(0))
            .map_err(store_error)?;
        if version as usize > MIGRATIONS.len() {
            return Err(SynthError::Store(format!(
                "the database is from a newer version of the app (version {version}). Update the app to open it."
            )));
        }
        for (index, migration) in MIGRATIONS.iter().enumerate().skip(version as usize) {
            // Each step commits with its version number, so a failure can't leave
            // the database half upgraded.
            let transaction = connection.transaction().map_err(store_error)?;
            transaction.execute_batch(migration).map_err(store_error)?;
            transaction
                .pragma_update(None, "user_version", (index + 1) as i64)
                .map_err(store_error)?;
            transaction.commit().map_err(store_error)?;
        }
        Ok(())
    }

    /// Reads a setting.
    pub fn setting(&self, key: &str) -> Result<Option<String>> {
        self.connection
            .query_row("SELECT value FROM settings WHERE key = ?1", [key], |row| {
                row.get(0)
            })
            .optional()
            .map_err(store_error)
    }

    /// Saves a setting.
    pub fn set_setting(&self, key: &str, value: &str) -> Result<()> {
        self.connection
            .execute(
                "INSERT INTO settings (key, value) VALUES (?1, ?2)
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                [key, value],
            )
            .map_err(store_error)?;
        Ok(())
    }

    /// Creates a project.
    pub fn create_project(&self, name: &str) -> Result<ProjectRow> {
        let time = now();
        self.connection
            .execute(
                "INSERT INTO projects (name, created_at, updated_at) VALUES (?1, ?2, ?2)",
                params![name, time],
            )
            .map_err(store_error)?;
        Ok(ProjectRow {
            id: self.connection.last_insert_rowid(),
            name: name.to_string(),
            created_at: time,
            updated_at: time,
        })
    }

    /// Lists projects, most recently changed first.
    pub fn projects(&self) -> Result<Vec<ProjectRow>> {
        let mut statement = self
            .connection
            .prepare("SELECT id, name, created_at, updated_at FROM projects ORDER BY updated_at DESC, id DESC")
            .map_err(store_error)?;
        statement
            .query_map([], |row| {
                Ok(ProjectRow {
                    id: row.get(0)?,
                    name: row.get(1)?,
                    created_at: row.get(2)?,
                    updated_at: row.get(3)?,
                })
            })
            .map_err(store_error)?
            .collect::<std::result::Result<_, _>>()
            .map_err(store_error)
    }

    /// Renames a project.
    pub fn rename_project(&self, id: i64, name: &str) -> Result<()> {
        self.connection
            .execute(
                "UPDATE projects SET name = ?1, updated_at = ?2 WHERE id = ?3",
                params![name, now(), id],
            )
            .map_err(store_error)?;
        Ok(())
    }

    /// Deletes a project and its run history. Data files aren't touched.
    pub fn delete_project(&self, id: i64) -> Result<()> {
        self.connection
            .execute("DELETE FROM projects WHERE id = ?1", [id])
            .map_err(store_error)?;
        Ok(())
    }

    /// Reads a project's saved state as JSON.
    pub fn project_state(&self, id: i64) -> Result<String> {
        self.connection
            .query_row(
                "SELECT state_json FROM projects WHERE id = ?1",
                [id],
                |row| row.get(0),
            )
            .map_err(store_error)
    }

    /// Saves a project's state as JSON.
    pub fn save_project_state(&self, id: i64, state_json: &str) -> Result<()> {
        self.connection
            .execute(
                "UPDATE projects SET state_json = ?1, updated_at = ?2 WHERE id = ?3",
                params![state_json, now(), id],
            )
            .map_err(store_error)?;
        Ok(())
    }

    /// Records that work has started, and returns its ID.
    pub fn start_run(
        &self,
        project_id: i64,
        kind: &str,
        summary: &str,
        params_json: &str,
    ) -> Result<i64> {
        self.connection
            .execute(
                "INSERT INTO runs (project_id, kind, status, summary, params_json, started_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![
                    project_id,
                    kind,
                    RunStatus::Running.as_str(),
                    summary,
                    params_json,
                    now()
                ],
            )
            .map_err(store_error)?;
        Ok(self.connection.last_insert_rowid())
    }

    /// Records how work ended.
    pub fn finish_run(
        &self,
        id: i64,
        status: RunStatus,
        summary: &str,
        result_json: &str,
    ) -> Result<()> {
        self.connection
            .execute(
                "UPDATE runs SET status = ?1, summary = ?2, result_json = ?3, finished_at = ?4 WHERE id = ?5",
                params![status.as_str(), summary, result_json, now(), id],
            )
            .map_err(store_error)?;
        Ok(())
    }

    /// Lists a project's runs, newest first.
    pub fn runs(&self, project_id: i64) -> Result<Vec<RunRow>> {
        let mut statement = self
            .connection
            .prepare(
                "SELECT id, project_id, kind, status, summary, params_json, result_json, started_at, finished_at
                 FROM runs WHERE project_id = ?1 ORDER BY started_at DESC, id DESC",
            )
            .map_err(store_error)?;
        statement
            .query_map([project_id], |row| {
                let status: String = row.get(3)?;
                Ok(RunRow {
                    id: row.get(0)?,
                    project_id: row.get(1)?,
                    kind: row.get(2)?,
                    status: RunStatus::parse(&status),
                    summary: row.get(4)?,
                    params_json: row.get(5)?,
                    result_json: row.get(6)?,
                    started_at: row.get(7)?,
                    finished_at: row.get(8)?,
                })
            })
            .map_err(store_error)?
            .collect::<std::result::Result<_, _>>()
            .map_err(store_error)
    }

    /// Marks runs left unfinished by a crash or forced quit as failed.
    pub fn close_abandoned_runs(&self) -> Result<usize> {
        self.connection
            .execute(
                "UPDATE runs SET status = ?1, summary = ?2, finished_at = ?3 WHERE status = ?4",
                params![
                    RunStatus::Failed.as_str(),
                    "The app closed before this finished.",
                    now(),
                    RunStatus::Running.as_str()
                ],
            )
            .map_err(store_error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store() -> Store {
        Store::open_in_memory().unwrap()
    }

    #[test]
    fn settings_round_trip_and_overwrite() {
        let store = store();
        assert_eq!(store.setting("theme").unwrap(), None);
        store.set_setting("theme", "dark").unwrap();
        store.set_setting("theme", "light").unwrap();
        assert_eq!(store.setting("theme").unwrap().as_deref(), Some("light"));
    }

    #[test]
    fn projects_can_be_created_listed_renamed_and_deleted() {
        let store = store();
        let first = store.create_project("One").unwrap();
        let second = store.create_project("Two").unwrap();
        assert_eq!(store.projects().unwrap().len(), 2);
        store.rename_project(first.id, "Renamed").unwrap();
        assert!(
            store
                .projects()
                .unwrap()
                .iter()
                .any(|p| p.name == "Renamed")
        );
        store.delete_project(second.id).unwrap();
        assert_eq!(store.projects().unwrap().len(), 1);
    }

    #[test]
    fn project_state_round_trips() {
        let store = store();
        let project = store.create_project("P").unwrap();
        assert_eq!(store.project_state(project.id).unwrap(), "{}");
        store.save_project_state(project.id, r#"{"a":1}"#).unwrap();
        assert_eq!(store.project_state(project.id).unwrap(), r#"{"a":1}"#);
        assert!(store.project_state(999).is_err());
    }

    #[test]
    fn runs_record_how_they_ended() {
        let store = store();
        let project = store.create_project("P").unwrap();
        let run = store
            .start_run(project.id, "train", "Training", r#"{"seed":1}"#)
            .unwrap();
        let runs = store.runs(project.id).unwrap();
        assert_eq!(runs[0].status, RunStatus::Running);
        assert_eq!(runs[0].finished_at, None);
        store
            .finish_run(run, RunStatus::Succeeded, "Trained", r#"{"ok":true}"#)
            .unwrap();
        let runs = store.runs(project.id).unwrap();
        assert_eq!(runs[0].status, RunStatus::Succeeded);
        assert_eq!(runs[0].summary, "Trained");
        assert_eq!(runs[0].params_json, r#"{"seed":1}"#);
        assert_eq!(runs[0].result_json, r#"{"ok":true}"#);
        assert!(runs[0].finished_at.is_some());
    }

    #[test]
    fn newest_runs_come_first() {
        let store = store();
        let project = store.create_project("P").unwrap();
        let first = store.start_run(project.id, "a", "", "{}").unwrap();
        let second = store.start_run(project.id, "b", "", "{}").unwrap();
        let ids: Vec<i64> = store
            .runs(project.id)
            .unwrap()
            .iter()
            .map(|r| r.id)
            .collect();
        assert_eq!(ids, vec![second, first]);
    }

    #[test]
    fn deleting_a_project_removes_its_runs() {
        let store = store();
        let project = store.create_project("P").unwrap();
        store.start_run(project.id, "a", "", "{}").unwrap();
        store.delete_project(project.id).unwrap();
        assert!(store.runs(project.id).unwrap().is_empty());
    }

    #[test]
    fn runs_left_open_by_a_crash_are_marked_failed() {
        let store = store();
        let project = store.create_project("P").unwrap();
        store
            .start_run(project.id, "train", "Training", "{}")
            .unwrap();
        assert_eq!(store.close_abandoned_runs().unwrap(), 1);
        let run = &store.runs(project.id).unwrap()[0];
        assert_eq!(run.status, RunStatus::Failed);
        assert!(run.summary.contains("closed"));
    }

    #[test]
    fn databases_persist_on_disk_and_keep_their_version() {
        let folder = std::env::temp_dir().join(format!("synthroute-store-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let path = folder.join("app.sqlite");
        {
            let store = Store::open(&path).unwrap();
            store.create_project("Kept").unwrap();
        }
        let store = Store::open(&path).unwrap();
        assert_eq!(store.projects().unwrap()[0].name, "Kept");
        let version: i64 = store
            .connection
            .query_row("PRAGMA user_version", [], |row| row.get(0))
            .unwrap();
        assert_eq!(version as usize, MIGRATIONS.len());
        drop(store);
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn a_database_from_a_newer_app_is_refused_with_guidance() {
        let mut connection = Connection::open_in_memory().unwrap();
        connection.pragma_update(None, "user_version", 999).unwrap();
        let error = Store::migrate(&mut connection).unwrap_err().to_string();
        assert!(error.contains("newer version"), "{error}");
    }
}
