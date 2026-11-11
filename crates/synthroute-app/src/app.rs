//! The app: its state, its actions and its frame. Screens draw and report what was
//! asked for. The actions here do the work, so they can be tested without a window.

use std::path::{Path, PathBuf};

use egui::{CentralPanel, Context, Frame, Margin, Panel, RichText, ThemePreference, Ui};
use synthroute::arena::run_arena;
use synthroute::recipe::Recipe;
use synthroute::{Constraint, Metadata, Result, SynthError, Table, split::train_holdout};
use synthroute_store::sqlite_io::write_database;
use synthroute_store::{ProjectRow, RunRow, RunStatus, Store};

use crate::jobs::{JobOutput, RunningJob, describe_seconds, output_summary};
use crate::screens;
use crate::state::{
    LoadedTable, ModelHandle, Project, SavedProject, Screen, SuggestionRow, TrainSettings,
    TrainedModel, profile,
};
use crate::theme::{self, Palette, size};
use crate::widgets::{self, StationState, Tone};
use crate::work;

/// How the user wants the app themed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThemeChoice {
    System,
    Light,
    Dark,
}

impl ThemeChoice {
    pub const ALL: [ThemeChoice; 3] = [ThemeChoice::System, ThemeChoice::Light, ThemeChoice::Dark];

    pub fn label(self) -> &'static str {
        match self {
            ThemeChoice::System => "Match system",
            ThemeChoice::Light => "Light",
            ThemeChoice::Dark => "Dark",
        }
    }

    fn key(self) -> &'static str {
        match self {
            ThemeChoice::System => "system",
            ThemeChoice::Light => "light",
            ThemeChoice::Dark => "dark",
        }
    }

    fn from_key(key: &str) -> Self {
        match key {
            "light" => ThemeChoice::Light,
            "dark" => ThemeChoice::Dark,
            _ => ThemeChoice::System,
        }
    }

    fn preference(self) -> ThemePreference {
        match self {
            ThemeChoice::System => ThemePreference::System,
            ThemeChoice::Light => ThemePreference::Light,
            ThemeChoice::Dark => ThemePreference::Dark,
        }
    }
}

/// App-wide settings, saved in the database.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Settings {
    pub theme: ThemeChoice,
    /// Worker threads. 0 uses every core. Takes effect at the next launch.
    pub threads: usize,
    /// The seed a new project starts with.
    pub default_seed: u64,
    /// Whether Quick Start adds the rules Rule Finder suggests before training.
    pub quick_start_rules: bool,
}

/// A message shown above the current screen.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Notice {
    pub tone: Tone,
    pub text: String,
}

/// Rows in the built-in sample data.
const SAMPLE_ROWS: usize = 5000;
/// Parent rows in the built-in linked sample data.
const SAMPLE_STATIONS: usize = 300;
const SAMPLE_MACHINES: usize = 200;

/// The whole app.
pub struct SynthRouteApp {
    pub store: Store,
    pub data_folder: PathBuf,
    pub settings: Settings,
    pub screen: Screen,
    pub project: Option<Project>,
    pub projects: Vec<ProjectRow>,
    pub runs: Vec<RunRow>,
    pub notice: Option<Notice>,
    pub job: Option<RunningJob>,
    /// A table's schema to apply once its file has loaded.
    pending_table_meta: Option<(String, synthroute::TableMeta)>,
    pub new_project_name: String,
    pub rename_buffer: Option<(i64, String)>,
    pub delete_confirm: Option<i64>,
    ctx: Option<Context>,
    styled: bool,
}

impl SynthRouteApp {
    /// Opens the app on a database. Runs a crash left open are marked as failed.
    pub fn new(store: Store, data_folder: PathBuf) -> Result<Self> {
        store.close_abandoned_runs()?;
        let settings = Settings {
            theme: ThemeChoice::from_key(&store.setting("theme")?.unwrap_or_default()),
            threads: store
                .setting("threads")?
                .and_then(|v| v.parse().ok())
                .unwrap_or(0),
            default_seed: store
                .setting("default_seed")?
                .and_then(|v| v.parse().ok())
                .unwrap_or(0),
            quick_start_rules: store
                .setting("quick_start_rules")?
                .and_then(|v| v.parse().ok())
                .unwrap_or(true),
        };
        let projects = store.projects()?;
        Ok(Self {
            store,
            data_folder,
            settings,
            screen: Screen::Home,
            project: None,
            projects,
            runs: Vec::new(),
            notice: None,
            job: None,
            pending_table_meta: None,
            new_project_name: String::new(),
            rename_buffer: None,
            delete_confirm: None,
            ctx: None,
            styled: false,
        })
    }

    fn repaint_handle(&self) -> impl Fn() + Send + Sync + 'static + use<> {
        let ctx = self.ctx.clone();
        move || {
            if let Some(ctx) = &ctx {
                ctx.request_repaint();
            }
        }
    }

    /// Shows a message, or replaces the current one.
    pub fn notify(&mut self, tone: Tone, text: impl Into<String>) {
        self.notice = Some(Notice {
            tone,
            text: text.into(),
        });
    }

    /// Shows a failed action's error.
    fn report(&mut self, outcome: Result<()>) {
        if let Err(error) = outcome {
            self.notify(Tone::Bad, error.to_string());
        }
    }

    /// True while background work is running.
    pub fn is_busy(&self) -> bool {
        self.job.is_some()
    }

    // ---- Settings ----

    /// Changes the theme and remembers the choice.
    pub fn set_theme(&mut self, choice: ThemeChoice) {
        self.settings.theme = choice;
        if let Some(ctx) = &self.ctx {
            ctx.set_theme(choice.preference());
        }
        let saved = self.store.set_setting("theme", choice.key());
        self.report(saved);
    }

    /// Saves the settings other than the theme.
    pub fn save_settings(&mut self) {
        let saved = self
            .store
            .set_setting("threads", &self.settings.threads.to_string())
            .and_then(|()| {
                self.store
                    .set_setting("default_seed", &self.settings.default_seed.to_string())
            })
            .and_then(|()| {
                self.store.set_setting(
                    "quick_start_rules",
                    &self.settings.quick_start_rules.to_string(),
                )
            });
        self.report(saved);
    }

    // ---- Projects ----

    fn refresh_projects(&mut self) {
        match self.store.projects() {
            Ok(projects) => self.projects = projects,
            Err(error) => self.notify(Tone::Bad, error.to_string()),
        }
    }

    fn refresh_runs(&mut self) {
        let Some(id) = self.project.as_ref().map(|project| project.id) else {
            self.runs.clear();
            return;
        };
        match self.store.runs(id) {
            Ok(runs) => self.runs = runs,
            Err(error) => self.notify(Tone::Bad, error.to_string()),
        }
    }

    /// Creates a project and opens it.
    pub fn create_project(&mut self, name: &str) -> Result<()> {
        let name = name.trim();
        let name = if name.is_empty() {
            "Untitled project"
        } else {
            name
        };
        let row = self.store.create_project(name)?;
        let mut project = Project::empty(row.id, row.name);
        project.train.seed = self.settings.default_seed;
        project.generate.seed = self.settings.default_seed;
        self.project = Some(project);
        self.notice = None;
        self.screen = Screen::Data;
        self.save_project();
        self.refresh_projects();
        self.refresh_runs();
        Ok(())
    }

    /// Writes the open project's state to the database.
    pub fn save_project(&mut self) {
        let Some(project) = &self.project else { return };
        let saved = serde_json::to_string(&project.saved())
            .map_err(SynthError::from)
            .and_then(|text| self.store.save_project_state(project.id, &text));
        self.report(saved);
    }

    /// Opens a project, reading its files again. Files that moved or changed are
    /// reported rather than stopping the project from opening.
    pub fn open_project(&mut self, id: i64) -> Result<()> {
        let row = self
            .projects
            .iter()
            .find(|row| row.id == id)
            .cloned()
            .ok_or_else(|| SynthError::Store(format!("no project with ID {id}")))?;
        let saved: SavedProject = serde_json::from_str(&self.store.project_state(id)?)?;
        let mut project = Project::empty(row.id, row.name);
        for entry in &saved.tables {
            match work::read_table(&entry.path, &entry.name) {
                Ok(table) => {
                    let fingerprint = table.fingerprint();
                    if fingerprint != entry.fingerprint {
                        project.open_notes.push(format!(
                            "{} changed since it was added. Train again to use the new data.",
                            entry.path.display()
                        ));
                    }
                    let loaded = LoadedTable {
                        path: entry.path.clone(),
                        profile: profile(&table),
                        table,
                        fingerprint,
                    };
                    project.tables.insert(entry.name.clone(), loaded);
                }
                Err(_) => project.open_notes.push(format!(
                    "Can't find {}. Add the file again to use this table.",
                    entry.path.display()
                )),
            }
        }
        if let Some(metadata) = saved.metadata {
            project.metadata = metadata;
            project
                .metadata
                .tables
                .retain(|name, _| saved.tables.iter().any(|t| &t.name == name));
        }
        project.rules = saved.rules;
        project.train = saved.train;
        project.generate = saved.generate;
        project.arena = saved.arena;
        for (name, loaded) in &project.tables {
            if let Ok(meta) = project.metadata.table(name) {
                project
                    .findings
                    .insert(name.clone(), work::scan_for_review(&loaded.table, meta));
            }
        }
        project.check_schema();
        project.settle_model_choice();
        if let Some(path) = saved.model_path {
            restore_model(&mut project, &path);
        }
        restore_synthetic(&mut project, &saved.synthetic_paths);
        let notes = project.open_notes.join(" ");
        self.project = Some(project);
        self.screen = Screen::Data;
        self.notice = (!notes.is_empty()).then_some(Notice {
            tone: Tone::Warn,
            text: notes,
        });
        self.refresh_runs();
        Ok(())
    }

    /// Returns to the project list.
    pub fn close_project(&mut self) {
        self.save_project();
        self.project = None;
        self.screen = Screen::Home;
        self.notice = None;
        self.refresh_projects();
    }

    pub fn rename_project(&mut self, id: i64, name: &str) -> Result<()> {
        let name = name.trim();
        if name.is_empty() {
            return Err(SynthError::Config("A project needs a name.".to_string()));
        }
        self.store.rename_project(id, name)?;
        if let Some(project) = self.project.as_mut().filter(|project| project.id == id) {
            project.name = name.to_string();
        }
        self.refresh_projects();
        Ok(())
    }

    /// Removes a project and its history. Data files and models aren't touched.
    pub fn delete_project(&mut self, id: i64) -> Result<()> {
        self.store.delete_project(id)?;
        if self
            .project
            .as_ref()
            .is_some_and(|project| project.id == id)
        {
            self.project = None;
            self.screen = Screen::Home;
        }
        self.refresh_projects();
        Ok(())
    }

    // ---- Background work ----

    fn begin(&mut self, job: RunningJob, params: &str) {
        let mut job = job;
        if let Some(project) = &self.project {
            match self
                .store
                .start_run(project.id, job.kind, &job.title, params)
            {
                Ok(id) => job.run_id = Some(id),
                Err(error) => self.notify(
                    Tone::Warn,
                    format!("This run won't appear in history: {error}"),
                ),
            }
        }
        self.job = Some(job);
        self.refresh_runs();
    }

    /// Asks running work to stop.
    pub fn cancel_job(&mut self) {
        if let Some(job) = &mut self.job {
            job.cancel();
        }
    }

    /// Reads CSV files into the project.
    pub fn add_files(&mut self, paths: Vec<PathBuf>) {
        if self.is_busy() || paths.is_empty() {
            return;
        }
        if self.project.is_none()
            && let Err(error) = self.create_project(&project_name_from(&paths))
        {
            self.notify(Tone::Bad, error.to_string());
            return;
        }
        let existing = self
            .project
            .as_ref()
            .map(|project| project.metadata.clone());
        let job = RunningJob::spawn("Reading files", "load", self.repaint_handle(), move |job| {
            work::load_files(&paths, existing.as_ref(), job).map(JobOutput::Loaded)
        });
        self.begin(job, "{}");
    }

    /// Adds the fictional sample table to the project.
    pub fn add_sample_data(&mut self) {
        if self.project.is_none()
            && let Err(error) = self.create_project("Bike rentals sample")
        {
            self.notify(Tone::Bad, error.to_string());
            return;
        }
        let Some(project) = &self.project else { return };
        let folder = work::project_folder(&self.data_folder, project.id);
        match work::write_sample_data(&folder, SAMPLE_ROWS) {
            Ok(path) => self.add_files(vec![path]),
            Err(error) => self.notify(Tone::Bad, error.to_string()),
        }
    }

    /// Adds the fictional sequential sample table to the project.
    pub fn add_sequence_sample_data(&mut self) {
        if self.project.is_none()
            && let Err(error) = self.create_project("Machine readings sample")
        {
            self.notify(Tone::Bad, error.to_string());
            return;
        }
        let Some(project) = &self.project else { return };
        let folder = work::project_folder(&self.data_folder, project.id);
        match work::write_sequence_sample_data(&folder, SAMPLE_MACHINES) {
            Ok(path) => {
                // Sequence keys can't be detected, so the sample's schema comes with it.
                self.pending_table_meta = Some((
                    synthroute::demo::MACHINE_READINGS.to_string(),
                    synthroute::demo::machine_readings_meta(),
                ));
                self.add_files(vec![path]);
            }
            Err(error) => self.notify(Tone::Bad, error.to_string()),
        }
    }

    /// Adds the fictional linked sample tables to the project.
    pub fn add_linked_sample_data(&mut self) {
        if self.project.is_none()
            && let Err(error) = self.create_project("Linked bike stations sample")
        {
            self.notify(Tone::Bad, error.to_string());
            return;
        }
        let Some(project) = &self.project else { return };
        let folder = work::project_folder(&self.data_folder, project.id);
        match work::write_linked_sample_data(&folder, SAMPLE_STATIONS) {
            Ok(paths) => self.add_files(paths),
            Err(error) => self.notify(Tone::Bad, error.to_string()),
        }
    }

    /// Looks for rules in the active table.
    pub fn find_rules(&mut self) {
        let Some(project) = &self.project else { return };
        let Some(name) = project.active_table_name() else {
            return;
        };
        let (Some(loaded), Ok(meta)) = (project.tables.get(&name), project.metadata.table(&name))
        else {
            return;
        };
        let (table, meta, seed) = (loaded.table.clone(), meta.clone(), project.train.seed);
        let job = RunningJob::spawn(
            "Looking for rules",
            "rules",
            self.repaint_handle(),
            move |job| {
                work::suggest_rules(&table, &meta, seed, job)
                    .map(|found| JobOutput::RulesFound { table: name, found })
            },
        );
        self.begin(job, "{}");
    }

    /// Why training can't start, if so.
    pub fn training_blocker(&self) -> Option<String> {
        let project = self.project.as_ref()?;
        if !project.has_data() {
            return Some("Add a table first.".to_string());
        }
        project
            .schema_problem
            .as_ref()
            .map(|problem| format!("Fix the schema first: {problem}"))
            .or_else(|| project.train.problem())
    }

    /// Trains the chosen model.
    pub fn train(&mut self) {
        if let Some(blocker) = self.training_blocker() {
            self.notify(Tone::Warn, blocker);
            return;
        }
        let Some(project) = &mut self.project else {
            return;
        };
        project.settle_model_choice();
        let Some(name) = project.active_table_name() else {
            return;
        };
        let data = project.dataset();
        let metadata = project.metadata.clone();
        let rules = project.rules.clone();
        let settings = project.train.clone();
        let params = serde_json::to_string(&settings).unwrap_or_default();
        let path = work::project_folder(&self.data_folder, project.id).join("model.srm");
        let title = format!("Training {}", settings.model.title());
        let job = RunningJob::spawn(title, "train", self.repaint_handle(), move |job| {
            work::train_model(&name, &data, &metadata, &rules, &settings, &path, job)
                .map(JobOutput::Trained)
        });
        self.begin(job, &params);
    }

    /// Generates rows from the trained model.
    pub fn generate(&mut self) {
        let Some(project) = &self.project else { return };
        let Some(model) = &project.model else {
            self.notify(Tone::Warn, "Train a model first.");
            return;
        };
        let handle = model.handle.clone();
        let settings = project.generate.clone();
        let params = serde_json::to_string(&settings).unwrap_or_default();
        let job = RunningJob::spawn(
            "Generating rows",
            "generate",
            self.repaint_handle(),
            move |job| work::generate_rows(&handle, &settings, job).map(JobOutput::Generated),
        );
        self.begin(job, &params);
    }

    /// Scores the generated rows.
    pub fn evaluate(&mut self) {
        let Some(project) = &self.project else { return };
        let (Some(model), Some(synthetic)) = (project.model.clone(), project.synthetic.clone())
        else {
            self.notify(Tone::Warn, "Generate rows first.");
            return;
        };
        let job = RunningJob::spawn("Scoring", "evaluate", self.repaint_handle(), move |job| {
            work::score(&model, &synthetic, job).map(|scores| JobOutput::Scored(Box::new(scores)))
        });
        self.begin(job, "{}");
    }

    /// Runs the rest of the route with sensible defaults: marks flagged personal data,
    /// adds Rule Finder's suggestions if settings ask and the model uses rules, trains,
    /// generates as many rows as were trained on, and scores them.
    pub fn quick_start(&mut self) {
        if let Some(blocker) = self.training_blocker() {
            self.notify(Tone::Warn, blocker);
            return;
        }
        let Some(project) = &mut self.project else {
            return;
        };
        project.settle_model_choice();
        let Some(name) = project.active_table_name() else {
            return;
        };
        let find_rules = self.settings.quick_start_rules && project.train.model.uses_rules();
        // Suggestions unticked on the Rules screen stay out.
        let declined: Vec<Constraint> = project
            .suggestions
            .iter()
            .filter(|row| row.table == name && !row.selected)
            .map(|row| row.suggestion.rule.clone())
            .collect();
        let data = project.dataset();
        let mut metadata = project.metadata.clone();
        let findings = project.findings.clone();
        let mut rules = project.rules.clone();
        let train = project.train.clone();
        let mut generate = project.generate.clone();
        let path = work::project_folder(&self.data_folder, project.id).join("model.srm");
        let params = serde_json::to_string(&train).unwrap_or_default();
        let job = RunningJob::spawn(
            "Quick start",
            "quick_start",
            self.repaint_handle(),
            move |job| {
                for (table, table_findings) in &findings {
                    for finding in table_findings {
                        work::apply_finding(&mut metadata, table, finding)?;
                    }
                }
                // After the findings, so rules never involve a column that gets fake values.
                let added_rules = if find_rules {
                    work::add_suggested_rules(
                        &mut rules, &name, &data, &metadata, &declined, train.seed, job,
                    )?
                } else {
                    0
                };
                let model = work::train_model(&name, &data, &metadata, &rules, &train, &path, job)?;
                generate.rows = model.train_rows();
                generate.scale = 1.0;
                let synthetic = work::generate_rows(&model.handle, &generate, job)?;
                let scores = work::score(&model, &synthetic, job)?;
                Ok(JobOutput::QuickStart {
                    metadata,
                    rules,
                    added_rules,
                    model: Box::new(model),
                    synthetic,
                    scores: Box::new(scores),
                })
            },
        );
        self.begin(job, &params);
    }

    /// Takes in news from running work, and applies its result when it ends.
    pub fn poll_job(&mut self) {
        let Some(job) = &mut self.job else { return };
        let Some(outcome) = job.poll() else { return };
        let run_id = job.run_id;
        let title = job.title.clone();
        self.job = None;
        match outcome {
            Ok(output) => {
                let summary = output_summary(&output);
                let made_rows = matches!(
                    output,
                    JobOutput::Generated(_) | JobOutput::QuickStart { .. }
                );
                self.apply_output(output);
                let result = if made_rows {
                    self.current_recipe_json()
                } else {
                    "{}".to_string()
                };
                if let Some(id) = run_id {
                    let finished =
                        self.store
                            .finish_run(id, RunStatus::Succeeded, &summary, &result);
                    self.report(finished);
                }
            }
            Err(SynthError::Cancelled) => {
                self.finish_run(
                    run_id,
                    RunStatus::Cancelled,
                    &format!("{title} was cancelled."),
                );
                self.notify(Tone::Note, format!("{title} was cancelled."));
            }
            Err(error) => {
                let text = error.to_string();
                self.finish_run(run_id, RunStatus::Failed, &text);
                self.notify(Tone::Bad, text);
            }
        }
        self.refresh_runs();
    }

    /// The current run as a recipe, for its history entry. A run that can't be described
    /// still succeeded, and just can't be repeated.
    fn current_recipe_json(&self) -> String {
        self.project
            .as_ref()
            .and_then(|project| work::recipe_for(project).ok())
            .and_then(|recipe| recipe.to_json().ok())
            .unwrap_or_else(|| "{}".to_string())
    }

    /// Repeats a run from history, to check that it makes the same rows.
    pub fn rerun(&mut self, recipe: &str) {
        let recipe = match Recipe::from_json(recipe) {
            Ok(recipe) => recipe,
            Err(error) => {
                self.notify(Tone::Bad, error.to_string());
                return;
            }
        };
        let job = RunningJob::spawn(
            "Running again",
            "run_again",
            self.repaint_handle(),
            move |job| work::rerun_recipe(&recipe, job),
        );
        self.begin(job, "{}");
    }

    /// Why the arena can't run on this project, if so.
    pub fn arena_blocker(&self) -> Option<String> {
        let project = self.project.as_ref()?;
        if !project.has_data() {
            return Some("Add a table first.".to_string());
        }
        if project.tables.len() > 1 {
            return Some(
                "The arena compares single-table models, and this project has linked tables."
                    .to_string(),
            );
        }
        if project
            .metadata
            .tables
            .values()
            .any(|meta| meta.sequence_key.is_some())
        {
            return Some(
                "The arena compares single-table models, and this table has sequences.".to_string(),
            );
        }
        if let Some(problem) = &project.schema_problem {
            return Some(format!("Fix the schema first: {problem}"));
        }
        if project.arena.models.is_empty() {
            return Some("Choose at least one model to compare.".to_string());
        }
        None
    }

    /// Compares the chosen models on the project's table.
    pub fn run_arena(&mut self) {
        if let Some(blocker) = self.arena_blocker() {
            self.notify(Tone::Warn, blocker);
            return;
        }
        let Some(project) = &self.project else { return };
        let Some(name) = project.active_table_name() else {
            return;
        };
        let Some(loaded) = project.tables.get(&name) else {
            return;
        };
        let Ok(meta) = project.metadata.table(&name) else {
            return;
        };
        let table = loaded.table.clone();
        let metadata = synthroute::Metadata::single(&name, meta.clone());
        let options = work::arena_options(project, &name);
        let job = RunningJob::spawn(
            "Comparing models",
            "arena",
            self.repaint_handle(),
            move |job| {
                run_arena(&table, &metadata, &options, job)
                    .map(|report| JobOutput::Arena(Box::new(report)))
            },
        );
        self.begin(job, "{}");
    }

    /// Writes generated rows to a new SQLite database, with their keys.
    pub fn export_synthetic_database(&self, path: &Path) -> Result<()> {
        let Some(project) = &self.project else {
            return Ok(());
        };
        let (Some(data), Some(model)) = (&project.synthetic, &project.model) else {
            return Err(SynthError::Sampling(
                "nothing has been generated yet".to_string(),
            ));
        };
        write_database(path, data, &model.handle.metadata())
    }

    fn finish_run(&mut self, run_id: Option<i64>, status: RunStatus, summary: &str) {
        if let Some(id) = run_id {
            let finished = self.store.finish_run(id, status, summary, "{}");
            self.report(finished);
        }
    }

    fn apply_output(&mut self, output: JobOutput) {
        let data_folder = self.data_folder.clone();
        let Some(project) = &mut self.project else {
            return;
        };
        let mut then_evaluate = false;
        match output {
            JobOutput::Loaded(files) => {
                project.metadata = files.metadata;
                project.findings.extend(files.findings);
                let notes = files.notes;
                if let Some((name, meta)) = self.pending_table_meta.take() {
                    project
                        .train
                        .par
                        .context
                        .insert(name.clone(), ["site".to_string()].into_iter().collect());
                    project.metadata.tables.insert(name, meta);
                }
                let first = files.tables.first().map(|(name, _)| name.clone());
                for (name, table) in files.tables {
                    project.tables.insert(name, table);
                }
                project.active_table = first;
                project.settle_model_choice();
                project.check_schema();
                project.mark_changed();
                self.notice = None;
                if !notes.is_empty() {
                    self.notify(Tone::Note, notes.join(" "));
                }
            }
            JobOutput::RulesFound { table, found } => {
                let count = found.len();
                project.suggestions.retain(|row| row.table != table);
                project
                    .suggestions
                    .extend(found.into_iter().map(|suggestion| SuggestionRow {
                        table: table.clone(),
                        suggestion,
                        selected: true,
                    }));
                if count == 0 {
                    self.notice = Some(Notice {
                        tone: Tone::Note,
                        text: "No rules stood out in this table. You can still add your own below."
                            .to_string(),
                    });
                }
            }
            JobOutput::Trained(model) => {
                project.generate.rows = model.train_rows();
                project.generate.scale = 1.0;
                project.model = Some(model);
                project.model_is_stale = false;
                project.synthetic = None;
                project.synthetic_paths.clear();
                project.scores = None;
                self.notice = None;
            }
            JobOutput::Generated(data) => {
                keep_synthetic(project, &data_folder, data);
                project.scores = None;
                self.notice = None;
                then_evaluate = true;
            }
            JobOutput::Scored(scores) => {
                project.scores = Some(*scores);
                self.notice = None;
            }
            JobOutput::Arena(report) => {
                project.arena_report = Some(*report);
                self.notice = None;
            }
            JobOutput::Reran { matches, .. } => {
                let (tone, text) = match matches {
                    Some(true) => (Tone::Good, "Ran again, and made exactly the same rows."),
                    Some(false) => (
                        Tone::Warn,
                        "Ran again, and made different rows. Results only repeat on the same build and CPU.",
                    ),
                    None => (
                        Tone::Note,
                        "Ran again. This run has no recorded rows to compare.",
                    ),
                };
                self.notify(tone, text);
                return;
            }
            JobOutput::QuickStart {
                metadata,
                rules,
                added_rules,
                model,
                synthetic,
                scores,
            } => {
                project.metadata = metadata;
                project.findings.clear();
                project.rules = rules;
                // A suggestion that's now a rule has nothing left to offer.
                let current = &project.rules;
                project.suggestions.retain(|row| {
                    !current
                        .get(&row.table)
                        .is_some_and(|list| list.contains(&row.suggestion.rule))
                });
                project.check_schema();
                project.generate.rows = model.train_rows();
                project.generate.scale = 1.0;
                project.model = Some(*model);
                project.model_is_stale = false;
                keep_synthetic(project, &data_folder, synthetic);
                project.scores = Some(*scores);
                self.screen = Screen::Evaluate;
                self.notice = match added_rules {
                    0 => None,
                    1 => Some(Notice {
                        tone: Tone::Note,
                        text: "Quick start added 1 rule that Rule Finder suggested. You can review it on the Rules screen.".to_string(),
                    }),
                    n => Some(Notice {
                        tone: Tone::Note,
                        text: format!("Quick start added {n} rules that Rule Finder suggested. You can review them on the Rules screen."),
                    }),
                };
            }
        }
        self.save_project();
        if then_evaluate {
            self.evaluate();
        }
    }

    // ---- Direct actions ----

    /// Adds a rule to the active table. Any model trained before it no longer matches.
    pub fn add_rule(&mut self, rule: Constraint) {
        if let Some(project) = &mut self.project {
            let table = project.active_table_name().unwrap_or_default();
            project.rules.entry(table).or_default().push(rule);
            project.mark_changed();
        }
        self.save_project();
    }

    /// Removes one of a table's rules.
    pub fn remove_rule(&mut self, table: &str, index: usize) {
        if let Some(project) = &mut self.project
            && let Some(rules) = project.rules.get_mut(table)
            && index < rules.len()
        {
            rules.remove(index);
            if rules.is_empty() {
                project.rules.remove(table);
            }
            project.mark_changed();
        }
        self.save_project();
    }

    /// Adds every ticked suggestion as a rule on its table.
    pub fn add_selected_suggestions(&mut self) {
        let Some(project) = &mut self.project else {
            return;
        };
        for row in project.suggestions.iter().filter(|row| row.selected) {
            project
                .rules
                .entry(row.table.clone())
                .or_default()
                .push(row.suggestion.rule.clone());
        }
        project.suggestions.retain(|row| !row.selected);
        project.mark_changed();
        self.save_project();
    }

    /// Removes a table from the project. Its file isn't touched.
    pub fn remove_table(&mut self, name: &str) {
        let Some(project) = &mut self.project else {
            return;
        };
        project.tables.shift_remove(name);
        project.metadata.tables.shift_remove(name);
        project
            .metadata
            .relationships
            .retain(|r| r.parent_table_name != name && r.child_table_name != name);
        project.findings.remove(name);
        project.rules.remove(name);
        project.suggestions.retain(|row| row.table != name);
        project.settle_model_choice();
        project.check_schema();
        project.mark_changed();
        self.save_project();
    }

    /// Replaces the schema from a metadata file.
    pub fn import_metadata(&mut self, path: &Path) -> Result<()> {
        let metadata = Metadata::load(path)?;
        metadata.validate()?;
        if let Some(project) = &mut self.project {
            project.metadata = metadata;
            project.check_schema();
            project.mark_changed();
        }
        self.save_project();
        Ok(())
    }

    /// Saves the schema to a metadata file.
    pub fn export_metadata(&self, path: &Path) -> Result<()> {
        match &self.project {
            Some(project) => project.metadata.save(path),
            None => Ok(()),
        }
    }

    /// Writes one table's generated rows to a CSV file.
    pub fn export_synthetic_table(&self, table: &str, path: &Path) -> Result<()> {
        let Some(project) = &self.project else {
            return Ok(());
        };
        let (Some(data), Some(model)) = (&project.synthetic, &project.model) else {
            return Ok(());
        };
        let generated = data
            .get(table)
            .ok_or_else(|| SynthError::UnknownTable(table.to_string()))?;
        generated.write_csv(path, Some(model.handle.metadata().table(table)?))
    }

    /// Writes every table's generated rows to CSV files in a folder.
    pub fn export_synthetic_folder(&self, folder: &Path) -> Result<()> {
        let Some(project) = &self.project else {
            return Ok(());
        };
        let (Some(data), Some(model)) = (&project.synthetic, &project.model) else {
            return Ok(());
        };
        work::write_tables(data, &model.handle.metadata(), folder, "").map(|_| ())
    }

    /// Saves a copy of the trained model.
    pub fn export_model(&self, path: &Path) -> Result<()> {
        match self
            .project
            .as_ref()
            .and_then(|project| project.model.as_ref())
        {
            Some(model) => work::save_model(&model.handle, path),
            None => Ok(()),
        }
    }

    /// Writes all scores to a JSON file.
    pub fn export_report(&self, path: &Path) -> Result<()> {
        let Some(scores) = self
            .project
            .as_ref()
            .and_then(|project| project.scores.as_ref())
        else {
            return Ok(());
        };
        let report = serde_json::json!({
            "quality": scores.quality,
            "diagnostic": scores.diagnostic,
            "privacy_audits": scores.audits,
            "hints": scores.hints,
            "column_comparisons": scores.comparisons,
            "pair_grids": scores.pairs,
        });
        std::fs::write(path, serde_json::to_string_pretty(&report)?)
            .map_err(|e| SynthError::io(path.display().to_string(), e))
    }

    // ---- The frame ----

    /// Draws one frame. The eframe entry point and UI tests both come through here.
    pub fn show(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        if !self.styled {
            theme::install(&ctx);
            ctx.set_theme(self.settings.theme.preference());
            self.styled = true;
        }
        self.ctx = Some(ctx.clone());
        self.poll_job();
        self.take_dropped_files(&ctx);

        let palette = Palette::of(&ctx);
        Panel::left("route")
            .exact_size(232.0)
            .resizable(false)
            .frame(
                Frame::new()
                    .fill(palette.ground)
                    .inner_margin(Margin::symmetric(12, 14)),
            )
            .show(ui, |ui| self.show_rail(ui));
        CentralPanel::default()
            .frame(
                Frame::new()
                    .fill(palette.surface)
                    .inner_margin(Margin::symmetric(28, 22)),
            )
            .show(ui, |ui| {
                // Actions stay in reach however long the screen is.
                if self.screen_has_actions() {
                    Panel::bottom("screen-actions")
                        .frame(
                            Frame::new()
                                .fill(palette.surface)
                                .inner_margin(Margin::symmetric(0, 10)),
                        )
                        .show(ui, |ui| {
                            ui.horizontal(|ui| match self.screen {
                                Screen::Data => screens::data::actions(self, ui),
                                Screen::Schema => screens::schema::actions(self, ui),
                                Screen::Rules => screens::rules::actions(self, ui),
                                Screen::Train => screens::train::actions(self, ui),
                                Screen::Generate => screens::generate::actions(self, ui),
                                Screen::Evaluate => screens::evaluate::actions(self, ui),
                                Screen::Arena => screens::arena::actions(self, ui),
                                _ => {}
                            });
                        });
                }
                self.show_notice(ui);
                self.show_job(ui);
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| {
                        ui.set_max_width(ui.available_width().min(1040.0));
                        match self.screen {
                            Screen::Home => screens::home::show(self, ui),
                            Screen::Data => screens::data::show(self, ui),
                            Screen::Schema => screens::schema::show(self, ui),
                            Screen::Rules => screens::rules::show(self, ui),
                            Screen::Train => screens::train::show(self, ui),
                            Screen::Generate => screens::generate::show(self, ui),
                            Screen::Evaluate => screens::evaluate::show(self, ui),
                            Screen::Arena => screens::arena::show(self, ui),
                            Screen::History => screens::history::show(self, ui),
                            Screen::Settings => screens::settings::show(self, ui),
                        }
                    });
            });
        if self.is_busy() {
            // Keeps the elapsed time moving between reports.
            ctx.request_repaint_after(std::time::Duration::from_millis(250));
        }
    }

    fn take_dropped_files(&mut self, ctx: &Context) {
        let dropped: Vec<PathBuf> = ctx.input(|input| {
            input
                .raw
                .dropped_files
                .iter()
                .map(|file| file.path().to_path_buf())
                .collect()
        });
        if dropped.is_empty() {
            return;
        }
        let (files, others): (Vec<PathBuf>, Vec<PathBuf>) = dropped
            .into_iter()
            .flat_map(|path| {
                if path.is_dir() {
                    std::fs::read_dir(&path)
                        .map(|entries| entries.filter_map(|e| e.ok().map(|e| e.path())).collect())
                        .unwrap_or_default()
                } else {
                    vec![path]
                }
            })
            .partition(|path| {
                path.extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("csv"))
            });
        if !others.is_empty() && files.is_empty() {
            self.notify(Tone::Warn, "Only CSV files can be added.");
            return;
        }
        self.add_files(files);
    }

    /// True when the current screen has actions to pin at the bottom.
    fn screen_has_actions(&self) -> bool {
        let Some(project) = &self.project else {
            return false;
        };
        match self.screen {
            Screen::Data | Screen::Schema | Screen::Rules | Screen::Train => project.has_data(),
            Screen::Generate => project.model.is_some(),
            Screen::Evaluate => project.scores.is_some(),
            Screen::Arena => project.has_data(),
            Screen::Home | Screen::History | Screen::Settings => false,
        }
    }

    fn show_notice(&mut self, ui: &mut Ui) {
        let Some(notice) = self.notice.clone() else {
            return;
        };
        let mut dismiss = false;
        ui.with_layout(egui::Layout::right_to_left(egui::Align::TOP), |ui| {
            dismiss = ui.button("Dismiss").clicked();
            ui.with_layout(egui::Layout::top_down(egui::Align::LEFT), |ui| {
                widgets::message(ui, notice.tone, &notice.text);
            });
        });
        if dismiss {
            self.notice = None;
        }
        ui.add_space(6.0);
    }

    fn show_job(&mut self, ui: &mut Ui) {
        let palette = Palette::of(ui.ctx());
        let Some(job) = &self.job else { return };
        let mut cancel = false;
        let mut text = if job.stage.is_empty() {
            job.title.clone()
        } else {
            job.stage.clone()
        };
        if let Some(left) = job.seconds_left() {
            text.push_str(&format!(", about {} left", describe_seconds(left)));
        }
        let progress = job.progress;
        let cancelling = job.cancel_requested;
        ui.horizontal(|ui| {
            ui.spinner();
            ui.label(text);
            if let Some(fraction) = progress {
                ui.add(
                    egui::ProgressBar::new(fraction as f32)
                        .desired_width(180.0)
                        .fill(palette.route),
                );
            }
            if cancelling {
                widgets::muted(ui, "Stopping...");
            } else {
                cancel = ui.button("Cancel").clicked();
            }
        });
        ui.add_space(6.0);
        if cancel {
            self.cancel_job();
        }
    }

    /// A station's short status and where it stands.
    fn station_status(&self, screen: Screen) -> (String, StationState) {
        let Some(project) = &self.project else {
            return (String::new(), StationState::Ahead);
        };
        match screen {
            Screen::Data => {
                if project.has_data() {
                    let rows: usize = project.tables.values().map(|t| t.table.nrows()).sum();
                    (
                        format!("{}, {rows} rows", plural(project.tables.len(), "table")),
                        StationState::Done,
                    )
                } else {
                    ("Add a table".to_string(), StationState::Ahead)
                }
            }
            Screen::Schema => {
                if !project.has_data() {
                    ("Waiting for data".to_string(), StationState::Ahead)
                } else if project.schema_problem.is_some() {
                    ("Needs a fix".to_string(), StationState::Stale)
                } else {
                    let flagged: usize = project.findings.values().map(Vec::len).sum();
                    if flagged > 0 {
                        (format!("{flagged} to review"), StationState::Done)
                    } else {
                        ("Ready".to_string(), StationState::Done)
                    }
                }
            }
            Screen::Rules => {
                let count = project.rule_count();
                if !project.has_data() {
                    ("Optional".to_string(), StationState::Ahead)
                } else if count > 0 {
                    (plural(count, "rule"), StationState::Done)
                } else {
                    ("Optional".to_string(), StationState::Done)
                }
            }
            // A long run shouldn't read as the model it's about to replace.
            Screen::Train if self.job.as_ref().is_some_and(|job| job.kind == "train") => {
                ("Training now".to_string(), StationState::Ahead)
            }
            Screen::Train => match (&project.model, project.model_is_stale) {
                (Some(_), true) => ("Out of date".to_string(), StationState::Stale),
                (Some(model), false) => (model.handle.name().to_string(), StationState::Done),
                (None, _) => ("Not trained".to_string(), StationState::Ahead),
            },
            Screen::Generate => {
                if project.synthetic.is_some() {
                    (
                        format!("{} rows", project.synthetic_rows()),
                        StationState::Done,
                    )
                } else {
                    ("Nothing yet".to_string(), StationState::Ahead)
                }
            }
            Screen::Evaluate => match &project.scores {
                Some(scores) => (
                    format!("Quality {:.0}%", scores.quality.overall * 100.0),
                    StationState::Done,
                ),
                None => ("Not scored".to_string(), StationState::Ahead),
            },
            _ => (String::new(), StationState::Ahead),
        }
    }

    fn show_rail(&mut self, ui: &mut Ui) {
        let palette = Palette::of(ui.ctx());
        let title = self.project.as_ref().map(|project| project.name.clone());
        let home_label = title.as_deref().unwrap_or("SynthRoute").to_string();
        let home = ui.add(
            egui::Label::new(RichText::new(&home_label).size(size::SECTION).strong())
                .sense(egui::Sense::click())
                .truncate(),
        );
        if home.clicked() {
            self.screen = Screen::Home;
        }
        home.on_hover_text("All projects");
        ui.add_space(10.0);

        let statuses: Vec<(Screen, String, StationState)> = Screen::ROUTE
            .iter()
            .map(|screen| {
                let (status, state) = self.station_status(*screen);
                (*screen, status, state)
            })
            .collect();
        let spacing = ui.spacing().item_spacing.y;
        ui.spacing_mut().item_spacing.y = 0.0;
        for (index, (screen, status, state)) in statuses.iter().enumerate() {
            // The line is solid up to the furthest station reached in order.
            let solid = |i: usize| statuses[i].2 == StationState::Done;
            let up = (index > 0).then(|| solid(index - 1) && *state == StationState::Done);
            let down = (index + 1 < statuses.len())
                .then(|| *state == StationState::Done && solid(index + 1));
            let response = widgets::station(
                ui,
                screen.title(),
                status,
                *state,
                self.screen == *screen,
                up,
                down,
            );
            if response.clicked() && self.project.is_some() {
                self.screen = *screen;
            }
        }
        ui.spacing_mut().item_spacing.y = spacing;

        ui.with_layout(egui::Layout::bottom_up(egui::Align::LEFT), |ui| {
            let links = [
                Screen::Settings,
                Screen::History,
                Screen::Arena,
                Screen::Home,
            ];
            for screen in links {
                let needs_project = matches!(screen, Screen::History | Screen::Arena);
                let enabled = !needs_project || self.project.is_some();
                let selected = self.screen == screen;
                let text = RichText::new(screen.title()).color(if selected {
                    palette.ink
                } else {
                    palette.muted
                });
                if ui
                    .add_enabled(enabled, egui::Button::new(text).frame(false))
                    .clicked()
                {
                    if screen == Screen::Home {
                        self.close_project();
                    } else {
                        self.screen = screen;
                    }
                }
            }
        });
    }
}

/// A new project's name, from the first file added.
fn project_name_from(paths: &[PathBuf]) -> String {
    paths.first().map_or_else(
        || "Untitled project".to_string(),
        |path| work::table_name_for(path),
    )
}

/// Reloads a saved model. On any problem, the project opens without it and says why.
fn restore_model(project: &mut Project, path: &Path) {
    match work::load_model(path) {
        Ok(handle) => {
            let (train, holdout) = split_for(project, &handle);
            // A model is current only if it trained on exactly these rows.
            project.model_is_stale = !work::model_matches_data(&handle, &train);
            let holdout_share = if holdout.is_some() {
                project.train.holdout_share
            } else {
                0.0
            };
            project.model = Some(TrainedModel {
                handle,
                path: path.to_path_buf(),
                train,
                holdout,
                holdout_share,
            });
        }
        Err(error) => project.open_notes.push(format!(
            "The saved model couldn't be read, so train again. {error}"
        )),
    }
}

/// Splits rows the way training did, from its saved settings and seed.
fn split_for(
    project: &Project,
    handle: &ModelHandle,
) -> (synthroute::Dataset, Option<synthroute::Dataset>) {
    let data = project.dataset();
    let settings: &TrainSettings = &project.train;
    if let ModelHandle::Single(model) = handle
        && settings.holdout_share > 0.0
        && let Some(table) = data.get(model.table_name())
    {
        let name = model.table_name().to_string();
        let (train, holdout) = train_holdout(table, settings.holdout_share, settings.seed);
        let one =
            |rows: Table| -> synthroute::Dataset { [(name.clone(), rows)].into_iter().collect() };
        let holdout = (holdout.nrows() > 0).then(|| one(holdout));
        return (one(train), holdout);
    }
    (data, None)
}

/// Reloads saved generated rows, if the model that made them is still here.
fn restore_synthetic(project: &mut Project, paths: &std::collections::BTreeMap<String, PathBuf>) {
    let Some(model) = &project.model else { return };
    if paths.is_empty() {
        return;
    }
    let metadata = model.handle.metadata();
    let loaded: Result<synthroute::Dataset> = paths
        .iter()
        .map(|(name, path)| {
            let table = Table::read_csv(path)?.conform(metadata.table(name)?)?;
            Ok((name.clone(), table))
        })
        .collect();
    match loaded {
        Ok(data) => {
            project.synthetic = Some(data);
            project.synthetic_paths = paths.clone();
        }
        Err(_) => project
            .open_notes
            .push("Can't find the generated rows. Generate them again.".to_string()),
    }
}

/// Holds generated rows, and writes them to the project's folder so they survive a
/// restart. If writing fails, the rows are still shown, and just won't be reopened.
fn keep_synthetic(project: &mut Project, data_folder: &Path, data: synthroute::Dataset) {
    let Some(metadata) = project.model.as_ref().map(|model| model.handle.metadata()) else {
        return;
    };
    let folder = work::project_folder(data_folder, project.id);
    project.synthetic_paths =
        work::write_tables(&data, &metadata, &folder, "-synthetic").unwrap_or_default();
    project.synthetic = Some(data);
}

impl eframe::App for SynthRouteApp {
    fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        self.show(ui);
    }

    fn on_exit(&mut self) {
        self.save_project();
    }
}

/// "1 table" or "3 tables".
pub(crate) fn plural(count: usize, noun: &str) -> String {
    if count == 1 {
        format!("1 {noun}")
    } else {
        format!("{count} {noun}s")
    }
}
