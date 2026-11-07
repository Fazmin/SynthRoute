//! The app: its state, its actions and its frame. Screens draw and report what was
//! asked for. The actions here do the work, so they can be tested without a window.

use std::path::{Path, PathBuf};

use egui::{CentralPanel, Context, Frame, Margin, Panel, RichText, ThemePreference, Ui};
use synthroute::{
    Constraint, Metadata, Result, SynthError, Synthesizer, Table, split::train_holdout,
};
use synthroute_store::{ProjectRow, RunRow, RunStatus, Store};

use crate::jobs::{JobOutput, RunningJob, describe_seconds, output_summary};
use crate::screens;
use crate::state::{
    LoadedTable, Project, SavedProject, Screen, SuggestionRow, TrainedModel, profile,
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
}

/// A message shown above the current screen.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Notice {
    pub tone: Tone,
    pub text: String,
}

/// Rows in the built-in sample data.
const SAMPLE_ROWS: usize = 5000;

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
            match Table::read_csv(&entry.path) {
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
        for (name, loaded) in &project.tables {
            if let Ok(meta) = project.metadata.table(name) {
                project
                    .findings
                    .insert(name.clone(), work::scan_for_review(&loaded.table, meta));
            }
        }
        project.check_schema();
        if let (Some(path), Some(table_name)) = (saved.model_path, saved.model_table) {
            restore_model(&mut project, &path, &table_name);
        }
        if let Some(path) = saved.synthetic_path {
            restore_synthetic(&mut project, &path);
        }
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
            move |job| work::suggest_rules(&table, &meta, seed, job).map(JobOutput::RulesFound),
        );
        self.begin(job, "{}");
    }

    /// Why training can't start, if so.
    pub fn training_blocker(&self) -> Option<String> {
        let project = self.project.as_ref()?;
        if !project.has_data() {
            return Some("Add a table first.".to_string());
        }
        if let Some(problem) = &project.schema_problem {
            return Some(format!("Fix the schema first: {problem}"));
        }
        if !project.is_single_table() {
            return Some("This project has several tables. Training on several linked tables isn't available yet: remove the extra tables to train on one.".to_string());
        }
        None
    }

    /// Trains a model on the active table.
    pub fn train(&mut self) {
        if let Some(blocker) = self.training_blocker() {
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
        let table = loaded.table.clone();
        let metadata = project.metadata.clone();
        let rules = project.rules.clone();
        let settings = project.train.clone();
        let params = serde_json::to_string(&settings).unwrap_or_default();
        let path = work::project_folder(&self.data_folder, project.id).join(format!("{name}.srm"));
        let title = format!("Training {}", settings.model_config().name());
        let job = RunningJob::spawn(title, "train", self.repaint_handle(), move |job| {
            work::train_model(&name, &table, &metadata, &rules, &settings, &path, job)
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
        let synthesizer = std::sync::Arc::clone(&model.synthesizer);
        let settings = project.generate.clone();
        let params = serde_json::to_string(&settings).unwrap_or_default();
        let title = format!("Generating {} rows", settings.rows);
        let job = RunningJob::spawn(title, "generate", self.repaint_handle(), move |job| {
            work::generate_rows(&synthesizer, &settings, job).map(JobOutput::Generated)
        });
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
    /// trains, generates as many rows as were trained on, and scores them.
    pub fn quick_start(&mut self) {
        if let Some(blocker) = self.training_blocker() {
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
        let table = loaded.table.clone();
        let mut metadata = project.metadata.clone();
        let findings = project.findings.get(&name).cloned().unwrap_or_default();
        let rules = project.rules.clone();
        let train = project.train.clone();
        let mut generate = project.generate.clone();
        let path = work::project_folder(&self.data_folder, project.id).join(format!("{name}.srm"));
        let params = serde_json::to_string(&train).unwrap_or_default();
        let job = RunningJob::spawn(
            "Quick start",
            "quick_start",
            self.repaint_handle(),
            move |job| {
                for finding in &findings {
                    work::apply_finding(&mut metadata, &name, finding)?;
                }
                let model =
                    work::train_model(&name, &table, &metadata, &rules, &train, &path, job)?;
                generate.rows = model.train.nrows();
                let synthetic = work::generate_rows(&model.synthesizer, &generate, job)?;
                let scores = work::score(&model, &synthetic, job)?;
                Ok(JobOutput::QuickStart {
                    metadata,
                    model,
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
                self.finish_run(run_id, RunStatus::Succeeded, &summary);
                self.apply_output(output);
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

    fn finish_run(&mut self, run_id: Option<i64>, status: RunStatus, summary: &str) {
        if let Some(id) = run_id {
            let finished = self.store.finish_run(id, status, summary, "{}");
            self.report(finished);
        }
    }

    fn apply_output(&mut self, output: JobOutput) {
        let Some(project) = &mut self.project else {
            return;
        };
        match output {
            JobOutput::Loaded(files) => {
                project.metadata = files.metadata;
                project.findings.extend(files.findings);
                let first = files.tables.first().map(|(name, _)| name.clone());
                for (name, table) in files.tables {
                    project.tables.insert(name, table);
                }
                project.active_table = first;
                project.check_schema();
                project.mark_changed();
                self.notice = None;
            }
            JobOutput::RulesFound(found) => {
                let count = found.len();
                project.suggestions = found
                    .into_iter()
                    .map(|suggestion| SuggestionRow {
                        suggestion,
                        selected: true,
                    })
                    .collect();
                if count == 0 {
                    self.notice = Some(Notice {
                        tone: Tone::Note,
                        text: "No rules stood out in this table. You can still add your own below."
                            .to_string(),
                    });
                }
            }
            JobOutput::Trained(model) => {
                project.generate.rows = model.train.nrows();
                project.model = Some(model);
                project.model_is_stale = false;
                project.synthetic = None;
                project.synthetic_path = None;
                project.scores = None;
                self.notice = None;
            }
            JobOutput::Generated(table) => {
                let name = project
                    .model
                    .as_ref()
                    .map_or_else(String::new, |m| m.synthesizer.table_name().to_string());
                let path = work::project_folder(&self.data_folder, project.id)
                    .join(format!("{name}-synthetic.csv"));
                let meta = project.model.as_ref().map(|m| m.synthesizer.metadata());
                let written = meta
                    .as_ref()
                    .ok_or(SynthError::NotFitted)
                    .and_then(|metadata| metadata.only_table().map(|(_, meta)| meta.clone()))
                    .and_then(|meta| table.write_csv(&path, Some(&meta)));
                project.synthetic_path = written.is_ok().then_some(path);
                project.synthetic = Some(table);
                project.scores = None;
                self.notice = None;
                self.evaluate();
            }
            JobOutput::Scored(scores) => {
                project.chart_column = scores.comparisons.first().map(|c| c.column.clone());
                project.scores = Some(*scores);
                self.notice = None;
            }
            JobOutput::QuickStart {
                metadata,
                model,
                synthetic,
                scores,
            } => {
                project.metadata = metadata;
                project.findings.clear();
                project.check_schema();
                project.generate.rows = model.train.nrows();
                let name = model.synthesizer.table_name().to_string();
                let path = work::project_folder(&self.data_folder, project.id)
                    .join(format!("{name}-synthetic.csv"));
                let meta = model.synthesizer.metadata();
                let written = meta
                    .only_table()
                    .map(|(_, meta)| meta.clone())
                    .and_then(|meta| synthetic.write_csv(&path, Some(&meta)));
                project.synthetic_path = written.is_ok().then_some(path);
                project.model = Some(model);
                project.model_is_stale = false;
                project.synthetic = Some(synthetic);
                project.chart_column = scores.comparisons.first().map(|c| c.column.clone());
                project.scores = Some(*scores);
                self.screen = Screen::Evaluate;
                self.notice = None;
            }
        }
        self.save_project();
    }

    // ---- Direct actions ----

    /// Adds a rule, and warns that a model trained before it no longer matches.
    pub fn add_rule(&mut self, rule: Constraint) {
        if let Some(project) = &mut self.project {
            project.rules.push(rule);
            project.mark_changed();
        }
        self.save_project();
    }

    pub fn remove_rule(&mut self, index: usize) {
        if let Some(project) = &mut self.project
            && index < project.rules.len()
        {
            project.rules.remove(index);
            project.mark_changed();
        }
        self.save_project();
    }

    /// Adds every ticked suggestion as a rule.
    pub fn add_selected_suggestions(&mut self) {
        let Some(project) = &mut self.project else {
            return;
        };
        let picked: Vec<Constraint> = project
            .suggestions
            .iter()
            .filter(|row| row.selected)
            .map(|row| row.suggestion.rule.clone())
            .collect();
        project.suggestions.retain(|row| !row.selected);
        project.rules.extend(picked);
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

    /// Writes generated rows to a CSV file.
    pub fn export_synthetic(&self, path: &Path) -> Result<()> {
        let Some(project) = &self.project else {
            return Ok(());
        };
        let (Some(table), Some(model)) = (&project.synthetic, &project.model) else {
            return Ok(());
        };
        let metadata = model.synthesizer.metadata();
        let (_, meta) = metadata.only_table()?;
        table.write_csv(path, Some(meta))
    }

    /// Saves a copy of the trained model.
    pub fn export_model(&self, path: &Path) -> Result<()> {
        match self
            .project
            .as_ref()
            .and_then(|project| project.model.as_ref())
        {
            Some(model) => model.synthesizer.save(path),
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
            "privacy_audit": scores.audit,
            "hints": scores.hints,
            "column_comparisons": scores.comparisons,
            "pair_grid": scores.pairs,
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
                                _ => {}
                            });
                        });
                }
                self.show_notice(ui);
                self.show_job(ui);
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| {
                        ui.set_max_width(1040.0);
                        match self.screen {
                            Screen::Home => screens::home::show(self, ui),
                            Screen::Data => screens::data::show(self, ui),
                            Screen::Schema => screens::schema::show(self, ui),
                            Screen::Rules => screens::rules::show(self, ui),
                            Screen::Train => screens::train::show(self, ui),
                            Screen::Generate => screens::generate::show(self, ui),
                            Screen::Evaluate => screens::evaluate::show(self, ui),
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
                        format!("{} table(s), {rows} rows", project.tables.len()),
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
                let count = project.rules.len();
                if !project.has_data() {
                    ("Optional".to_string(), StationState::Ahead)
                } else if count > 0 {
                    (format!("{count} rule(s)"), StationState::Done)
                } else {
                    ("Optional".to_string(), StationState::Done)
                }
            }
            Screen::Train => match (&project.model, project.model_is_stale) {
                (Some(_), true) => ("Out of date".to_string(), StationState::Stale),
                (Some(model), false) => (
                    model.synthesizer.parameters().name().to_string(),
                    StationState::Done,
                ),
                (None, _) => ("Not trained".to_string(), StationState::Ahead),
            },
            Screen::Generate => match &project.synthetic {
                Some(table) => (format!("{} rows", table.nrows()), StationState::Done),
                None => ("Nothing yet".to_string(), StationState::Ahead),
            },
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
            let links = [Screen::Settings, Screen::History, Screen::Home];
            for screen in links {
                let enabled = screen != Screen::History || self.project.is_some();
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
fn restore_model(project: &mut Project, path: &Path, table_name: &str) {
    let Some(loaded) = project.tables.get(table_name) else {
        return;
    };
    match Synthesizer::load(path) {
        Ok(synthesizer) => {
            let (train, holdout) = split_for(loaded, &project.train);
            // A model is current only if it trained on exactly these rows.
            let metadata = synthesizer.metadata();
            let current = metadata
                .only_table()
                .and_then(|(_, meta)| train.conform(meta))
                .is_ok_and(|rows| {
                    synthesizer.data_fingerprint() == Some(rows.fingerprint().as_str())
                });
            project.model_is_stale = !current;
            project.model = Some(TrainedModel {
                synthesizer: std::sync::Arc::new(synthesizer),
                path: path.to_path_buf(),
                train,
                holdout,
            });
        }
        Err(error) => project.open_notes.push(format!(
            "The saved model couldn't be read, so train again. {error}"
        )),
    }
}

/// Splits rows the way training did, from its saved settings and seed.
fn split_for(
    loaded: &LoadedTable,
    settings: &crate::state::TrainSettings,
) -> (Table, Option<Table>) {
    if settings.holdout_share > 0.0 {
        let (train, holdout) = train_holdout(&loaded.table, settings.holdout_share, settings.seed);
        (train, (holdout.nrows() > 0).then_some(holdout))
    } else {
        (loaded.table.clone(), None)
    }
}

/// Reloads saved generated rows, if the model that made them is still here.
fn restore_synthetic(project: &mut Project, path: &Path) {
    let Some(model) = &project.model else { return };
    let metadata = model.synthesizer.metadata();
    let conformed = metadata
        .only_table()
        .and_then(|(_, meta)| Table::read_csv(path).and_then(|table| table.conform(meta)));
    match conformed {
        Ok(table) => {
            project.synthetic = Some(table);
            project.synthetic_path = Some(path.to_path_buf());
        }
        Err(_) => project.open_notes.push(format!(
            "Can't find the generated rows at {}. Generate them again.",
            path.display()
        )),
    }
}

impl eframe::App for SynthRouteApp {
    fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        self.show(ui);
    }

    fn on_exit(&mut self) {
        self.save_project();
    }
}
