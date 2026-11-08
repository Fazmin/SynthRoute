//! Runs the app in a real window, walks the main flow, and saves what the window
//! actually shows. UI tests use a headless harness, so this is the check on the parts
//! they can't reach: the native window, the GPU renderer, and background threads waking
//! the real event loop.
//!
//! Needs no system permissions, since the app captures its own frames.
//!
//!     cargo run -p synthroute-app --release --example window_check -- <output folder>
//!
//! Exits with an error if any step fails or a frame comes back blank.

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use egui::{ColorImage, ScreenshotCallback, ViewportCommand};
use synthroute_app::{ModelChoice, Screen, SynthRouteApp, ThemeChoice};
use synthroute_store::Store;

/// Gives up if the whole walk takes longer than this.
const TIME_LIMIT: Duration = Duration::from_secs(300);
/// Frames to wait after a change before capturing, so layout has settled.
const SETTLE_FRAMES: u32 = 12;
/// Epochs for the neural models the arena compares: enough to give real results, few
/// enough to keep the walk short.
const ARENA_EPOCHS: usize = 40;
/// Epochs to wait for before capturing the live chart, so it has a line to show.
const LIVE_EPOCHS: usize = 12;
/// A real frame has many colors. A blank or failed one has very few.
const MIN_DISTINCT_COLORS: usize = 16;

/// What the walk does next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step {
    /// Shows the first screen, then captures it in both themes.
    Home,
    LoadSample,
    Data,
    /// Runs Rule Finder and accepts what it suggests, as a careful user would.
    FindRules,
    AcceptRules,
    QuickStart,
    Evaluate,
    Generate,
    /// Compares models, which runs several trainings in the background.
    StartArena,
    ArenaResults,
    /// Starts a neural model, whose chart must repaint from a background thread.
    StartTraining,
    TrainingLive,
    StopTraining,
    Finished,
}

struct Walk {
    app: SynthRouteApp,
    step: Step,
    folder: PathBuf,
    frames_in_step: u32,
    /// Themes left to capture on this step, in order.
    pending_shots: Vec<(ThemeChoice, &'static str)>,
    awaiting_shot: Option<String>,
    shot_sender: Sender<Arc<ColorImage>>,
    shot_receiver: Receiver<Arc<ColorImage>>,
    started: Instant,
    outcome: Arc<Mutex<Result<Vec<String>, String>>>,
}

impl Walk {
    fn fail(&mut self, ctx: &egui::Context, reason: String) {
        *self.outcome.lock().expect("no thread panics holding this") = Err(reason);
        ctx.send_viewport_cmd(ViewportCommand::Close);
    }

    fn advance(&mut self, step: Step) {
        self.step = step;
        self.frames_in_step = 0;
    }

    /// Queues a capture of the current screen in both themes.
    fn queue_shots(&mut self, name: &'static str) {
        self.pending_shots = vec![(ThemeChoice::Dark, name), (ThemeChoice::Light, name)];
    }

    /// Saves any finished capture. Returns false if it was unusable.
    fn take_screenshot(&mut self) -> Result<(), String> {
        let (Ok(image), Some(name)) = (self.shot_receiver.try_recv(), self.awaiting_shot.clone())
        else {
            return Ok(());
        };
        let distinct: std::collections::BTreeSet<[u8; 4]> =
            image.pixels.iter().map(|pixel| pixel.to_array()).collect();
        if distinct.len() < MIN_DISTINCT_COLORS {
            return Err(format!("{name} is blank: only {} colors", distinct.len()));
        }
        let bytes: Vec<u8> = image
            .pixels
            .iter()
            .flat_map(|pixel| pixel.to_array())
            .collect();
        let path = self.folder.join(format!("{name}.png"));
        image::save_buffer(
            &path,
            &bytes,
            image.size[0] as u32,
            image.size[1] as u32,
            image::ColorType::Rgba8,
        )
        .map_err(|error| format!("couldn't save {}: {error}", path.display()))?;
        if let Ok(mut outcome) = self.outcome.lock()
            && let Ok(saved) = outcome.as_mut()
        {
            saved.push(format!(
                "{name}: {}x{}, {} colors",
                image.size[0],
                image.size[1],
                distinct.len()
            ));
        }
        self.awaiting_shot = None;
        self.frames_in_step = 0;
        Ok(())
    }

    /// Takes the next queued capture. Returns true once none are left.
    fn capture_queue(&mut self, ctx: &egui::Context) -> bool {
        if self.awaiting_shot.is_some() {
            return false;
        }
        let Some((theme, name)) = self.pending_shots.first().copied() else {
            return true;
        };
        if self.app.settings.theme != theme {
            self.app.set_theme(theme);
            self.frames_in_step = 0;
            return false;
        }
        if self.frames_in_step >= SETTLE_FRAMES {
            let suffix = if theme == ThemeChoice::Dark {
                "dark"
            } else {
                "light"
            };
            self.awaiting_shot = Some(format!("window_{name}_{suffix}"));
            self.pending_shots.remove(0);
            let sender = self.shot_sender.clone();
            ctx.send_viewport_cmd(ViewportCommand::Screenshot(ScreenshotCallback::new(
                move |image| {
                    // The receiver lives as long as the walk does.
                    let _ = sender.send(image);
                },
            )));
        }
        false
    }
}

impl eframe::App for Walk {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.app.show(ui);
        let ctx = ui.ctx().clone();
        self.frames_in_step += 1;
        // Keeps frames coming, since the walk reacts to frame counts.
        ctx.request_repaint();

        if self.started.elapsed() > TIME_LIMIT {
            self.fail(&ctx, format!("timed out at step {:?}", self.step));
            return;
        }
        if let Err(reason) = self.take_screenshot() {
            self.fail(&ctx, reason);
            return;
        }
        // Cancelling on purpose reports a note, and that isn't a problem.
        if self.step != Step::StopTraining
            && self.step != Step::Finished
            && let Some(notice) = self.app.notice.clone()
        {
            self.fail(
                &ctx,
                format!(
                    "the app reported a problem at {:?}: {}",
                    self.step, notice.text
                ),
            );
            return;
        }
        // Most steps wait for work to end, but these two act during it.
        let during_work = matches!(self.step, Step::TrainingLive | Step::StopTraining);
        let waits = self.app.is_busy() && !during_work;
        if waits || !self.capture_queue(&ctx) {
            return;
        }
        match self.step {
            Step::Home => {
                if self.frames_in_step > SETTLE_FRAMES {
                    self.queue_shots("home");
                    self.advance(Step::LoadSample);
                }
            }
            Step::LoadSample => {
                self.app.add_sample_data();
                self.advance(Step::Data);
            }
            Step::Data => {
                if !self.app.is_busy() && self.app.project.as_ref().is_some_and(|p| p.has_data()) {
                    self.queue_shots("data");
                    self.advance(Step::FindRules);
                }
            }
            Step::FindRules => {
                self.app.find_rules();
                self.advance(Step::AcceptRules);
            }
            Step::AcceptRules => {
                let found = self
                    .app
                    .project
                    .as_ref()
                    .is_some_and(|project| !project.suggestions.is_empty());
                if !found {
                    self.fail(
                        &ctx,
                        "Rule Finder suggested nothing for the sample".to_string(),
                    );
                    return;
                }
                self.app.add_selected_suggestions();
                self.advance(Step::QuickStart);
            }
            Step::QuickStart => {
                self.app.quick_start();
                self.advance(Step::Evaluate);
            }
            Step::Evaluate => {
                if self.app.screen == Screen::Evaluate
                    && self
                        .app
                        .project
                        .as_ref()
                        .is_some_and(|p| p.scores.is_some())
                {
                    self.queue_shots("evaluate");
                    self.advance(Step::Generate);
                }
            }
            Step::Generate => {
                self.app.screen = Screen::Generate;
                self.queue_shots("generate");
                self.advance(Step::StartArena);
            }
            Step::StartArena => {
                if let Some(project) = self.app.project.as_mut() {
                    project.arena.epochs = ARENA_EPOCHS;
                }
                self.app.screen = Screen::Arena;
                self.app.run_arena();
                self.advance(Step::ArenaResults);
            }
            Step::ArenaResults => {
                if self
                    .app
                    .project
                    .as_ref()
                    .is_some_and(|p| p.arena_report.is_some())
                {
                    self.queue_shots("arena");
                    self.advance(Step::StartTraining);
                }
            }
            Step::StartTraining => {
                if let Some(project) = self.app.project.as_mut() {
                    project.train.model = ModelChoice::Tvae;
                    project.train.tvae.epochs = 100_000;
                }
                self.app.screen = Screen::Train;
                self.app.train();
                self.advance(Step::TrainingLive);
            }
            Step::TrainingLive => {
                let reported = self
                    .app
                    .job
                    .as_ref()
                    .and_then(|job| job.metrics.get("loss"))
                    .map_or(0, Vec::len);
                if reported >= LIVE_EPOCHS {
                    self.queue_shots("training");
                    self.advance(Step::StopTraining);
                }
            }
            Step::StopTraining => {
                self.app.cancel_job();
                self.advance(Step::Finished);
            }
            Step::Finished => ctx.send_viewport_cmd(ViewportCommand::Close),
        }
    }
}

fn main() -> ExitCode {
    let Some(folder) = std::env::args().nth(1).map(PathBuf::from) else {
        eprintln!("usage: window_check <output folder>");
        return ExitCode::FAILURE;
    };
    if let Err(error) = std::fs::create_dir_all(&folder) {
        eprintln!("couldn't create {}: {error}", folder.display());
        return ExitCode::FAILURE;
    }
    let data = folder.join("data");
    let _ = std::fs::remove_dir_all(&data);
    let prepared = std::fs::create_dir_all(&data)
        .map_err(|error| error.to_string())
        .and_then(|()| Store::open(data.join("app.sqlite")).map_err(|error| error.to_string()))
        .and_then(|store| {
            SynthRouteApp::new(store, data.clone()).map_err(|error| error.to_string())
        });
    let mut app = match prepared {
        Ok(app) => app,
        Err(error) => {
            eprintln!("couldn't start: {error}");
            return ExitCode::FAILURE;
        }
    };
    app.settings.theme = ThemeChoice::Light;
    let outcome: Arc<Mutex<Result<Vec<String>, String>>> = Arc::new(Mutex::new(Ok(Vec::new())));
    let (shot_sender, shot_receiver) = channel();
    let walk = Walk {
        app,
        step: Step::Home,
        folder,
        frames_in_step: 0,
        pending_shots: Vec::new(),
        awaiting_shot: None,
        shot_sender,
        shot_receiver,
        started: Instant::now(),
        outcome: Arc::clone(&outcome),
    };
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("SynthRoute window check")
            .with_inner_size([1100.0, 720.0]),
        ..eframe::NativeOptions::default()
    };
    if let Err(error) = eframe::run_native(
        "SynthRoute window check",
        options,
        Box::new(|_| Ok(Box::new(walk))),
    ) {
        eprintln!("the window failed: {error}");
        return ExitCode::FAILURE;
    }
    let result = outcome
        .lock()
        .expect("no thread panics holding this")
        .clone();
    match result {
        Ok(saved) if saved.len() == 12 => {
            for line in saved {
                println!("{line}");
            }
            println!("window check passed");
            ExitCode::SUCCESS
        }
        Ok(saved) => {
            eprintln!(
                "the window closed early, with {} of 12 captures: {saved:?}",
                saved.len()
            );
            ExitCode::FAILURE
        }
        Err(reason) => {
            eprintln!("window check failed: {reason}");
            ExitCode::FAILURE
        }
    }
}
