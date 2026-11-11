//! Background work. Everything slow runs on a worker thread and reports over a
//! channel, so the window never freezes.

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::Instant;

use crossbeam_channel::{Receiver, TryRecvError, unbounded};
use synthroute::arena::ArenaReport;
use synthroute::{Constraint, Dataset, Metadata, Result, RuleSuggestion, SynthError};
use synthroute_core::pii_radar::PiiFinding;
use synthroute_core::{Job, JobEvent};

use crate::state::{LoadedTable, Scores, TrainedModel};

/// Tables read from files, with what was detected about them.
pub struct LoadedFiles {
    pub tables: Vec<(String, LoadedTable)>,
    pub metadata: Metadata,
    pub findings: BTreeMap<String, Vec<PiiFinding>>,
    /// What a database's schema couldn't carry over, for the user to read.
    pub notes: Vec<String>,
}

/// What finished work hands back.
pub enum JobOutput {
    Loaded(LoadedFiles),
    RulesFound {
        table: String,
        found: Vec<RuleSuggestion>,
    },
    Trained(TrainedModel),
    Generated(Dataset),
    Scored(Box<Scores>),
    /// A comparison of models.
    Arena(Box<ArenaReport>),
    /// A recipe run again: whether its rows matched the recorded ones.
    Reran {
        hash: String,
        matches: Option<bool>,
    },
    /// The whole route at once.
    QuickStart {
        metadata: Metadata,
        /// Every table's rules, including any Quick Start added.
        rules: BTreeMap<String, Vec<Constraint>>,
        /// How many of Rule Finder's suggestions Quick Start added.
        added_rules: usize,
        model: Box<TrainedModel>,
        synthetic: Dataset,
        scores: Box<Scores>,
    },
}

enum Message {
    Event(JobEvent),
    Done(Box<Result<JobOutput>>),
}

/// Work in progress.
pub struct RunningJob {
    pub title: String,
    pub kind: &'static str,
    pub stage: String,
    pub progress: Option<f64>,
    /// Values reported during the work, such as training loss, by name.
    pub metrics: BTreeMap<String, Vec<[f64; 2]>>,
    pub started: Instant,
    pub run_id: Option<i64>,
    pub cancel_requested: bool,
    handle: Job,
    receiver: Receiver<Message>,
}

impl RunningJob {
    /// Starts work on a new thread. `repaint` is called whenever there's news.
    pub fn spawn(
        title: impl Into<String>,
        kind: &'static str,
        repaint: impl Fn() + Send + Sync + 'static,
        work: impl FnOnce(&Job) -> Result<JobOutput> + Send + 'static,
    ) -> Self {
        let (sender, receiver) = unbounded();
        let repaint = std::sync::Arc::new(repaint);
        let event_sender = sender.clone();
        let event_repaint = std::sync::Arc::clone(&repaint);
        let handle = Job::with_sink(move |event| {
            // The receiver only goes away when the app closes, so a failed send is fine.
            let _ = event_sender.send(Message::Event(event));
            event_repaint();
        });
        let worker_handle = handle.clone();
        std::thread::spawn(move || {
            let outcome =
                catch_unwind(AssertUnwindSafe(|| work(&worker_handle))).unwrap_or_else(|panic| {
                    let detail = panic
                        .downcast_ref::<String>()
                        .map(String::as_str)
                        .or_else(|| panic.downcast_ref::<&str>().copied())
                        .unwrap_or("no details");
                    Err(SynthError::Numeric(format!(
                        "this work stopped unexpectedly ({detail})"
                    )))
                });
            let _ = sender.send(Message::Done(Box::new(outcome)));
            repaint();
        });
        Self {
            title: title.into(),
            kind,
            stage: String::new(),
            progress: None,
            metrics: BTreeMap::new(),
            started: Instant::now(),
            run_id: None,
            cancel_requested: false,
            handle,
            receiver,
        }
    }

    /// Takes in any news. Returns the outcome once the work is over.
    pub fn poll(&mut self) -> Option<Result<JobOutput>> {
        loop {
            match self.receiver.try_recv() {
                Ok(Message::Event(JobEvent::Stage(stage))) => {
                    self.stage = stage;
                    self.progress = None;
                }
                Ok(Message::Event(JobEvent::Progress(fraction))) => self.progress = Some(fraction),
                Ok(Message::Event(JobEvent::Metric { name, step, value })) => {
                    self.metrics
                        .entry(name)
                        .or_default()
                        .push([step as f64, value]);
                }
                Ok(Message::Event(JobEvent::Note(note))) => self.stage = note,
                Ok(Message::Done(outcome)) => return Some(*outcome),
                Err(TryRecvError::Empty) => return None,
                Err(TryRecvError::Disconnected) => {
                    return Some(Err(SynthError::Numeric(
                        "this work stopped unexpectedly".to_string(),
                    )));
                }
            }
        }
    }

    /// Asks the work to stop at its next check.
    pub fn cancel(&mut self) {
        self.cancel_requested = true;
        self.handle.cancel();
    }

    /// Seconds left, from progress so far. `None` until there's enough to go on.
    pub fn seconds_left(&self) -> Option<f64> {
        let fraction = self.progress?;
        let elapsed = self.started.elapsed().as_secs_f64();
        (fraction > 0.02 && elapsed > 1.0).then(|| elapsed * (1.0 - fraction) / fraction)
    }
}

/// Shortens a number of seconds for display.
pub fn describe_seconds(seconds: f64) -> String {
    let rounded = seconds.round() as u64;
    match rounded {
        0..=59 => format!("{rounded} s"),
        60..=3599 => format!("{} min {} s", rounded / 60, rounded % 60),
        _ => format!("{} h {} min", rounded / 3600, (rounded % 3600) / 60),
    }
}

/// A one-line result, for run history.
pub fn output_summary(output: &JobOutput) -> String {
    match output {
        JobOutput::Loaded(files) => {
            format!("Loaded {}", crate::app::plural(files.tables.len(), "table"))
        }
        JobOutput::RulesFound { found, .. } => {
            format!("Found {}", crate::app::plural(found.len(), "possible rule"))
        }
        JobOutput::Trained(model) => format!(
            "Trained {} on {} rows",
            model.handle.name(),
            model.train_rows()
        ),
        JobOutput::Generated(data) => {
            let rows: usize = data.values().map(synthroute::Table::nrows).sum();
            format!("Generated {rows} rows")
        }
        JobOutput::Scored(scores) => format!("Quality {:.1}%", scores.quality.overall * 100.0),
        JobOutput::Arena(report) => match report.recommended() {
            Some(entry) => format!("Compared models: {} ranked first", entry.name),
            None => "Compared models: none finished".to_string(),
        },
        JobOutput::Reran { matches, .. } => match matches {
            Some(true) => "Ran again: the same rows".to_string(),
            Some(false) => "Ran again: different rows".to_string(),
            None => "Ran again".to_string(),
        },
        JobOutput::QuickStart {
            scores,
            added_rules,
            ..
        } => {
            let quality = format!(
                "Quick start: quality {:.1}%",
                scores.quality.overall * 100.0
            );
            match added_rules {
                0 => quality,
                1 => format!("{quality}, added 1 rule"),
                n => format!("{quality}, added {n} rules"),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn wait(job: &mut RunningJob) -> Result<JobOutput> {
        for _ in 0..500 {
            if let Some(outcome) = job.poll() {
                return outcome;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("the job didn't finish");
    }

    #[test]
    fn events_reach_the_job_and_the_outcome_returns() {
        let mut job = RunningJob::spawn(
            "T",
            "test",
            || {},
            |job| {
                job.stage("Working");
                job.progress(0.5);
                job.metric("loss", 3, 0.25);
                Ok(JobOutput::Generated(Dataset::new()))
            },
        );
        assert!(matches!(wait(&mut job), Ok(JobOutput::Generated(_))));
        assert_eq!(job.stage, "Working");
        assert_eq!(job.progress, Some(0.5));
        assert_eq!(job.metrics["loss"], vec![[3.0, 0.25]]);
    }

    #[test]
    fn errors_are_returned() {
        let mut job = RunningJob::spawn("T", "test", || {}, |_| Err(SynthError::Cancelled));
        assert!(matches!(wait(&mut job), Err(SynthError::Cancelled)));
    }

    #[test]
    fn a_panic_becomes_an_error_rather_than_taking_down_the_app() {
        let mut job = RunningJob::spawn("T", "test", || {}, |_| panic!("boom"));
        let error = wait(&mut job).err().unwrap().to_string();
        assert!(error.contains("stopped unexpectedly"), "{error}");
        assert!(error.contains("boom"), "{error}");
    }

    #[test]
    fn cancelling_reaches_the_work() {
        let mut job = RunningJob::spawn(
            "T",
            "test",
            || {},
            |job| {
                for _ in 0..2000 {
                    job.check()?;
                    std::thread::sleep(Duration::from_millis(1));
                }
                Ok(JobOutput::Generated(Dataset::new()))
            },
        );
        job.cancel();
        assert!(job.cancel_requested);
        assert!(matches!(wait(&mut job), Err(SynthError::Cancelled)));
    }

    #[test]
    fn durations_read_plainly() {
        assert_eq!(describe_seconds(5.4), "5 s");
        assert_eq!(describe_seconds(125.0), "2 min 5 s");
        assert_eq!(describe_seconds(7300.0), "2 h 1 min");
    }
}
