//! Progress reporting and cancellation for long-running work.
//!
//! Every `fit` and `sample` takes a [`Job`]. The CLI prints its events, the
//! desktop app charts them, and tests use [`Job::silent`].

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::error::{Result, SynthError};

/// Something that happened while a job ran.
#[derive(Debug, Clone, PartialEq)]
pub enum JobEvent {
    /// A new stage of work began, such as "Fitting column marginals".
    Stage(String),
    /// Overall progress of the current stage, from 0.0 to 1.0.
    Progress(f64),
    /// A named value at a step, such as a training loss per epoch.
    Metric { name: String, step: u64, value: f64 },
    /// A message for the user that isn't an error.
    Note(String),
}

type Sink = dyn Fn(JobEvent) + Send + Sync;

/// A handle for reporting progress and checking for cancellation. Clones share
/// state, so a clone can cancel the job from another thread.
#[derive(Clone)]
pub struct Job {
    cancelled: Arc<AtomicBool>,
    sink: Option<Arc<Sink>>,
}

impl std::fmt::Debug for Job {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Job")
            .field("cancelled", &self.is_cancelled())
            .field("has_sink", &self.sink.is_some())
            .finish()
    }
}

impl Job {
    /// A job that reports to nobody.
    pub fn silent() -> Self {
        Self {
            cancelled: Arc::new(AtomicBool::new(false)),
            sink: None,
        }
    }

    /// A job that sends every event to `sink`.
    pub fn with_sink(sink: impl Fn(JobEvent) + Send + Sync + 'static) -> Self {
        Self {
            cancelled: Arc::new(AtomicBool::new(false)),
            sink: Some(Arc::new(sink)),
        }
    }

    /// Asks the job to stop at its next check.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }

    /// True once [`Job::cancel`] has been called.
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }

    /// Returns an error if the job was cancelled. Call this between units of work.
    pub fn check(&self) -> Result<()> {
        if self.is_cancelled() {
            Err(SynthError::Cancelled)
        } else {
            Ok(())
        }
    }

    fn emit(&self, event: JobEvent) {
        if let Some(sink) = &self.sink {
            sink(event);
        }
    }

    /// Announces a new stage of work.
    pub fn stage(&self, name: impl Into<String>) {
        self.emit(JobEvent::Stage(name.into()));
    }

    /// Reports progress of the current stage. Values are clamped to `[0, 1]`.
    pub fn progress(&self, fraction: f64) {
        self.emit(JobEvent::Progress(fraction.clamp(0.0, 1.0)));
    }

    /// Reports `done` of `total` units as progress.
    pub fn progress_of(&self, done: usize, total: usize) {
        if total > 0 {
            self.progress(done as f64 / total as f64);
        }
    }

    /// Records a named value at a step.
    pub fn metric(&self, name: impl Into<String>, step: u64, value: f64) {
        self.emit(JobEvent::Metric {
            name: name.into(),
            step,
            value,
        });
    }

    /// Sends a message that isn't an error.
    pub fn note(&self, message: impl Into<String>) {
        self.emit(JobEvent::Note(message.into()));
    }
}

impl Default for Job {
    fn default() -> Self {
        Self::silent()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn events_reach_the_sink_in_order() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let sink_log = Arc::clone(&log);
        let job = Job::with_sink(move |event| sink_log.lock().unwrap().push(event));
        job.stage("fit");
        job.progress_of(1, 4);
        job.metric("loss", 3, 0.5);
        let events = log.lock().unwrap();
        assert_eq!(events[0], JobEvent::Stage("fit".into()));
        assert_eq!(events[1], JobEvent::Progress(0.25));
        assert_eq!(
            events[2],
            JobEvent::Metric {
                name: "loss".into(),
                step: 3,
                value: 0.5
            }
        );
    }

    #[test]
    fn progress_is_clamped_and_empty_totals_are_ignored() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let sink_log = Arc::clone(&log);
        let job = Job::with_sink(move |event| sink_log.lock().unwrap().push(event));
        job.progress(1.5);
        job.progress_of(1, 0);
        let events = log.lock().unwrap();
        assert_eq!(events.as_slice(), &[JobEvent::Progress(1.0)]);
    }

    #[test]
    fn cancelling_a_clone_cancels_the_original() {
        let job = Job::silent();
        assert!(job.check().is_ok());
        job.clone().cancel();
        assert!(job.is_cancelled());
        assert!(matches!(job.check(), Err(SynthError::Cancelled)));
    }
}
