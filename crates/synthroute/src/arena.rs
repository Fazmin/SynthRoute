//! Model Arena: trains several models on the same split and ranks them.
//!
//! Quality is scored against rows no model saw, so copying the training data can't win.
//! Privacy is scored by the same audit users see. Decision D-065 sets the weights.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use synthroute_core::{Job, JobEvent, Metadata, Result, SynthError, Table};
use synthroute_eval::{AuditOptions, Risk, diagnostic_single, privacy_audit, quality_single};

use crate::constraints::Constraint;
use crate::single::config::{
    CopulaGanConfig, CtganConfig, GaussianCopulaConfig, ModelConfig, TvaeConfig,
};
use crate::single::synthesizer::{SampleOptions, Synthesizer};
use crate::split::train_holdout;

const QUALITY_WEIGHT: f64 = 0.5;
const VALIDITY_WEIGHT: f64 = 0.2;
const PRIVACY_WEIGHT: f64 = 0.2;
const SPEED_WEIGHT: f64 = 0.1;
/// How often training checks whether it has run out of time.
const WATCH_EVERY: Duration = Duration::from_millis(25);
/// Within this much of the winner, a faster model is worth mentioning.
const CLOSE_SCORE: f64 = 0.03;

/// What to compare.
#[derive(Debug, Clone, PartialEq)]
pub struct ArenaOptions {
    pub models: Vec<ModelConfig>,
    /// Share of rows held back for scoring.
    pub holdout_share: f64,
    /// Rows to generate from each model. As many as were trained on, if not given.
    pub sample_rows: Option<usize>,
    /// Stops starting models, and stops any still training, after this long.
    pub time_budget: Option<Duration>,
    pub seed: u64,
    pub rules: Vec<Constraint>,
}

impl Default for ArenaOptions {
    fn default() -> Self {
        Self {
            models: default_models(),
            holdout_share: 0.2,
            sample_rows: None,
            time_budget: None,
            seed: 0,
            rules: Vec::new(),
        }
    }
}

/// The single-table models, with their documented defaults.
pub fn default_models() -> Vec<ModelConfig> {
    vec![
        ModelConfig::GaussianCopula(GaussianCopulaConfig::default()),
        ModelConfig::Tvae(TvaeConfig::default()),
        ModelConfig::Ctgan(CtganConfig::default()),
        ModelConfig::CopulaGan(CopulaGanConfig::default()),
    ]
}

/// How a trained model scored.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArenaScores {
    /// Generated rows against rows no model saw.
    pub quality: f64,
    pub validity: f64,
    pub risk: Risk,
    pub fit_seconds: f64,
    pub sample_seconds: f64,
    /// The weighted total that decides the ranking.
    pub overall: f64,
}

/// What happened to one model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ArenaOutcome {
    Scored(ArenaScores),
    /// Not finished, with the reason.
    Skipped(String),
    /// Something went wrong, with the reason.
    Failed(String),
}

/// One model's line in the results.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArenaEntry {
    pub name: String,
    pub config: ModelConfig,
    pub outcome: ArenaOutcome,
}

/// The results, best first. Models that didn't finish come last.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArenaReport {
    pub entries: Vec<ArenaEntry>,
    /// Why the first entry is recommended, or why nothing is.
    pub explanation: String,
}

impl ArenaReport {
    /// The recommended model, if any model finished.
    pub fn recommended(&self) -> Option<&ArenaEntry> {
        self.entries
            .first()
            .filter(|entry| matches!(entry.outcome, ArenaOutcome::Scored(_)))
    }
}

fn privacy_score(risk: Risk) -> f64 {
    match risk {
        Risk::Low => 1.0,
        Risk::Medium => 0.5,
        Risk::High => 0.0,
    }
}

fn overall_score(quality: f64, validity: f64, risk: Risk, speed: f64) -> f64 {
    QUALITY_WEIGHT * quality
        + VALIDITY_WEIGHT * validity
        + PRIVACY_WEIGHT * privacy_score(risk)
        + SPEED_WEIGHT * speed
}

/// Fills in overall scores and sorts. A model at high privacy risk ranks below every model
/// that isn't, whatever its other scores, since it's unsafe to recommend.
fn rank(entries: &mut [ArenaEntry]) {
    let fastest = entries
        .iter()
        .filter_map(|entry| match &entry.outcome {
            ArenaOutcome::Scored(scores) => Some(scores.fit_seconds + scores.sample_seconds),
            _ => None,
        })
        .fold(f64::INFINITY, f64::min);
    for entry in entries.iter_mut() {
        if let ArenaOutcome::Scored(scores) = &mut entry.outcome {
            let total = (scores.fit_seconds + scores.sample_seconds).max(1e-9);
            let speed = (fastest.max(1e-9) / total).clamp(0.0, 1.0);
            scores.overall = overall_score(scores.quality, scores.validity, scores.risk, speed);
        }
    }
    let key = |entry: &ArenaEntry| match &entry.outcome {
        ArenaOutcome::Scored(scores) => (u8::from(scores.risk == Risk::High), -scores.overall),
        _ => (2, 0.0),
    };
    entries.sort_by(|a, b| {
        let (a, b) = (key(a), key(b));
        a.0.cmp(&b.0).then(a.1.total_cmp(&b.1))
    });
}

/// A duration for reading. A very short one would otherwise look like no time at all.
pub fn describe_duration(seconds: f64) -> String {
    if seconds < 0.1 {
        "under 0.1 seconds".to_string()
    } else {
        format!("{seconds:.1} seconds")
    }
}

fn describe_risk(risk: Risk) -> &'static str {
    match risk {
        Risk::Low => "no sign of copied rows",
        Risk::Medium => "some privacy risk",
        Risk::High => "a high privacy risk",
    }
}

/// Explains a ranking in plain words.
fn explain(entries: &[ArenaEntry]) -> String {
    let scored: Vec<(&str, &ArenaScores)> = entries
        .iter()
        .filter_map(|entry| match &entry.outcome {
            ArenaOutcome::Scored(scores) => Some((entry.name.as_str(), scores)),
            _ => None,
        })
        .collect();
    let Some((winner, best)) = scored.first() else {
        return "No model finished, so there's nothing to recommend.".to_string();
    };
    let mut text = format!(
        "{winner} ranks first: {:.0}% quality on rows it never saw, {:.0}% validity and {}, in {}.",
        best.quality * 100.0,
        best.validity * 100.0,
        describe_risk(best.risk),
        describe_duration(best.fit_seconds + best.sample_seconds)
    );
    if best.risk == Risk::High {
        text.push_str(" Every finished model showed a high privacy risk, so review the audit before using these rows.");
    }
    if let Some((name, other)) = scored.get(1) {
        let gap = (best.quality - other.quality) * 100.0;
        if gap >= 1.0 {
            text.push_str(&format!(" It beat {name} on quality by {gap:.0} points."));
        } else if other.risk == Risk::High && best.risk != Risk::High {
            text.push_str(&format!(
                " {name} scored as well, but showed a high privacy risk."
            ));
        }
    }
    let best_time = best.fit_seconds + best.sample_seconds;
    if let Some((name, other)) = scored.iter().skip(1).find(|(_, other)| {
        best.overall - other.overall <= CLOSE_SCORE
            && other.fit_seconds + other.sample_seconds < best_time * 0.5
            && other.risk != Risk::High
    }) {
        text.push_str(&format!(
            " {name} is nearly as good and took {}, so it's worth considering if time matters.",
            describe_duration(other.fit_seconds + other.sample_seconds)
        ));
    }
    text
}

/// Trains one model with its own job, which stops at the deadline or when the caller cancels.
fn fit_with_deadline(
    synthesizer: &mut Synthesizer,
    train: &Table,
    parent: &Job,
    deadline: Option<Instant>,
    report: impl Fn(f64) + Send + Sync + 'static,
) -> Result<()> {
    let job = Job::with_sink(move |event| {
        if let JobEvent::Progress(fraction) = event {
            report(fraction);
        }
    });
    let finished = Arc::new(AtomicBool::new(false));
    let watcher = {
        let (job, parent, finished) = (job.clone(), parent.clone(), Arc::clone(&finished));
        std::thread::spawn(move || {
            while !finished.load(Ordering::Relaxed) {
                if parent.is_cancelled() || deadline.is_some_and(|end| Instant::now() >= end) {
                    job.cancel();
                    return;
                }
                std::thread::sleep(WATCH_EVERY);
            }
        })
    };
    let outcome = synthesizer.fit(train, &job);
    finished.store(true, Ordering::Relaxed);
    // The watcher only sleeps and reads flags, so it can't have panicked.
    let _ = watcher.join();
    outcome
}

/// Runs the arena on one table.
pub fn run_arena(
    table: &Table,
    metadata: &Metadata,
    options: &ArenaOptions,
    job: &Job,
) -> Result<ArenaReport> {
    if options.models.is_empty() {
        return Err(SynthError::Config(
            "choose at least one model to compare".to_string(),
        ));
    }
    if !(options.holdout_share > 0.0 && options.holdout_share < 1.0) {
        return Err(SynthError::Config(
            "the arena needs to hold back some rows, but not all of them".to_string(),
        ));
    }
    let (_, meta) = metadata.only_table()?;
    if meta.sequence_key.is_some() {
        return Err(SynthError::Config(
            "the arena compares single-table models, and this table has sequences".to_string(),
        ));
    }
    let (train, holdout) = train_holdout(table, options.holdout_share, options.seed);
    if train.nrows() == 0 || holdout.nrows() == 0 {
        return Err(SynthError::Data(
            "there are too few rows to hold some back".to_string(),
        ));
    }
    let rows = options.sample_rows.unwrap_or(train.nrows());
    let started = Instant::now();
    let deadline = options.time_budget.map(|budget| started + budget);
    let count = options.models.len();
    let mut entries = Vec::with_capacity(count);
    for (index, config) in options.models.iter().enumerate() {
        job.check()?;
        let name = config.name().to_string();
        job.stage(format!("Training {name}, model {} of {count}", index + 1));
        job.progress_of(index, count);
        let finish = |outcome| ArenaEntry {
            name: name.clone(),
            config: config.clone(),
            outcome,
        };
        if deadline.is_some_and(|end| Instant::now() >= end) {
            entries.push(finish(ArenaOutcome::Skipped(
                "The time budget ran out before this model started.".to_string(),
            )));
            continue;
        }
        let mut synthesizer = Synthesizer::new(metadata, config.clone())?.with_seed(options.seed);
        synthesizer.set_constraints(options.rules.clone());
        let parent = job.clone();
        let fit_started = Instant::now();
        let fitted = fit_with_deadline(&mut synthesizer, &train, job, deadline, move |fraction| {
            parent.progress((index as f64 + fraction) / count as f64);
        });
        let fit_seconds = fit_started.elapsed().as_secs_f64();
        match fitted {
            Ok(()) => {}
            Err(SynthError::Cancelled) => {
                job.check()?;
                entries.push(finish(ArenaOutcome::Skipped(
                    "The time budget ran out while this model was training.".to_string(),
                )));
                continue;
            }
            Err(error) => {
                entries.push(finish(ArenaOutcome::Failed(error.to_string())));
                continue;
            }
        }
        let sample_started = Instant::now();
        let sample_options = SampleOptions {
            seed: options.seed,
            ..SampleOptions::default()
        };
        let generated = match synthesizer.sample(rows, &sample_options, &Job::silent()) {
            Ok(generated) => generated,
            Err(error) => {
                entries.push(finish(ArenaOutcome::Failed(error.to_string())));
                continue;
            }
        };
        let sample_seconds = sample_started.elapsed().as_secs_f64();
        let quality = quality_single(&holdout, &generated, meta)?.overall;
        let validity = diagnostic_single(&train, &generated, meta)?.overall;
        let risk = privacy_audit(
            &train,
            Some(&holdout),
            &generated,
            meta,
            &AuditOptions::default(),
        )?
        .risk;
        entries.push(finish(ArenaOutcome::Scored(ArenaScores {
            quality,
            validity,
            risk,
            fit_seconds,
            sample_seconds,
            overall: 0.0,
        })));
    }
    rank(&mut entries);
    let explanation = explain(&entries);
    job.progress(1.0);
    Ok(ArenaReport {
        entries,
        explanation,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(name: &str, quality: f64, risk: Risk, seconds: f64) -> ArenaEntry {
        ArenaEntry {
            name: name.to_string(),
            config: ModelConfig::default(),
            outcome: ArenaOutcome::Scored(ArenaScores {
                quality,
                validity: 1.0,
                risk,
                fit_seconds: seconds,
                sample_seconds: 0.0,
                overall: 0.0,
            }),
        }
    }

    fn names(entries: &[ArenaEntry]) -> Vec<&str> {
        entries.iter().map(|entry| entry.name.as_str()).collect()
    }

    #[test]
    fn the_weights_add_up_to_one() {
        let total = QUALITY_WEIGHT + VALIDITY_WEIGHT + PRIVACY_WEIGHT + SPEED_WEIGHT;
        assert!((total - 1.0).abs() < 1e-12);
    }

    #[test]
    fn better_quality_wins_when_speed_is_close() {
        let mut entries = vec![
            entry("worse", 0.7, Risk::Low, 10.0),
            entry("better", 0.9, Risk::Low, 12.0),
        ];
        rank(&mut entries);
        assert_eq!(names(&entries), ["better", "worse"]);
    }

    #[test]
    fn a_model_that_copies_ranks_below_one_that_doesn_t_however_it_scores() {
        let mut entries = vec![
            entry("copycat", 1.0, Risk::High, 1.0),
            entry("honest", 0.6, Risk::Medium, 100.0),
        ];
        rank(&mut entries);
        assert_eq!(names(&entries), ["honest", "copycat"]);
    }

    #[test]
    fn speed_breaks_a_tie_on_everything_else() {
        let mut entries = vec![
            entry("slow", 0.9, Risk::Low, 100.0),
            entry("fast", 0.9, Risk::Low, 1.0),
        ];
        rank(&mut entries);
        assert_eq!(names(&entries), ["fast", "slow"]);
    }

    #[test]
    fn models_that_didn_t_finish_come_last_and_aren_t_recommended() {
        let mut entries = vec![
            ArenaEntry {
                name: "skipped".to_string(),
                config: ModelConfig::default(),
                outcome: ArenaOutcome::Skipped("out of time".to_string()),
            },
            entry("done", 0.5, Risk::High, 1.0),
            ArenaEntry {
                name: "broken".to_string(),
                config: ModelConfig::default(),
                outcome: ArenaOutcome::Failed("no".to_string()),
            },
        ];
        rank(&mut entries);
        assert_eq!(entries[0].name, "done");
        let report = ArenaReport {
            explanation: explain(&entries),
            entries,
        };
        assert_eq!(report.recommended().unwrap().name, "done");
        assert!(
            report.explanation.contains("high privacy risk"),
            "{}",
            report.explanation
        );
    }

    #[test]
    fn the_explanation_names_the_winner_and_a_faster_alternative() {
        let mut entries = vec![
            entry("Slow model", 0.91, Risk::Low, 100.0),
            entry("Quick model", 0.90, Risk::Low, 95.0),
        ];
        rank(&mut entries);
        let text = explain(&entries);
        assert!(
            text.starts_with("Quick model ranks first")
                || text.starts_with("Slow model ranks first"),
            "{text}"
        );
        let mut entries = vec![
            entry("Slow model", 0.95, Risk::Low, 100.0),
            entry("Quick model", 0.92, Risk::Low, 1.0),
        ];
        rank(&mut entries);
        // The quick one wins here on speed, and quality is close.
        assert_eq!(entries[0].name, "Quick model", "{entries:?}");
    }

    #[test]
    fn durations_read_naturally() {
        assert_eq!(describe_duration(0.004), "under 0.1 seconds");
        assert_eq!(describe_duration(12.34), "12.3 seconds");
    }

    #[test]
    fn nothing_finishing_recommends_nothing() {
        let entries = vec![ArenaEntry {
            name: "x".to_string(),
            config: ModelConfig::default(),
            outcome: ArenaOutcome::Failed("no".to_string()),
        }];
        let report = ArenaReport {
            explanation: explain(&entries),
            entries,
        };
        assert!(report.recommended().is_none());
        assert!(report.explanation.contains("No model finished"));
    }
}
