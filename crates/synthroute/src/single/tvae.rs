//! TVAE: a variational autoencoder for tables (Xu et al. 2019, section 4.3 and appendix).

use ndarray::{Array2, Axis, s};
use serde::{Deserialize, Serialize};
use synthroute_core::{Job, Result, SynthError, SynthRng};
use synthroute_nn::{Adam, AdamOptions, Bound, Linear, ParamId, Params, Tape, Var};

use crate::processor::Encoded;
use crate::single::config::TvaeConfig;
use crate::single::rows::{RowLayout, Span, SpanValues};

/// A position within a mode is in units of four standard deviations, so values that
/// fit their mode exactly spread by 0.25. That's where sigma starts, since a decoder
/// that has learned nothing yet leaves exactly that much unexplained.
const START_SIGMA: f64 = 0.25;
/// Limits on the learned sigma, from decision D-038. Without a floor, the likelihood
/// grows without bound as sigma shrinks. The ceiling is twice a mode's own spread.
const MIN_SIGMA: f64 = 0.02;
const MAX_SIGMA: f64 = 0.5;
/// Rows generated per chunk, with its own random stream.
const SAMPLE_CHUNK: usize = 4096;
/// Latent draws used to calibrate category shares, and the steps to do it.
const CALIBRATION_ROWS: usize = 20_000;
const CALIBRATION_STEPS: usize = 100;
/// Close enough to every target share to stop.
const CALIBRATION_TOLERANCE: f64 = 0.001;
/// The step at which calibration's step size has halved.
const CALIBRATION_HALVING: f64 = 10.0;

/// A stack of fully connected layers, ending in a layer per output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Stack {
    hidden: Vec<Linear>,
}

impl Stack {
    fn new(
        params: &mut Params<f32>,
        input: usize,
        sizes: &[usize],
        rng: &mut SynthRng,
    ) -> (Self, usize) {
        let mut hidden = Vec::with_capacity(sizes.len());
        let mut from = input;
        for size in sizes {
            hidden.push(Linear::new(params, from, *size, rng));
            from = *size;
        }
        (Self { hidden }, from)
    }

    fn forward(&self, tape: &mut Tape<f32>, bound: &Bound, x: Var) -> Var {
        let mut h = x;
        for layer in &self.hidden {
            let out = layer.forward(tape, bound, h);
            h = tape.relu(out);
        }
        h
    }
}

/// The generating half, which is all that's kept after training.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Decoder {
    stack: Stack,
    output: Linear,
    /// The log of each continuous column's sigma, as one row.
    log_sigma: ParamId,
}

impl Decoder {
    fn forward(&self, tape: &mut Tape<f32>, bound: &Bound, z: Var) -> Var {
        let h = self.stack.forward(tape, bound, z);
        self.output.forward(tape, bound, h)
    }
}

/// A fitted TVAE.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TvaeModel {
    layout: RowLayout,
    decoder: Decoder,
    params: Params<f32>,
    latent: usize,
    /// The average loss per row at each epoch.
    losses: Vec<f64>,
    /// For each column, what's added to each category's log probability before choosing
    /// the most likely, so that generated shares match the data's.
    offsets: Vec<Vec<f32>>,
}

/// The reconstruction term of the loss, summed over a batch: each continuous column's
/// Gaussian likelihood around its tanh output, and cross-entropy for every categorical
/// output. Constants that don't affect training are left out.
fn reconstruction(
    tape: &mut Tape<f32>,
    layout: &RowLayout,
    output: Var,
    target: Var,
    log_sigma: Var,
) -> Var {
    let rows = tape.value(target).nrows() as f32;
    let cross_entropy = |tape: &mut Tape<f32>, start: usize, len: usize| -> Var {
        let logits = tape.narrow(output, start, len);
        let logs = tape.log_softmax(logits);
        let wanted = tape.narrow(target, start, len);
        let matched = tape.mul(logs, wanted);
        let total = tape.sum(matched);
        tape.scale(total, -1.0)
    };
    let mut parts = Vec::with_capacity(layout.spans().len() * 2);
    let mut continuous = 0;
    for span in layout.spans() {
        match span {
            Span::Continuous {
                start, normalizer, ..
            } => {
                let raw = tape.narrow(output, *start, 1);
                let predicted = tape.tanh(raw);
                let wanted = tape.narrow(target, *start, 1);
                let sigma_log = tape.narrow(log_sigma, continuous, 1);
                let difference = tape.sub(predicted, wanted);
                let squared = tape.square(difference);
                let inverse = tape.scale(sigma_log, -2.0);
                let precision = tape.exp(inverse);
                let weighted = tape.mul(squared, precision);
                let total = tape.sum(weighted);
                parts.push(tape.scale(total, 0.5));
                let sum_log = tape.sum(sigma_log);
                parts.push(tape.scale(sum_log, rows));
                parts.push(cross_entropy(tape, start + 1, normalizer.components()));
                continuous += 1;
            }
            Span::Discrete {
                start, categories, ..
            } => parts.push(cross_entropy(tape, *start, *categories)),
        }
    }
    let mut total = parts[0];
    for part in &parts[1..] {
        total = tape.add(total, *part);
    }
    total
}

/// The KL divergence from a diagonal Gaussian to the standard normal, summed over a batch.
fn kl_divergence(tape: &mut Tape<f32>, mean: Var, log_variance: Var) -> Var {
    let mean_squared = tape.square(mean);
    let variance = tape.exp(log_variance);
    let one = tape.constant(Array2::from_elem((1, 1), 1.0));
    let plus_one = tape.add(log_variance, one);
    let shrunk = tape.sub(plus_one, mean_squared);
    let inner = tape.sub(shrunk, variance);
    let total = tape.sum(inner);
    tape.scale(total, -0.5)
}

impl TvaeModel {
    pub fn fit(encoded: &Encoded, config: &TvaeConfig, seed: u64, job: &Job) -> Result<Self> {
        check_config(config)?;
        job.check()?;
        job.stage("Learning each column's modes");
        let layout = RowLayout::fit(encoded)?;
        let data = layout.encode(encoded, seed)?;
        let rows = data.nrows();
        if rows == 0 {
            return Err(SynthError::Data(
                "the table has no rows to learn from".to_string(),
            ));
        }

        let mut init = SynthRng::keyed(seed, "tvae-init");
        let mut encoder_params = Params::<f32>::new();
        let (encoder, encoded_size) = Stack::new(
            &mut encoder_params,
            layout.width(),
            &config.encoder_layers,
            &mut init,
        );
        let mean_head = Linear::new(
            &mut encoder_params,
            encoded_size,
            config.latent_size,
            &mut init,
        );
        let variance_head = Linear::new(
            &mut encoder_params,
            encoded_size,
            config.latent_size,
            &mut init,
        );

        let mut params = Params::<f32>::new();
        let (stack, decoded_size) = Stack::new(
            &mut params,
            config.latent_size,
            &config.decoder_layers,
            &mut init,
        );
        let output = Linear::new(&mut params, decoded_size, layout.width(), &mut init);
        let continuous = layout
            .spans()
            .iter()
            .filter(|span| matches!(span, Span::Continuous { .. }))
            .count();
        let log_sigma = params.add(Array2::from_elem((1, continuous), START_SIGMA.ln() as f32));
        let decoder = Decoder {
            stack,
            output,
            log_sigma,
        };

        let options = AdamOptions {
            learning_rate: config.learning_rate,
            weight_decay: config.l2scale,
            ..AdamOptions::default()
        };
        let mut encoder_optimizer = Adam::new(&encoder_params, options);
        let mut decoder_optimizer = Adam::new(&params, options);
        let batch_size = config.batch_size.clamp(1, rows);
        let loss_factor = config.loss_factor as f32;
        let (sigma_low, sigma_high) = (MIN_SIGMA.ln() as f32, MAX_SIGMA.ln() as f32);

        job.stage("Training the network");
        let mut losses = Vec::with_capacity(config.epochs);
        let mut order: Vec<usize> = (0..rows).collect();
        for epoch in 0..config.epochs {
            let mut shuffle = SynthRng::keyed_path(seed, "tvae-shuffle", &[epoch as u64]);
            shuffle.shuffle(&mut order);
            let mut noise = SynthRng::keyed_path(seed, "tvae-noise", &[epoch as u64]);
            let mut total = 0.0;
            for chunk in order.chunks(batch_size) {
                job.check()?;
                let batch = data.select(Axis(0), chunk);
                let count = chunk.len() as f32;
                let mut tape = Tape::new();
                let encoder_bound = encoder_params.bind(&mut tape);
                let decoder_bound = params.bind(&mut tape);
                let x = tape.constant(batch);
                let h = encoder.forward(&mut tape, &encoder_bound, x);
                let mean = mean_head.forward(&mut tape, &encoder_bound, h);
                let log_variance = variance_head.forward(&mut tape, &encoder_bound, h);
                let half = tape.scale(log_variance, 0.5);
                let spread = tape.exp(half);
                let epsilon = tape.constant(Array2::from_shape_fn(
                    (chunk.len(), config.latent_size),
                    |_| noise.normal() as f32,
                ));
                let scaled = tape.mul(spread, epsilon);
                let z = tape.add(mean, scaled);
                let out = decoder.forward(&mut tape, &decoder_bound, z);
                let sigma = decoder_bound.get(decoder.log_sigma);
                let error = reconstruction(&mut tape, &layout, out, x, sigma);
                let weighted = tape.scale(error, loss_factor);
                let divergence = kl_divergence(&mut tape, mean, log_variance);
                let sum = tape.add(weighted, divergence);
                let loss = tape.scale(sum, 1.0 / count);
                let value = f64::from(tape.scalar(loss));
                if !value.is_finite() {
                    return Err(SynthError::Numeric(format!(
                        "training stopped at epoch {} because the loss stopped being a number. Try a lower learning rate.",
                        epoch + 1
                    )));
                }
                total += value * chunk.len() as f64;
                let grads = tape.backward(loss);
                encoder_optimizer.step(&mut encoder_params, &encoder_bound, &grads);
                decoder_optimizer.step(&mut params, &decoder_bound, &grads);
                params
                    .get_mut(decoder.log_sigma)
                    .mapv_inplace(|value| value.clamp(sigma_low, sigma_high));
            }
            let average = total / rows as f64;
            losses.push(average);
            job.metric("loss", epoch as u64, average);
            job.progress_of(epoch + 1, config.epochs);
        }
        let mut model = Self {
            layout,
            decoder,
            params,
            latent: config.latent_size,
            losses,
            offsets: Vec::new(),
        };
        job.check()?;
        job.stage("Calibrating category shares");
        model.offsets = model.calibrate(&data, seed);
        Ok(model)
    }

    /// Finds offsets that make each column's generated shares match the data's, given
    /// that a row takes its most likely category. Choosing the most likely keeps a row's
    /// columns consistent with each other, but on its own it favors common categories.
    /// This is prior correction (Saerens et al. 2002): moving a category's decision
    /// threshold changes how often it's chosen, without retraining (decision D-039).
    fn calibrate(&self, data: &Array2<f32>, seed: u64) -> Vec<Vec<f32>> {
        let spans = self.layout.spans();
        let mut rng = SynthRng::keyed(seed, "tvae-calibrate");
        let mut tape = Tape::new();
        let bound = self.params.bind_frozen(&mut tape);
        let z = tape.constant(Array2::from_shape_fn(
            (CALIBRATION_ROWS, self.latent),
            |_| rng.normal() as f32,
        ));
        let output = self.decoder.forward(&mut tape, &bound, z);
        // Shares in the data, kept above zero so the update below stays finite.
        let floor = 0.5 / data.nrows().max(1) as f64;
        spans
            .iter()
            .map(|span| {
                let (start, count) = match span {
                    Span::Continuous {
                        start, normalizer, ..
                    } => (start + 1, normalizer.components()),
                    Span::Discrete {
                        start, categories, ..
                    } => (*start, *categories),
                };
                let target: Vec<f64> = (0..count)
                    .map(|category| {
                        let total: f64 = data
                            .column(start + category)
                            .iter()
                            .map(|value| f64::from(*value))
                            .sum();
                        (total / data.nrows().max(1) as f64).max(floor)
                    })
                    .collect();
                let logits = tape.narrow(output, start, count);
                let logs = tape.log_softmax(logits);
                solve_offsets(tape.value(logs), &target)
            })
            .collect()
    }

    /// The average loss per row at each epoch.
    pub fn losses(&self) -> &[f64] {
        &self.losses
    }

    /// Generates rows: a latent draw through the decoder, then each column's position
    /// with its learned noise, and each mode and category by its adjusted most likely
    /// value (decision D-039).
    pub fn sample(&self, rows: usize, seed: u64, job: &Job) -> Result<Encoded> {
        let spans = self.layout.spans();
        let mut values: Vec<SpanValues> = spans
            .iter()
            .map(|span| match span {
                Span::Continuous { .. } => {
                    SpanValues::Continuous(Vec::with_capacity(rows), Vec::with_capacity(rows))
                }
                Span::Discrete { .. } => SpanValues::Discrete(Vec::with_capacity(rows)),
            })
            .collect();
        let sigmas: Vec<f64> = self
            .params
            .get(self.decoder.log_sigma)
            .iter()
            .map(|log| f64::from(*log).exp())
            .collect();
        for (chunk, start) in (0..rows).step_by(SAMPLE_CHUNK).enumerate() {
            job.check()?;
            let count = SAMPLE_CHUNK.min(rows - start);
            let mut rng = SynthRng::keyed_path(seed, "tvae-sample", &[chunk as u64]);
            let mut tape = Tape::new();
            let bound = self.params.bind_frozen(&mut tape);
            let z = tape.constant(Array2::from_shape_fn((count, self.latent), |_| {
                rng.normal() as f32
            }));
            let output = self.decoder.forward(&mut tape, &bound, z);
            let mut next_sigma = 0;
            for ((span, target), offsets) in spans.iter().zip(&mut values).zip(&self.offsets) {
                match (span, target) {
                    (
                        Span::Continuous {
                            start, normalizer, ..
                        },
                        SpanValues::Continuous(alpha, modes),
                    ) => {
                        let raw = tape.narrow(output, *start, 1);
                        let predicted = tape.tanh(raw);
                        let logits = tape.narrow(output, start + 1, normalizer.components());
                        let logs = tape.log_softmax(logits);
                        let sigma = sigmas[next_sigma];
                        next_sigma += 1;
                        for row in 0..count {
                            let center = f64::from(tape.value(predicted)[[row, 0]]);
                            alpha.push((center + sigma * rng.normal()).clamp(-1.0, 1.0));
                            let row_logs = tape.value(logs).slice(s![row, ..]);
                            modes.push(most_likely(row_logs.iter().copied(), offsets));
                        }
                    }
                    (
                        Span::Discrete {
                            start, categories, ..
                        },
                        SpanValues::Discrete(chosen),
                    ) => {
                        let logits = tape.narrow(output, *start, *categories);
                        let logs = tape.log_softmax(logits);
                        for row in 0..count {
                            let row_logs = tape.value(logs).slice(s![row, ..]);
                            chosen.push(most_likely(row_logs.iter().copied(), offsets));
                        }
                    }
                    _ => unreachable!("values are built from these same spans"),
                }
            }
            job.progress_of(start + count, rows);
        }
        Ok(self.layout.decode(values, rows))
    }
}

/// The category with the highest adjusted log probability.
fn most_likely(logs: impl Iterator<Item = f32>, offsets: &[f32]) -> usize {
    let mut best = (0, f32::NEG_INFINITY);
    for (index, (log, offset)) in logs.zip(offsets).enumerate() {
        let adjusted = log + offset;
        if adjusted > best.1 {
            best = (index, adjusted);
        }
    }
    best.0
}

/// Finds offsets so that the most likely categories have the target shares. Moves each
/// offset by the log of how far its share is from its target. Steps are bounded and
/// shrink over time, since categories compete for the same rows and larger steps swing
/// between them. It returns the best offsets seen, measured by the largest share error.
fn solve_offsets(logs: &Array2<f32>, target: &[f64]) -> Vec<f32> {
    let rows = logs.nrows().max(1) as f64;
    let mut offsets = vec![0.0f32; target.len()];
    let mut best = (offsets.clone(), f64::INFINITY);
    let mut counts = vec![0usize; target.len()];
    for step in 0..CALIBRATION_STEPS {
        counts.iter_mut().for_each(|count| *count = 0);
        for row in logs.rows() {
            counts[most_likely(row.iter().copied(), &offsets)] += 1;
        }
        let error = counts
            .iter()
            .zip(target)
            .map(|(count, wanted)| (*count as f64 / rows - wanted).abs())
            .fold(0.0, f64::max);
        if error < best.1 {
            best = (offsets.clone(), error);
        }
        if error < CALIBRATION_TOLERANCE {
            break;
        }
        let rate = 1.0 / (1.0 + step as f64 / CALIBRATION_HALVING);
        for ((offset, count), wanted) in offsets.iter_mut().zip(&counts).zip(target) {
            let share = (*count as f64 / rows).max(0.25 / rows);
            *offset += (rate * (wanted / share).ln().clamp(-1.0, 1.0)) as f32;
        }
    }
    best.0
}

fn check_config(config: &TvaeConfig) -> Result<()> {
    if config.epochs == 0 {
        return Err(SynthError::Config("epochs must be at least 1".to_string()));
    }
    if config.batch_size == 0 {
        return Err(SynthError::Config(
            "the batch size must be at least 1".to_string(),
        ));
    }
    if config.latent_size == 0 {
        return Err(SynthError::Config(
            "the latent size must be at least 1".to_string(),
        ));
    }
    if config
        .encoder_layers
        .iter()
        .chain(&config.decoder_layers)
        .any(|size| *size == 0)
    {
        return Err(SynthError::Config(
            "every layer needs at least 1 unit".to_string(),
        ));
    }
    if !(config.learning_rate.is_finite() && config.learning_rate > 0.0) {
        return Err(SynthError::Config(
            "the learning rate must be above 0".to_string(),
        ));
    }
    if !(config.loss_factor.is_finite() && config.loss_factor > 0.0) {
        return Err(SynthError::Config(
            "the loss factor must be above 0".to_string(),
        ));
    }
    if !(config.l2scale.is_finite() && config.l2scale >= 0.0) {
        return Err(SynthError::Config(
            "the L2 scale can't be negative".to_string(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::processor::{EncodedColumn, EncodedKind};
    use ndarray::array;
    use synthroute_nn::check::gradient_error_with;

    /// A layout with one continuous column of two modes and one 3-way category.
    fn layout() -> RowLayout {
        let mut rng = SynthRng::new(1);
        let rows = 2000;
        let values: Vec<f64> = (0..rows)
            .map(|_| {
                if rng.bernoulli(0.5) {
                    rng.normal()
                } else {
                    20.0 + rng.normal()
                }
            })
            .collect();
        let encoded = Encoded {
            columns: vec![
                EncodedColumn {
                    name: "n".to_string(),
                    kind: EncodedKind::Continuous,
                    values,
                },
                EncodedColumn {
                    name: "c".to_string(),
                    kind: EncodedKind::Discrete {
                        shares: vec![1.0 / 3.0; 3],
                        ordered: false,
                    },
                    values: (0..rows).map(|row| (row % 3) as f64).collect(),
                },
            ],
            rows,
        };
        RowLayout::fit(&encoded).unwrap()
    }

    /// The same reconstruction formula, on f64, for gradient checks.
    fn reconstruction_f64(tape: &mut Tape<f64>, output: Var, target: Var, log_sigma: Var) -> Var {
        let rows = tape.value(target).nrows() as f64;
        let raw = tape.narrow(output, 0, 1);
        let predicted = tape.tanh(raw);
        let wanted = tape.narrow(target, 0, 1);
        let difference = tape.sub(predicted, wanted);
        let squared = tape.square(difference);
        let inverse = tape.scale(log_sigma, -2.0);
        let precision = tape.exp(inverse);
        let weighted = tape.mul(squared, precision);
        let total = tape.sum(weighted);
        let half = tape.scale(total, 0.5);
        let sum_log = tape.sum(log_sigma);
        let penalty = tape.scale(sum_log, rows);
        let logits = tape.narrow(output, 1, 3);
        let logs = tape.log_softmax(logits);
        let target_logits = tape.narrow(target, 1, 3);
        let matched = tape.mul(logs, target_logits);
        let entropy = tape.sum(matched);
        let cross = tape.scale(entropy, -1.0);
        let joined = tape.add(half, penalty);
        tape.add(joined, cross)
    }

    #[test]
    fn the_loss_matches_a_hand_worked_likelihood() {
        // One row, one continuous column, sigma of 0.5: (tanh(0.5) − 0.25)² / (2 · 0.25)
        // plus ln(0.5), and the negative log of a softmax of three equal logits.
        let mut tape = Tape::<f64>::new();
        let output = tape.constant(array![[0.5, 0.0, 0.0, 0.0]]);
        let target = tape.constant(array![[0.25, 1.0, 0.0, 0.0]]);
        let log_sigma = tape.constant(array![[0.5f64.ln()]]);
        let loss = reconstruction_f64(&mut tape, output, target, log_sigma);
        let expected = (0.5f64.tanh() - 0.25).powi(2) / 0.5 + 0.5f64.ln() + 3.0f64.ln();
        assert!((tape.scalar(loss) - expected).abs() < 1e-12);
    }

    #[test]
    fn the_loss_gradient_matches_finite_differences() {
        let mut rng = SynthRng::new(2);
        let output = Array2::from_shape_fn((5, 4), |_| rng.normal());
        let log_sigma = Array2::from_elem((1, 1), -1.0);
        let target = Array2::from_shape_fn((5, 4), |(row, column)| match column {
            0 => (row as f64 - 2.0) / 3.0,
            _ => f64::from(u8::from(column == 1 + row % 3)),
        });
        let error = gradient_error_with(&[output, log_sigma], |tape, v| {
            let target = tape.constant(target.clone());
            reconstruction_f64(tape, v[0], target, v[1])
        });
        assert!(error < 1e-7, "{error:e}");
    }

    #[test]
    fn the_kl_term_is_zero_at_the_prior_and_positive_elsewhere() {
        let divergence = |mean: f64, log_variance: f64| {
            let mut tape = Tape::<f32>::new();
            let m = tape.constant(Array2::from_elem((1, 1), mean as f32));
            let v = tape.constant(Array2::from_elem((1, 1), log_variance as f32));
            let out = kl_divergence(&mut tape, m, v);
            f64::from(tape.scalar(out))
        };
        assert!(divergence(0.0, 0.0).abs() < 1e-6);
        // ½(μ² + σ² − ln σ² − 1), worked by hand.
        assert!((divergence(1.0, 0.0) - 0.5).abs() < 1e-6);
        let expected = 0.5 * (2f64.exp() - 2.0 - 1.0);
        assert!((divergence(0.0, 2.0) - expected).abs() < 1e-5);
    }

    #[test]
    fn the_real_reconstruction_agrees_with_its_f64_twin() {
        // The f32 production path and the f64 path used for gradient checks must be the
        // same formula, or checking one says nothing about the other.
        let layout = layout();
        let Span::Continuous { normalizer, .. } = &layout.spans()[0] else {
            panic!("the first column is continuous");
        };
        assert_eq!(normalizer.components(), 2);
        let mut tape = Tape::<f32>::new();
        let output = tape.constant(array![[0.5, 0.1, -0.2, 0.3, 0.0, -0.3]]);
        let target = tape.constant(array![[0.25, 1.0, 0.0, 0.0, 1.0, 0.0]]);
        let log_sigma = tape.constant(array![[0.5f32.ln()]]);
        let actual = reconstruction(&mut tape, &layout, output, target, log_sigma);
        let by_hand = (0.5f64.tanh() - 0.25).powi(2) / 0.5
            + 0.5f64.ln()
            + negative_log_softmax(&[0.1, -0.2], 0)
            + negative_log_softmax(&[0.3, 0.0, -0.3], 1);
        assert!((f64::from(tape.scalar(actual)) - by_hand).abs() < 1e-5);
    }

    fn negative_log_softmax(logits: &[f64], index: usize) -> f64 {
        let total: f64 = logits.iter().map(|v| v.exp()).sum();
        total.ln() - logits[index]
    }

    /// Log probabilities for rows spread along a line, so categories overlap as they do
    /// in a real decoder's output.
    fn overlapping_logs(rows: usize, categories: usize, seed: u64) -> Array2<f32> {
        let mut rng = SynthRng::new(seed);
        let mut logs = Array2::<f32>::zeros((rows, categories));
        for mut row in logs.rows_mut() {
            let place = rng.uniform() * categories as f64;
            let scores: Vec<f64> = (0..categories)
                .map(|category| -(place - category as f64 - 0.5).powi(2))
                .collect();
            let total: f64 = scores.iter().map(|score| score.exp()).sum();
            for (slot, score) in row.iter_mut().zip(&scores) {
                *slot = (score - total.ln()) as f32;
            }
        }
        logs
    }

    fn shares_of(logs: &Array2<f32>, offsets: &[f32]) -> Vec<f64> {
        let mut counts = vec![0.0; offsets.len()];
        for row in logs.rows() {
            counts[most_likely(row.iter().copied(), offsets)] += 1.0;
        }
        counts
            .iter()
            .map(|count| count / logs.nrows() as f64)
            .collect()
    }

    #[test]
    fn calibration_reaches_target_shares_including_rare_ones() {
        let logs = overlapping_logs(20_000, 4, 3);
        let target = [0.02, 0.48, 0.3, 0.2];
        let offsets = solve_offsets(&logs, &target);
        for (share, wanted) in shares_of(&logs, &offsets).iter().zip(&target) {
            assert!((share - wanted).abs() < 0.005, "{share} against {wanted}");
        }
    }

    #[test]
    fn calibration_keeps_every_level_of_a_many_level_category() {
        // The earlier solver took large steps and knocked levels out for good.
        let logs = overlapping_logs(20_000, 12, 4);
        let target = vec![1.0 / 12.0; 12];
        let offsets = solve_offsets(&logs, &target);
        for share in shares_of(&logs, &offsets) {
            assert!((share - 1.0 / 12.0).abs() < 0.01, "{share}");
        }
    }

    #[test]
    fn calibration_changes_nothing_when_shares_already_match() {
        let logs = overlapping_logs(20_000, 3, 5);
        let current = shares_of(&logs, &[0.0; 3]);
        let offsets = solve_offsets(&logs, &current);
        assert_eq!(offsets, vec![0.0; 3]);
    }

    #[test]
    fn the_most_likely_category_follows_its_offset() {
        let logs = [0.6f32.ln(), 0.4f32.ln()];
        assert_eq!(most_likely(logs.iter().copied(), &[0.0, 0.0]), 0);
        assert_eq!(most_likely(logs.iter().copied(), &[0.0, 1.0]), 1);
    }

    #[test]
    fn bad_settings_are_rejected() {
        let good = TvaeConfig::default();
        assert!(check_config(&good).is_ok());
        for bad in [
            TvaeConfig {
                epochs: 0,
                ..good.clone()
            },
            TvaeConfig {
                batch_size: 0,
                ..good.clone()
            },
            TvaeConfig {
                latent_size: 0,
                ..good.clone()
            },
            TvaeConfig {
                encoder_layers: vec![0],
                ..good.clone()
            },
            TvaeConfig {
                decoder_layers: vec![8, 0],
                ..good.clone()
            },
            TvaeConfig {
                learning_rate: 0.0,
                ..good.clone()
            },
            TvaeConfig {
                learning_rate: f64::NAN,
                ..good.clone()
            },
            TvaeConfig {
                loss_factor: -1.0,
                ..good.clone()
            },
            TvaeConfig {
                l2scale: -1.0,
                ..good.clone()
            },
        ] {
            assert!(check_config(&bad).is_err(), "{bad:?}");
        }
    }
}
