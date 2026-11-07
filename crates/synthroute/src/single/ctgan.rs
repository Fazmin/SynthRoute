//! CTGAN: a conditional GAN for tables (Xu et al. 2019). The critic and its gradient
//! penalty live in `synthroute-nn`.

use ndarray::{Array2, Axis, s};
use serde::{Deserialize, Serialize};
use synthroute_core::{Job, Result, SynthError, SynthRng};
use synthroute_nn::{Adam, AdamOptions, BatchNorm, Bound, Critic, Linear, Params, Tape, Var};

use crate::processor::{Encoded, EncodedCondition};
use crate::single::config::CtganConfig;
use crate::single::rows::{
    CALIBRATION_ROWS, RowLayout, Span, SpanValues, calibrate_offsets, most_likely,
};

/// The paper's Gumbel-softmax temperature, leaky rectifier slope and penalty weight.
const TEMPERATURE: f32 = 0.2;
const LEAK: f64 = 0.2;
const PENALTY_WEIGHT: f32 = 10.0;
/// The critic's dropout rate and Adam's betas, from decisions D-032 and D-033.
const DROPOUT: f64 = 0.0;
const BETA1: f64 = 0.5;
const BETA2: f64 = 0.9;
/// Rows generated per chunk, with its own random stream.
const SAMPLE_CHUNK: usize = 4096;

/// One discrete column's place in the condition vector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct ConditionColumn {
    name: String,
    /// Where its categories start in the condition vector.
    offset: usize,
    /// Where its categories start in a row.
    start: usize,
    /// How many real rows have each category.
    counts: Vec<f64>,
}

/// Every discrete column, as the conditional generator sees them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct ConditionSpace {
    columns: Vec<ConditionColumn>,
    width: usize,
}

impl ConditionSpace {
    fn new(layout: &RowLayout, data: &Array2<f32>) -> Self {
        let mut columns = Vec::new();
        let mut width = 0;
        for span in layout.spans() {
            if let Span::Discrete {
                name,
                start,
                categories,
                ..
            } = span
            {
                let counts = (0..*categories)
                    .map(|category| {
                        data.column(start + category)
                            .iter()
                            .map(|value| f64::from(*value))
                            .sum()
                    })
                    .collect();
                columns.push(ConditionColumn {
                    name: name.clone(),
                    offset: width,
                    start: *start,
                    counts,
                });
                width += categories;
            }
        }
        Self { columns, width }
    }

    /// Picks a condition the way generating does: a column at random, then a category
    /// by how often it really occurs.
    fn draw_by_frequency(&self, rng: &mut SynthRng) -> Option<(usize, usize)> {
        if self.columns.is_empty() {
            return None;
        }
        let column = rng.below(self.columns.len());
        Some((column, rng.weighted_index(&self.columns[column].counts)))
    }

    fn set(&self, target: &mut [f32], column: usize, category: usize) {
        target[self.columns[column].offset + category] = 1.0;
    }
}

/// Training by sampling (Xu et al. 2019, section 4.3): a real row is drawn for a chosen
/// condition, so every category gets its share of training however rare it is.
struct TrainingSampler {
    /// The real rows with each category, for each column.
    rows_with: Vec<Vec<Vec<u32>>>,
    /// How likely each category is to be chosen, for each column.
    weights: Vec<Vec<f64>>,
    rows: usize,
}

impl TrainingSampler {
    fn new(space: &ConditionSpace, data: &Array2<f32>, log_frequency: bool) -> Self {
        let mut rows_with = Vec::with_capacity(space.columns.len());
        let mut weights = Vec::with_capacity(space.columns.len());
        for column in &space.columns {
            let mut lists = vec![Vec::new(); column.counts.len()];
            for (row, values) in data.rows().into_iter().enumerate() {
                for (category, list) in lists.iter_mut().enumerate() {
                    if values[column.start + category] > 0.5 {
                        list.push(row as u32);
                        break;
                    }
                }
            }
            rows_with.push(lists);
            weights.push(
                column
                    .counts
                    .iter()
                    .map(|count| {
                        // 1 is added so that a category seen once keeps some weight.
                        if log_frequency {
                            (1.0 + count).ln()
                        } else {
                            *count
                        }
                    })
                    .collect(),
            );
        }
        Self {
            rows_with,
            weights,
            rows: data.nrows(),
        }
    }

    /// One training row and its condition, if the table has any discrete columns.
    fn draw(&self, rng: &mut SynthRng) -> (usize, Option<(usize, usize)>) {
        if self.rows_with.is_empty() {
            return (rng.below(self.rows), None);
        }
        let column = rng.below(self.rows_with.len());
        let category = rng.weighted_index(&self.weights[column]);
        let list = &self.rows_with[column][category];
        (
            list[rng.below(list.len())] as usize,
            Some((column, category)),
        )
    }
}

/// The generator: fully connected blocks with batch norm, each joined to its input.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Generator {
    blocks: Vec<(Linear, BatchNorm<f32>)>,
    output: Linear,
}

impl Generator {
    fn new(
        params: &mut Params<f32>,
        input: usize,
        sizes: &[usize],
        output: usize,
        rng: &mut SynthRng,
    ) -> Self {
        let mut blocks = Vec::with_capacity(sizes.len());
        let mut from = input;
        for size in sizes {
            let layer = Linear::new(params, from, *size, rng);
            let norm = BatchNorm::new(params, *size);
            blocks.push((layer, norm));
            from += size;
        }
        Self {
            blocks,
            output: Linear::new(params, from, output, rng),
        }
    }

    fn forward_train(&mut self, tape: &mut Tape<f32>, bound: &Bound, x: Var) -> Var {
        let mut h = x;
        for (layer, norm) in &mut self.blocks {
            let out = layer.forward(tape, bound, h);
            let normalized = norm.forward_train(tape, bound, out);
            let active = tape.relu(normalized);
            h = tape.concat_columns(&[h, active]);
        }
        self.output.forward(tape, bound, h)
    }

    fn forward_eval(&self, tape: &mut Tape<f32>, bound: &Bound, x: Var) -> Var {
        let mut h = x;
        for (layer, norm) in &self.blocks {
            let out = layer.forward(tape, bound, h);
            let normalized = norm.forward_eval(tape, bound, out);
            let active = tape.relu(normalized);
            h = tape.concat_columns(&[h, active]);
        }
        self.output.forward(tape, bound, h)
    }
}

/// Turns raw generator output into rows: tanh for positions, Gumbel-softmax for modes and
/// categories, so the critic sees values shaped like real rows.
fn activate(tape: &mut Tape<f32>, layout: &RowLayout, raw: Var, rng: &mut SynthRng) -> Var {
    let rows = tape.value(raw).nrows();
    let mut gumbel = |tape: &mut Tape<f32>, start: usize, len: usize| -> Var {
        let logits = tape.narrow(raw, start, len);
        let noise = tape.constant(Array2::from_shape_fn((rows, len), |_| rng.gumbel() as f32));
        let noisy = tape.add(logits, noise);
        let scaled = tape.scale(noisy, 1.0 / TEMPERATURE);
        let logs = tape.log_softmax(scaled);
        tape.exp(logs)
    };
    let mut parts = Vec::with_capacity(layout.spans().len() * 2);
    for span in layout.spans() {
        match span {
            Span::Continuous {
                start, normalizer, ..
            } => {
                let position = tape.narrow(raw, *start, 1);
                parts.push(tape.tanh(position));
                parts.push(gumbel(tape, start + 1, normalizer.components()));
            }
            Span::Discrete {
                start, categories, ..
            } => parts.push(gumbel(tape, *start, *categories)),
        }
    }
    tape.concat_columns(&parts)
}

/// The generator's extra loss: cross-entropy between each row's condition and what it
/// produced for that column, so it can't ignore the condition. Summed over a batch.
fn condition_loss(
    tape: &mut Tape<f32>,
    space: &ConditionSpace,
    raw: Var,
    condition: Var,
) -> Option<Var> {
    let mut total = None;
    for column in &space.columns {
        let count = column.counts.len();
        let logits = tape.narrow(raw, column.start, count);
        let logs = tape.log_softmax(logits);
        let wanted = tape.narrow(condition, column.offset, count);
        let matched = tape.mul(logs, wanted);
        let sum = tape.sum(matched);
        total = Some(match total {
            Some(existing) => tape.add(existing, sum),
            None => sum,
        });
    }
    total.map(|sum| tape.scale(sum, -1.0))
}

/// A fitted CTGAN.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CtganModel {
    layout: RowLayout,
    space: ConditionSpace,
    generator: Generator,
    params: Params<f32>,
    embedding: usize,
    /// The average losses at each epoch.
    generator_losses: Vec<f64>,
    discriminator_losses: Vec<f64>,
    /// For each column, what's added to each category's log probability before choosing
    /// the most likely, so that generated shares match the data's.
    offsets: Vec<Vec<f32>>,
}

impl CtganModel {
    pub fn fit(encoded: &Encoded, config: &CtganConfig, seed: u64, job: &Job) -> Result<Self> {
        check_config(config)?;
        job.check()?;
        job.stage("Learning each column's modes");
        let layout = RowLayout::fit(encoded)?;
        let data = layout.encode(encoded, seed)?;
        if data.nrows() == 0 {
            return Err(SynthError::Data(
                "the table has no rows to learn from".to_string(),
            ));
        }
        let space = ConditionSpace::new(&layout, &data);
        let sampler = TrainingSampler::new(&space, &data, config.log_frequency);

        let mut init = SynthRng::keyed(seed, "ctgan-init");
        let mut params = Params::<f32>::new();
        let mut generator = Generator::new(
            &mut params,
            config.embedding_dim + space.width,
            &config.generator_layers,
            layout.width(),
            &mut init,
        );
        let mut critic_params = Params::<f32>::new();
        let row_width = layout.width() + space.width;
        let critic = Critic::new(
            &mut critic_params,
            row_width * config.pac,
            &config.discriminator_layers,
            LEAK,
            &mut init,
        );
        let mut generator_optimizer = Adam::new(
            &params,
            AdamOptions {
                learning_rate: config.generator_learning_rate,
                beta1: BETA1,
                beta2: BETA2,
                weight_decay: config.generator_decay,
                ..AdamOptions::default()
            },
        );
        let mut critic_optimizer = Adam::new(
            &critic_params,
            AdamOptions {
                learning_rate: config.discriminator_learning_rate,
                beta1: BETA1,
                beta2: BETA2,
                weight_decay: config.discriminator_decay,
                ..AdamOptions::default()
            },
        );

        let batch = config.batch_size;
        let packs = batch / config.pac;
        let steps = (data.nrows() / batch).max(1);
        let scale_packs = 1.0 / packs as f32;
        let scale_rows = 1.0 / batch as f32;
        job.stage("Training the networks");
        let mut generator_losses = Vec::with_capacity(config.epochs);
        let mut discriminator_losses = Vec::with_capacity(config.epochs);
        for epoch in 0..config.epochs {
            let (mut generator_total, mut discriminator_total) = (0.0, 0.0);
            let mut last_mixed = None;
            for step in 0..steps {
                job.check()?;
                let mut rng =
                    SynthRng::keyed_path(seed, "ctgan-step", &[epoch as u64, step as u64]);
                for _ in 0..config.discriminator_steps {
                    let mut chosen = Vec::with_capacity(batch);
                    let mut condition = Array2::<f32>::zeros((batch, space.width));
                    for row in 0..batch {
                        let (real_row, pick) = sampler.draw(&mut rng);
                        chosen.push(real_row);
                        if let Some((column, category)) = pick {
                            space.set(
                                condition
                                    .slice_mut(s![row, ..])
                                    .as_slice_mut()
                                    .expect("rows are contiguous"),
                                column,
                                category,
                            );
                        }
                    }
                    let real = data.select(Axis(0), &chosen);
                    let mut tape = Tape::new();
                    let frozen = params.bind_frozen(&mut tape);
                    let bound = critic_params.bind(&mut tape);
                    let wanted = tape.constant(condition);
                    let noise = tape
                        .constant(Array2::from_shape_fn((batch, config.embedding_dim), |_| {
                            rng.normal() as f32
                        }));
                    let input = tape.concat_columns(&[noise, wanted]);
                    let raw = generator.forward_train(&mut tape, &frozen, input);
                    let fake = activate(&mut tape, &layout, raw, &mut rng);
                    let real = tape.constant(real);
                    let fake_row = tape.concat_columns(&[fake, wanted]);
                    let real_row = tape.concat_columns(&[real, wanted]);
                    let fake_pack = tape.reshape(fake_row, packs, row_width * config.pac);
                    let real_pack = tape.reshape(real_row, packs, row_width * config.pac);
                    let masks = critic.draw_masks(packs, DROPOUT, &critic_params, &mut rng);
                    let fake_score = critic.forward(&mut tape, &bound, fake_pack, &masks);
                    let masks = critic.draw_masks(packs, DROPOUT, &critic_params, &mut rng);
                    let real_score = critic.forward(&mut tape, &bound, real_pack, &masks);
                    // One interpolation per pack, the critic's single sample (D-034).
                    let mut mixed = tape.value(real_pack).clone();
                    for (mut row, other) in mixed
                        .rows_mut()
                        .into_iter()
                        .zip(tape.value(fake_pack).rows())
                    {
                        let share = rng.uniform() as f32;
                        row.zip_mut_with(&other, |value, fake| {
                            *value = share * *value + (1.0 - share) * *fake;
                        });
                    }
                    let masks = critic.draw_masks(packs, DROPOUT, &critic_params, &mut rng);
                    let penalty = critic.gradient_penalty(&mut tape, &bound, &mixed, &masks);
                    last_mixed = Some((mixed, masks));
                    let fake_mean = tape.sum(fake_score);
                    let real_mean = tape.sum(real_score);
                    let gap = tape.sub(fake_mean, real_mean);
                    let distance = tape.scale(gap, scale_packs);
                    let weighted = tape.scale(penalty, PENALTY_WEIGHT);
                    let loss = tape.add(distance, weighted);
                    let value = f64::from(tape.scalar(loss));
                    if !value.is_finite() {
                        return Err(stopped(epoch));
                    }
                    discriminator_total += value / config.discriminator_steps as f64;
                    let grads = tape.backward(loss);
                    critic_optimizer.step(&mut critic_params, &bound, &grads);
                }

                let mut condition = Array2::<f32>::zeros((batch, space.width));
                for row in 0..batch {
                    if let (_, Some((column, category))) = sampler.draw(&mut rng) {
                        space.set(
                            condition
                                .slice_mut(s![row, ..])
                                .as_slice_mut()
                                .expect("rows are contiguous"),
                            column,
                            category,
                        );
                    }
                }
                let mut tape = Tape::new();
                let bound = params.bind(&mut tape);
                let frozen = critic_params.bind_frozen(&mut tape);
                let wanted = tape.constant(condition);
                let noise = tape
                    .constant(Array2::from_shape_fn((batch, config.embedding_dim), |_| {
                        rng.normal() as f32
                    }));
                let input = tape.concat_columns(&[noise, wanted]);
                let raw = generator.forward_train(&mut tape, &bound, input);
                let fake = activate(&mut tape, &layout, raw, &mut rng);
                let fake_row = tape.concat_columns(&[fake, wanted]);
                let fake_pack = tape.reshape(fake_row, packs, row_width * config.pac);
                let masks = critic.draw_masks(packs, DROPOUT, &critic_params, &mut rng);
                let score = critic.forward(&mut tape, &frozen, fake_pack, &masks);
                let total = tape.sum(score);
                let scaled = tape.scale(total, -scale_packs);
                let loss = match condition_loss(&mut tape, &space, raw, wanted) {
                    Some(cross) => {
                        let per_row = tape.scale(cross, scale_rows);
                        tape.add(scaled, per_row)
                    }
                    None => scaled,
                };
                let value = f64::from(tape.scalar(loss));
                if !value.is_finite() {
                    return Err(stopped(epoch));
                }
                generator_total += value;
                let grads = tape.backward(loss);
                generator_optimizer.step(&mut params, &bound, &grads);
            }
            let generator_loss = generator_total / steps as f64;
            let discriminator_loss = discriminator_total / steps as f64;
            generator_losses.push(generator_loss);
            discriminator_losses.push(discriminator_loss);
            job.metric("generator loss", epoch as u64, generator_loss);
            job.metric("discriminator loss", epoch as u64, discriminator_loss);
            // How well the critic keeps to the penalty's target of 1, on interpolated rows.
            if let Some((mixed, masks)) = &last_mixed {
                let norms = critic.gradient_norms(&critic_params, mixed, masks);
                let mean = norms.iter().sum::<f64>() / norms.len().max(1) as f64;
                job.metric("gradient norm", epoch as u64, mean);
            }
            job.progress_of(epoch + 1, config.epochs);
        }
        let mut model = Self {
            layout,
            space,
            generator,
            params,
            embedding: config.embedding_dim,
            generator_losses,
            discriminator_losses,
            offsets: Vec::new(),
        };
        job.check()?;
        job.stage("Calibrating category shares");
        model.offsets = model.calibrate(&data, seed);
        Ok(model)
    }

    /// Finds the offsets for choosing categories, from rows generated the usual way (D-039).
    fn calibrate(&self, data: &Array2<f32>, seed: u64) -> Vec<Vec<f32>> {
        let mut rng = SynthRng::keyed(seed, "ctgan-calibrate");
        let mut tape = Tape::new();
        let bound = self.params.bind_frozen(&mut tape);
        let raw = self.generate_raw(&mut tape, &bound, CALIBRATION_ROWS, None, &mut rng);
        calibrate_offsets(&self.layout, data, &mut tape, raw)
    }

    /// Raw generator output for `rows` rows, each with a condition drawn the way generating
    /// does, or with `direct` if given.
    fn generate_raw(
        &self,
        tape: &mut Tape<f32>,
        bound: &Bound,
        rows: usize,
        direct: Option<(usize, usize)>,
        rng: &mut SynthRng,
    ) -> Var {
        let mut condition = Array2::<f32>::zeros((rows, self.space.width));
        for row in 0..rows {
            if let Some((column, category)) = direct.or_else(|| self.space.draw_by_frequency(rng)) {
                self.space.set(
                    condition
                        .slice_mut(s![row, ..])
                        .as_slice_mut()
                        .expect("rows are contiguous"),
                    column,
                    category,
                );
            }
        }
        let wanted = tape.constant(condition);
        let noise = tape.constant(Array2::from_shape_fn((rows, self.embedding), |_| {
            rng.normal() as f32
        }));
        let input = tape.concat_columns(&[noise, wanted]);
        self.generator.forward_eval(tape, bound, input)
    }

    pub fn generator_losses(&self) -> &[f64] {
        &self.generator_losses
    }

    pub fn discriminator_losses(&self) -> &[f64] {
        &self.discriminator_losses
    }

    /// A category to condition on directly, when one is requested. It makes rare values
    /// far cheaper to reach. Anything else is met by keeping the rows that match.
    fn direct_condition(
        &self,
        conditions: &[(String, EncodedCondition)],
    ) -> Option<(usize, usize)> {
        conditions.iter().find_map(|(name, condition)| {
            let EncodedCondition::Category(category) = condition else {
                return None;
            };
            let column = self.space.columns.iter().position(|c| c.name == *name)?;
            Some((column, *category))
        })
    }

    /// Generates rows.
    pub fn sample(
        &self,
        rows: usize,
        conditions: &[(String, EncodedCondition)],
        seed: u64,
        job: &Job,
    ) -> Result<Encoded> {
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
        let direct = self.direct_condition(conditions);
        for (chunk, start) in (0..rows).step_by(SAMPLE_CHUNK).enumerate() {
            job.check()?;
            let count = SAMPLE_CHUNK.min(rows - start);
            let mut rng = SynthRng::keyed_path(seed, "ctgan-sample", &[chunk as u64]);
            let mut tape = Tape::new();
            let bound = self.params.bind_frozen(&mut tape);
            let raw = self.generate_raw(&mut tape, &bound, count, direct, &mut rng);
            for ((span, target), offsets) in spans.iter().zip(&mut values).zip(&self.offsets) {
                match (span, target) {
                    (
                        Span::Continuous {
                            start, normalizer, ..
                        },
                        SpanValues::Continuous(alpha, modes),
                    ) => {
                        let position = tape.narrow(raw, *start, 1);
                        let squashed = tape.tanh(position);
                        alpha.extend(tape.value(squashed).iter().map(|value| f64::from(*value)));
                        let logits = tape.narrow(raw, start + 1, normalizer.components());
                        let logs = tape.log_softmax(logits);
                        choose_each(tape.value(logs), offsets, modes);
                    }
                    (
                        Span::Discrete {
                            start, categories, ..
                        },
                        SpanValues::Discrete(chosen),
                    ) => {
                        let logits = tape.narrow(raw, *start, *categories);
                        let logs = tape.log_softmax(logits);
                        choose_each(tape.value(logs), offsets, chosen);
                    }
                    _ => unreachable!("values are built from these same spans"),
                }
            }
            job.progress_of(start + count, rows);
        }
        Ok(self.layout.decode(values, rows))
    }
}

/// Each row's most likely category, after its calibrated offset (decision D-039).
fn choose_each(logs: &Array2<f32>, offsets: &[f32], out: &mut Vec<usize>) {
    out.extend(
        logs.rows()
            .into_iter()
            .map(|row| most_likely(row.iter().copied(), offsets)),
    );
}

fn stopped(epoch: usize) -> SynthError {
    SynthError::Numeric(format!(
        "training stopped at epoch {} because a loss stopped being a number. Try a lower learning rate.",
        epoch + 1
    ))
}

fn check_config(config: &CtganConfig) -> Result<()> {
    let bad = |message: &str| Err(SynthError::Config(message.to_string()));
    if config.epochs == 0 {
        return bad("epochs must be at least 1");
    }
    if config.pac == 0 {
        return bad("the pack size must be at least 1");
    }
    if config.batch_size == 0
        || !config.batch_size.is_multiple_of(2)
        || !config.batch_size.is_multiple_of(config.pac)
    {
        return Err(SynthError::Config(format!(
            "the batch size must be even and divisible by the pack size ({})",
            config.pac
        )));
    }
    if config.embedding_dim == 0 {
        return bad("the noise size must be at least 1");
    }
    if config.discriminator_steps == 0 {
        return bad("discriminator steps must be at least 1");
    }
    if config
        .generator_layers
        .iter()
        .chain(&config.discriminator_layers)
        .any(|size| *size == 0)
    {
        return bad("every layer needs at least 1 unit");
    }
    for rate in [
        config.generator_learning_rate,
        config.discriminator_learning_rate,
    ] {
        if !(rate.is_finite() && rate > 0.0) {
            return bad("learning rates must be above 0");
        }
    }
    for decay in [config.generator_decay, config.discriminator_decay] {
        if !(decay.is_finite() && decay >= 0.0) {
            return bad("weight decay can't be negative");
        }
    }
    Ok(())
}
