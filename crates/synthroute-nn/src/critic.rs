//! A critic for WGAN-GP, with a gradient penalty that needs only first-order gradients.
//!
//! The penalty is about the critic's gradient with respect to its input, and training
//! needs that penalty's gradient with respect to the weights. Tapes that record only
//! first derivatives can't differentiate twice. But this critic is piecewise linear: its
//! slopes and dropout masks are constant at any given point, so its input gradient can be
//! written directly as `g = W1 D1 W2 D2 W3`, where each `D` holds those constants. That
//! expression is ordinary for a first-order tape (decision D-030).

use ndarray::Array2;
use serde::{Deserialize, Serialize};
use synthroute_core::SynthRng;

use crate::layers::{Bound, Linear, Params};
use crate::tape::{Real, Tape, Var, matmul};

/// Keeps the norm's gradient finite where the input gradient is exactly zero.
const NORM_EPSILON: f64 = 1e-12;

/// Fully connected layers with leaky rectifiers and dropout, ending in one output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Critic {
    hidden: Vec<Linear>,
    output: Linear,
    leak: f64,
}

impl Critic {
    pub fn new<F: Real>(
        params: &mut Params<F>,
        input: usize,
        sizes: &[usize],
        leak: f64,
        rng: &mut SynthRng,
    ) -> Self {
        let mut hidden = Vec::with_capacity(sizes.len());
        let mut from = input;
        for size in sizes {
            hidden.push(Linear::new(params, from, *size, rng));
            from = *size;
        }
        Self {
            hidden,
            output: Linear::new(params, from, 1, rng),
            leak,
        }
    }

    /// Draws a mask for each hidden layer: each unit is dropped with probability `rate`,
    /// and the rest are scaled up so a unit's expected value doesn't change.
    pub fn draw_masks<F: Real>(
        &self,
        rows: usize,
        rate: f64,
        params: &Params<F>,
        rng: &mut SynthRng,
    ) -> Vec<Array2<F>> {
        let kept = F::of(1.0 / (1.0 - rate).max(1e-9));
        self.hidden
            .iter()
            .map(|layer| {
                let units = params.get(layer.weight).ncols();
                Array2::from_shape_fn((rows, units), |_| {
                    if rate > 0.0 && rng.bernoulli(rate) {
                        F::zero()
                    } else {
                        kept
                    }
                })
            })
            .collect()
    }

    /// The critic's score for each row.
    pub fn forward<F: Real>(
        &self,
        tape: &mut Tape<F>,
        bound: &Bound,
        x: Var,
        masks: &[Array2<F>],
    ) -> Var {
        let leak = F::of(self.leak);
        let mut h = x;
        for (layer, mask) in self.hidden.iter().zip(masks) {
            let out = layer.forward(tape, bound, h);
            let active = tape.leaky_relu(out, leak);
            let mask = tape.constant(mask.clone());
            h = tape.mul(active, mask);
        }
        self.output.forward(tape, bound, h)
    }

    /// Each row's slopes through each hidden layer at `x`, including its dropout mask.
    fn slopes<F: Real>(
        &self,
        tape: &Tape<F>,
        bound: &Bound,
        x: &Array2<F>,
        masks: &[Array2<F>],
    ) -> Vec<Array2<F>> {
        let leak = F::of(self.leak);
        let mut h = x.clone();
        let mut slopes = Vec::with_capacity(self.hidden.len());
        for (layer, mask) in self.hidden.iter().zip(masks) {
            let weight = tape.value(bound.get(layer.weight));
            let bias = tape.value(bound.get(layer.bias));
            let raw = matmul(h.view(), weight.view()) + bias;
            let mut slope = Array2::<F>::zeros(raw.raw_dim());
            let mut next = Array2::<F>::zeros(raw.raw_dim());
            ndarray::Zip::from(&mut slope)
                .and(&mut next)
                .and(&raw)
                .and(mask)
                .for_each(|slope, next, raw, mask| {
                    // The same rule as the tape's leaky rectifier, kink included.
                    let local = if *raw > F::zero() { F::one() } else { leak };
                    *slope = local * *mask;
                    *next = *raw * *slope;
                });
            slopes.push(slope);
            h = next;
        }
        slopes
    }

    /// The gradient of each row's score with respect to that row's input, as an
    /// expression in the weights. One row of the result per row of `x`.
    pub fn input_gradient<F: Real>(
        &self,
        tape: &mut Tape<F>,
        bound: &Bound,
        x: &Array2<F>,
        masks: &[Array2<F>],
    ) -> Var {
        let slopes = self.slopes(tape, bound, x, masks);
        let mut g = tape.transpose(bound.get(self.output.weight));
        for (layer, slope) in self.hidden.iter().zip(slopes).rev() {
            let slope = tape.constant(slope);
            let through = tape.mul(g, slope);
            let flipped = tape.transpose(bound.get(layer.weight));
            g = tape.matmul(through, flipped);
        }
        g
    }

    /// The penalty of Gulrajani et al. (2017): the mean of `(‖g‖ − 1)²` over rows.
    pub fn gradient_penalty<F: Real>(
        &self,
        tape: &mut Tape<F>,
        bound: &Bound,
        x: &Array2<F>,
        masks: &[Array2<F>],
    ) -> Var {
        let rows = x.nrows().max(1) as f64;
        let g = self.input_gradient(tape, bound, x, masks);
        let squared = tape.square(g);
        let total = tape.sum_columns(squared);
        let epsilon = tape.constant(Array2::from_elem((1, 1), F::of(NORM_EPSILON)));
        let padded = tape.add(total, epsilon);
        let norm = tape.sqrt(padded);
        let one = tape.constant(Array2::from_elem((1, 1), F::one()));
        let gap = tape.sub(norm, one);
        let squared_gap = tape.square(gap);
        let sum = tape.sum(squared_gap);
        tape.scale(sum, F::of(1.0 / rows))
    }

    /// The largest input-gradient norm over rows, and the mean, as plain numbers. For
    /// tests and diagnostics.
    pub fn gradient_norms<F: Real>(
        &self,
        params: &Params<F>,
        x: &Array2<F>,
        masks: &[Array2<F>],
    ) -> Vec<f64> {
        let mut tape = Tape::new();
        let bound = params.bind_frozen(&mut tape);
        let g = self.input_gradient(&mut tape, &bound, x, masks);
        tape.value(g)
            .rows()
            .into_iter()
            .map(|row| {
                row.iter()
                    .map(|value| {
                        let value = Real::to_f64(*value);
                        value * value
                    })
                    .sum::<f64>()
                    .sqrt()
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::check::gradient_error_with;
    use crate::optim::{Adam, AdamOptions};
    use ndarray::{Axis, array};

    fn critic_and_params(input: usize, seed: u64) -> (Critic, Params<f64>) {
        let mut rng = SynthRng::new(seed);
        let mut params = Params::new();
        let critic = Critic::new(&mut params, input, &[6, 5], 0.2, &mut rng);
        (critic, params)
    }

    fn matrix(rows: usize, columns: usize, seed: u64) -> Array2<f64> {
        let mut rng = SynthRng::new(seed);
        Array2::from_shape_fn((rows, columns), |_| rng.normal())
    }

    /// All the weights, as leaves for a gradient check.
    fn leaves(params: &Params<f64>) -> Vec<Array2<f64>> {
        (0..params.len())
            .map(|index| params.get(crate::layers::tests_id(index)).clone())
            .collect()
    }

    #[test]
    fn the_closed_form_equals_the_tape_s_own_input_gradient() {
        // Both ways to the same derivative: the tape walking back through the critic, and
        // the direct expression. Dropout masks are included.
        for rate in [0.0, 0.5] {
            let (critic, params) = critic_and_params(4, 1);
            let x = matrix(7, 4, 2);
            let mut rng = SynthRng::new(3);
            let masks = critic.draw_masks(7, rate, &params, &mut rng);

            let mut tape = Tape::new();
            let bound = params.bind_frozen(&mut tape);
            let input = tape.variable(x.clone());
            let scores = critic.forward(&mut tape, &bound, input, &masks);
            let total = tape.sum(scores);
            let grads = tape.backward(total);
            let by_tape = grads.get(input).unwrap().clone();

            let mut direct = Tape::new();
            let direct_bound = params.bind_frozen(&mut direct);
            let g = critic.input_gradient(&mut direct, &direct_bound, &x, &masks);
            for (a, b) in by_tape.iter().zip(direct.value(g).iter()) {
                assert!((a - b).abs() < 1e-12, "rate {rate}: {a} against {b}");
            }
        }
    }

    #[test]
    fn milestone_gate_the_penalty_gradient_matches_finite_differences() {
        // With a mask frozen, and at points away from any rectifier's kink, the penalty is
        // smooth in the weights, so finite differences are an exact check of the formula.
        for (seed, rate) in [(10, 0.0), (11, 0.0), (12, 0.5), (13, 0.5)] {
            let (critic, params) = critic_and_params(4, seed);
            let x = matrix(5, 4, seed + 100);
            let mut rng = SynthRng::new(seed + 200);
            let masks = critic.draw_masks(5, rate, &params, &mut rng);
            let error = gradient_error_with(&leaves(&params), |tape, v| {
                let bound = Bound::from_vars(v.to_vec());
                critic.gradient_penalty(tape, &bound, &x, &masks)
            });
            assert!(error < 1e-5, "seed {seed}, rate {rate}: {error:e}");
        }
    }

    #[test]
    fn the_penalty_matches_a_hand_worked_case() {
        // One hidden unit with a positive input, so its slope is 1:
        // g = W1 · 1 · W2 = [3, 4] · 2 = [6, 8], so ‖g‖ = 10, and the penalty is 81.
        let mut params = Params::<f64>::new();
        let w1 = params.add(array![[3.0], [4.0]]);
        let b1 = params.add(array![[0.0]]);
        let w2 = params.add(array![[2.0]]);
        let b2 = params.add(array![[0.0]]);
        let critic = Critic {
            hidden: vec![Linear {
                weight: w1,
                bias: b1,
            }],
            output: Linear {
                weight: w2,
                bias: b2,
            },
            leak: 0.2,
        };
        let x = array![[1.0, 1.0]];
        let masks = vec![array![[1.0]]];
        let mut tape = Tape::new();
        let bound = params.bind(&mut tape);
        let penalty = critic.gradient_penalty(&mut tape, &bound, &x, &masks);
        assert!((tape.scalar(penalty) - 81.0).abs() < 1e-9);
        // With a negative input, the slope is the leak: ‖g‖ = 2, so the penalty is 1.
        let x = array![[-1.0, -1.0]];
        let mut tape = Tape::new();
        let bound = params.bind(&mut tape);
        let penalty = critic.gradient_penalty(&mut tape, &bound, &x, &masks);
        assert!((tape.scalar(penalty) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn milestone_gate_training_on_the_penalty_brings_gradient_norms_near_one() {
        let input = 6;
        let mut rng = SynthRng::new(20);
        let mut params = Params::<f64>::new();
        let critic = Critic::new(&mut params, input, &[32, 32], 0.2, &mut rng);
        let options = AdamOptions {
            learning_rate: 2e-3,
            ..AdamOptions::default()
        };
        let mut adam = Adam::new(&params, options);
        let no_dropout = |rows: usize, params: &Params<f64>, rng: &mut SynthRng| {
            critic.draw_masks(rows, 0.0, params, rng)
        };
        for step in 0..800 {
            let mut noise = SynthRng::keyed_path(21, "x", &[step]);
            let x = Array2::from_shape_fn((64, input), |_| noise.normal());
            let masks = no_dropout(64, &params, &mut noise);
            let mut tape = Tape::new();
            let bound = params.bind(&mut tape);
            let penalty = critic.gradient_penalty(&mut tape, &bound, &x, &masks);
            let grads = tape.backward(penalty);
            adam.step(&mut params, &bound, &grads);
        }
        let mut noise = SynthRng::new(22);
        let x = Array2::from_shape_fn((500, input), |_| noise.normal());
        let masks = no_dropout(500, &params, &mut noise);
        let norms = critic.gradient_norms(&params, &x, &masks);
        let mean = norms.iter().sum::<f64>() / norms.len() as f64;
        assert!((mean - 1.0).abs() < 0.05, "mean norm {mean}");
    }

    #[test]
    fn masks_drop_the_requested_share_and_keep_the_mean() {
        let (critic, params) = critic_and_params(4, 30);
        let mut rng = SynthRng::new(31);
        let masks: Vec<Array2<f64>> = critic.draw_masks(20_000, 0.25, &params, &mut rng);
        assert_eq!(masks.len(), 2);
        assert_eq!(masks[0].ncols(), 6);
        let n = masks[0].len() as f64;
        let dropped = masks[0].iter().filter(|m| **m == 0.0).count() as f64 / n;
        let mean = masks[0].iter().sum::<f64>() / n;
        assert!((dropped - 0.25).abs() < 0.01, "{dropped}");
        assert!((mean - 1.0).abs() < 0.01, "{mean}");
        // No dropout keeps every unit at full strength.
        let masks: Vec<Array2<f64>> = critic.draw_masks(10, 0.0, &params, &mut rng);
        assert!(masks[1].iter().all(|m| *m == 1.0));
    }

    #[test]
    fn forward_gives_one_score_per_row() {
        let (critic, params) = critic_and_params(4, 40);
        let mut rng = SynthRng::new(41);
        let x = matrix(9, 4, 42);
        let masks = critic.draw_masks(9, 0.0, &params, &mut rng);
        let mut tape = Tape::new();
        let bound = params.bind_frozen(&mut tape);
        let input = tape.constant(x);
        let scores = critic.forward(&mut tape, &bound, input, &masks);
        assert_eq!(tape.value(scores).dim(), (9, 1));
        assert_eq!(tape.value(scores).len_of(Axis(0)), 9);
    }
}
