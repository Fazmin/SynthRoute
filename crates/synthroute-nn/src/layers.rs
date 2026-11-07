//! Trainable parameters and layers.

use ndarray::Array2;
use serde::{Deserialize, Serialize};
use synthroute_core::SynthRng;

use crate::tape::{Real, Tape, Var};

/// A trainable matrix within a [`Params`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParamId(usize);

/// The id of a [`Params`] entry by position, for tests that walk all of them.
#[cfg(test)]
pub(crate) fn tests_id(index: usize) -> ParamId {
    ParamId(index)
}

/// One matrix as saved. Kept apart from ndarray's own format, so a file doesn't depend
/// on that library's version.
#[derive(Serialize, Deserialize)]
struct StoredMatrix<F> {
    rows: usize,
    columns: usize,
    values: Vec<F>,
}

/// A set of trainable matrices.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(
    try_from = "Vec<StoredMatrix<F>>",
    into = "Vec<StoredMatrix<F>>",
    bound = "F: Real"
)]
pub struct Params<F: Real> {
    values: Vec<Array2<F>>,
}

impl<F: Real> TryFrom<Vec<StoredMatrix<F>>> for Params<F> {
    type Error = String;

    fn try_from(stored: Vec<StoredMatrix<F>>) -> Result<Self, String> {
        let values = stored
            .into_iter()
            .map(|matrix| {
                Array2::from_shape_vec((matrix.rows, matrix.columns), matrix.values)
                    .map_err(|error| format!("a saved matrix has the wrong size: {error}"))
            })
            .collect::<Result<_, _>>()?;
        Ok(Self { values })
    }
}

impl<F: Real> From<Params<F>> for Vec<StoredMatrix<F>> {
    fn from(params: Params<F>) -> Self {
        params
            .values
            .into_iter()
            .map(|matrix| StoredMatrix {
                rows: matrix.nrows(),
                columns: matrix.ncols(),
                values: matrix.iter().copied().collect(),
            })
            .collect()
    }
}

impl<F: Real> Default for Params<F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F: Real> Params<F> {
    pub fn new() -> Self {
        Self { values: Vec::new() }
    }

    pub fn add(&mut self, value: Array2<F>) -> ParamId {
        self.values.push(value);
        ParamId(self.values.len() - 1)
    }

    pub fn get(&self, id: ParamId) -> &Array2<F> {
        &self.values[id.0]
    }

    pub fn get_mut(&mut self, id: ParamId) -> &mut Array2<F> {
        &mut self.values[id.0]
    }

    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    pub(crate) fn iter_mut(&mut self) -> impl Iterator<Item = &mut Array2<F>> {
        self.values.iter_mut()
    }

    pub(crate) fn shapes(&self) -> Vec<(usize, usize)> {
        self.values.iter().map(Array2::dim).collect()
    }

    /// Puts every matrix on a tape, to train it.
    pub fn bind(&self, tape: &mut Tape<F>) -> Bound {
        Bound {
            vars: self
                .values
                .iter()
                .map(|value| tape.variable(value.clone()))
                .collect(),
        }
    }

    /// Puts every matrix on a tape as a constant, to use it without training it.
    pub fn bind_frozen(&self, tape: &mut Tape<F>) -> Bound {
        Bound {
            vars: self
                .values
                .iter()
                .map(|value| tape.constant(value.clone()))
                .collect(),
        }
    }
}

/// A [`Params`] on a tape.
#[derive(Debug, Clone)]
pub struct Bound {
    vars: Vec<Var>,
}

impl Bound {
    pub fn get(&self, id: ParamId) -> Var {
        self.vars[id.0]
    }

    /// A set of values to stand in for parameters, as a gradient check needs.
    #[cfg(test)]
    pub(crate) fn from_vars(vars: Vec<Var>) -> Self {
        Self { vars }
    }

    pub(crate) fn vars(&self) -> &[Var] {
        &self.vars
    }
}

/// A fully connected layer: `x W + b`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Linear {
    pub weight: ParamId,
    pub bias: ParamId,
}

impl Linear {
    /// Starts from He et al.'s (2015) uniform initialization, which keeps the size of
    /// activations steady through rectified layers. The bias starts at zero.
    pub fn new<F: Real>(
        params: &mut Params<F>,
        input: usize,
        output: usize,
        rng: &mut SynthRng,
    ) -> Self {
        let bound = (6.0 / input.max(1) as f64).sqrt();
        let weight =
            Array2::from_shape_fn((input, output), |_| F::of(rng.uniform_range(-bound, bound)));
        Self {
            weight: params.add(weight),
            bias: params.add(Array2::zeros((1, output))),
        }
    }

    pub fn forward<F: Real>(&self, tape: &mut Tape<F>, bound: &Bound, x: Var) -> Var {
        let product = tape.matmul(x, bound.get(self.weight));
        tape.add(product, bound.get(self.bias))
    }
}

/// Batch normalization (Ioffe and Szegedy 2015): each column is centered and scaled by
/// its batch's statistics while training, then given a learned scale and shift. Running
/// averages of those statistics stand in when generating.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(bound = "F: Real")]
pub struct BatchNorm<F: Real> {
    scale: ParamId,
    shift: ParamId,
    running_mean: Vec<F>,
    running_variance: Vec<F>,
}

/// Keeps the square root's gradient finite for a column with no spread.
const NORM_EPSILON: f64 = 1e-5;
/// The share of each batch that goes into the running averages.
const NORM_MOMENTUM: f64 = 0.1;

impl<F: Real> BatchNorm<F> {
    pub fn new(params: &mut Params<F>, columns: usize) -> Self {
        Self {
            scale: params.add(Array2::ones((1, columns))),
            shift: params.add(Array2::zeros((1, columns))),
            running_mean: vec![F::zero(); columns],
            running_variance: vec![F::one(); columns],
        }
    }

    /// Normalizes by the batch's own statistics and updates the running averages.
    pub fn forward_train(&mut self, tape: &mut Tape<F>, bound: &Bound, x: Var) -> Var {
        let mean = tape.mean_rows(x);
        let centered = tape.sub(x, mean);
        let squared = tape.square(centered);
        let variance = tape.mean_rows(squared);
        let keep = F::of(1.0 - NORM_MOMENTUM);
        let take = F::of(NORM_MOMENTUM);
        for (running, value) in self.running_mean.iter_mut().zip(tape.value(mean).iter()) {
            *running = keep * *running + take * *value;
        }
        for (running, value) in self
            .running_variance
            .iter_mut()
            .zip(tape.value(variance).iter())
        {
            *running = keep * *running + take * *value;
        }
        let epsilon = tape.constant(Array2::from_elem((1, 1), F::of(NORM_EPSILON)));
        let padded = tape.add(variance, epsilon);
        let spread = tape.sqrt(padded);
        let normalized = tape.div(centered, spread);
        self.finish(tape, bound, normalized)
    }

    /// Normalizes by the running averages, so one row at a time gives the same answer.
    pub fn forward_eval(&self, tape: &mut Tape<F>, bound: &Bound, x: Var) -> Var {
        let columns = self.running_mean.len();
        let mean = tape.constant(
            Array2::from_shape_vec((1, columns), self.running_mean.clone())
                .expect("one value per column"),
        );
        let spread = tape.constant(
            Array2::from_shape_vec(
                (1, columns),
                self.running_variance
                    .iter()
                    .map(|variance| (*variance + F::of(NORM_EPSILON)).sqrt())
                    .collect(),
            )
            .expect("one value per column"),
        );
        let centered = tape.sub(x, mean);
        let normalized = tape.div(centered, spread);
        self.finish(tape, bound, normalized)
    }

    fn finish(&self, tape: &mut Tape<F>, bound: &Bound, normalized: Var) -> Var {
        let scaled = tape.mul(normalized, bound.get(self.scale));
        tape.add(scaled, bound.get(self.shift))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::check::gradient_error_with;
    use ndarray::array;

    #[test]
    fn a_linear_layer_computes_its_formula() {
        let mut params = Params::<f64>::new();
        let weight = params.add(array![[1.0, 2.0], [3.0, 4.0]]);
        let bias = params.add(array![[10.0, 20.0]]);
        let layer = Linear { weight, bias };
        let mut tape = Tape::new();
        let bound = params.bind(&mut tape);
        let x = tape.constant(array![[1.0, 1.0], [2.0, 0.0]]);
        let out = layer.forward(&mut tape, &bound, x);
        assert_eq!(tape.value(out), array![[14.0, 26.0], [12.0, 24.0]]);
    }

    #[test]
    fn initialization_has_the_intended_spread_and_is_seeded() {
        let build = |seed| {
            let mut params = Params::<f64>::new();
            let mut rng = SynthRng::new(seed);
            let layer = Linear::new(&mut params, 100, 1000, &mut rng);
            params.get(layer.weight).clone()
        };
        let weights = build(1);
        // Uniform on ±√(6/100) has a variance of 2/100.
        let n = weights.len() as f64;
        let variance = weights.iter().map(|w| w * w).sum::<f64>() / n;
        assert!((variance - 0.02).abs() < 0.001, "{variance}");
        assert_eq!(weights, build(1));
        assert_ne!(weights, build(2));
    }

    #[test]
    fn frozen_parameters_get_no_gradient_but_pass_one_through() {
        let mut params = Params::<f64>::new();
        let mut rng = SynthRng::new(3);
        let layer = Linear::new(&mut params, 2, 2, &mut rng);
        let mut tape = Tape::new();
        let bound = params.bind_frozen(&mut tape);
        let x = tape.variable(array![[1.0, 2.0]]);
        let out = layer.forward(&mut tape, &bound, x);
        let total = tape.sum(out);
        let grads = tape.backward(total);
        assert!(grads.get(bound.get(layer.weight)).is_none());
        assert!(grads.get(x).is_some());
    }

    fn norm_input(seed: u64) -> Array2<f64> {
        let mut rng = SynthRng::new(seed);
        Array2::from_shape_fn((200, 3), |(_, column)| {
            5.0 * column as f64 + (column + 1) as f64 * rng.normal()
        })
    }

    #[test]
    fn batch_norm_centers_and_scales_each_column_while_training() {
        let mut params = Params::<f64>::new();
        let mut norm = BatchNorm::new(&mut params, 3);
        let mut tape = Tape::new();
        let bound = params.bind(&mut tape);
        let x = tape.constant(norm_input(1));
        let out = norm.forward_train(&mut tape, &bound, x);
        for column in tape.value(out).columns() {
            let mean = column.iter().sum::<f64>() / 200.0;
            let variance = column.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / 200.0;
            assert!(mean.abs() < 1e-9, "{mean}");
            assert!((variance - 1.0).abs() < 1e-3, "{variance}");
        }
    }

    #[test]
    fn batch_norm_scale_and_shift_are_applied_and_learned() {
        let mut params = Params::<f64>::new();
        let mut norm = BatchNorm::new(&mut params, 3);
        *params.get_mut(norm.scale) = array![[2.0, 2.0, 2.0]];
        *params.get_mut(norm.shift) = array![[7.0, 7.0, 7.0]];
        let mut tape = Tape::new();
        let bound = params.bind(&mut tape);
        let x = tape.constant(norm_input(2));
        let out = norm.forward_train(&mut tape, &bound, x);
        let total = tape.sum(out);
        let mean = tape.scalar(total) / 600.0;
        assert!((mean - 7.0).abs() < 1e-9, "{mean}");
        let grads = tape.backward(total);
        assert!(grads.get(bound.get(norm.scale)).is_some());
        assert!(grads.get(bound.get(norm.shift)).is_some());
    }

    #[test]
    fn running_statistics_converge_and_one_row_works() {
        let mut params = Params::<f64>::new();
        let mut norm = BatchNorm::new(&mut params, 3);
        for seed in 0..100 {
            let mut tape = Tape::new();
            let bound = params.bind_frozen(&mut tape);
            let x = tape.constant(norm_input(seed));
            norm.forward_train(&mut tape, &bound, x);
        }
        for (column, mean) in norm.running_mean.iter().enumerate() {
            assert!((mean - 5.0 * column as f64).abs() < 0.2, "{mean}");
        }
        for (column, variance) in norm.running_variance.iter().enumerate() {
            let wanted = ((column + 1) * (column + 1)) as f64;
            assert!((variance - wanted).abs() < 0.2 * wanted, "{variance}");
        }
        // A batch of one has no statistics of its own, and evaluation doesn't need them.
        let mut tape = Tape::new();
        let bound = params.bind_frozen(&mut tape);
        let x = tape.constant(array![[0.0, 6.0, 12.0]]);
        let out = norm.forward_eval(&mut tape, &bound, x);
        assert!(
            tape.value(out)
                .iter()
                .all(|v| v.is_finite() && v.abs() < 3.0)
        );
    }

    #[test]
    fn batch_norm_gradients_match_finite_differences() {
        let columns = 3;
        let x = norm_input(3).slice(ndarray::s![..20, ..]).to_owned();
        let scale = array![[1.5, 0.5, 2.0]];
        let shift = array![[0.5, -0.5, 1.0]];
        let error = gradient_error_with(&[x, scale, shift], |tape, v| {
            let mut params = Params::<f64>::new();
            let mut norm = BatchNorm::new(&mut params, columns);
            let bound = Bound {
                vars: vec![v[1], v[2]],
            };
            let out = norm.forward_train(tape, &bound, v[0]);
            let squared = tape.square(out);
            tape.sum(squared)
        });
        assert!(error < 1e-6, "{error:e}");
    }

    #[test]
    fn parameters_survive_a_save_and_load() {
        let mut params = Params::<f32>::new();
        params.add(array![[1.5, 2.5], [3.5, 4.5]]);
        params.add(array![[0.25]]);
        let text = serde_json::to_string(&params).unwrap();
        let back: Params<f32> = serde_json::from_str(&text).unwrap();
        assert_eq!(params, back);
    }

    #[test]
    fn a_damaged_save_is_an_error_not_a_panic() {
        let text = r#"[{"rows":2,"columns":2,"values":[1.0,2.0,3.0]}]"#;
        assert!(serde_json::from_str::<Params<f32>>(text).is_err());
    }
}
