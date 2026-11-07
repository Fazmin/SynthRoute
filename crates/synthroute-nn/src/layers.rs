//! Trainable parameters and layers.

use ndarray::Array2;
use serde::{Deserialize, Serialize};
use synthroute_core::SynthRng;

use crate::tape::{Real, Tape, Var};

/// A trainable matrix within a [`Params`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParamId(usize);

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

#[cfg(test)]
mod tests {
    use super::*;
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
