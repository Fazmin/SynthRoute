//! Reverse-mode automatic differentiation over matrices.
//!
//! Each operation records its result and its inputs. [`Tape::backward`] walks the
//! record from the end, so every node's gradient is complete before it's passed on.

use std::fmt::Debug;

use ndarray::linalg::general_mat_mul;
use ndarray::{Array2, ArrayView2, Axis, Ix2, NdFloat, s};
use rayon::prelude::*;
use serde::Serialize;
use serde::de::DeserializeOwned;
use synthroute_stats::special::{digamma, ln_gamma};

/// A floating-point type the engine can run on. Models train in f32. Gradient checks
/// use f64, where finite differences are accurate enough to catch a wrong formula.
pub trait Real: NdFloat + Serialize + DeserializeOwned + Debug + Send + Sync + 'static {
    fn of(value: f64) -> Self;
    fn to_f64(self) -> f64;
}

impl Real for f32 {
    fn of(value: f64) -> Self {
        value as f32
    }
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
}

impl Real for f64 {
    fn of(value: f64) -> Self {
        value
    }
    fn to_f64(self) -> f64 {
        self
    }
}

/// Rows or columns per chunk of a parallel matrix product. Fixed, so the arithmetic for
/// each output element is the same however many threads run.
const CHUNK_SIZE: usize = 64;
/// Below this many multiplications, threads cost more than they save. The choice
/// depends only on the shape, so it can't make results vary.
const PARALLEL_WORK: usize = 1 << 20;

/// `a × b`. Results don't depend on the thread count.
pub fn matmul<F: Real>(a: ArrayView2<F>, b: ArrayView2<F>) -> Array2<F> {
    let mut out = Array2::<F>::zeros((a.nrows(), b.ncols()));
    if a.nrows() * a.ncols() * b.ncols() < PARALLEL_WORK {
        general_mat_mul(F::one(), &a, &b, F::zero(), &mut out);
        return out;
    }
    // Splits along whichever side is longer. A critic's batch has few rows and very wide
    // ones, and splitting by rows would leave that work on one thread.
    if a.nrows() >= b.ncols() {
        let pieces: Vec<_> = out
            .axis_chunks_iter_mut(Axis(0), CHUNK_SIZE)
            .zip(a.axis_chunks_iter(Axis(0), CHUNK_SIZE))
            .collect();
        pieces.into_par_iter().for_each(|(mut part, rows)| {
            general_mat_mul(F::one(), &rows, &b, F::zero(), &mut part);
        });
    } else {
        let pieces: Vec<_> = out
            .axis_chunks_iter_mut(Axis(1), CHUNK_SIZE)
            .zip(b.axis_chunks_iter(Axis(1), CHUNK_SIZE))
            .collect();
        pieces.into_par_iter().for_each(|(mut part, columns)| {
            general_mat_mul(F::one(), &a, &columns, F::zero(), &mut part);
        });
    }
    out
}

/// A value on a tape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Var(usize);

#[derive(Debug, Clone)]
enum Op<F> {
    /// A constant or a value gradients are wanted for.
    Leaf,
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    Div(usize, usize),
    Scale(usize, F),
    MatMul(usize, usize),
    Transpose(usize),
    Relu(usize),
    LeakyRelu(usize, F),
    Tanh(usize),
    Sigmoid(usize),
    Exp(usize),
    Ln(usize),
    Square(usize),
    Sqrt(usize),
    Softplus(usize),
    LnGamma(usize),
    LogSoftmax(usize),
    Narrow(usize, usize, usize),
    ConcatColumns(Vec<usize>),
    Reshape(usize),
    Sum(usize),
    SumColumns(usize),
    MeanRows(usize),
}

#[derive(Debug, Clone)]
struct Node<F> {
    value: Array2<F>,
    op: Op<F>,
    /// Whether any input needs a gradient. Other nodes skip the backward pass.
    tracked: bool,
}

/// A record of one forward computation.
#[derive(Debug, Clone, Default)]
pub struct Tape<F> {
    nodes: Vec<Node<F>>,
}

/// Gradients from [`Tape::backward`], for every tracked leaf.
#[derive(Debug, Clone)]
pub struct Grads<F> {
    values: Vec<Option<Array2<F>>>,
}

impl<F> Grads<F> {
    /// The gradient of a leaf, if the result depended on it.
    pub fn get(&self, var: Var) -> Option<&Array2<F>> {
        self.values.get(var.0).and_then(Option::as_ref)
    }
}

/// Adds up a gradient along any axis a broadcast stretched, so it matches its input.
fn fit_to_shape<F: Real>(gradient: Array2<F>, shape: (usize, usize)) -> Array2<F> {
    let mut out = gradient;
    if shape.0 == 1 && out.nrows() != 1 {
        out = out.sum_axis(Axis(0)).insert_axis(Axis(0));
    }
    if shape.1 == 1 && out.ncols() != 1 {
        out = out.sum_axis(Axis(1)).insert_axis(Axis(1));
    }
    out
}

impl<F: Real> Tape<F> {
    pub fn new() -> Self {
        Self {
            nodes: Vec::with_capacity(64),
        }
    }

    fn push(&mut self, value: Array2<F>, op: Op<F>, tracked: bool) -> Var {
        self.nodes.push(Node { value, op, tracked });
        Var(self.nodes.len() - 1)
    }

    fn tracked(&self, var: Var) -> bool {
        self.nodes[var.0].tracked
    }

    /// A value no gradient flows into.
    pub fn constant(&mut self, value: Array2<F>) -> Var {
        self.push(value, Op::Leaf, false)
    }

    /// A value gradients are wanted for.
    pub fn variable(&mut self, value: Array2<F>) -> Var {
        self.push(value, Op::Leaf, true)
    }

    pub fn value(&self, var: Var) -> &Array2<F> {
        &self.nodes[var.0].value
    }

    /// The value of a 1 × 1 result.
    pub fn scalar(&self, var: Var) -> F {
        self.nodes[var.0].value[[0, 0]]
    }

    /// The same value, with no gradient flowing back through it.
    pub fn detach(&mut self, var: Var) -> Var {
        self.constant(self.nodes[var.0].value.clone())
    }

    fn unary(&mut self, a: Var, value: Array2<F>, op: Op<F>) -> Var {
        let tracked = self.tracked(a);
        self.push(value, op, tracked)
    }

    fn binary(&mut self, a: Var, b: Var, value: Array2<F>, op: Op<F>) -> Var {
        let tracked = self.tracked(a) || self.tracked(b);
        self.push(value, op, tracked)
    }

    /// `a + b`. A dimension of size 1 broadcasts.
    pub fn add(&mut self, a: Var, b: Var) -> Var {
        let value = &self.nodes[a.0].value + &self.nodes[b.0].value;
        self.binary(a, b, value, Op::Add(a.0, b.0))
    }

    /// `a − b`. A dimension of size 1 broadcasts.
    pub fn sub(&mut self, a: Var, b: Var) -> Var {
        let value = &self.nodes[a.0].value - &self.nodes[b.0].value;
        self.binary(a, b, value, Op::Sub(a.0, b.0))
    }

    /// `a × b` element by element. A dimension of size 1 broadcasts.
    pub fn mul(&mut self, a: Var, b: Var) -> Var {
        let value = &self.nodes[a.0].value * &self.nodes[b.0].value;
        self.binary(a, b, value, Op::Mul(a.0, b.0))
    }

    /// `a ÷ b` element by element. A dimension of size 1 broadcasts.
    pub fn div(&mut self, a: Var, b: Var) -> Var {
        let value = &self.nodes[a.0].value / &self.nodes[b.0].value;
        self.binary(a, b, value, Op::Div(a.0, b.0))
    }

    /// `a × factor`.
    pub fn scale(&mut self, a: Var, factor: F) -> Var {
        let value = &self.nodes[a.0].value * factor;
        self.unary(a, value, Op::Scale(a.0, factor))
    }

    /// The matrix product.
    pub fn matmul(&mut self, a: Var, b: Var) -> Var {
        let value = matmul(self.nodes[a.0].value.view(), self.nodes[b.0].value.view());
        self.binary(a, b, value, Op::MatMul(a.0, b.0))
    }

    pub fn transpose(&mut self, a: Var) -> Var {
        let value = self.nodes[a.0].value.t().to_owned();
        self.unary(a, value, Op::Transpose(a.0))
    }

    pub fn relu(&mut self, a: Var) -> Var {
        let value = self.nodes[a.0].value.mapv(|v| v.max(F::zero()));
        self.unary(a, value, Op::Relu(a.0))
    }

    pub fn leaky_relu(&mut self, a: Var, slope: F) -> Var {
        let value = self.nodes[a.0]
            .value
            .mapv(|v| if v > F::zero() { v } else { slope * v });
        self.unary(a, value, Op::LeakyRelu(a.0, slope))
    }

    pub fn tanh(&mut self, a: Var) -> Var {
        let value = self.nodes[a.0].value.mapv(F::tanh);
        self.unary(a, value, Op::Tanh(a.0))
    }

    pub fn sigmoid(&mut self, a: Var) -> Var {
        let value = self.nodes[a.0]
            .value
            .mapv(|v| F::one() / (F::one() + (-v).exp()));
        self.unary(a, value, Op::Sigmoid(a.0))
    }

    pub fn exp(&mut self, a: Var) -> Var {
        let value = self.nodes[a.0].value.mapv(F::exp);
        self.unary(a, value, Op::Exp(a.0))
    }

    pub fn ln(&mut self, a: Var) -> Var {
        let value = self.nodes[a.0].value.mapv(F::ln);
        self.unary(a, value, Op::Ln(a.0))
    }

    pub fn square(&mut self, a: Var) -> Var {
        let value = self.nodes[a.0].value.mapv(|v| v * v);
        self.unary(a, value, Op::Square(a.0))
    }

    pub fn sqrt(&mut self, a: Var) -> Var {
        let value = self.nodes[a.0].value.mapv(F::sqrt);
        self.unary(a, value, Op::Sqrt(a.0))
    }

    /// `ln(1 + eˣ)`, computed so that a large `x` can't overflow.
    pub fn softplus(&mut self, a: Var) -> Var {
        let value = self.nodes[a.0].value.mapv(|v| {
            // Beyond this, the result equals `x` to f64 precision.
            if v > F::of(40.0) { v } else { v.exp().ln_1p() }
        });
        self.unary(a, value, Op::Softplus(a.0))
    }

    /// The log of the gamma function, for positive values.
    pub fn ln_gamma(&mut self, a: Var) -> Var {
        let value = self.nodes[a.0]
            .value
            .mapv(|v| F::of(ln_gamma(Real::to_f64(v))));
        self.unary(a, value, Op::LnGamma(a.0))
    }

    /// The log of the softmax of each row.
    pub fn log_softmax(&mut self, a: Var) -> Var {
        let mut value = self.nodes[a.0].value.clone();
        for mut row in value.rows_mut() {
            let top = row.iter().copied().fold(F::neg_infinity(), F::max);
            let total = row.iter().fold(F::zero(), |sum, v| sum + (*v - top).exp());
            let shift = top + total.ln();
            row.mapv_inplace(|v| v - shift);
        }
        self.unary(a, value, Op::LogSoftmax(a.0))
    }

    /// `len` columns starting at `start`.
    pub fn narrow(&mut self, a: Var, start: usize, len: usize) -> Var {
        let value = self.nodes[a.0]
            .value
            .slice(s![.., start..start + len])
            .to_owned();
        self.unary(a, value, Op::Narrow(a.0, start, len))
    }

    /// Joins matrices side by side.
    pub fn concat_columns(&mut self, parts: &[Var]) -> Var {
        let views: Vec<ArrayView2<F>> = parts
            .iter()
            .map(|part| self.nodes[part.0].value.view())
            .collect();
        let value = ndarray::concatenate(Axis(1), &views).expect("the row counts must match");
        let tracked = parts.iter().any(|part| self.tracked(*part));
        let inputs = parts.iter().map(|part| part.0).collect();
        self.push(value, Op::ConcatColumns(inputs), tracked)
    }

    /// Rearranges into a new shape, reading row by row.
    pub fn reshape(&mut self, a: Var, rows: usize, columns: usize) -> Var {
        let value = self.nodes[a.0]
            .value
            .to_shape((rows, columns))
            .expect("the element count must match")
            .into_owned();
        self.unary(a, value, Op::Reshape(a.0))
    }

    /// The sum of all elements, as a 1 × 1 matrix.
    pub fn sum(&mut self, a: Var) -> Var {
        let total = self.nodes[a.0]
            .value
            .iter()
            .fold(F::zero(), |sum, v| sum + *v);
        self.unary(a, Array2::from_elem((1, 1), total), Op::Sum(a.0))
    }

    /// Each row's sum, as one column.
    pub fn sum_columns(&mut self, a: Var) -> Var {
        let value = self.nodes[a.0].value.sum_axis(Axis(1)).insert_axis(Axis(1));
        self.unary(a, value, Op::SumColumns(a.0))
    }

    /// Each column's mean, as one row.
    pub fn mean_rows(&mut self, a: Var) -> Var {
        let source = &self.nodes[a.0].value;
        let factor = F::one() / F::of(source.nrows().max(1) as f64);
        let value = (source.sum_axis(Axis(0)) * factor).insert_axis(Axis(0));
        self.unary(a, value, Op::MeanRows(a.0))
    }

    /// The gradients of a 1 × 1 result with respect to every tracked leaf.
    pub fn backward(&self, root: Var) -> Grads<F> {
        let mut pending: Vec<Option<Array2<F>>> = (0..self.nodes.len()).map(|_| None).collect();
        let mut finished: Vec<Option<Array2<F>>> = (0..self.nodes.len()).map(|_| None).collect();
        pending[root.0] = Some(Array2::ones(self.nodes[root.0].value.raw_dim()));
        for at in (0..=root.0).rev() {
            let Some(gradient) = pending[at].take() else {
                continue;
            };
            let node = &self.nodes[at];
            if !node.tracked {
                continue;
            }
            if matches!(node.op, Op::Leaf) {
                finished[at] = Some(gradient);
                continue;
            }
            self.pass_back(at, gradient, &mut pending);
        }
        Grads { values: finished }
    }

    fn give(&self, input: usize, gradient: Array2<F>, pending: &mut [Option<Array2<F>>]) {
        if !self.nodes[input].tracked {
            return;
        }
        let gradient = fit_to_shape(gradient, self.nodes[input].value.dim());
        match &mut pending[input] {
            Some(existing) => *existing += &gradient,
            slot => *slot = Some(gradient),
        }
    }

    /// Passes one node's gradient to its inputs: each operation's chain rule.
    fn pass_back(&self, at: usize, g: Array2<F>, pending: &mut [Option<Array2<F>>]) {
        let value = &self.nodes[at].value;
        match &self.nodes[at].op {
            Op::Leaf => {}
            Op::Add(a, b) => {
                if self.nodes[*b].tracked {
                    self.give(*b, g.clone(), pending);
                }
                self.give(*a, g, pending);
            }
            Op::Sub(a, b) => {
                if self.nodes[*b].tracked {
                    self.give(*b, g.mapv(|v| -v), pending);
                }
                self.give(*a, g, pending);
            }
            Op::Mul(a, b) => {
                if self.nodes[*a].tracked {
                    self.give(*a, &g * &self.nodes[*b].value, pending);
                }
                if self.nodes[*b].tracked {
                    self.give(*b, &g * &self.nodes[*a].value, pending);
                }
            }
            Op::Div(a, b) => {
                let divisor = &self.nodes[*b].value;
                if self.nodes[*b].tracked {
                    // d(a/b)/db = −(a/b)/b, and `value` already holds a/b.
                    self.give(*b, (&g * value).mapv(|v| -v) / divisor, pending);
                }
                if self.nodes[*a].tracked {
                    self.give(*a, g / divisor, pending);
                }
            }
            Op::Scale(a, factor) => self.give(*a, g * *factor, pending),
            Op::MatMul(a, b) => {
                let (left, right) = (&self.nodes[*a].value, &self.nodes[*b].value);
                if self.nodes[*a].tracked {
                    self.give(*a, matmul(g.view(), right.t()), pending);
                }
                if self.nodes[*b].tracked {
                    self.give(*b, matmul(left.t(), g.view()), pending);
                }
            }
            Op::Transpose(a) => self.give(*a, g.t().to_owned(), pending),
            Op::Relu(a) => {
                let mut out = g;
                ndarray::Zip::from(&mut out)
                    .and(&self.nodes[*a].value)
                    .for_each(|slot, input| {
                        if *input <= F::zero() {
                            *slot = F::zero();
                        }
                    });
                self.give(*a, out, pending);
            }
            Op::LeakyRelu(a, slope) => {
                let mut out = g;
                ndarray::Zip::from(&mut out)
                    .and(&self.nodes[*a].value)
                    .for_each(|slot, input| {
                        if *input <= F::zero() {
                            *slot *= *slope;
                        }
                    });
                self.give(*a, out, pending);
            }
            Op::Tanh(a) => self.give(*a, g * &value.mapv(|y| F::one() - y * y), pending),
            Op::Sigmoid(a) => self.give(*a, g * &value.mapv(|y| y * (F::one() - y)), pending),
            Op::Exp(a) => self.give(*a, g * value, pending),
            Op::Ln(a) => self.give(*a, g / &self.nodes[*a].value, pending),
            Op::Square(a) => {
                let two = F::of(2.0);
                self.give(*a, g * &self.nodes[*a].value * two, pending);
            }
            Op::Sqrt(a) => {
                let half = F::of(0.5);
                self.give(*a, g * half / value, pending);
            }
            Op::Softplus(a) => {
                // The derivative is the sigmoid of the input.
                let slope = self.nodes[*a]
                    .value
                    .mapv(|x| F::one() / (F::one() + (-x).exp()));
                self.give(*a, g * &slope, pending);
            }
            Op::LnGamma(a) => {
                let slope = self.nodes[*a]
                    .value
                    .mapv(|x| F::of(digamma(Real::to_f64(x))));
                self.give(*a, g * &slope, pending);
            }
            Op::LogSoftmax(a) => {
                let mut out = g;
                for (mut row, logs) in out.rows_mut().into_iter().zip(value.rows()) {
                    let total = row.iter().fold(F::zero(), |sum, v| sum + *v);
                    ndarray::Zip::from(&mut row)
                        .and(&logs)
                        .for_each(|slot, log| {
                            *slot -= log.exp() * total;
                        });
                }
                self.give(*a, out, pending);
            }
            Op::Narrow(a, start, len) => {
                let mut out = Array2::<F>::zeros(self.nodes[*a].value.raw_dim());
                out.slice_mut(s![.., *start..*start + *len]).assign(&g);
                self.give(*a, out, pending);
            }
            Op::ConcatColumns(inputs) => {
                let mut start = 0;
                for input in inputs {
                    let width = self.nodes[*input].value.ncols();
                    if self.nodes[*input].tracked {
                        let part = g.slice(s![.., start..start + width]).to_owned();
                        self.give(*input, part, pending);
                    }
                    start += width;
                }
            }
            Op::Reshape(a) => {
                let shape = self.nodes[*a].value.dim();
                let out = g
                    .to_shape(shape)
                    .expect("the element count matches")
                    .into_owned()
                    .into_dimensionality::<Ix2>()
                    .expect("the shape has two axes");
                self.give(*a, out, pending);
            }
            Op::Sum(a) => {
                let out = Array2::from_elem(self.nodes[*a].value.raw_dim(), g[[0, 0]]);
                self.give(*a, out, pending);
            }
            Op::SumColumns(a) => {
                let columns = self.nodes[*a].value.ncols();
                let out = g
                    .broadcast((g.nrows(), columns))
                    .expect("one column broadcasts")
                    .to_owned();
                self.give(*a, out, pending);
            }
            Op::MeanRows(a) => {
                let rows = self.nodes[*a].value.nrows();
                let factor = F::one() / F::of(rows.max(1) as f64);
                let out = g
                    .broadcast((rows, g.ncols()))
                    .expect("one row broadcasts")
                    .to_owned()
                    * factor;
                self.give(*a, out, pending);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::check::{Case, gradient_error};
    use ndarray::array;
    use synthroute_core::SynthRng;

    /// Random values kept away from zero, so a kink can't fall between finite differences.
    fn inputs(rows: usize, columns: usize, seed: u64) -> Array2<f64> {
        let mut rng = SynthRng::new(seed);
        Array2::from_shape_fn((rows, columns), |_| {
            let magnitude = rng.uniform_range(0.2, 1.5);
            if rng.bernoulli(0.5) {
                magnitude
            } else {
                -magnitude
            }
        })
    }

    fn positive(rows: usize, columns: usize, seed: u64) -> Array2<f64> {
        inputs(rows, columns, seed).mapv(f64::abs)
    }

    /// Checks one operation's derivative against finite differences.
    fn check(name: &str, leaves: Vec<Array2<f64>>, build: Case) {
        let error = gradient_error(&leaves, build);
        assert!(error < 1e-7, "{name}: relative error {error:e}");
    }

    #[test]
    fn every_operation_matches_finite_differences() {
        let two = || vec![inputs(4, 3, 1), inputs(4, 3, 2)];
        check("add", two(), |tape, v| {
            let out = tape.add(v[0], v[1]);
            let squared = tape.square(out);
            tape.sum(squared)
        });
        check("sub", two(), |tape, v| {
            let out = tape.sub(v[0], v[1]);
            let squared = tape.square(out);
            tape.sum(squared)
        });
        check("mul", two(), |tape, v| {
            let out = tape.mul(v[0], v[1]);
            let squared = tape.square(out);
            tape.sum(squared)
        });
        check(
            "div",
            vec![inputs(4, 3, 3), positive(4, 3, 4)],
            |tape, v| {
                let out = tape.div(v[0], v[1]);
                let squared = tape.square(out);
                tape.sum(squared)
            },
        );
        check("scale", vec![inputs(3, 3, 5)], |tape, v| {
            let out = tape.scale(v[0], 2.5);
            let squared = tape.square(out);
            tape.sum(squared)
        });
        check(
            "matmul",
            vec![inputs(4, 3, 6), inputs(3, 5, 7)],
            |tape, v| {
                let out = tape.matmul(v[0], v[1]);
                let squared = tape.square(out);
                tape.sum(squared)
            },
        );
        check(
            "transpose",
            vec![inputs(4, 3, 8), inputs(4, 3, 9)],
            |tape, v| {
                let flipped = tape.transpose(v[0]);
                let out = tape.matmul(flipped, v[1]);
                let squared = tape.square(out);
                tape.sum(squared)
            },
        );
        check("relu", vec![inputs(4, 3, 10)], |tape, v| {
            let out = tape.relu(v[0]);
            let squared = tape.square(out);
            tape.sum(squared)
        });
        check("leaky relu", vec![inputs(4, 3, 11)], |tape, v| {
            let out = tape.leaky_relu(v[0], 0.2);
            let squared = tape.square(out);
            tape.sum(squared)
        });
        check("tanh", vec![inputs(4, 3, 12)], |tape, v| {
            let out = tape.tanh(v[0]);
            let squared = tape.square(out);
            tape.sum(squared)
        });
        check("sigmoid", vec![inputs(4, 3, 13)], |tape, v| {
            let out = tape.sigmoid(v[0]);
            let squared = tape.square(out);
            tape.sum(squared)
        });
        check("exp", vec![inputs(4, 3, 14)], |tape, v| {
            let out = tape.exp(v[0]);
            tape.sum(out)
        });
        check("ln", vec![positive(4, 3, 15)], |tape, v| {
            let out = tape.ln(v[0]);
            tape.sum(out)
        });
        check("sqrt", vec![positive(4, 3, 16)], |tape, v| {
            let out = tape.sqrt(v[0]);
            tape.sum(out)
        });
        check("softplus", vec![inputs(4, 3, 26)], |tape, v| {
            let out = tape.softplus(v[0]);
            let squared = tape.square(out);
            tape.sum(squared)
        });
        check("ln gamma", vec![positive(4, 3, 27)], |tape, v| {
            let out = tape.ln_gamma(v[0]);
            tape.sum(out)
        });
        check(
            "log softmax",
            vec![inputs(4, 3, 17), positive(4, 3, 18)],
            |tape, v| {
                let logs = tape.log_softmax(v[0]);
                let out = tape.mul(logs, v[1]);
                tape.sum(out)
            },
        );
        check("narrow", vec![inputs(4, 6, 19)], |tape, v| {
            let out = tape.narrow(v[0], 2, 3);
            let squared = tape.square(out);
            tape.sum(squared)
        });
        check(
            "concat",
            vec![inputs(4, 2, 20), inputs(4, 3, 21)],
            |tape, v| {
                let out = tape.concat_columns(&[v[0], v[1]]);
                let squared = tape.square(out);
                tape.sum(squared)
            },
        );
        check(
            "reshape",
            vec![inputs(6, 2, 22), inputs(3, 4, 23)],
            |tape, v| {
                let packed = tape.reshape(v[0], 3, 4);
                let flipped = tape.transpose(v[1]);
                let out = tape.matmul(packed, flipped);
                let squared = tape.square(out);
                tape.sum(squared)
            },
        );
        check("sum columns", vec![inputs(4, 3, 24)], |tape, v| {
            let out = tape.sum_columns(v[0]);
            let squared = tape.square(out);
            tape.sum(squared)
        });
        check("mean rows", vec![inputs(4, 3, 25)], |tape, v| {
            let out = tape.mean_rows(v[0]);
            let squared = tape.square(out);
            tape.sum(squared)
        });
    }

    #[test]
    fn broadcasting_matches_finite_differences_on_both_sides() {
        // A row, a column and a single value, on either side of each operation.
        for (left, right) in [
            (inputs(4, 3, 30), inputs(1, 3, 31)),
            (inputs(1, 3, 32), inputs(4, 3, 33)),
            (inputs(4, 3, 34), inputs(4, 1, 35)),
            (inputs(4, 1, 36), inputs(4, 3, 37)),
            (inputs(4, 3, 38), inputs(1, 1, 39)),
            (inputs(1, 1, 40), inputs(4, 3, 41)),
        ] {
            check(
                "broadcast add",
                vec![left.clone(), right.clone()],
                |tape, v| {
                    let out = tape.add(v[0], v[1]);
                    let squared = tape.square(out);
                    tape.sum(squared)
                },
            );
            check(
                "broadcast sub",
                vec![left.clone(), right.clone()],
                |tape, v| {
                    let out = tape.sub(v[0], v[1]);
                    let squared = tape.square(out);
                    tape.sum(squared)
                },
            );
            check(
                "broadcast mul",
                vec![left.clone(), right.clone()],
                |tape, v| {
                    let out = tape.mul(v[0], v[1]);
                    let squared = tape.square(out);
                    tape.sum(squared)
                },
            );
            let divisor = right.mapv(f64::abs);
            check("broadcast div", vec![left, divisor], |tape, v| {
                let out = tape.div(v[0], v[1]);
                let squared = tape.square(out);
                tape.sum(squared)
            });
        }
    }

    #[test]
    fn a_value_used_twice_collects_both_gradients() {
        let mut tape = Tape::<f64>::new();
        let x = tape.variable(array![[3.0]]);
        let doubled = tape.add(x, x);
        let out = tape.mul(doubled, x);
        let grads = tape.backward(out);
        // 2x², so 4x.
        assert_eq!(grads.get(x).unwrap()[[0, 0]], 12.0);
    }

    #[test]
    fn hand_worked_gradients_are_exact() {
        // y = sum(x w), so dy/dw is the column sums of x and dy/dx is the row sums of w.
        let mut tape = Tape::<f64>::new();
        let x = tape.variable(array![[1.0, 2.0], [3.0, 4.0]]);
        let w = tape.variable(array![[5.0], [6.0]]);
        let product = tape.matmul(x, w);
        let out = tape.sum(product);
        assert_eq!(tape.scalar(out), 17.0 + 39.0);
        let grads = tape.backward(out);
        assert_eq!(grads.get(w).unwrap(), array![[4.0], [6.0]]);
        assert_eq!(grads.get(x).unwrap(), array![[5.0, 6.0], [5.0, 6.0]]);
    }

    #[test]
    fn constants_and_detached_values_stop_gradients() {
        let mut tape = Tape::<f64>::new();
        let x = tape.variable(array![[2.0]]);
        let c = tape.constant(array![[3.0]]);
        let frozen = tape.detach(x);
        let kept = tape.mul(x, c);
        let cut = tape.mul(frozen, c);
        let out = tape.add(kept, cut);
        let grads = tape.backward(out);
        // Only the path through `kept` counts.
        assert_eq!(grads.get(x).unwrap()[[0, 0]], 3.0);
        assert!(grads.get(c).is_none());
        assert!(grads.get(frozen).is_none());
    }

    #[test]
    fn unused_values_have_no_gradient() {
        let mut tape = Tape::<f64>::new();
        let used = tape.variable(array![[1.0]]);
        let unused = tape.variable(array![[1.0]]);
        let out = tape.square(used);
        let grads = tape.backward(out);
        assert!(grads.get(used).is_some());
        assert!(grads.get(unused).is_none());
    }

    #[test]
    fn softplus_and_ln_gamma_match_known_values() {
        let mut tape = Tape::<f64>::new();
        let x = tape.variable(array![[0.0, 1000.0, -1000.0]]);
        let out = tape.softplus(x);
        let values = tape.value(out);
        assert!((values[[0, 0]] - 2f64.ln()).abs() < 1e-12);
        assert_eq!(values[[0, 1]], 1000.0);
        assert!(values[[0, 2]].abs() < 1e-12);
        let total = tape.sum(out);
        let grads = tape.backward(total);
        let slope = grads.get(x).unwrap();
        assert!((slope[[0, 0]] - 0.5).abs() < 1e-12);
        assert_eq!(slope[[0, 1]], 1.0);
        assert!(slope[[0, 2]].abs() < 1e-12);

        // Γ(5) = 24.
        let mut tape = Tape::<f64>::new();
        let x = tape.constant(array![[5.0]]);
        let out = tape.ln_gamma(x);
        assert!((tape.scalar(out) - 24f64.ln()).abs() < 1e-10);
    }

    #[test]
    fn log_softmax_stays_finite_for_extreme_values() {
        let mut tape = Tape::<f32>::new();
        let x = tape.variable(array![[1000.0, -1000.0, 0.0], [1e4, 1e4, 1e4]]);
        let logs = tape.log_softmax(x);
        assert!(tape.value(logs).iter().all(|v| v.is_finite()));
        assert!(tape.value(logs)[[0, 0]].abs() < 1e-3);
        let sum = tape.sum(logs);
        let grads = tape.backward(sum);
        assert!(grads.get(x).unwrap().iter().all(|v| v.is_finite()));
    }

    fn product_bits(threads: usize, a: &Array2<f32>, b: &Array2<f32>) -> Vec<u32> {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                matmul(a.view(), b.view())
                    .iter()
                    .map(|v| v.to_bits())
                    .collect()
            })
    }

    #[test]
    fn matrix_products_do_not_depend_on_thread_count() {
        let mut rng = SynthRng::new(50);
        for (rows, inner, columns) in [
            (500, 256, 256),
            (63, 40, 7),
            (65, 2000, 11),
            (1000, 64, 200),
            (50, 2000, 256),
            (20, 256, 1500),
        ] {
            let a = Array2::from_shape_fn((rows, inner), |_| rng.normal() as f32);
            let b = Array2::from_shape_fn((inner, columns), |_| rng.normal() as f32);
            let one = product_bits(1, &a, &b);
            for threads in [2, 3, 4, 8] {
                assert_eq!(
                    one,
                    product_bits(threads, &a, &b),
                    "{rows}x{inner}x{columns}"
                );
            }
        }
    }

    #[test]
    fn matrix_products_match_a_plain_loop() {
        let a = array![[1.0f64, 2.0], [3.0, 4.0], [5.0, 6.0]];
        let b = array![[1.0, 0.0, 2.0], [0.0, 1.0, 3.0]];
        assert_eq!(
            matmul(a.view(), b.view()),
            array![[1.0, 2.0, 8.0], [3.0, 4.0, 18.0], [5.0, 6.0, 28.0]]
        );
        // Large enough for the parallel paths, split by rows and then by columns, checked
        // against a plain loop.
        let mut rng = SynthRng::new(51);
        for (rows, inner, columns) in [(300, 80, 90), (40, 300, 200)] {
            let a = Array2::from_shape_fn((rows, inner), |_| rng.normal());
            let b = Array2::from_shape_fn((inner, columns), |_| rng.normal());
            let fast = matmul(a.view(), b.view());
            let mut plain = Array2::<f64>::zeros((rows, columns));
            for row in 0..rows {
                for step in 0..inner {
                    for column in 0..columns {
                        plain[[row, column]] += a[[row, step]] * b[[step, column]];
                    }
                }
            }
            assert!(fast.iter().zip(&plain).all(|(x, y)| (x - y).abs() < 1e-9));
        }
    }
}
