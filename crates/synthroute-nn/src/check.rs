//! Gradient checks: the tape's answer against central finite differences, in f64.

use ndarray::Array2;

use crate::tape::{Tape, Var};

/// Builds a scalar from leaves on a tape.
pub type Case = fn(&mut Tape<f64>, &[Var]) -> Var;

/// A step that balances truncation error against rounding error in f64.
const STEP: f64 = 1e-6;

/// The largest relative difference between the tape's gradient and finite differences,
/// over every element of every leaf.
pub fn gradient_error(leaves: &[Array2<f64>], build: Case) -> f64 {
    gradient_error_with(leaves, build)
}

/// Like [`gradient_error`], for a closure that captures fixed values such as masks.
pub fn gradient_error_with(
    leaves: &[Array2<f64>],
    build: impl Fn(&mut Tape<f64>, &[Var]) -> Var,
) -> f64 {
    let evaluate = |values: &[Array2<f64>]| -> f64 {
        let mut tape = Tape::new();
        let vars: Vec<Var> = values
            .iter()
            .map(|value| tape.constant(value.clone()))
            .collect();
        let out = build(&mut tape, &vars);
        tape.scalar(out)
    };
    let mut tape = Tape::new();
    let vars: Vec<Var> = leaves
        .iter()
        .map(|value| tape.variable(value.clone()))
        .collect();
    let out = build(&mut tape, &vars);
    let grads = tape.backward(out);

    let mut worst: f64 = 0.0;
    let mut moved = leaves.to_vec();
    for (index, leaf) in leaves.iter().enumerate() {
        let zeros = Array2::zeros(leaf.raw_dim());
        let gradient = grads.get(vars[index]).unwrap_or(&zeros);
        for (position, original) in leaf.indexed_iter() {
            moved[index][position] = original + STEP;
            let above = evaluate(&moved);
            moved[index][position] = original - STEP;
            let below = evaluate(&moved);
            moved[index][position] = *original;
            let numeric = (above - below) / (2.0 * STEP);
            let error = (numeric - gradient[position]).abs() / (1.0 + numeric.abs());
            worst = worst.max(error);
        }
    }
    worst
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    /// The check must be able to fail, or a pass means nothing. This operation's value
    /// and gradient disagree: it's scaled by 3 after the tape has recorded a factor of 2.
    #[test]
    fn a_wrong_gradient_is_caught() {
        let leaves = [array![[1.0, 2.0], [3.0, 4.0]]];
        let honest = gradient_error(&leaves, |tape, v| {
            let squared = tape.square(v[0]);
            tape.sum(squared)
        });
        assert!(honest < 1e-7, "{honest:e}");
        let broken = gradient_error(&leaves, |tape, v| {
            // Detaching half of a product drops a term from the gradient alone.
            let frozen = tape.detach(v[0]);
            let product = tape.mul(v[0], frozen);
            tape.sum(product)
        });
        assert!(broken > 0.1, "{broken:e}");
    }
}
