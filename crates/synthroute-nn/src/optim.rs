//! The Adam optimizer (Kingma and Ba 2015).

use ndarray::{Array2, Zip};
use num_traits::Float;

use crate::layers::{Bound, Params};
use crate::tape::{Grads, Real};

/// Adam's settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamOptions {
    pub learning_rate: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub epsilon: f64,
    /// L2 regularization: this share of each weight is added to its gradient.
    pub weight_decay: f64,
}

impl Default for AdamOptions {
    fn default() -> Self {
        // The paper's suggested values.
        Self {
            learning_rate: 1e-3,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            weight_decay: 0.0,
        }
    }
}

/// An optimizer's running state for one [`Params`].
#[derive(Debug, Clone)]
pub struct Adam<F: Real> {
    options: AdamOptions,
    first: Vec<Array2<F>>,
    second: Vec<Array2<F>>,
    steps: i32,
}

impl<F: Real> Adam<F> {
    pub fn new(params: &Params<F>, options: AdamOptions) -> Self {
        let zeros: Vec<Array2<F>> = params.shapes().into_iter().map(Array2::zeros).collect();
        Self {
            options,
            first: zeros.clone(),
            second: zeros,
            steps: 0,
        }
    }

    /// Takes one step. A parameter the result didn't depend on stays where it is.
    pub fn step(&mut self, params: &mut Params<F>, bound: &Bound, grads: &Grads<F>) {
        self.steps += 1;
        let learning_rate = F::of(self.options.learning_rate);
        let beta1 = F::of(self.options.beta1);
        let beta2 = F::of(self.options.beta2);
        let epsilon = F::of(self.options.epsilon);
        let decay = F::of(self.options.weight_decay);
        let correct1 = F::one() - Float::powi(beta1, self.steps);
        let correct2 = F::one() - Float::powi(beta2, self.steps);
        let matrices = params
            .iter_mut()
            .zip(bound.vars())
            .zip(self.first.iter_mut().zip(&mut self.second));
        for ((weights, var), (first, second)) in matrices {
            let Some(gradient) = grads.get(*var) else {
                continue;
            };
            Zip::from(weights)
                .and(gradient)
                .and(first)
                .and(second)
                .for_each(|weight, g, m, v| {
                    let g = *g + decay * *weight;
                    *m = beta1 * *m + (F::one() - beta1) * g;
                    *v = beta2 * *v + (F::one() - beta2) * g * g;
                    let scaled = (*m / correct1) / (Float::sqrt(*v / correct2) + epsilon);
                    *weight -= learning_rate * scaled;
                });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::Linear;
    use crate::tape::Tape;
    use ndarray::array;
    use synthroute_core::SynthRng;

    /// One update by hand: the first step moves each weight by the learning rate, in
    /// the direction against its gradient, once the moment estimates are corrected.
    #[test]
    fn the_first_step_matches_the_formula() {
        let mut params = Params::<f64>::new();
        let id = params.add(array![[1.0, -2.0]]);
        let mut adam = Adam::new(&params, AdamOptions::default());
        let mut tape = Tape::new();
        let bound = params.bind(&mut tape);
        let squared = tape.square(bound.get(id));
        let loss = tape.sum(squared);
        let grads = tape.backward(loss);
        adam.step(&mut params, &bound, &grads);
        let moved = params.get(id);
        assert!((moved[[0, 0]] - (1.0 - 1e-3)).abs() < 1e-8, "{moved}");
        assert!((moved[[0, 1]] - (-2.0 + 1e-3)).abs() < 1e-8, "{moved}");
    }

    #[test]
    fn weight_decay_adds_to_the_gradient() {
        // With no loss on this weight, decay alone moves it toward zero.
        let mut params = Params::<f64>::new();
        let id = params.add(array![[1.0]]);
        let options = AdamOptions {
            weight_decay: 0.1,
            ..AdamOptions::default()
        };
        let mut adam = Adam::new(&params, options);
        let mut tape = Tape::new();
        let bound = params.bind(&mut tape);
        let zero = tape.scale(bound.get(id), 0.0);
        let loss = tape.sum(zero);
        let grads = tape.backward(loss);
        adam.step(&mut params, &bound, &grads);
        assert!(params.get(id)[[0, 0]] < 1.0);
    }

    #[test]
    fn untouched_parameters_stay_put() {
        let mut params = Params::<f64>::new();
        let used = params.add(array![[1.0]]);
        let unused = params.add(array![[5.0]]);
        let mut adam = Adam::new(&params, AdamOptions::default());
        let mut tape = Tape::new();
        let bound = params.bind(&mut tape);
        let squared = tape.square(bound.get(used));
        let loss = tape.sum(squared);
        let grads = tape.backward(loss);
        adam.step(&mut params, &bound, &grads);
        assert_eq!(params.get(unused)[[0, 0]], 5.0);
    }

    #[test]
    fn a_network_learns_a_function_that_needs_its_hidden_layer() {
        // Exclusive or can't be learned without a nonlinearity, so this also exercises
        // the whole chain: layers, activation, tape and optimizer together.
        let mut rng = SynthRng::new(4);
        let mut params = Params::<f64>::new();
        let hidden = Linear::new(&mut params, 2, 8, &mut rng);
        let output = Linear::new(&mut params, 8, 1, &mut rng);
        let options = AdamOptions {
            learning_rate: 0.02,
            ..AdamOptions::default()
        };
        let mut adam = Adam::new(&params, options);
        let x = array![[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]];
        let y = array![[0.0], [1.0], [1.0], [0.0]];
        let mut last = f64::MAX;
        for _ in 0..1500 {
            let mut tape = Tape::new();
            let bound = params.bind(&mut tape);
            let input = tape.constant(x.clone());
            let target = tape.constant(y.clone());
            let h = hidden.forward(&mut tape, &bound, input);
            let h = tape.relu(h);
            let out = output.forward(&mut tape, &bound, h);
            let difference = tape.sub(out, target);
            let squared = tape.square(difference);
            let loss = tape.sum(squared);
            last = tape.scalar(loss);
            let grads = tape.backward(loss);
            adam.step(&mut params, &bound, &grads);
        }
        assert!(last < 1e-3, "final loss {last}");
    }
}
