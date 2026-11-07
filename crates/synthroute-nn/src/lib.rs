//! A small neural network engine: a reverse-mode tape over matrices, layers and an
//! optimizer. Decision D-031 records why it's hand-written.
//!
//! Thread count can't change a result. Matrix products run in chunks fixed by their
//! shape, and every other operation runs in sequence.

pub mod check;
pub mod critic;
pub mod layers;
pub mod optim;
pub mod tape;

pub use critic::Critic;
pub use layers::{BatchNorm, Bound, Gru, Linear, ParamId, Params, swish};
pub use optim::{Adam, AdamOptions};
pub use tape::{Grads, Real, Tape, Var};
