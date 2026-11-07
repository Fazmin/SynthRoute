//! Keeps generated numbers in the shape of the real column: within its range and
//! at its number of decimal places.

use serde::{Deserialize, Serialize};
use synthroute_core::SynthRng;

/// Decimal places beyond this are treated as float noise, not as a format.
const MAX_LEARNED_DECIMALS: u32 = 12;

/// Number of decimal places a value is written with.
pub fn count_decimals(value: f64) -> u32 {
    if !value.is_finite() {
        return 0;
    }
    let text = format!("{value}");
    text.split_once('.')
        .map_or(0, |(_, fraction)| fraction.len() as u32)
}

/// Rounds to a number of decimal places.
pub fn round_to(value: f64, decimals: u32) -> f64 {
    let factor = 10f64.powi(decimals as i32);
    let rounded = (value * factor).round() / factor;
    // Large values can overflow the multiplication, and are whole anyway.
    if rounded.is_finite() { rounded } else { value }
}

/// Options for [`NumericFormatter::fit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormatOptions {
    pub enforce_min_max: bool,
    pub enforce_rounding: bool,
}

impl Default for FormatOptions {
    fn default() -> Self {
        Self {
            enforce_min_max: true,
            enforce_rounding: true,
        }
    }
}

/// Bounds and precision given in metadata, which override learned ones.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DeclaredFormat {
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub decimals: Option<u32>,
}

/// Applies a column's range and precision to generated values.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NumericFormatter {
    min: Option<f64>,
    max: Option<f64>,
    decimals: Option<u32>,
}

impl NumericFormatter {
    /// Learns the format from values. Non-finite values are ignored.
    pub fn fit(values: &[f64], options: FormatOptions, declared: DeclaredFormat) -> Self {
        let finite = || values.iter().copied().filter(|v| v.is_finite());
        let (min, max) = if options.enforce_min_max {
            (
                declared.min.or_else(|| finite().reduce(f64::min)),
                declared.max.or_else(|| finite().reduce(f64::max)),
            )
        } else {
            (None, None)
        };
        let decimals = if options.enforce_rounding {
            declared.decimals.or_else(|| {
                let learned = finite().map(count_decimals).max().unwrap_or(0);
                (learned <= MAX_LEARNED_DECIMALS).then_some(learned)
            })
        } else {
            None
        };
        Self { min, max, decimals }
    }

    /// Rounds then clips. Clipping comes last, so the result is always in range.
    pub fn apply(&self, value: f64) -> f64 {
        let mut value = value;
        if let Some(decimals) = self.decimals {
            value = round_to(value, decimals);
        }
        if let Some(min) = self.min {
            value = value.max(min);
        }
        if let Some(max) = self.max {
            value = value.min(max);
        }
        value
    }

    pub fn min(&self) -> Option<f64> {
        self.min
    }

    pub fn max(&self) -> Option<f64> {
        self.max
    }

    pub fn decimals(&self) -> Option<u32> {
        self.decimals
    }
}

/// Fills missing values by drawing from the present ones, as the thesis describes
/// (section 4.3.1). With no present values, they become 0.
pub fn fill_missing(values: &[Option<f64>], rng: &mut SynthRng) -> Vec<f64> {
    let present: Vec<f64> = values.iter().flatten().copied().collect();
    values
        .iter()
        .map(|value| match value {
            Some(v) => *v,
            None if present.is_empty() => 0.0,
            None => present[rng.below(present.len())],
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn counts_decimals() {
        assert_eq!(count_decimals(1.0), 0);
        assert_eq!(count_decimals(1.5), 1);
        assert_eq!(count_decimals(-12.345), 3);
        assert_eq!(count_decimals(f64::NAN), 0);
    }

    #[test]
    fn learns_range_and_precision() {
        let formatter = NumericFormatter::fit(
            &[1.5, 2.25, 10.0],
            FormatOptions::default(),
            DeclaredFormat::default(),
        );
        assert_eq!(formatter.decimals(), Some(2));
        assert_eq!(formatter.apply(5.1234), 5.12);
        assert_eq!(formatter.apply(-3.0), 1.5);
        assert_eq!(formatter.apply(99.0), 10.0);
    }

    #[test]
    fn options_turn_enforcement_off() {
        let options = FormatOptions {
            enforce_min_max: false,
            enforce_rounding: false,
        };
        let formatter = NumericFormatter::fit(&[1.0, 2.0], options, DeclaredFormat::default());
        assert_eq!(formatter.apply(99.123), 99.123);
    }

    #[test]
    fn metadata_overrides_learned_values() {
        let declared = DeclaredFormat {
            min: Some(0.0),
            max: Some(100.0),
            decimals: Some(1),
        };
        let formatter = NumericFormatter::fit(&[5.0, 6.0], FormatOptions::default(), declared);
        assert_eq!(formatter.apply(-1.0), 0.0);
        assert_eq!(formatter.apply(50.26), 50.3);
        assert_eq!(formatter.apply(500.0), 100.0);
    }

    #[test]
    fn noisy_floats_do_not_become_a_format() {
        let formatter = NumericFormatter::fit(
            &[0.1 + 0.2, std::f64::consts::PI],
            FormatOptions::default(),
            DeclaredFormat::default(),
        );
        assert_eq!(formatter.decimals(), None);
    }

    #[test]
    fn non_finite_values_are_ignored_when_learning() {
        let formatter = NumericFormatter::fit(
            &[f64::NAN, 1.0, f64::INFINITY, 3.0],
            FormatOptions::default(),
            DeclaredFormat::default(),
        );
        assert_eq!(formatter.min(), Some(1.0));
        assert_eq!(formatter.max(), Some(3.0));
    }

    #[test]
    fn missing_values_draw_from_present_ones() {
        let mut rng = SynthRng::new(1);
        let filled = fill_missing(&[Some(1.0), None, Some(2.0), None], &mut rng);
        assert_eq!(filled[0], 1.0);
        assert!(filled[1] == 1.0 || filled[1] == 2.0);
        assert_eq!(fill_missing(&[None, None], &mut rng), vec![0.0, 0.0]);
    }

    proptest! {
        // A formatter fitted to values must leave those same values unchanged.
        #[test]
        fn training_values_pass_through_unchanged(
            whole in prop::collection::vec(-1_000_000i64..1_000_000, 1..50),
            decimals in 0u32..5,
        ) {
            let divisor = 10f64.powi(decimals as i32);
            let values: Vec<f64> = whole.iter().map(|v| *v as f64 / divisor).collect();
            let formatter = NumericFormatter::fit(&values, FormatOptions::default(), DeclaredFormat::default());
            for value in &values {
                prop_assert_eq!(formatter.apply(*value), *value);
            }
        }

        // Output must stay in range, whatever goes in.
        #[test]
        fn output_is_always_in_range(
            values in prop::collection::vec(-1e6f64..1e6, 1..50),
            input in -1e12f64..1e12,
        ) {
            let formatter = NumericFormatter::fit(&values, FormatOptions::default(), DeclaredFormat::default());
            let output = formatter.apply(input);
            prop_assert!(output >= formatter.min().unwrap() && output <= formatter.max().unwrap());
        }
    }
}
