//! Special functions from standard numerical methods. Every iteration is capped,
//! so bad inputs give a NaN or a bound rather than a hang (decision D-001).

/// Most iterations for any continued fraction or series in this module.
const MAX_ITERATIONS: usize = 500;
const EPSILON: f64 = 1e-15;
const TINY: f64 = 1e-300;

/// Natural log of the gamma function, for `x > 0` (Lanczos approximation).
pub fn ln_gamma(x: f64) -> f64 {
    const COEFFICIENTS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        // Reflection formula.
        return (std::f64::consts::PI / (std::f64::consts::PI * x).sin()).ln() - ln_gamma(1.0 - x);
    }
    let x = x - 1.0;
    let mut series = COEFFICIENTS[0];
    for (index, coefficient) in COEFFICIENTS.iter().enumerate().skip(1) {
        series += coefficient / (x + index as f64);
    }
    let t = x + 7.5;
    0.5 * std::f64::consts::TAU.ln() + (x + 0.5) * t.ln() - t + series.ln()
}

/// The digamma function, for `x > 0`.
pub fn digamma(x: f64) -> f64 {
    let mut x = x;
    let mut result = 0.0;
    // Shifts upward, where the asymptotic series is accurate.
    while x < 8.0 {
        result -= 1.0 / x;
        x += 1.0;
        if !x.is_finite() {
            return f64::NAN;
        }
    }
    let inverse = 1.0 / x;
    let square = inverse * inverse;
    result + x.ln()
        - 0.5 * inverse
        - square
            * (1.0 / 12.0
                - square
                    * (1.0 / 120.0
                        - square * (1.0 / 252.0 - square * (1.0 / 240.0 - square / 132.0))))
}

/// The trigamma function, for `x > 0`.
pub fn trigamma(x: f64) -> f64 {
    let mut x = x;
    let mut result = 0.0;
    while x < 8.0 {
        result += 1.0 / (x * x);
        x += 1.0;
        if !x.is_finite() {
            return f64::NAN;
        }
    }
    let inverse = 1.0 / x;
    let square = inverse * inverse;
    result
        + inverse
        + 0.5 * square
        + inverse
            * square
            * (1.0 / 6.0 - square * (1.0 / 30.0 - square * (1.0 / 42.0 - square / 30.0)))
}

/// The standard normal CDF, accurate to near double precision across its range.
/// Uses a power series near the center and Laplace's continued fraction in the tails.
pub fn norm_cdf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let magnitude = x.abs();
    let tail = if magnitude >= 38.5 {
        0.0
    } else if magnitude < 2.5 {
        // Φ(a) = ½ + φ(a) (a + a³/3 + a⁵/15 + ...).
        let square = magnitude * magnitude;
        let mut term = magnitude;
        let mut sum = magnitude;
        let mut divisor = 1.0;
        for _ in 0..MAX_ITERATIONS {
            divisor += 2.0;
            term *= square / divisor;
            sum += term;
            if term <= sum * 1e-17 {
                break;
            }
        }
        0.5 - norm_pdf(magnitude) * sum
    } else {
        // Q(a) = φ(a) / (a + 1/(a + 2/(a + 3/(a + ...)))), by Lentz's method.
        let guard = |value: f64| if value.abs() < TINY { TINY } else { value };
        let mut h = magnitude;
        let mut c = magnitude;
        let mut d = 0.0;
        for i in 1..=MAX_ITERATIONS {
            let numerator = i as f64;
            d = 1.0 / guard(magnitude + numerator * d);
            c = guard(magnitude + numerator / c);
            let step = c * d;
            h *= step;
            if (step - 1.0).abs() < EPSILON {
                break;
            }
        }
        norm_pdf(magnitude) / h
    };
    if x > 0.0 { 1.0 - tail } else { tail }
}

fn polynomial(coefficients: &[f64], x: f64) -> f64 {
    coefficients.iter().rev().fold(0.0, |sum, c| sum * x + c)
}

/// The standard normal quantile function (Wichura's AS 241, PPND16). Returns
/// infinities at 0 and 1, and NaN outside `[0, 1]`.
#[allow(clippy::excessive_precision)] // Published coefficients, kept as printed.
pub fn norm_ppf(p: f64) -> f64 {
    if !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::NEG_INFINITY;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    const A: [f64; 8] = [
        3.387_132_872_796_366_5,
        133.141_667_891_784_38,
        1_971.590_950_306_551_3,
        13_731.693_765_509_46,
        45_921.953_931_549_87,
        67_265.770_927_008_7,
        33_430.575_583_588_13,
        2_509.080_928_730_122_7,
    ];
    const B: [f64; 8] = [
        1.0,
        42.313_330_701_600_91,
        687.187_007_492_057_9,
        5_394.196_021_424_751,
        21_213.794_301_586_597,
        39_307.895_800_092_71,
        28_729.085_735_721_943,
        5_226.495_278_852_854_5,
    ];
    const C: [f64; 8] = [
        1.423_437_110_749_683_5,
        4.630_337_846_156_546,
        5.769_497_221_460_691,
        3.647_848_324_763_204_5,
        1.270_458_252_452_368_4,
        0.241_780_725_177_450_6,
        0.022_723_844_989_269_184,
        7.745_450_142_783_414e-4,
    ];
    const D: [f64; 8] = [
        1.0,
        2.053_191_626_637_759,
        1.676_384_830_183_803_8,
        0.689_767_334_985_1,
        0.148_103_976_427_480_08,
        0.015_198_666_563_616_457,
        5.475_938_084_995_345e-4,
        1.050_750_071_644_416_9e-9,
    ];
    const E: [f64; 8] = [
        6.657_904_643_501_103,
        5.463_784_911_164_114,
        1.784_826_539_917_291_3,
        0.296_560_571_828_504_87,
        0.026_532_189_526_576_124,
        0.001_242_660_947_388_078_4,
        2.711_555_568_743_487_6e-5,
        2.010_334_399_292_288_1e-7,
    ];
    const F: [f64; 8] = [
        1.0,
        0.599_832_206_555_888,
        0.136_929_880_922_735_8,
        0.014_875_361_290_850_615,
        7.868_691_311_456_133e-4,
        1.846_318_317_510_054_8e-5,
        1.421_511_758_316_446e-7,
        2.044_263_103_389_939_8e-15,
    ];
    let q = p - 0.5;
    if q.abs() <= 0.425 {
        let r = 0.180_625 - q * q;
        return q * polynomial(&A, r) / polynomial(&B, r);
    }
    let tail = if q < 0.0 { p } else { 1.0 - p };
    let r = (-tail.ln()).sqrt();
    let magnitude = if r <= 5.0 {
        let r = r - 1.6;
        polynomial(&C, r) / polynomial(&D, r)
    } else {
        let r = r - 5.0;
        polynomial(&E, r) / polynomial(&F, r)
    };
    if q < 0.0 { -magnitude } else { magnitude }
}

/// The standard normal density.
pub fn norm_pdf(x: f64) -> f64 {
    (-0.5 * x * x).exp() / std::f64::consts::TAU.sqrt()
}

/// The regularized incomplete beta function `I_x(a, b)`, using Lentz's continued
/// fraction. NaN inputs give NaN.
pub fn reg_inc_beta(a: f64, b: f64, x: f64) -> f64 {
    if a.is_nan() || b.is_nan() || x.is_nan() || a <= 0.0 || b <= 0.0 {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let front =
        (ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln()).exp();
    // The fraction converges fastest on this side of the mean.
    if x < (a + 1.0) / (a + b + 2.0) {
        front * beta_fraction(a, b, x) / a
    } else {
        1.0 - front * beta_fraction(b, a, 1.0 - x) / b
    }
}

fn beta_fraction(a: f64, b: f64, x: f64) -> f64 {
    let (qab, qap, qam) = (a + b, a + 1.0, a - 1.0);
    let guard = |value: f64| if value.abs() < TINY { TINY } else { value };
    let mut c = 1.0;
    let mut d = 1.0 / guard(1.0 - qab * x / qap);
    let mut h = d;
    for m in 1..=MAX_ITERATIONS {
        let m = m as f64;
        let even = m * (b - m) * x / ((qam + 2.0 * m) * (a + 2.0 * m));
        d = 1.0 / guard(1.0 + even * d);
        c = guard(1.0 + even / c);
        h *= d * c;
        let odd = -(a + m) * (qab + m) * x / ((a + 2.0 * m) * (qap + 2.0 * m));
        d = 1.0 / guard(1.0 + odd * d);
        c = guard(1.0 + odd / c);
        let step = d * c;
        h *= step;
        if (step - 1.0).abs() < EPSILON {
            break;
        }
    }
    h
}

/// The regularized lower incomplete gamma function `P(a, x)`. NaN inputs give NaN.
pub fn reg_lower_gamma(a: f64, x: f64) -> f64 {
    if a.is_nan() || x.is_nan() || a <= 0.0 {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if x.is_infinite() {
        return 1.0;
    }
    let front = (a * x.ln() - x - ln_gamma(a)).exp();
    if x < a + 1.0 {
        let mut term = 1.0 / a;
        let mut sum = term;
        let mut shape = a;
        for _ in 0..MAX_ITERATIONS {
            shape += 1.0;
            term *= x / shape;
            sum += term;
            if term.abs() < sum.abs() * EPSILON {
                break;
            }
        }
        (front * sum).min(1.0)
    } else {
        // Lentz's continued fraction for the upper tail.
        let guard = |value: f64| if value.abs() < TINY { TINY } else { value };
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / TINY;
        let mut d = 1.0 / guard(b);
        let mut h = d;
        for i in 1..=MAX_ITERATIONS {
            let i = i as f64;
            let an = -i * (i - a);
            b += 2.0;
            d = 1.0 / guard(an * d + b);
            c = guard(b + an / c);
            let step = d * c;
            h *= step;
            if (step - 1.0).abs() < EPSILON {
                break;
            }
        }
        (1.0 - front * h).max(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{actual} != {expected} (tolerance {tolerance})"
        );
    }

    #[test]
    fn ln_gamma_matches_known_values() {
        close(ln_gamma(1.0), 0.0, 1e-12);
        close(ln_gamma(2.0), 0.0, 1e-12);
        close(ln_gamma(5.0), 24f64.ln(), 1e-12);
        close(ln_gamma(0.5), std::f64::consts::PI.sqrt().ln(), 1e-12);
        close(ln_gamma(100.0), 359.134_205_369_575_4, 1e-9);
    }

    #[test]
    fn digamma_and_trigamma_match_known_values() {
        const EULER: f64 = std::f64::consts::EULER_GAMMA;
        close(digamma(1.0), -EULER, 1e-10);
        close(digamma(0.5), -EULER - 2.0 * 2f64.ln(), 1e-10);
        close(digamma(10.0), 2.251_752_589_066_721, 1e-10);
        close(trigamma(1.0), std::f64::consts::PI.powi(2) / 6.0, 1e-10);
        close(trigamma(0.5), std::f64::consts::PI.powi(2) / 2.0, 1e-10);
    }

    #[test]
    fn norm_cdf_matches_published_values() {
        close(norm_cdf(0.0), 0.5, 1e-15);
        close(norm_cdf(1.0), 0.841_344_746_068_542_9, 1e-14);
        close(norm_cdf(-1.0), 0.158_655_253_931_457_05, 1e-14);
        close(norm_cdf(-3.0), 0.001_349_898_031_630_094_5, 1e-14);
        close(norm_cdf(-6.0), 9.865_876_450_376_98e-10, 1e-20);
        close(norm_cdf(-10.0), 7.619_853_024_160_525e-24, 1e-34);
        assert_eq!(norm_cdf(-40.0), 0.0);
        assert_eq!(norm_cdf(40.0), 1.0);
        assert!(norm_cdf(f64::NAN).is_nan());
    }

    #[test]
    fn norm_ppf_matches_published_values() {
        close(norm_ppf(0.5), 0.0, 1e-15);
        close(norm_ppf(0.975), 1.959_963_984_540_054, 1e-12);
        close(norm_ppf(0.001), -3.090_232_306_167_813_5, 1e-12);
        close(norm_ppf(1e-10), -6.361_340_902_404_056, 1e-10);
        assert_eq!(norm_ppf(0.0), f64::NEG_INFINITY);
        assert_eq!(norm_ppf(1.0), f64::INFINITY);
        assert!(norm_ppf(-0.1).is_nan());
        assert!(norm_ppf(1.1).is_nan());
        assert!(norm_ppf(f64::NAN).is_nan());
    }

    #[test]
    fn norm_ppf_inverts_norm_cdf_across_the_range() {
        for i in -80..=80 {
            let z = f64::from(i) / 10.0;
            let u = norm_cdf(z);
            if u > 0.0 && u < 1.0 - 1e-12 {
                close(norm_ppf(u), z, 1e-5);
            }
        }
    }

    #[test]
    fn reg_inc_beta_matches_closed_forms() {
        // I_x(1, 1) = x.
        close(reg_inc_beta(1.0, 1.0, 0.3), 0.3, 1e-12);
        // I_x(1, b) = 1 - (1 - x)^b.
        close(reg_inc_beta(1.0, 3.0, 0.2), 1.0 - 0.8f64.powi(3), 1e-12);
        // I_x(a, 1) = x^a.
        close(reg_inc_beta(4.0, 1.0, 0.5), 0.5f64.powi(4), 1e-12);
        // Symmetric case at the middle.
        close(reg_inc_beta(2.0, 2.0, 0.5), 0.5, 1e-12);
        // I_x(2, 2) = 3x^2 - 2x^3.
        close(
            reg_inc_beta(2.0, 2.0, 0.25),
            3.0 * 0.0625 - 2.0 * 0.015_625,
            1e-12,
        );
        // Symmetry: I_x(a, b) = 1 - I_(1-x)(b, a).
        close(
            reg_inc_beta(2.5, 7.0, 0.3),
            1.0 - reg_inc_beta(7.0, 2.5, 0.7),
            1e-12,
        );
    }

    #[test]
    fn reg_inc_beta_handles_edges_and_bad_input() {
        assert_eq!(reg_inc_beta(2.0, 3.0, 0.0), 0.0);
        assert_eq!(reg_inc_beta(2.0, 3.0, 1.0), 1.0);
        assert_eq!(reg_inc_beta(2.0, 3.0, -1.0), 0.0);
        assert!(reg_inc_beta(f64::NAN, 3.0, 0.5).is_nan());
        assert!(reg_inc_beta(2.0, 3.0, f64::NAN).is_nan());
        assert!(reg_inc_beta(-1.0, 3.0, 0.5).is_nan());
        // Extreme shapes must return, not spin.
        let value = reg_inc_beta(1e6, 1e-6, 0.5);
        assert!((0.0..=1.0).contains(&value));
    }

    #[test]
    fn reg_lower_gamma_matches_closed_forms() {
        // P(1, x) = 1 - exp(-x).
        close(reg_lower_gamma(1.0, 2.0), 1.0 - (-2f64).exp(), 1e-12);
        close(reg_lower_gamma(1.0, 0.1), 1.0 - (-0.1f64).exp(), 1e-12);
        // P(2, x) = 1 - (1 + x) exp(-x).
        close(reg_lower_gamma(2.0, 3.0), 1.0 - 4.0 * (-3f64).exp(), 1e-12);
        // Tail branch, for x above a + 1.
        close(reg_lower_gamma(1.0, 30.0), 1.0 - (-30f64).exp(), 1e-12);
    }

    #[test]
    fn reg_lower_gamma_handles_edges_and_bad_input() {
        assert_eq!(reg_lower_gamma(2.0, 0.0), 0.0);
        assert_eq!(reg_lower_gamma(2.0, f64::INFINITY), 1.0);
        assert!(reg_lower_gamma(f64::NAN, 1.0).is_nan());
        assert!(reg_lower_gamma(2.0, f64::NAN).is_nan());
        assert!(reg_lower_gamma(0.0, 1.0).is_nan());
        let value = reg_lower_gamma(1e8, 1e8);
        assert!((0.0..=1.0).contains(&value));
    }
}
