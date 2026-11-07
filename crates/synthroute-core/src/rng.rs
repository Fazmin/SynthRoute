//! Seeded randomness.
//!
//! All model randomness comes from [`SynthRng`], an in-house xoshiro256++
//! generator. Owning the generator means a recipe's random stream can't change
//! because a dependency changed (decision D-002).
//!
//! Each stream is keyed by the seed plus a path of labels such as component,
//! step and chunk. Parallel code derives one stream per fixed chunk, so results
//! don't depend on how many threads ran it (decision D-050).

/// A fast, seedable, non-cryptographic random number generator.
#[derive(Debug, Clone)]
pub struct SynthRng {
    s: [u64; 4],
    /// Second value from the last Box-Muller pair, if any.
    spare_normal: Option<f64>,
}

/// Advances a splitmix64 state, used to expand seeds into generator state.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Hashes a label to a stable 64-bit value (FNV-1a).
fn label_hash(label: &str) -> u64 {
    let mut hash = 0xCBF2_9CE4_8422_2325u64;
    for byte in label.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
    hash
}

impl SynthRng {
    /// Creates a generator from a seed.
    pub fn new(seed: u64) -> Self {
        let mut state = seed;
        let s = [
            splitmix64(&mut state),
            splitmix64(&mut state),
            splitmix64(&mut state),
            splitmix64(&mut state),
        ];
        Self {
            s,
            spare_normal: None,
        }
    }

    /// Creates the stream for `seed` at a named component, such as `"ctgan"`.
    pub fn keyed(seed: u64, component: &str) -> Self {
        Self::keyed_path(seed, component, &[])
    }

    /// Creates the stream for `seed` at a component and numeric path, such as
    /// a step and chunk. The same inputs always give the same stream.
    pub fn keyed_path(seed: u64, component: &str, path: &[u64]) -> Self {
        let mut state = seed ^ label_hash(component);
        let mut mixed = splitmix64(&mut state);
        for part in path {
            let mut part_state = mixed ^ part.wrapping_mul(0xA24B_AED4_963E_E407);
            mixed = splitmix64(&mut part_state);
        }
        Self::new(mixed)
    }

    /// Next raw 64 random bits (xoshiro256++).
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// A uniform value in `[0, 1)`.
    #[inline]
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// A uniform value strictly inside `(0, 1)`.
    #[inline]
    pub fn uniform_open(&mut self) -> f64 {
        loop {
            let u = self.uniform();
            if u > 0.0 {
                return u;
            }
        }
    }

    /// A uniform value in `[low, high)`.
    #[inline]
    pub fn uniform_range(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.uniform()
    }

    /// A uniform integer in `[0, n)`, without modulo bias. `n` must be above 0.
    #[inline]
    pub fn below(&mut self, n: usize) -> usize {
        debug_assert!(n > 0);
        let n = n as u64;
        // Lemire's method: multiply and reject the small biased region.
        let mut wide = u128::from(self.next_u64()) * u128::from(n);
        if (wide as u64) < n {
            let threshold = n.wrapping_neg() % n;
            while (wide as u64) < threshold {
                wide = u128::from(self.next_u64()) * u128::from(n);
            }
        }
        (wide >> 64) as usize
    }

    /// A standard normal value (Box-Muller).
    #[inline]
    pub fn normal(&mut self) -> f64 {
        if let Some(value) = self.spare_normal.take() {
            return value;
        }
        let radius = (-2.0 * self.uniform_open().ln()).sqrt();
        let angle = std::f64::consts::TAU * self.uniform();
        self.spare_normal = Some(radius * angle.sin());
        radius * angle.cos()
    }

    /// True with probability `p`.
    #[inline]
    pub fn bernoulli(&mut self, p: f64) -> bool {
        self.uniform() < p
    }

    /// A standard Gumbel value, used for Gumbel-softmax.
    #[inline]
    pub fn gumbel(&mut self) -> f64 {
        -(-self.uniform_open().ln()).ln()
    }

    /// A Gamma(shape, 1) value (Marsaglia and Tsang 2000). `shape` must be above 0.
    pub fn gamma(&mut self, shape: f64) -> f64 {
        if shape < 1.0 {
            let boosted = self.gamma(shape + 1.0);
            return boosted * self.uniform_open().powf(1.0 / shape);
        }
        let d = shape - 1.0 / 3.0;
        let c = (9.0 * d).sqrt().recip();
        loop {
            let x = self.normal();
            let v = 1.0 + c * x;
            if v <= 0.0 {
                continue;
            }
            let v = v * v * v;
            let u = self.uniform_open();
            if u.ln() < 0.5 * x * x + d - d * v + d * v.ln() {
                return d * v;
            }
        }
    }

    /// A Poisson value. Uses Knuth's method for small means and a rounded
    /// normal approximation for large ones.
    pub fn poisson(&mut self, mean: f64) -> u64 {
        if mean <= 0.0 {
            return 0;
        }
        if mean > 256.0 {
            let draw = mean + mean.sqrt() * self.normal();
            return draw.round().max(0.0) as u64;
        }
        let limit = (-mean).exp();
        let mut count = 0;
        let mut product = self.uniform_open();
        while product > limit {
            count += 1;
            product *= self.uniform_open();
        }
        count
    }

    /// Shuffles a slice in place (Fisher-Yates).
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let j = self.below(i + 1);
            items.swap(i, j);
        }
    }

    /// Picks an index in proportion to non-negative `weights`. Falls back to a
    /// uniform pick if the weights don't sum to a positive finite value.
    pub fn weighted_index(&mut self, weights: &[f64]) -> usize {
        debug_assert!(!weights.is_empty());
        let total: f64 = weights.iter().map(|w| w.max(0.0)).sum();
        if !(total.is_finite() && total > 0.0) {
            return self.below(weights.len());
        }
        let mut target = self.uniform() * total;
        for (index, weight) in weights.iter().enumerate() {
            target -= weight.max(0.0);
            if target < 0.0 {
                return index;
            }
        }
        // Rounding can leave a tiny remainder: use the last positive weight.
        weights
            .iter()
            .rposition(|w| *w > 0.0)
            .unwrap_or(weights.len() - 1)
    }

    /// Picks `count` distinct indices from `0..n`, in random order.
    pub fn sample_indices(&mut self, n: usize, count: usize) -> Vec<usize> {
        let mut all: Vec<usize> = (0..n).collect();
        let count = count.min(n);
        for i in 0..count {
            let j = i + self.below(n - i);
            all.swap(i, j);
        }
        all.truncate(count);
        all
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_seed_gives_same_stream() {
        let mut a = SynthRng::new(42);
        let mut b = SynthRng::new(42);
        for _ in 0..1000 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn stream_is_pinned_so_recipes_stay_repeatable() {
        // Changing these values means every saved recipe stops reproducing.
        let mut rng = SynthRng::keyed_path(1, "pin", &[2, 3]);
        let got = [rng.next_u64(), rng.next_u64(), rng.next_u64()];
        assert_eq!(
            got,
            [
                15017802699575613778,
                14952361088521198893,
                7797666658977980667
            ]
        );
    }

    #[test]
    fn keys_separate_streams() {
        let mut a = SynthRng::keyed_path(7, "ctgan", &[1, 2]);
        let mut b = SynthRng::keyed_path(7, "ctgan", &[1, 3]);
        let mut c = SynthRng::keyed_path(7, "tvae", &[1, 2]);
        let mut d = SynthRng::keyed_path(7, "ctgan", &[1, 2]);
        let first = a.next_u64();
        assert_ne!(first, b.next_u64());
        assert_ne!(first, c.next_u64());
        assert_eq!(first, d.next_u64());
    }

    #[test]
    fn path_order_matters() {
        let mut a = SynthRng::keyed_path(7, "x", &[1, 2]);
        let mut b = SynthRng::keyed_path(7, "x", &[2, 1]);
        assert_ne!(a.next_u64(), b.next_u64());
    }

    #[test]
    fn uniform_stays_in_range_with_expected_mean() {
        let mut rng = SynthRng::new(3);
        let n = 200_000;
        let mut sum = 0.0;
        for _ in 0..n {
            let u = rng.uniform();
            assert!((0.0..1.0).contains(&u));
            sum += u;
        }
        assert!((sum / n as f64 - 0.5).abs() < 0.005);
    }

    #[test]
    fn normal_has_expected_moments() {
        let mut rng = SynthRng::new(4);
        let n = 200_000;
        let values: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
        let mean = values.iter().sum::<f64>() / n as f64;
        let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64;
        assert!(mean.abs() < 0.01, "mean {mean}");
        assert!((var - 1.0).abs() < 0.02, "variance {var}");
    }

    #[test]
    fn below_is_unbiased_and_in_range() {
        let mut rng = SynthRng::new(5);
        let mut counts = [0usize; 7];
        for _ in 0..70_000 {
            counts[rng.below(7)] += 1;
        }
        for count in counts {
            assert!((count as i64 - 10_000).abs() < 500, "count {count}");
        }
    }

    #[test]
    fn gamma_has_expected_mean_for_small_and_large_shapes() {
        let mut rng = SynthRng::new(6);
        for shape in [0.5, 1.0, 2.5, 9.0] {
            let n = 100_000;
            let mean = (0..n).map(|_| rng.gamma(shape)).sum::<f64>() / n as f64;
            assert!(
                (mean - shape).abs() < 0.05 * shape.max(1.0),
                "shape {shape}: {mean}"
            );
        }
    }

    #[test]
    fn poisson_has_expected_mean() {
        let mut rng = SynthRng::new(8);
        for mean in [0.5, 4.0, 40.0, 500.0] {
            let n = 50_000;
            let avg = (0..n).map(|_| rng.poisson(mean) as f64).sum::<f64>() / n as f64;
            assert!(
                (avg - mean).abs() < 0.03 * mean.max(1.0),
                "mean {mean}: {avg}"
            );
        }
    }

    #[test]
    fn weighted_index_follows_weights_and_handles_bad_input() {
        let mut rng = SynthRng::new(9);
        let mut hits = [0usize; 3];
        for _ in 0..30_000 {
            hits[rng.weighted_index(&[1.0, 0.0, 3.0])] += 1;
        }
        assert_eq!(hits[1], 0);
        assert!((hits[2] as f64 / hits[0] as f64 - 3.0).abs() < 0.25);
        // All-zero and NaN weights must still return a valid index.
        assert!(rng.weighted_index(&[0.0, 0.0]) < 2);
        assert!(rng.weighted_index(&[f64::NAN, 1.0]) < 2);
    }

    #[test]
    fn sample_indices_are_distinct() {
        let mut rng = SynthRng::new(10);
        let mut picked = rng.sample_indices(100, 40);
        assert_eq!(picked.len(), 40);
        picked.sort_unstable();
        picked.dedup();
        assert_eq!(picked.len(), 40);
        assert_eq!(rng.sample_indices(3, 10).len(), 3);
    }

    #[test]
    fn shuffle_keeps_every_element() {
        let mut rng = SynthRng::new(11);
        let mut items: Vec<usize> = (0..500).collect();
        rng.shuffle(&mut items);
        assert_ne!(items, (0..500).collect::<Vec<_>>());
        items.sort_unstable();
        assert_eq!(items, (0..500).collect::<Vec<_>>());
    }
}
