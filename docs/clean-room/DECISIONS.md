# Decisions on gaps in the public spec

Each entry is a choice the public sources leave open, with its independent basis. Entries marked **open** are settled by the listed experiment when that milestone is reached. Update them with the measured result.

## Dependencies

| ID | Decision | Basis |
|---|---|---|
| D-001 | Implement special functions and quantiles ourselves, and drop the planned `statrs` dependency | The design review found statrs's inverse beta can spin on NaN (from reading its code). Per-column tables need a capped solver regardless, so a dependency buys little. Standard numerical methods; tested against known values |
| D-002 | Use our own xoshiro256++ `SynthRng` instead of `rand` for model randomness | A recipe rerun must not change because a dependency changed its stream |
| D-003 | Turn off chrono's `clock` feature | Not needed, and it pulled `core-foundation-sys` through timezone detection. Caught by the purity script |
| D-004 | Model files use a magic header, version and postcard, with metadata embedded as a JSON string | postcard isn't self-describing, so it can't hold metadata's free-form properties directly. Loading can't execute code |
| D-005 | Add `sha2` (pure Rust) for data fingerprints in recipes | Needs a stable, well-known hash. `DefaultHasher` isn't stable across releases |

## Statistics

| ID | Gap | Decision | Basis |
|---|---|---|---|
| D-010 | Quantile computation | Per-column lookup table built at fit time with a capped bisection; clamp CDF values away from 0 and 1 | Avoids hangs and is fast for large samples |
| D-011 | Cluster normalizer algorithm details | 1-D variational Gaussian mixture with Dirichlet weights and a Normal-Gamma prior; documented limits of 10 components and 0.005 weight | Bishop PRML section 10.2, RDT docs |
| D-012 | Copula correlation repair | Clamp eigenvalues to a small positive floor and renormalize to unit diagonal | Standard PSD repair |
| D-013 | Missing values in the copula | Model an indicator column for any column with missing values | Thesis section 4.3.1: missingness can carry information |
| D-014 | Categorical encoding in the copula | Sort categories by descending frequency, breaking ties by value. Assign each a sub-interval of [0, 1] and draw uniformly inside it | Thesis section 4.3.2 uses this interval idea; the docs name a uniform encoder. Explicit tie-breaking keeps runs deterministic |
| D-015 | Conditioning on a category | Sequential truncated draws with importance weights (GHK), with reject sampling as fallback | The thesis's formula applies to exact values; a category is an interval |

## HMA

| ID | Gap | Decision | Basis |
|---|---|---|---|
| D-020 | Parents with fewer children than columns | Pool toward the global covariance: `(n·Sp + κ·Σglobal)/(n + κ)` | Conjugate prior, PRML chapter 2. Without it, covariance is singular in the common case |
| D-021 | Keeping sampled parameters valid | Store log-Cholesky factors, log standard deviations and unconstrained proportions | Pinheiro and Bates 1996: any real vector decodes to a valid parameter |
| D-022 | Column explosion | Check a derived-column budget before fitting, and fail with a clear error | About 40k derived columns are possible at depth 2 |

## Neural models

| ID | Gap | Decision | Basis |
|---|---|---|---|
| D-030 | Gradient penalty without second-order autodiff | Compute the critic's input gradient in closed form, `g = W1ᵀ D1 W2ᵀ D2 W3ᵀ`, with detached slope and dropout masks. Check against finite differences in f64 | The critic is piecewise linear, so slopes are constant at a given point |
| D-031 | Engine | **Open, milestone 7.** Burn on ndarray if it gives identical results across thread counts and stays within 1.5× of a minimal tape; otherwise the tape | Measured spike |
| D-032 | CTGAN dropout rate | **Open, milestone 8.** Test 0, 0.25 and 0.5 | Planted-structure and holdout scores |
| D-033 | CTGAN Adam betas | **Open, milestone 8.** Test (0, 0.9), then (0.5, 0.9) | WGAN-GP paper's recommendation, then experiment |
| D-034 | Gradient penalty interpolation | Per pack | A pack is the critic's single sample. PacGAN, WGAN-GP |
| D-035 | Batch norm when sampling | **Open, milestone 8.** Compare running and batch statistics | Batch statistics would break single-row sampling |
| D-036 | TVAE batch size | **Open, milestone 7.** Docs don't state a default; start at 500 to match CTGAN and test it | Experiment |
| D-037 | PAR sizes, optimizer, context | **Open, milestone 9.** Adam; feed context at every step; small grid on hidden size and learning rate | Kingma and Ba, experiment |

## Constraints

| ID | Gap | Decision | Basis |
|---|---|---|---|
| D-040 | How each constraint is enforced | A closed-form transform where one exists, reject sampling otherwise. Always verify with `is_valid` after reversal | Own design from each rule's definition |

## Determinism

| ID | Decision | Basis |
|---|---|---|
| D-050 | Key every RNG by seed, component, step and chunk. Use fixed chunking and ordered reduction | Results must not depend on thread count |
| D-051 | Promise identical results for the same binary and CPU kernel only | Runtime kernel selection and unspecified float function precision prevent a wider promise |
