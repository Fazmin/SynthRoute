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
| D-011 | Cluster normalizer algorithm details | 1-D variational Gaussian mixture with Dirichlet weights and a Normal-Gamma prior; documented limits of 10 components and 0.005 weight. Start from wide, soft shares at quantiles, then merge neighbors of similar width (ratio up to 2) that show no dip between their means | Bishop PRML section 10.2, RDT docs. Measured: the variational fit alone split one normal into 10 components, and even with soft starts left 3 near-duplicates. Behboodian 1970's sufficient rule was too strict here, so it tests for the dip directly |
| D-018 | Clipping of mode-specific positions | Clip to `[-1, 1]`, the generator's tanh range | The paper leaves it implicit: its tanh output can't go further |
| D-019 | Order of category intervals in the copula | Order by the mean of the column each category explains best, when that explains at least 1% of its variance. Otherwise by frequency. Ordinal columns keep their declared order | Measured: frequency order lost the planted link between a category and a number, because correlation only expresses monotonic links. Our own design |
| D-024 | Correlations and scores of categories in the copula | A category scores as the normal mean of its interval. The correlation of the normal variables behind two columns is solved from those scores with the Hermite series of Mehler's formula. A link within 3 standard errors of zero is kept as seen. To describe child rows, HMA draws each category's score inside its interval, given the rest of its row | Measured: a category fully set by a number showed correlation 0.68, because a score drawn at random inside its interval carries noise. The polyserial (Olsson et al. 1982) and tetrachoric (Pearson 1900) correlations are the standard answer, and the series is tested against Sheppard's closed form. Dividing by reliability alone was tried and rejected: two independent 1% flags showed a mean false correlation of 0.88 to 0.96. With the gate that falls to under 0.1, and a strong link needs a real overlap in the sample. Scores given the row are data augmentation (Albert and Chib 1993; Hoff 2007), which took a planted child link's pair score from 0.79 to 0.93 |
| D-016 | KDE bandwidth | Leave-one-out likelihood over multiples of Silverman's rule of thumb | Measured: the rule alone gave KS 0.08 on two-peaked data. Cross-validation is standard (Habbema et al. 1974, Duin 1976) |
| D-017 | Normal CDF | Power series near the center, Laplace's continued fraction in the tails | Exact methods tested against published values to high precision. A rational approximation I first tried was off in the 10th significant digit |
| D-012 | Copula correlation repair | Clamp eigenvalues to a small positive floor and renormalize to unit diagonal | Standard PSD repair |
| D-013 | Missing values in the copula | Model an indicator column for any column with missing values | Thesis section 4.3.1: missingness can carry information |
| D-014 | Categorical encoding in the copula | Assign each category a sub-interval of [0, 1] sized by its share and draw uniformly inside it. Positions run by descending frequency, breaking ties by value (see D-019 for interval order) | Thesis section 4.3.2 uses this interval idea; the docs name a uniform encoder. Explicit tie-breaking keeps runs deterministic |
| D-015 | Conditioning on a category | Sequential truncated draws with importance weights (GHK), with reject sampling as fallback | The thesis's formula applies to exact values; a category is an interval |

## Evaluation

| ID | Gap | Decision | Basis |
|---|---|---|---|
| D-060 | How numeric columns are binned for mixed pairs and disclosure protection | Equal-width bins on the real range; synthetic values outside it go in the end bins. The docs give 10 bins but no method | Simple and stable. Out-of-range values shouldn't invent new categories |
| D-061 | Privacy Audit thresholds | High risk: exact copies over 5 points above the holdout rate (or, with no holdout, the rate at which real rows repeat each other), or over 65% of rows closer to training than holdout. Medium: over 1 point, over 55%, nearest-neighbor ratio under half the holdout baseline, or attribute protection under 0.5 | Our own, from Platzer and Reutterer's expected 50% share. Tested on planted copies and fresh data. They're heuristics, and the report labels them as an empirical check |
| D-065 | Model Arena ranking | 50% quality against rows no model saw, 20% validity, 20% privacy, 10% speed relative to the fastest. A high privacy risk ranks below every model without one | Our own weights. Scoring on unseen rows stops a copying model from winning on quality, and the risk rule keeps one from being recommended at all. Tested on planted data: a neural model wins where a copula can't express the pattern, and the copula wins where it's enough. Time affects the ranking, so rankings with close scores can vary between runs |
| D-066 | Recipe contents | Input paths and fingerprints, metadata, rules, model settings, seeds and the output's hash. No data | Enough to repeat a run and detect a difference. Changed inputs are an error rather than a different result. The promise is the one in D-051: the same build and CPU |
| D-067 | SQLite import | The schema's keys and foreign keys replace what detection guessed. Composite keys, keys that don't point at a primary key, and binary columns are left out, with a note saying so | Metadata supports single-column keys. Reporting what's lost is better than failing a whole database over one column |
| D-068 | SQLite export | Only ever a new file, with foreign keys enforced in one transaction, and nothing left behind on failure | Overwriting a database would be destructive. Enforcing keys makes broken referential integrity an error here, not a surprise later |
| D-062 | Table Structure score | Shared column names over all column names | The docs only say names should match |
| D-063 | Disclosure estimate parameters | Rows per iteration and iteration count are caller-set; average over random subsamples | The docs recommend an estimate on large data but the pages read don't give its parameters |
| D-064 | Quality report score when a property has nothing to score | Left out of the average | The docs drop pairs without strong patterns, which can leave none |

## HMA

| ID | Gap | Decision | Basis |
|---|---|---|---|
| D-020 | Parents with few children | Spread and correlation pool toward the shared within-parent covariance: `(n·Sp + κ·Σw)/(n + κ)`. Levels use a hierarchical linear model: predict from the parent's own columns, then pull toward the child mean by `n τ² / (n τ² + w²)` | Conjugate prior, PRML chapter 2, and standard hierarchical linear models. Measured: shrinking means toward zero cut the attribute-to-child link from 0.67 to 0.51, because small parents were pulled hardest |
| D-023 | Child with several parents | The first relationship generates its rows. Others are assigned so each parent gets about the count it asked for | The thesis doesn't cover generating from two parents. Own choice |
| D-021 | Keeping sampled parameters valid | Store log-Cholesky factors, log standard deviations and unconstrained proportions | Pinheiro and Bates 1996: any real vector decodes to a valid parameter |
| D-022 | Column explosion | Check a derived-column budget before fitting, and fail with a clear error | About 40k derived columns are possible at depth 2 |

## Neural models

| ID | Gap | Decision | Basis |
|---|---|---|---|
| D-030 | Gradient penalty without second-order autodiff | Compute the critic's input gradient in closed form, `g = W1ᵀ D1 W2ᵀ D2 W3ᵀ`, with detached slope and dropout masks. Check against finite differences in f64 | The critic is piecewise linear, so slopes are constant at a given point |
| D-031 | Engine | A hand-written reverse-mode tape over matrices, generic over f32 and f64. Burn 0.22 failed both spike criteria | Measured on a Burn-versus-tape training step with identical weights and batches, on this machine's 14 cores. **Determinism:** Burn's `flex` backend gave identical bits on 40 matrix shapes at 8 thread counts, but a float sum over 4M values or more changed with the thread count (403728.56 against 403728.6), since it sums a rayon iterator. **Speed:** `flex` took 1.16× to 1.22× the tape's time on wide networks, 1.51× on a 40-input network and 1.67× on a small one. Burn's `ndarray` backend is deprecated, ignored the thread setting and reached 1.58×. **Not settled:** Burn converts f64 data to f32 unless the device is configured, and f64 gradients weren't verified after it had already failed. All engines reached the same loss to 4 digits, which cross-checks the tape. The tape multiplies in fixed row chunks, so thread independence holds by construction. The cost is no GPU path, which is out of scope for this version |
| D-032 | CTGAN dropout rate | 0, kept as a constant in the code | The paper names dropout without a rate. Measured on planted data at 300 epochs. On one seed, rare-category KS was 0.79 at 0, 0.54 at 0.25 and 0.54 at 0.5. A second seed agreed: 0.68 at 0 and 0.52 at 0.25. Quality didn't favor dropout either. Dropout also adds noise to the gradient the penalty is trying to hold at 1 |
| D-033 | CTGAN Adam betas | (0.5, 0.9) | Started from (0, 0.9), the WGAN-GP paper's recommendation, then measured on two seeds. Rare-category KS was 0.79 and 0.68 at (0.5, 0.9), against 0.74 and 0.65 at (0, 0.9). Quality split, 0.929 and 0.935 against 0.956 and 0.917. Close to a tie, decided by the rare category |
| D-034 | Gradient penalty interpolation | Per pack | A pack is the critic's single sample. PacGAN, WGAN-GP |
| D-035 | Batch norm when generating | Running statistics | Measured. Batch statistics raised a 2% category to 5.7% and a 15% missing rate to 23%, with lower KS. They also can't generate a single row |
| D-036 | TVAE batch size | 500 | Measured at 300 epochs on planted data, with outputs as in D-039. 1000: quality 0.970, rare-category KS 0.83. **500: 0.980 and 0.90.** 250: 0.987 and 0.82. 100: 0.981 and 0.75, taking 1.5 times as long. A fair choice among close results, with 500 strongest on the planted rare category |
| D-038 | TVAE's learned sigma | Starts at 0.25, limited to 0.02 through 0.5 | A position is in units of four standard deviations, so values fitting their mode spread by 0.25, which is what a decoder that has learned nothing leaves unexplained. Measured: starts of 0.05 and 0.02 cut quality to 0.88 and 0.83, and 0.5 changed little. Trained sigmas reach about 0.08 to 0.13, so neither limit binds. A ceiling of 0.15 did hurt. The floor exists because the likelihood grows without bound as sigma shrinks |
| D-039 | How TVAE turns outputs into rows | Each mode and category takes its most likely value, after an offset per category calibrated so generated shares match the data's (prior correction: Saerens et al. 2002; Menon et al. 2021). Positions keep their learned noise | Measured on planted data at the documented 300 epochs. Drawing from the softmax, as the paper's generative model reads, kept shares but mixed up columns: only 52% of rows labeled with a planted 2% category had that category's numbers, rare-category KS 0.52, quality 0.956. Most likely alone: KS 0.86 and quality 0.973, but an independent 10% category fell to 3.8%, and to 0.1% after 20 epochs. **Calibrated: KS 0.90, quality 0.980, rare share 2.2%, independent category 8.6%.** **CTGAN, at dropout 0 on two seeds:** draws gave quality 0.929 and 0.935 with rare share 1.3 to 1.5%. Most likely alone gave 0.937 and 0.948 with rare share 1.0 to 1.1% and a 15% missing rate at 8 to 10%. Calibrated gave 0.958 and 0.952 with rare share 2.1 to 2.3% and missing rate 14 to 15%, with KS 0.77 and 0.75. **Tried and rejected for TVAE, no clear gain:** a latent mixture fitted after training (Dai and Wipf 2019; Ghosh et al. 2020) and KL annealing (Bowman et al. 2016). **Known limit:** a fine correlation within a segment reaches 0.38 against a real 0.79. Calibrating categories but not modes gave 0.57, at a cost of rare-category KS 0.60 |
| D-045 | TVAE weight initialization and L2 | He et al.'s (2015) uniform initialization, zero biases, and `l2scale` added to the gradient before Adam's moments | Standard for rectified layers. The docs call `l2scale` a regularization term without saying how it's applied. At 1e-5 it's small next to the gradient |
| D-046 | What CTGAN's gradient penalty is taken over | The whole packed input, condition vector included | The paper's critic takes rows and conditions together as its input, and the penalty is defined on the critic's input. Measured: on real interpolates, the norm settled at a mean of 1.03, from 1.01 to 1.06 |
| D-047 | Log frequency for choosing training categories | `ln(1 + count)` | The paper says log frequency. Without the 1, a category seen once would have zero weight and never be trained on |
| D-048 | Batch norm details | Running averages take 10% of each batch, and 1e-5 is added to variances | Ioffe and Szegedy use a moving average without fixing a rate. The small constant keeps a column with no spread from dividing by zero |
| D-049 | CTGAN's condition when generating | A column at random, then a category by its real frequency. A requested category is set directly, which makes rare values far cheaper to reach. Other conditions are met by keeping rows that match | The paper's generation step. Setting a category directly is our own use of the conditional generator. Tested: a 2% category generated on request, with its numbers |
| D-052 | CTGAN's matrix product split | Fixed chunks along whichever side is longer | Measured: a critic's 50 wide rows fit in one row chunk, so 10 threads gave no gain. Splitting by columns took 300 epochs at 100k rows from 15.1 to 12.3 minutes on 4 threads. Chunks depend only on shape, and the thread-count test covers both directions |
| D-037 | PAR sizes, optimizer, context | Adam, context fed at every step, hidden size 64, learning rate 0.003, 32 sequences per step | Measured on planted sequences at 128 epochs, across hidden sizes 32, 64 and 128 and rates 0.001, 0.003 and 0.01. Size 128 took 5 times as long with no gain. At 64 and 0.003, two seeds gave MSAS 0.900 and 0.898, lag-1 correlation 0.69 and 0.68 against a real 0.68, and length spread of 6.9 and 6.6 against a real 6.1. A rate of 0.01 was less stable between seeds, and 0.001 left lengths too spread, at 9.9 |
| D-053 | How PAR ends a sequence | Draws the stop from its probability at each step, with at least one row per sequence, and caps length at twice the longest real sequence | **Differs from the docs,** which describe ending when the output is above 0.5. Measured on sequences of 5 to 25 rows with a real mean of 15.2, both at a learning rate of 0.001: with that threshold, every sequence ran to the cap, with a length score of 0.00, since a stop chance rarely exceeds 0.5 before the very end. Drawing gave a mean of 14.7 and a score of 0.85. At the final settings, drawing reaches a mean of 15.6 and a score of 0.91 |
| D-054 | PAR's sequence index | Each sequence's first value joins its context, and the rest become gaps between rows, as an ordinary column. Gaps stay at or above the smallest real one | Own design. It guarantees an index that rises within every sequence, which modeling the raw values wouldn't |
| D-055 | Which columns PAR treats as counts | Whole numbers with a range of 1 to 1000 | The paper names counts without a test. Whole numbers with a wider range fit a count distribution poorly, so they stay continuous |
| D-056 | Rules and holdout for PAR | Neither, for now | Rules assume rows are independent, and a holdout set must keep sequences whole. The app says so where it matters |

## Keys

| ID | Gap | Decision | Basis |
|---|---|---|---|
| D-041 | How key values are generated when no format is declared | Infer one from the data: counters start above the highest real value, so they can't repeat one. Same-length values get a positional regex if it has 10 times the room needed | Own design. Inferred regexes can match a real value by chance, since real values aren't stored to check against |

## Constraints

| ID | Gap | Decision | Basis |
|---|---|---|---|
| D-040 | How each constraint is enforced | A closed-form transform where one exists, reject sampling otherwise. Always verify with `is_valid` after reversal | Own design from each rule's definition |
| D-042 | Conditions on a column a rule rewrote | Check after sampling. A number within 1% of the column's range qualifies and is then set to the exact value | The model can't fix a column it doesn't have |
| D-043 | Rules sharing a column | Rejected with a clear error | Each transform assumes it owns its columns |
| D-044 | Missing values in a rule's columns | They pass the check. A rule can't judge a value that isn't there | Docs don't say. Own choice |

## Determinism

| ID | Decision | Basis |
|---|---|---|
| D-050 | Key every RNG by seed, component, step and chunk. Use fixed chunking and ordered reduction | Results must not depend on thread count |
| D-051 | Promise identical results for the same binary and CPU kernel only | Runtime kernel selection and unspecified float function precision prevent a wider promise |
