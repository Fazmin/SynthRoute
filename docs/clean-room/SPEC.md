# Behavior specification

Requirements in our own words, with citations. `[docs:x]` refers to a page in `SOURCES.md`. Output is not expected to match SDV number for number. Rust APIs are our own design.

## 1. Metadata [docs:metadata-json, docs:sdtypes]

- JSON with `METADATA_SPEC_VERSION` (`"V2"`), `tables` keyed by name, and a `relationships` list. All three are required at the top level.
- Each table has `columns` (required), and optionally `primary_key`, `alternate_keys`, `sequence_key`, `sequence_index`, `column_relationships`.
- Each column has an `sdtype` plus type-specific properties:
  - `numerical`: `range_min`, `range_max`, `decimal_places`, `range_is_nullable`
  - `categorical`, `ordinal`: `range_values`, `high_cardinality`, `range_is_nullable`. For `ordinal`, the order of `range_values` is meaningful.
  - `datetime`: `datetime_format` (required), `range_min`, `range_max`, `range_is_nullable`
  - `boolean`: `range_is_nullable`
  - `id`: `regex_format`
  - Other sdtypes are semantic or PII kinds, with `pii` (default true) and `range_is_nullable`. `pii: false` means the exact observed values may be reused.
- Documented PII kinds: `phone_number`, `email`, `ssn`, `first_name`, `last_name`, `country_code`, `administrative_unit`, `state_abbr`, `city`, `postcode`, `street_address`, `secondary_address`, `latitude`, `longitude`, `ipv4_address`, `ipv6_address`, `mac_address`, `user_agent_string`, `iban`, `swift11`, `swift8`, `credit_card_number`, `vin`, `license_plate`. SDV also accepts Faker provider names; that is Python-specific, so we support only kinds we can generate and give a clear error otherwise.
- Keys: `primary_key` must be an `id` or PII column. Composite keys are a paid SDV feature and are out of scope.
- Relationship items: `parent_table_name`, `parent_primary_key`, `child_table_name`, `child_foreign_key`.
- `column_relationships` items have a `type` (`address`, `gps`) and `column_names`.
- Operations: detect from data, update a column, validate, save, load [docs:metadata].

## 2. Transforms [docs:compare-features, docs:cluster-normalizer, docs:gaussian-normalizer]

- Numeric formatter: optional min/max clipping and learned decimal rounding on the reverse direction.
- Missing values: replaced on transform; on reverse, recreated at about the original rate, or from a dedicated indicator column for more accuracy.
- Gaussian normalizer: approximate the column's distribution, map through its CDF to uniform, then to standard normal. Distributions: `norm`, `beta`, `truncnorm`, `uniform`, `gamma`, `gaussian_kde`.
- Cluster normalizer: Bayesian Gaussian mixture; at most 10 components by default; a component needs at least 0.005 weight by default.
- Categorical: uniform, label and one-hot encoders.
- Datetime: encoded as a number. Thesis section 4.3.3 uses seconds relative to the Unix epoch.
- Domain: regex and ID generators for keys; fake and pseudo-anonymized PII. Pseudo-anonymized means a stable one-to-one mapping from real values to fake ones.

## 3. Shared single-table behavior [docs:gaussian-copula, docs:ctgan, docs:tvae]

- Options: `enforce_min_max_values` (default true); `enforce_rounding` (default true, except TVAE where the docs state false); `locales` (default `en_US`).
- Fitting again discards the previous fit.
- `get_parameters` returns a copy of all parameters. `get_metadata` returns a copy of the metadata.
- Save and load. SDV uses pickle; we use our own format.
- Non-numerical columns and columns with missing values are supported.

## 4. Gaussian copula [docs:gaussian-copula; thesis 4.1, 5.1]

- Fit in two stages: learn each marginal and normalize to standard normal, then learn the between-column correlation.
- Options: `numerical_distributions` (per-column), `default_distribution` (default `beta`).
- `get_learned_distributions` reports the distribution and fitted parameters per column, except for `gaussian_kde`. The fitted shape may differ from the requested one, such as falling back to `truncnorm`.
- Sampling: draw a standard normal vector, multiply by the Cholesky factor of the correlation, map through the normal CDF, then through each column's inverse CDF.
- Conditioning on known values uses `Σ' = Σuu − Σuk Σkk⁻¹ Σku`, `μ' = Σuk Σkk⁻¹ obs` [thesis 5.2.1].

## 5. CTGAN [paper: Xu 2019; docs:ctgan]

- Mode-specific normalization: fit a variational mixture per continuous column. For value `c`, compute `ρk = μk N(c; ηk, φk)`, sample mode `k` in proportion to `ρ`, then encode `α = (c − ηk) / (4 φk)` and a one-hot `β`.
- Conditional vector over all discrete categories, with exactly one active category.
- Training by sampling: pick a discrete column uniformly, pick a category by log frequency, then pick a real row having that category.
- Generator: input is noise (128) plus condition. Two fully connected blocks of 256 with batch norm and ReLU, each concatenated with its input. Outputs: tanh for `α`, Gumbel-softmax with τ = 0.2 for `β` and discrete columns.
- Critic: PacGAN with pack size 10. Two fully connected blocks of 256 with LeakyReLU(0.2) and dropout, then one output.
- Loss: WGAN with gradient penalty weight 10. The generator also takes a cross-entropy term on the conditioned column.
- Defaults [docs:ctgan]: `epochs` 300, `batch_size` 500 (must be even and divisible by `pac`), `pac` 10, `embedding_dim` 128, `generator_dim` and `discriminator_dim` (256, 256), learning rates 2e-4, weight decays 1e-6, `discriminator_steps` 1, `log_frequency` true.
- Loss values are available per epoch.

## 6. TVAE [paper: Xu 2019; docs:tvae]

- Encoder and decoder with two hidden layers of 128 and ReLU; latent size 128.
- Decoder: `α` is tanh with a learned per-column sigma; `β` and discrete outputs are softmax.
- Loss: ELBO. Defaults: `epochs` 300, `loss_factor` 2, `l2scale` 1e-5. The paper states Adam with learning rate 1e-3.
- Docs do not state the `batch_size` default.

## 7. CopulaGAN [docs:copulagan]

- Labeled experimental. Learns marginals and normalizes numeric columns, then trains CTGAN on the normalized data.
- Takes CTGAN's options plus `numerical_distributions` and `default_distribution` (`beta`).

## 8. HMA [thesis 4.2 to 5.1; docs:hma]

- Multi-table copula, processing children before parents.
- For each parent row, look up its child rows per foreign key, fit a copula to them, and append its parameters and the child count to the parent row as derived columns. Then fit a copula on the extended parent table.
- Sampling: sample rows for tables with no parents, read each row's child parameters and count, sample its children, and recurse.
- Parametric distributions only: `gaussian_kde` is rejected. Options per table: `enforce_min_max_values`, `default_distribution`, `numerical_distributions`. Scaled sampling with `scale` (default 1.0).
- Docs describe it as tuned for about 5 tables and one level of depth. Conditional sampling is not supported in Community for multi-table.

## 9. PAR [paper: Zhang 2022; docs:par]

- Context columns stay constant within a sequence. They are modeled by a Gaussian copula.
- Network: GRU between two dense layers with Swish activations.
- Per-step outputs: continuous gets mean, sigma (softplus) and a missing probability; discrete counts get Negative Binomial `r`, `ρ` and a missing probability; categorical gets softmax. A termination output ends the sequence when above 0.5.
- Preprocessing: continuous z-score, discrete min-max, categorical one-hot, start and stop markers, missing values filled with the mean plus an indicator.
- Options: `context_columns`, `epochs` 128, `sample_size` 1 (draw that many and keep the most likely), `segment_size` optional.
- Sampling: generate a context, then generate steps. By default, as many sequences as the real data has.

## 10. Constraints [docs:constraints, docs:custom-constraints]

- FixedCombinations: only observed value combinations across the columns may appear.
- FixedIncrements: values are whole multiples of a set step.
- Inequality: one column is always greater than another.
- OneHotEncoding: exactly one of the columns is 1 in each row.
- Range: a column lies between two others.
- Custom: a programmable check with optional transform and reverse transform. Any column type except keys.

## 11. Sampling [docs:conditional-sampling]

- Row count, `batch_size`, `max_tries_per_batch`, seeds.
- Conditions: given a row count and fixed column values, generate rows having those values, with other columns following learned patterns.
- Reject sampling is used when needed. Rare conditions and many constraints take more attempts.

## 12. Evaluation [docs:quality, docs:kscomplement, docs:correlation, docs:contingency, docs:diagnostic]

**Quality score** is the average of its properties:
- **Column Shapes:** average per-column score. Numeric and datetime: `KSComplement = 1 − KS`, ignoring missing values. Boolean, categorical, ordinal: TVComplement.
- **Column Pair Trends:** average per-pair score.
  - Numeric pairs: `CorrelationSimilarity = 1 − |S − R| / 2` (Pearson by default).
  - Categorical pairs: `ContingencySimilarity = 1 − ½ Σ|S − R|` over normalized contingency tables, missing counted as a category.
  - Mixed pairs: bin the numeric column into 10 bins, then contingency.
  - Pairs without a strong real pattern are dropped first: keep a pair when `|r| > 0.5` or Cramér's V > 0.3.
- **Cardinality** (multi-table): CardinalityShapeSimilarity per relationship.
- **Intertable Trends** (multi-table): denormalize parent and child, then apply the pair metrics.

**Diagnostic:**
- Data Validity: BoundaryAdherence for numeric and datetime; CategoryAdherence for discrete; KeyUniqueness for keys. Missing values are valid when the real data has them.
- Data Structure: real and synthetic tables have the same column names.
- Relationship Validity: ReferentialIntegrity and CardinalityBoundaryAdherence.

**Sequential:** MSAS: compute a statistic per sequence in real and synthetic data, compare the two sets with KSComplement, and average across columns [paper: Zhang 2022]. Statistics: sequence length; per-sequence mean, median, standard deviation; inter-row differences at a lag.

**Disclosure protection** [docs:disclosure-protection]: simulates an attacker who knows some columns and guesses sensitive ones.
- For each real row, the matching synthetic rows on the known columns vote on the sensitive values. A row's safety is the share of votes that aren't right on all sensitive columns. CAP protection is the mean.
- Baseline: `1 − ∏(1 / n_values)` over sensitive columns. Score: `min(cap / baseline, 1)`.
- When no synthetic row matches: `cap` skips the real row, `zero_cap` scores it 0, `generalized_cap` uses the closest rows by Hamming distance.
- Numeric and datetime columns are discretized into 10 bins by default. Missing is its own category.
- An estimate variant exists for large data.

**Other metrics** [docs: per-metric pages]:
- TVComplement: `1 − ½ Σ|R − S|`, ignoring missing.
- CardinalityShapeSimilarity: KSComplement of child counts per parent, including parents with zero children.
- CardinalityBoundaryAdherence: share of synthetic child counts within the real min and max.
- MissingValueSimilarity: `1 − |S_p − R_p|`.
- RangeCoverage: `1 − [max((min s − min r) / span, 0) + max((max r − max s) / span, 0)]`, clipped at 0. Going past the real range isn't penalized.
- CategoryCoverage: share of real categories present in synthetic data.
- StatisticSimilarity: `1 − |f(r) − f(s)| / span`, clipped at 0, for mean, median and standard deviation.
- StatisticMSAS: KSComplement of a per-sequence statistic: mean, median, standard deviation, min or max.
- InterRowMSAS: KSComplement of pooled differences between rows `n` apart, with `n` defaulting to 1, optionally on logs.
- SequenceLengthSimilarity: KSComplement of sequence lengths.

## 13. Beyond SDV: our own features

No SDV behavior to match. Designed from first principles and the cited literature.

- **PII Radar:** content and name-based scanning.
- **Rule Finder:** constraint discovery, confirmed on a held-out split.
- **Model Arena:** ranked comparison on a train/holdout split.
- **Privacy Audit:** exact copies, distance to closest record against holdout (Platzer and Reutterer 2021), nearest-neighbor ratio, attribute disclosure.
- **Rebalance and scenarios:** target proportions and what-if values.
- **Recipes and lineage:** portable, repeatable run records.
- **SQLite import/export** and **report hints**.
