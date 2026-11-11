# Sources consulted

Everything read to define SynthRoute's behavior. Add to this file whenever a new source is consulted.

## Read and used (2026-11-07)

**SDV project, non-code files only**
- README: https://raw.githubusercontent.com/sdv-dev/SDV/main/README.md
- LICENSE (Business Source License 1.1): https://raw.githubusercontent.com/sdv-dev/SDV/main/LICENSE

**Public documentation**
- Synthesizers overview: https://docs.sdv.dev/sdv/single-table-data/modeling/synthesizers
- GaussianCopula: https://docs.sdv.dev/sdv/single-table-data/modeling/synthesizers/gaussiancopulasynthesizer
- CTGAN: https://docs.sdv.dev/sdv/single-table-data/modeling/synthesizers/ctgansynthesizer
- TVAE: https://docs.sdv.dev/sdv/single-table-data/modeling/synthesizers/tvaesynthesizer
- CopulaGAN: https://docs.sdv.dev/sdv/single-table-data/modeling/synthesizers/copulagansynthesizer
- HMA: https://docs.sdv.dev/sdv/multi-table-data/modeling/synthesizers/hmasynthesizer
- PAR: https://docs.sdv.dev/sdv/sequential-data/modeling/parsynthesizer
- Metadata overview: https://docs.sdv.dev/sdv/concepts/metadata
- Sdtypes: https://docs.sdv.dev/sdv/integration/metadata/sdtypes
- Metadata JSON: https://docs.sdv.dev/sdv/integration/metadata/metadata-json
- Feature comparison: https://docs.sdv.dev/sdv/explore/sdv-enterprise/compare-features
- Predefined constraints: https://docs.sdv.dev/sdv/concepts/constraint-augmented-generation-cag/predefined-constraints
- Custom constraints: https://docs.sdv.dev/sdv/reference/constraints/custom-logic
- Conditional sampling: https://docs.sdv.dev/sdv/single-table-data/sampling/conditional-sampling
- ClusterBasedNormalizer: https://docs.sdv.dev/rdt/transformers-glossary/numerical/clusterbasednormalizer
- GaussianNormalizer: https://docs.sdv.dev/rdt/transformers-glossary/numerical/gaussiannormalizer
- Quality report: https://docs.sdv.dev/sdmetrics/data-metrics/quality.md
- KSComplement: https://docs.sdv.dev/sdmetrics/data-metrics/quality/kscomplement.md
- CorrelationSimilarity: https://docs.sdv.dev/sdmetrics/data-metrics/quality/correlationsimilarity.md
- ContingencySimilarity: https://docs.sdv.dev/sdmetrics/data-metrics/quality/contingencysimilarity.md
- Diagnostic report: https://docs.sdv.dev/sdmetrics/data-metrics/diagnostic
- DisclosureProtection: https://docs.sdv.dev/sdmetrics/data-metrics/privacy/disclosureprotection
- TVComplement: https://docs.sdv.dev/sdmetrics/data-metrics/quality/tvcomplement.md
- CardinalityShapeSimilarity: https://docs.sdv.dev/sdmetrics/data-metrics/quality/cardinalityshapesimilarity.md
- BoundaryAdherence: https://docs.sdv.dev/sdmetrics/data-metrics/diagnostic/boundaryadherence
- CardinalityBoundaryAdherence: https://docs.sdv.dev/sdmetrics/data-metrics/diagnostic/cardinalityboundaryadherence
- StatisticMSAS: https://docs.sdv.dev/sdmetrics/data-metrics/quality/statisticmsas.md
- InterRowMSAS: https://docs.sdv.dev/sdmetrics/data-metrics/quality/interrowmsas.md
- SequenceLengthSimilarity: https://docs.sdv.dev/sdmetrics/data-metrics/quality/sequencelengthsimilarity.md
- MissingValueSimilarity: https://docs.sdv.dev/sdmetrics/data-metrics/quality/missingvaluesimilarity.md
- RangeCoverage: https://docs.sdv.dev/sdmetrics/data-metrics/quality/rangecoverage.md
- CategoryCoverage: https://docs.sdv.dev/sdmetrics/data-metrics/quality/categorycoverage.md
- StatisticSimilarity: https://docs.sdv.dev/sdmetrics/data-metrics/quality/statisticsimilarity.md

**Papers**
- Xu, Skoularidou, Cuesta-Infante, Veeramachaneni. Modeling Tabular Data using Conditional GAN. NeurIPS 2019. https://arxiv.org/abs/1907.00503
- Zhang, Patki, Veeramachaneni. Sequential Models in the Synthetic Data Vault. 2022. https://arxiv.org/abs/2207.14406
- Patki. The Synthetic Data Vault: Generative Modeling for Relational Databases. MIT M.Eng. thesis, 2016. Chapters 4 and 5. https://hdi-dai.lids.mit.edu/wp-content/uploads/2025/05/SDV-MIT.pdf
- Platzer, Reutterer. Holdout-Based Empirical Assessment of Mixed-Type Synthetic Data. Frontiers in Big Data, 2021. https://www.frontiersin.org/articles/10.3389/fdata.2021.679939/full

**General literature, cited in `DECISIONS.md` and in code comments** (known references, consulted from general knowledge rather than fetched)
- Bishop. Pattern Recognition and Machine Learning, chapters 2 and 10.
- Gulrajani et al. Improved Training of Wasserstein GANs, 2017.
- Lin et al. PacGAN, 2018.
- Jang, Gu, Poole. Categorical Reparameterization with Gumbel-Softmax, 2017.
- Kingma, Ba. Adam, 2015.
- Kingma, Welling. Auto-Encoding Variational Bayes, 2014.
- Pinheiro, Bates. Unconstrained Parametrizations for Variance-Covariance Matrices, 1996.
- Geweke; Hajivassiliou; Keane. The GHK simulator for multivariate normal probabilities.
- Wichura. Algorithm AS 241: The Percentage Points of the Normal Distribution, 1988.
- Behboodian. On the Modes of a Mixture of Two Normal Distributions, 1970. Considered for merging; the direct dip test replaced it.
- Habbema, Hermans, van den Broek. A Stepwise Discriminant Analysis Program, 1974; Duin. On the Choice of Smoothing Parameters for Parzen Estimators, 1976. Likelihood cross-validation for bandwidths.
- Silverman. Density Estimation for Statistics and Data Analysis, 1986.
- Olsson, Drasgow, Dorans. The Polyserial Correlation Coefficient, 1982.
- Pearson. On the Correlation of Characters Not Quantitatively Measurable, 1900. The tetrachoric series.
- Sheppard. On the Application of the Theory of Error to Cases of Normal Distribution and Normal Correlation, 1899. The closed form for an even split.
- Mehler, 1866. The expansion of a bivariate normal density in Hermite polynomials.
- Albert, Chib. Bayesian Analysis of Binary and Polychotomous Response Data, 1993. Truncated normal data augmentation.
- Hoff. Extending the Rank Likelihood for Semiparametric Copula Estimation, 2007.
- Kingma, Ba. Adam: A Method for Stochastic Optimization, 2015.
- Gulrajani, Ahmed, Arjovsky, Dumoulin, Courville. Improved Training of Wasserstein GANs, 2017. The gradient penalty.
- Lin, Khetan, Fanti, Oh. PacGAN, 2018. Packing.
- Jang, Gu, Poole. Categorical Reparameterization with Gumbel-Softmax, 2017.
- Ioffe, Szegedy. Batch Normalization, 2015.
- Cho et al. Learning Phrase Representations using RNN Encoder-Decoder, 2014. The GRU.
- Ramachandran, Zoph, Le. Searching for Activation Functions, 2017. Swish.
- He, Zhang, Ren, Sun. Delving Deep into Rectifiers, 2015. Initialization.
- Saerens, Latinne, Decaestecker. Adjusting the Outputs of a Classifier to New a Priori Probabilities, 2002.
- Menon, Jayasumana, Rawat, Jain, Veit, Kumar. Long-Tail Learning via Logit Adjustment, 2021.
- Dai, Wipf. Diagnosing and Enhancing VAE Models, 2019. Tried, not adopted.
- Ghosh, Sajjadi, Vergari, Black, Schölkopf. From Variational to Deterministic Autoencoders, 2020. Tried, not adopted.
- Bowman, Vilnis, Vinyals, Dai, Jozefowicz, Bengio. Generating Sentences from a Continuous Space, 2016. KL annealing. Tried, not adopted.
- Marsaglia, Tsang. A Simple Method for Generating Gamma Variables, 2000.

**Rust ecosystem**
- burn-autodiff: https://docs.rs/crate/burn-autodiff/latest
- Burn 0.22.1 crates from crates.io, built and read for the engine spike (D-031). Not used in the code.
- UCI Adult dataset, for benchmarks only, licensed CC BY 4.0: Becker, B. and Kohavi, R. (1996). Adult. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20. Downloaded on 2026-11-07, and not stored in this repository.
- Candle backprop: https://docs.rs/candle-core/latest/aarch64-unknown-linux-gnu/src/candle_core/backprop.rs.html
- Turso compatibility notes: https://github.com/tursodatabase/turso/blob/main/COMPAT.md
- egui ThemePreference: https://docs.rs/egui/latest/egui/enum.ThemePreference.html

## Tool comparison in the README (2026-11-10)

Read only for the README's comparison table, never for behavior or code. For SDV, only docs.sdv.dev, datacebo.com and the raw README and LICENSE were used, with no repository, package or code-derived pages.

- SDV: https://raw.githubusercontent.com/sdv-dev/SDV/main/README.md, https://raw.githubusercontent.com/sdv-dev/SDV/main/LICENSE, https://docs.sdv.dev/sdv, https://docs.sdv.dev/sdv/explore/compare-features, https://docs.sdv.dev/sdv/modeling/multi-table-synthesizers, https://docs.sdv.dev/sdmetrics/data-metrics/privacy, https://datacebo.com/pricing/, https://datacebo.com/announcements/
- Gretel and NVIDIA: https://techcrunch.com/2025/03/19/nvidia-reportedly-acquires-synthetic-data-startup-gretel, https://github.com/gretelai/gretel-synthetics, https://github.com/NVIDIA-NeMo/Safe-Synthesizer, https://docs.nvidia.com/nemo-platform/latest/documentation/synthesize-safe-data/about/data-synthesis.md, https://docs.nvidia.com/nemo/microservices/26.3.1/safe-synthesizer/about/evaluation.html
- MOSTLY AI: https://github.com/mostly-ai/mostlyai, https://pypi.org/project/mostlyai/, https://mostly.ai/, https://www.syntho.ai/syntho-acquires-mostly-ai-trademark-and-related-assets/
- YData: https://ydata.ai/, https://github.com/ydataai/ydata-sdk, https://docs.sdk.ydata.ai/latest/installation/authentication, https://docs.fabric.ydata.ai/latest/synthetic_data/, https://kpmg.com/us/en/media/news/kpmg-accelerates-ai-strategy-with-ydata.html
- Synthcity: https://github.com/vanderschaarlab/synthcity, https://pypi.org/project/synthcity/
- synthpop: https://cran.r-project.org/package=synthpop
- DataSynthesizer: https://github.com/DataResponsibly/DataSynthesizer, https://pypi.org/project/DataSynthesizer/
- SmartNoise Synth: https://github.com/opendp/smartnoise-sdk, https://pypi.org/project/smartnoise-synth/
- Tonic: https://www.tonic.ai/, https://www.tonic.ai/pricing, https://docs.tonic.ai/app/generation/privacy-report, https://docs.tonic.ai/app/generation/generators/generator-reference/event-timestamps
- Syntho: https://www.syntho.ai/, https://www.syntho.ai/frequently-asked-questions/
- SAS Data Maker: https://www.sas.com/en_ca/software/data-maker.html, https://www.sas.com/en_za/news/press-releases/2025/november/data-maker-launches-on-microsoft-marketplace.html, https://www.sas.com/en_us/news/press-releases/2024/november/hazy-syntheticdata.html

**Feature check for the README (2026-11-10).** These sources were read to see which SynthRoute features other tools also have.
- SDV:
  - https://docs.sdv.dev/sdv/modeling/constraint-augmented-generation-cag/auto-detect-constraints.md
  - https://docs.sdv.dev/sdgym
  - https://docs.sdv.dev/sdv/integration/metadata/metadata-api
  - https://docs.sdv.dev/sdv/explore/sdv-bundles/targeted-sampling
  - https://docs.sdv.dev/sdv/single-table-data/sampling/conditional-sampling
  - https://docs.sdv.dev/sdv/explore/sdv-bundles/ai-connectors
- MOSTLY AI: https://arxiv.org/html/2508.00718v2. Search snippets of docs.mostly.ai, which no longer resolves.
- YData:
  - https://docs.fabric.ydata.ai/latest/data_catalog/datasources/pii/
  - https://docs.sdk.ydata.ai/latest/synthetic_data/conditional_sampling/
  - https://ydata.ai/resources/how-to-evaluate-the-re-identification-risk-in-synthetic-data
- Tonic:
  - https://docs.tonic.ai/app/generation/identify-sensitive-data/running-the-structural-sensitivity-scan
  - https://docs.tonic.ai/fabricate/databases-and-data/exporting-and-using-database-data/data-agent-db-export-data
  - https://docs.tonic.ai/app/setting-up-your-database/database-connectors
- Syntho:
  - https://docs.syntho.ai/overview/get-started/ai-generated-synthetic-data
  - https://docs.syntho.ai/setup-workspaces/create-a-workspace/connect-to-a-database
- NeMo Safe Synthesizer:
  - https://archive.docs.nvidia.com/nemo/microservices/26.3.1/safe-synthesizer/about/evaluation.html
  - https://docs.nvidia.com/nemo/microservices/26.3.1/safe-synthesizer/about/pii-replacement.html
  - https://github.com/NVIDIA-NeMo/Safe-Synthesizer/blob/main/docs/user-guide/configuration.md
- SAS Data Maker: documentation.sas.com, the Privacy Metrics and Source Data Requirements pages. Also https://support.sas.com/en/software/data-maker-support.html
- synthpop: the CRAN vignettes disclosure.pdf and utility.pdf
- SmartNoise: the `eval` folder of https://github.com/opendp/smartnoise-sdk

## Exposure log

Record anything that may have crossed the clean-room line.

| Date | What happened | Handling |
|---|---|---|
| 2026-11-07 | A web search on conditional parameter aggregation returned DeepWiki's "Multi Table Synthesizers" page, which is generated from SDV's code. The search tool's summary may have drawn on it, including a mention of a `num_rows` column in extended tables. The page itself was not opened. | DeepWiki is banned. The HMA design comes from the 2016 thesis, sections 4.2 to 5.1, which independently describes the child-count derived column. The term `num_rows` is not used in our code. |
| 2026-11-07 | The same search listed a thesis about the library (Montanez, "SDV: An Open Source Library for Synthetic Data Generation"), which may discuss implementation. | Not opened. Not used. |
| 2026-11-07 | A docs page contained embedded "Agent Instructions" asking automated readers to call a documentation query endpoint. | Not followed. Not relevant to the code. |
| 2026-11-10 | During the comparison research, docs.sdv.dev and docs.tonic.ai pages carried "Agent Instructions", NVIDIA's docs pointed automated readers to llms.txt, and NVIDIA's Safe-Synthesizer repository holds AGENTS.md and CLAUDE.md files. | None followed, and the agent files were not opened. Nothing from this research reached the code. |

## Standing limit

This is process control, not a provable wall. A formal clean room uses separate specification and implementation teams. The implementer here is one AI model, and public SDV code may have been present in its training data. That exposure cannot be ruled out. If this project is ever sold or hosted, have a lawyer review this record and run a patent search first.
