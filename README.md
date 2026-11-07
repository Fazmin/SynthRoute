# SynthRoute

SynthRoute learns from real tables and generates realistic fake ones. It's a Rust library, a command line tool and a desktop app. It's an independent, clean-room implementation of the publicly documented behavior of [SDV](https://github.com/sdv-dev/sdv)'s Community features, plus new features of its own.

It's for personal or internal use. All crates have `publish = false`, and there's no open-source license.

## What it does

| Data | Models |
|---|---|
| One table | Gaussian copula, TVAE, CTGAN, CopulaGAN |
| Linked tables | HMA |
| Sequences | PAR, with fixed details per sequence |

Around those models:

- **Describe the data:** detect column types, set keys and links, and read or write SDV-style metadata JSON.
- **Protect sensitive columns:** PII Radar flags them from their contents and names. They get fake values, optionally with a stable one-to-one mapping.
- **Keep rules:** inequalities, ranges, fixed combinations, increments, one-hot groups and comparisons. Rule Finder suggests them from the data.
- **Control the output:** set row counts, fix column values, or change category shares with Rebalance.
- **Check the result:** quality and validity reports, column and pair charts, sequence scores, and a Privacy Audit with suggestions for what to try next.

Features of its own: PII Radar, Rule Finder, Model Arena, Privacy Audit, Rebalance, Recipes and SQLite import and export.

## Build

You need Rust 1.99 or later. macOS is the only tested platform.

```
cargo build --release
```

**Never build with `--all-features`**, since that would turn on ndarray's BLAS option. See [the pure Rust rule](#pure-rust).

## Desktop app

```
cargo run --release -p synthroute-app
```

To build a double-clickable app in `target/package`, signed for this Mac only:

```
scripts/package-macos.sh
```

The app guides you through **Data**, **Schema**, **Rules**, **Train**, **Generate** and **Evaluate**. To try it with nothing to hand, choose **Try it with sample data**, **Try linked tables** or **Try sequences** on the first screen. All of that data is fictional.

Your data stays in its own files. The app's database holds only settings, schemas, rules and run history, and `SYNTHROUTE_DATA_DIR` sets where it's kept. Model files can contain values from your data, such as categories and ranges, and they aren't encrypted.

## Command line

The binary is `synthroute`, which `cargo run --release -p synthroute-cli --` runs.

```
# Describe the data, then review the metadata file it writes
synthroute detect rentals.csv --output metadata.json

# Train, generate and score
synthroute fit rentals.csv --metadata metadata.json --output model.srm --model ctgan
synthroute sample model.srm --rows 5000 --output synthetic.csv
synthroute evaluate --real rentals.csv --synthetic synthetic.csv --metadata metadata.json

# Compare models on the same rows
synthroute arena rentals.csv --metadata metadata.json

# Record a run, then repeat it and check that it makes the same rows
synthroute make-recipe rentals.csv --metadata metadata.json --output recipe.json --rows 5000
synthroute run recipe.json --output first.csv --record
synthroute run recipe.json --output second.csv
```

`--model` takes `gaussian_copula`, `tvae`, `ctgan`, `copula_gan` or `par`. Several input files train linked tables. Run `synthroute --help` for the rest, including `audit`, `find-rules`, `scan-pii`, conditions and Rebalance.

SQLite commands need a build with the optional feature, since SQLite is C code:

```
cargo build --release -p synthroute-cli --features sqlite
synthroute import-sqlite shop.sqlite --output tables/
synthroute export-sqlite tables/ --metadata tables/metadata.json --output new.sqlite
```

## How far to trust it

- **Scores are measured.** [docs/benchmarks.md](docs/benchmarks.md) has results on real data, between a ceiling and floors that say what the numbers mean.
- **Every model has planted tests.** These use data with known answers, scored by a crate that shares no encoding code with the models, so an encoder bug can't cancel itself out.
- **Known limits are written down.** TVAE reaches about half of a fine correlation within a category at its default training length. The Gaussian copula can't place several separate peaks exactly. The Privacy Audit is an empirical check of one dataset, not a privacy guarantee. [docs/feature-matrix.md](docs/feature-matrix.md) lists other gaps.
- **Results repeat, within limits.** The same data, settings and seed give identical rows on the same build and CPU, at any thread count. That isn't promised across machines.

## Pure Rust

The library and CLI contain no C, C++, BLAS, libtorch or Python. Neural models run on a small reverse-mode autodiff engine in `synthroute-nn`, on the CPU. The one exception is `rusqlite`'s bundled SQLite, confined to `synthroute-store` and `synthroute-app`, and to the CLI's off-by-default `sqlite` feature. `scripts/check-purity.sh` enforces this by inspecting the dependency graph.

## Clean-room process

No SDV source code was consulted, and SDV wasn't installed or run for comparison. Requirements come from SDV's public docs and the academic papers, in our own words, and each open choice has an independent basis, usually a measured experiment. The records are in [docs/clean-room/](docs/clean-room/):

- [SPEC.md](docs/clean-room/SPEC.md): requirements, with citations
- [DECISIONS.md](docs/clean-room/DECISIONS.md): every choice the sources leave open, and why
- [SOURCES.md](docs/clean-room/SOURCES.md): everything consulted

**This is process control, not a provable wall.** A formal clean room separates its specification and implementation teams, and here an AI model did both. Public SDV code may have been in that model's training data, which can't be ruled out. A clean room also addresses copyright, not patents. If this is ever sold or hosted, have a lawyer review the record and run a patent search first.

## Layout

| Crate | Responsibility |
|---|---|
| `synthroute-core` | Tables, metadata, jobs (progress and cancel), seeded randomness, PII Radar |
| `synthroute-stats` | Distributions, copula math, mixtures, matrix repair |
| `synthroute-nn` | The autodiff engine, layers, optimizer, gradient penalty |
| `synthroute-eval` | Quality, diagnostic, sequence and privacy reports |
| `synthroute` | Transforms, rules, models, Arena, Rebalance, Recipes |
| `synthroute-cli` | Command line |
| `synthroute-store` | The app's database, and SQLite import and export (contains C) |
| `synthroute-app` | Desktop app |

Before each commit, run the checks listed in [CLAUDE.md](CLAUDE.md). Use `--release` for anything that trains a neural model.
