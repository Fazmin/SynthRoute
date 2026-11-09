# SynthRoute

**Make realistic fake copies of your data tables, on your own computer.**

SynthRoute studies a table you give it, such as customers, orders, sensor readings or patient visits, and then generates new rows that look and behave like the real ones. The columns, the kinds of values, and the patterns between columns carry over. The people and records don't: the new rows are made up.

Everything runs on your computer. SynthRoute has no networking code, so nothing is uploaded.

![The Generate screen, showing new rows made from a fictional bike rental table](docs/images/generate.png)

## Who it's for

Anyone who works with data and wants to use AI, but can't hand over the real records: data scientists, analysts, data engineers, researchers, and people who keep their work in spreadsheets and databases.

## What you can do with it

- **Use AI tools on realistic data.** Share synthetic rows with an AI assistant, a notebook or a model, instead of real customers or patients.
- **Test and build with data that looks real.** Give developers, testers and demos data with the right shapes, ranges and edge cases.
- **Share data across teams or with partners,** when the real data can't leave its home.
- **Train and try out models** when access to the real data is slow or restricted.
- **Make more of what's rare.** Ask for more examples of an uncommon category, and they keep that category's own patterns.

## How it works

You don't need to write code. The app walks you through it one step at a time, down its left side.

**1. Add your data.** Drop in a CSV file or a SQLite database. SynthRoute works out what each column holds, and flags columns that look like personal data, such as emails, so they get fake values instead.

![The Data screen, with an email column flagged as personal data](docs/images/data.png)

**2. Check the schema and rules.** Confirm column types and keys. SynthRoute also suggests rules the data follows, such as "a trip ends after it starts", for you to accept.

**3. Train a model.** Pick a model, or keep the default. Neural models show their progress as they learn.

![The Train screen during training, with a live chart of the model's progress](docs/images/train.png)

**4. Generate rows,** as many as you need. You can fix some values or change how often each category appears.

**5. Check the result.** Every run gets a score for how closely the new rows match the real data, a check that they're valid, and a privacy check that looks for copied or memorized rows. Suggestions say what to try next.

![The Evaluate screen, scoring the generated rows for quality, validity and privacy](docs/images/evaluate.png)

**Not sure which model to use?** The Arena trains several on the same rows and ranks them, scoring each on rows it never saw.

![The Arena screen in dark mode, ranking three models](docs/images/arena.png)

Each run is recorded with its settings, so you can repeat it later and check that it makes exactly the same rows.

## Features

### Made for this app

- **Point-and-click app:** walk through each step on screen, with no code to write. Light and dark themes.
- **PII Radar:** spots personal data by reading the values themselves, such as emails, phone numbers, card numbers, bank and social security numbers, addresses, locations and names, and offers to swap them for fake ones.
- **Rule Finder:** finds rules your data always follows, like "a trip ends after it starts", double-checks them, and suggests them for you to accept.
- **Model Arena:** trains several models on the same data, scores each on rows it never saw, and tells you which fits best and why.
- **Privacy Audit:** checks whether the fake rows copy real ones or give away sensitive values, and rates the risk as low, some or high.
- **Rebalance:** choose how often each category appears, such as more of a rare case, and each category keeps its realistic patterns.
- **Recipes:** saves everything about a run, so you can repeat it later and confirm you get exactly the same rows.
- **History and rerun:** lists every step you've run, and repeats a past result with one click.
- **Next-step tips:** each report points out the weakest spots and suggests what to try.
- **SQLite import and export:** open a SQLite database with its tables and the links between them, and save fake data to a new one.
- **Live training chart:** watch a model learn as it trains, and cancel any time.
- **Same result every time:** the same data, settings and seed give identical rows on the same computer.
- **Stays on your computer:** nothing is uploaded, and no internet connection is needed.

### Also included

- **Six models:**
  - Gaussian copula, a fast statistical model and the best place to start
  - TVAE, CTGAN and CopulaGAN, neural models for complex patterns
  - HMA, for linked tables such as customers and their orders
  - PAR, for sequences such as readings over time
- **Column detection:** works out what each column holds, such as numbers, dates, categories or IDs. You can change any of it.
- **Keys and links:** set each table's ID column and how tables connect, with a diagram of the links.
- **Fake values:** sensitive columns get made-up values. You can keep repeats, so the same real value always becomes the same fake one.
- **Rules:** keep values in order (a start before an end), keep combinations that really occur, round to steps, keep exactly one of a group of flags, or compare against a number.
- **Fixed values:** generate only rows with values you choose, such as only one region.
- **Quality and validity reports:** how closely the fake data matches the real data, and whether every value is valid.
- **Charts:** compare real and fake data column by column, and see how strongly columns relate.
- **Sequence scores:** compare sequence lengths and how values change from one row to the next.
- **Saved projects:** reopen your data, settings, model and results later.
- **Exports:** save fake data as CSV or SQLite, and save models, reports and metadata files.
- **Command line and Rust library:** do everything from scripts, or build it into your own software.

## A word of caution

Synthetic data lowers the risk of sharing data, but it doesn't remove it. A model can memorize real rows, especially from small tables or rare cases. SynthRoute's privacy check catches the common signs, and it's an empirical check of one dataset, not a guarantee. Look at its report before sharing generated data, and follow your organization's rules for sensitive information.

It's a Rust library, a command line tool and a desktop app. It's for personal or internal use: all crates have `publish = false`, and there's no open-source license.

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

To try it with nothing to hand, choose **Try it with sample data**, **Try linked tables** or **Try sequences** on the first screen. All of that data is fictional.

![The first screen, with three fictional sample datasets to try](docs/images/home.png)

To build a double-clickable app in `target/package`, signed for this Mac only:

```
scripts/package-macos.sh
```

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
