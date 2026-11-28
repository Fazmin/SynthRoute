# SynthRoute

**Make realistic fake copies of your data tables, on your own computer.**

In the AI era, teams and individuals want to use the full capabilities of modern AI models and assistants on their data, to explore tables, write queries, build pipelines and train models, without compromising sensitive data. Real customer, financial or patient records often can't be pasted into a prompt, shared with an assistant or sent to an external model.

SynthRoute bridges that gap. It studies a table you give it, such as customers, orders, sensor readings or patient visits, and then generates new rows that look and behave like the real ones. The columns, the kinds of values, and the patterns between columns carry over. The people and records don't: the new rows are made up, so you can put AI models to work on realistic data while keeping sensitive records private.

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

**In a hurry?** Quick start, on the Data screen, runs every step with sensible defaults and ends on the scores. It adds the rules Rule Finder suggests too, unless you untick that.

**Not sure which model to use?** The Arena trains several on the same rows and ranks them, scoring each on rows it never saw.

![The Arena screen in dark mode, ranking three models](docs/images/arena.png)

Each run is recorded with its settings, so you can repeat it later and check that it makes exactly the same rows.

## Features

### Made for this app

- **Point-and-click app:** walk through each step on screen, with no code to write. Light and dark themes.
- **Quick start:** one click runs every step with sensible defaults: fake values for personal data, the suggested rules, training, new rows and a score. You can leave the rules out.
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

## How it compares

Most free tools for synthetic tables are Python or R libraries, so you need to write code. The ones with a point-and-click app are mostly paid platforms that run on servers. SynthRoute is a desktop app for single tables, linked tables and sequences that runs on a laptop, with no Python, server, cloud account or GPU.

| Tool | What it is | Runs on your own machines | No-code app | Linked tables | Sequences | Privacy checks | Differential privacy | License and price |
|---|---|---|---|---|---|---|---|---|
| **SynthRoute** | Desktop app, command line and Rust library | Yes, offline | Yes | Yes | Yes | Yes | No | Free, open source (Apache 2.0) |
| [SDV Community](https://docs.sdv.dev/sdv) | Python library | Yes | No | Yes, a few tables | Yes | Yes | No | Free, source-available (BSL 1.1) |
| [SDV Enterprise](https://datacebo.com/pricing/) | Python library | Yes | No | Yes | Yes | Yes | Paid add-on | Paid |
| [MOSTLY AI Synthetic Data SDK](https://github.com/mostly-ai/mostlyai) | Python library | Yes | No | Yes | Yes | Yes | Yes | Free, open source (Apache 2.0) |
| [Synthcity](https://github.com/vanderschaarlab/synthcity) | Python library | Yes | No | No | Yes | Yes | Yes | Free, open source (Apache 2.0) |
| [synthpop](https://cran.r-project.org/package=synthpop) | R package | Yes | No | No | No | Yes | No | Free, open source (GPL) |
| [DataSynthesizer](https://github.com/DataResponsibly/DataSynthesizer) | Python library | Yes | Partly, a separate web app | No | No | No | Yes | Free, open source (MIT) |
| [SmartNoise Synth](https://github.com/opendp/smartnoise-sdk) | Python library | Yes | No | No | No | No | Yes | Free, open source (MIT) |
| [NVIDIA NeMo Safe Synthesizer](https://github.com/NVIDIA-NeMo/Safe-Synthesizer) | Python tool that replaces Gretel | Yes, with a data-center NVIDIA GPU | No | Not stated | Partly | Yes | Yes | Free, open source (Apache 2.0), early release |
| [YData Fabric](https://ydata.ai/) | Platform | Yes, on your servers or cloud | Yes | Yes | Yes | Yes | Not stated | Paid |
| [Tonic](https://www.tonic.ai/) (Structural, Fabricate) | Web platform | Only on the self-hosted paid plan | Yes | Yes | Partly | Yes | Some generators | Paid, with a free tier |
| [Syntho](https://www.syntho.ai/) | Platform | Yes, on your servers | Yes | Yes | Yes | Yes | Not stated | Paid |
| [SAS Data Maker](https://www.sas.com/en_ca/software/data-maker.html), formerly Hazy | Azure app | Partly, in your own Azure account | Yes | Yes | Yes | Yes | Yes | Paid |

### What only SynthRoute does

None of the other tools in the table documents these, as of 10 November 2026. Commercial tools may have more behind a sign-in.

| Only in SynthRoute | The nearest we found elsewhere |
|---|---|
| **A desktop app that works offline** on a laptop, with no Python, server, cloud account or GPU | None. The others are code libraries or server and cloud platforms, or need a data-center GPU |
| **The same rows at any thread count:** the same data, settings and seed give identical rows | Seeds, with no promise about threads |
| **Model Arena:** trains several models, scores each on rows it never saw, and recommends one | Synthcity, and SDV's separate SDGym library, compare models without recommending one |
| **Recipes that check themselves:** rerun a saved run and confirm it made exactly the same rows | MOSTLY AI and NeMo Safe Synthesizer save settings, without checking the output |
| **Next-step tips** that name the weakest columns and pairs, and say what to try | NeMo Safe Synthesizer gives general recommendations, and synthpop shows where the data differ |
| **SQLite import and export** that keep the keys and links between tables | Tonic Fabricate exports to SQLite |
| **A live training chart,** with cancel at any time | MOSTLY AI's platform shows progress, with cancel |

**Not unique, but all in one place.** Rule Finder, PII Radar, the Privacy Audit and Rebalance each have a counterpart in another tool, often a paid one:
- Rule detection is in SDV Enterprise.
- Scanning values for personal data is in Tonic, Syntho and NeMo Safe Synthesizer.
- Privacy checks against held-out rows are in SDV and several platforms.
- Rebalancing is in MOSTLY AI, YData and SDV Enterprise.

SynthRoute has all four in one app on your computer.

### Speed and size

These were measured on an Apple M4 Pro laptop, on the CPU, with the 32,561 rows of the public UCI Adult census data. The other tools weren't run on the same machine, so these aren't head-to-head numbers. Details are in [docs/benchmarks.md](docs/benchmarks.md).

| What | Result |
|---|---|
| Install | One 25 MB app, with no Python, runtime or GPU drivers to install |
| Startup | The command line starts in 3 ms |
| Gaussian copula | Trains in 0.14 s, and makes 100,000 rows in 0.22 s |
| CTGAN, the slowest model | About 4.5 minutes for 300 epochs on 26,049 rows |
| Memory | Under 210 MB for the Gaussian copula, and 634 MB for CTGAN |
| Repeatability | Identical rows on every rerun with the same build and CPU, at any thread count |

### Notes

Checked on 10 November 2026, from each tool's website, docs and license, and from news reports. Products change, so check a tool's own site before you rely on this.

- **Recent changes:** NVIDIA bought Gretel in 2025, and Gretel's cloud service has given way to NeMo Safe Synthesizer. KPMG agreed to buy YData's technology in October 2025. Syntho bought the MOSTLY AI brand in June 2026, and it isn't clear what that means for the MOSTLY AI platform, so only the open-source SDK is listed. Synthcity hasn't had a release since May 2025.
- **Where SynthRoute is behind:** it has no differential privacy, a mathematical privacy guarantee that several others offer. It trains on the CPU only, so neural models on large tables are slow. It's a new project, tested only on macOS, without the track record of the established tools.

## A word of caution

Synthetic data lowers the risk of sharing data, but it doesn't remove it. A model can memorize real rows, especially from small tables or rare cases. SynthRoute's privacy check catches the common signs, and it's an empirical check of one dataset, not a guarantee. Look at its report before sharing generated data, and follow your organization's rules for sensitive information.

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

Before each commit use `--release` for anything that trains a neural model.

## Contributing

Contributions, bug reports and platform testing are welcome. Before opening a pull request, read [CONTRIBUTING.md](CONTRIBUTING.md) for the build checks, crate boundaries and the pure-Rust and clean-room rules. Participation in this project follows the [Code of Conduct](CODE_OF_CONDUCT.md), and security issues can be reported as described in [SECURITY.md](SECURITY.md).

## Citation

If you use SynthRoute in research, benchmarks or a publication, please cite it as:

> Nizam, F. (2026). *SynthRoute: Local Synthetic Tabular Data Generation* (Version 0.1.0) [Computer software]. https://github.com/Fazmin/SynthDataRoute

```bibtex
@software{nizam2026synthroute,
  author  = {Nizam, Fazmin},
  title   = {{SynthRoute}: Local Synthetic Tabular Data Generation},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/Fazmin/SynthDataRoute},
  license = {Apache-2.0}
}
```

For the statistical and machine-learning papers behind the models and metrics implemented in SynthRoute, see [docs/clean-room/SOURCES.md](docs/clean-room/SOURCES.md).

## License

SynthRoute is open source under the [Apache License, Version 2.0](LICENSE).
