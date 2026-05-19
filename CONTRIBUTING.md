# Contributing to SynthRoute

Thank you for your interest in improving SynthRoute. Whether you are fixing a bug, testing on Linux or Windows, improving the desktop app, or working on models and metrics, contributions are welcome.

By participating in this project, you agree to follow our [Code of Conduct](CODE_OF_CONDUCT.md).

## Ways to contribute

- **Bug reports:** Open an issue describing what you ran, what you expected, and what happened instead. Never include real personal or confidential data in issues—use fictional rows or one of the built-in sample datasets.
- **Platform support:** macOS is currently the primary tested platform. Testing builds, UI rendering, and packaging on Linux and Windows is very helpful.
- **Models, rules, and evaluation:** Improvements to model quality, speed, privacy checks, or constraint handling—backed by planted-structure tests and benchmarks.
- **Desktop app and CLI:** Usability improvements, clearer error messages, accessibility, and documentation.

For larger features or architectural changes, open an issue first to discuss the design before writing a large patch.

## Getting started

You need **Rust 1.99 or later**.

```bash
# Build the workspace
cargo build --release

# Run the desktop app
cargo run --release -p synthroute-app

# Run the CLI
cargo run --release -p synthroute-cli -- --help
```

**Important:** Never build or test with `--all-features`. Doing so enables `ndarray`'s BLAS feature and pulls in native C/Fortran dependencies, breaking the pure-Rust guarantee.

## Architecture and project rules

SynthRoute enforces strict architectural boundaries to keep the tool offline, deterministic, pure Rust, and independently verifiable. Pull requests must preserve all of the following rules:

### 1. Pure Rust and zero networking

- **No network dependencies:** SynthRoute processes sensitive local data. Do not add HTTP clients, telemetry, update checks, or any networking code anywhere in the workspace.
- **No C, C++, BLAS, libtorch, or Python** in `synthroute-core`, `synthroute-stats`, `synthroute-nn`, `synthroute-eval`, `synthroute`, or default `synthroute-cli`.
- **Single exception:** `rusqlite`'s bundled SQLite C library is allowed *only* in `synthroute-store`, `synthroute-app`, and the optional `sqlite` feature on `synthroute-cli`.
- **Unsafe code is denied** across the workspace (`unsafe_code = "deny"`).
- `scripts/check-purity.sh` checks the resolved dependency graph across targets and must pass on every change.

### 2. Independent evaluation (`synthroute-eval`)

| Crate | Responsibility |
|---|---|
| `synthroute-core` | Tables, columns, metadata, errors, `Job` (progress and cancel), `SynthRng`, PII Radar |
| `synthroute-stats` | Distributions, quantile tables, copula math, 1-D variational GMM, PSD matrix repair |
| `synthroute-nn` | Reverse-mode autodiff engine, layers, optimizer, gradient penalty |
| `synthroute-eval` | Quality, diagnostic, sequence, and privacy reports |
| `synthroute` | Transforms, rules/constraints, synthesizers, Arena, Rebalance, Recipes |
| `synthroute-cli` | Command line interface |
| `synthroute-store` | App database and SQLite import/export (contains bundled SQLite C) |
| `synthroute-app` | `eframe` / `egui` desktop app |

- **`synthroute-eval` must depend only on `synthroute-core`.** Never give it access to `synthroute` transforms or models: evaluation must not share encoding code with the models it scores, or an encoding bug can cancel itself out in the score.
- **Planted-structure tests:** Every synthesizer or statistical change needs tests on synthetic inputs with known ground-truth structure, scored through `synthroute-eval`.

### 3. Thread-count-independent determinism

- Take all randomness from `SynthRng`, keyed by seed, component, step, and chunk.
- Do not introduce thread-count dependence: use fixed chunks and ordered reduction rather than non-associative float `.sum()` or `.reduce()` on parallel `rayon` iterators.
- Never derive output order from `HashMap` iteration (use `IndexMap` or explicit sorting).
- Identical inputs, settings, and seed must produce identical rows on the same binary and CPU at any thread count.

### 4. Progress, cancellation, and UI parity

- Every long-running `fit` and `sample` path takes a `Job`, reports progress, and honors cancellation promptly.
- Library capabilities meant for users should be reachable from the desktop app. Keep [docs/feature-matrix.md](docs/feature-matrix.md) updated with the corresponding UI test in `crates/synthroute-app/tests/app_flows.rs`.

### 5. Clean-room and independent implementation

- Implement algorithms from first principles, academic papers, general statistics/ML literature, and publicly documented specifications.
- **Never copy, port, or inspect source code** from BSL-licensed, GPL-licensed, or proprietary synthetic data repositories (such as `sdv-dev/*` repositories, packages, or code-derived summaries).
- When adding or changing model/metric behavior:
  - Record behavioral requirements in `docs/clean-room/SPEC.md` in your own words with citations.
  - Record design choices left open by public literature in `docs/clean-room/DECISIONS.md` with their mathematical or experimental basis.
  - Log papers and references consulted in `docs/clean-room/SOURCES.md`.

## Required checks before opening a pull request

Run all five commands locally and ensure they succeed with zero warnings:

```bash
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo test -p synthroute-cli --features sqlite
scripts/check-purity.sh
```

Use `--release` when running benchmarks or heavy neural-model training checks, as unoptimized dev builds of neural models are much slower.

## Pull request checklist

- [ ] Focused change with a clear description of *why* as well as *what*
- [ ] Tests added or updated (including planted-structure tests for model changes and UI flow tests for app changes)
- [ ] `docs/feature-matrix.md` and `docs/clean-room/*` updated if capabilities or specifications changed
- [ ] All five check commands above pass

## License of contributions

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in SynthRoute shall be licensed under the [Apache License, Version 2.0](LICENSE), without any additional terms or conditions (per Section 5 of the license).
