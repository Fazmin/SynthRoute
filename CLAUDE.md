# SynthRoute

A Rust library, CLI and egui desktop app for tabular synthetic data. It is an independent, clean-room implementation of the publicly documented behavior of SDV (Community features), plus new features of our own. Personal or internal use: all crates stay `publish = false`.

## Clean-room rules (mandatory)

**Never access, in any session or subagent:**
- `github.com/sdv-dev/*` source code (SDV, CTGAN, RDT, Copulas, DeepEcho, SDMetrics)
- Forks or mirrors of those repositories
- PyPI packages or sdists of those projects, installed or unpacked
- DeepWiki and any other summary generated from that code

**Do not** install or run SDV for comparison, and do not choose constants or structures because you remember them from that code.

**Allowed:** docs.sdv.dev, the SDV README and LICENSE, academic papers, general statistics and ML literature, docs.rs and crates.io.

**When adding behavior:**
- Record each requirement in `docs/clean-room/SPEC.md`, in our own words, with a citation.
- If the public sources leave a choice open, record it in `docs/clean-room/DECISIONS.md` with its independent basis: literature or an experiment.
- Record anything consulted in `docs/clean-room/SOURCES.md`.
- Paraphrase. Do not paste documentation text into code or docs.

## Pure Rust rule

The library and CLI contain no C, C++, BLAS, libtorch or Python. `rusqlite`'s bundled SQLite is the single exception, confined to `synthroute-store` and `synthroute-app`.

- `scripts/check-purity.sh` enforces this by inspecting the dependency graph.
- Never build with `--all-features`: it would enable ndarray's BLAS option. Keep default features off for faer.
- Fix a purity failure by removing the dependency or feature before reaching for the allowlist.

## Commands

Run all of these before each milestone commit:

```
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo test -p synthroute-cli --features sqlite
scripts/check-purity.sh
```

Use `--release` for anything that trains a neural model. Dev builds of the neural models are slow.

## Layout

| Crate | Responsibility |
|---|---|
| `synthroute-core` | Table, Column, Metadata, errors, Job (progress and cancel), seeded RNG |
| `synthroute-stats` | Distributions, quantile tables, copula math, 1-D variational GMM, PSD repair |
| `synthroute-nn` | Layers, optimizer, gradient penalty, gradient checks |
| `synthroute-eval` | Quality, diagnostic and privacy reports |
| `synthroute` | Transforms, constraints, synthesizers, new features, recipes |
| `synthroute-cli` | Command line interface |
| `synthroute-store` | App database and SQLite import/export (contains C) |
| `synthroute-app` | eframe desktop app |

**`synthroute-eval` depends only on `synthroute-core`.** Do not give it access to transforms or models: it must not share encoding code with what it scores, or an encoder bug can cancel itself out in the score.

## Engineering rules

- **Determinism:** take randomness only from `SynthRng`, keyed by seed, component, step and chunk. No thread-count dependence: use fixed chunks and ordered reduction, never float `.sum()` or `.reduce()` on a rayon iterator. Never derive an order from `HashMap` iteration. The promise is identical results for the same binary and CPU kernel, not across machines.
- **Jobs:** every long-running `fit` and `sample` takes a `Job`, reports progress and honors cancellation.
- **Silent model errors:** each synthesizer needs planted-structure tests with known answers, scored by `synthroute-eval`.
- **Docs:** every library capability must be reachable from the app. Keep `docs/feature-matrix.md` current.
- **Commits:** no attribution lines.
