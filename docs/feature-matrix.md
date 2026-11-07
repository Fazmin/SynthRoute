# Feature matrix

Every library capability, where it appears in the app, and the test that covers it. Each row needs a passing UI test before the project is done. `app_flows` is `crates/synthroute-app/tests/app_flows.rs`.

| Capability | Screen | UI test |
|---|---|---|
| Load CSV files | Data | `moved_and_changed_files_are_reported_when_a_project_reopens` |
| Sample dataset | Home, Data | `milestone_gate_the_whole_route_works_in_both_themes` |
| Detect metadata | Data (runs on load) | `milestone_gate_the_whole_route_works_in_both_themes` |
| PII Radar | Data | `milestone_gate_the_whole_route_works_in_both_themes` |
| Column types, keys | Schema | `milestone_gate_the_whole_route_works_in_both_themes` |
| Rule Finder | Rules | `milestone_gate_the_whole_route_works_in_both_themes` |
| Predefined rules | Rules | Pending at milestone 11 |
| Gaussian copula | Train | `milestone_gate_the_whole_route_works_in_both_themes` |
| TVAE, with a live loss chart | Train | `milestone_gate_a_neural_model_trains_from_the_app` |
| CTGAN and CopulaGAN | Train | `milestone_gate_gan_models_train_from_the_app` |
| PAR, with context and sequence scores | Schema, Train, Generate, Evaluate | `milestone_gate_sequences_work_from_start_to_finish` |
| Save and load models | Train, reopening a project | `a_project_reopens_with_its_schema_rules_model_and_rows` |
| Linked tables (HMA) | Data, Schema, Train, Generate, Evaluate | `milestone_gate_linked_tables_work_from_start_to_finish` |
| Sampling | Generate | `milestone_gate_the_whole_route_works_in_both_themes` |
| Conditional sampling | Generate | Pending at milestone 11 |
| Quality, diagnostic, Privacy Audit | Evaluate | `milestone_gate_the_whole_route_works_in_both_themes` |
| Model Arena | Arena | `milestone_gate_the_arena_compares_models_and_its_pick_can_be_used` |
| Rebalance | Generate | `rebalancing_changes_the_generated_shares` |
| Recipes and lineage, rerun | History | `milestone_gate_a_run_from_history_repeats_to_the_same_rows` |
| SQLite import and export | Data, Generate | `milestone_gate_a_sqlite_database_loads_with_its_keys_and_exports_with_them` |
| Run history | History | `history_records_each_step` |
| Themes | Settings | `the_theme_choice_is_remembered` |

**Library only, by design:**

- Custom rules written in Rust (`CustomConstraint`). They're code, so the app offers comparison rules instead, which cover the same simple cases.

**Measured training time,** on an Apple M4 Pro with 100,000 rows and 20 columns, at the documented 300 epochs. TVAE took about 3 minutes and CTGAN about 12 on 4 threads, and 5 and 23 minutes on one. CTGAN gains nothing past 4 threads. Wider tables take longer.

**Known gaps:**

- PAR doesn't use rules, and says so on the Train screen. Sequences have no holdout set yet, for the same reason as linked tables.

- Linked tables are audited without a holdout set, so the app can't test them for memorized rows. The audit says so on screen. Splitting linked tables needs parents and their children kept together.
