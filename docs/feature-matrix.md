# Feature matrix

Every library capability, where it appears in the app, and the test that covers it. Each row names a passing UI test, and a test of its own checks that this stays true. `app_flows` is `crates/synthroute-app/tests/app_flows.rs`.

| Capability | Screen | UI test |
|---|---|---|
| Load CSV files | Data | `moved_and_changed_files_are_reported_when_a_project_reopens` |
| Sample datasets | Home, Data | `milestone_gate_the_whole_route_works_in_both_themes` |
| Quick Start, adding Rule Finder's suggestions | Data | `quick_start_runs_the_route_and_lands_on_the_scores` |
| Quick Start without suggested rules, a remembered choice | Data | `quick_start_can_leave_out_suggested_rules_and_remembers_the_choice` |
| Quick Start never adds a rule twice | Data | `quick_start_adds_each_suggested_rule_once` |
| Projects: open, rename, delete | Home | `projects_can_be_renamed_and_deleted_with_a_confirmation` |
| Detect metadata | Data (runs on load) | `milestone_gate_the_whole_route_works_in_both_themes` |
| PII Radar | Data | `milestone_gate_the_whole_route_works_in_both_themes` |
| Fake and pseudo-anonymized values | Data, Train | `sensitive_columns_get_fake_values_and_can_keep_their_repeats` |
| Column types, keys | Schema | `milestone_gate_the_whole_route_works_in_both_themes` |
| Metadata files: load and save | Schema | `metadata_files_and_every_export_write_what_the_screen_shows` |
| Rule Finder | Rules | `milestone_gate_the_whole_route_works_in_both_themes` |
| Predefined rules: all six kinds | Rules | `every_kind_of_rule_can_be_added_on_the_rules_screen_and_holds` |
| Gaussian copula | Train | `milestone_gate_the_whole_route_works_in_both_themes` |
| Column shapes and category encodings | Train | `shapes_and_encodings_set_per_column_reach_the_model` |
| TVAE, with a live loss chart | Train | `milestone_gate_a_neural_model_trains_from_the_app` |
| Cancelling long training | Train | `the_loss_chart_appears_during_training_and_cancelling_leaves_no_model` |
| CTGAN and CopulaGAN | Train | `milestone_gate_gan_models_train_from_the_app` |
| Settings that can't work get a reason | Train | `a_batch_the_pack_size_cannot_divide_blocks_training_and_says_why` |
| PAR, with context and sequence scores | Schema, Train, Generate, Evaluate | `milestone_gate_sequences_work_from_start_to_finish` |
| Linked tables (HMA) | Data, Schema, Train, Generate, Evaluate | `milestone_gate_linked_tables_work_from_start_to_finish` |
| Save and load models | Train, reopening a project | `a_project_reopens_with_its_schema_rules_model_and_rows` |
| Sampling | Generate | `milestone_gate_the_whole_route_works_in_both_themes` |
| Conditional sampling | Generate | `fixed_values_limit_the_generated_rows_and_charts_follow` |
| Rebalance | Generate | `rebalancing_changes_the_generated_shares` |
| Exports: CSV, SQLite, model, report | Generate, Train, Evaluate | `metadata_files_and_every_export_write_what_the_screen_shows` |
| Quality, diagnostic, Privacy Audit | Evaluate | `milestone_gate_the_whole_route_works_in_both_themes` |
| Comparison charts and pair grid | Evaluate | `fixed_values_limit_the_generated_rows_and_charts_follow` |
| Model Arena | Arena | `milestone_gate_the_arena_compares_models_and_its_pick_can_be_used` |
| Recipes and lineage, rerun | History | `milestone_gate_a_run_from_history_repeats_to_the_same_rows` |
| SQLite import and export | Data, Generate | `milestone_gate_a_sqlite_database_loads_with_its_keys_and_exports_with_them` |
| Run history | History | `history_records_each_step` |
| Themes | Settings | `the_theme_choice_is_remembered` |
| Worker threads and starting seed | Settings | `settings_are_remembered_and_set_a_new_project_s_seed` |

**Library only, by design:**

- Custom rules written in Rust (`CustomConstraint`). They're code, so the app offers comparison rules instead, which cover the same simple cases.

**Measured training time,** on an Apple M4 Pro with 100,000 rows and 20 columns, at the documented 300 epochs. TVAE took about 3 minutes and CTGAN about 12 on 4 threads, and 5 and 23 minutes on one. CTGAN gains nothing past 4 threads. Wider tables take longer.

**Known gaps:**

- PAR doesn't use rules, and says so on the Train screen. Sequences have no holdout set yet, for the same reason as linked tables.

- Linked tables are audited without a holdout set, so the app can't test them for memorized rows. The audit says so on screen. Splitting linked tables needs parents and their children kept together.
