# Scripts

Run every command from the repository root, for example `uv run --frozen python -m scripts.score_mirage_course_timing --help`.

The scripts stay in one flat folder on purpose. They import each other as `scripts.<name>`, and archived experiments record source hashes. Moving or renaming a file can break those checks.

## Final report and presentation

| Result | Script |
| --- | --- |
| Matched timing, 0 to 60 s on 644 rounds | [score_mirage_course_timing.py](score_mirage_course_timing.py) |
| Feature ablations, equipment split and weapon counts | [evaluate_mirage_v1_followups.py](evaluate_mirage_v1_followups.py) |
| Small MLP, pooled MLP and player Transformer | [mirage_player_data.py](mirage_player_data.py) → [fit_mirage_player.py](fit_mirage_player.py) → [score_mirage_player.py](score_mirage_player.py) |
| Frozen Singapore Swiss stages 1–3 | [evaluate_mirage_singapore_swiss.py](evaluate_mirage_singapore_swiss.py) |

Commands and required inputs: [December reproduction notes](../docs/mirage_december_followups.md#reproduction).

## Data import and preparation

| Script | Purpose |
| --- | --- |
| [download_sample.py](download_sample.py) | Download the pinned public replay and verify its SHA-256 |
| [import_user_hltv.py](import_user_hltv.py) | Extract and parse pinned Mirage files from HLTV archives |
| [import_holdout_50.py](import_holdout_50.py) | Import the 50-match evaluation batch |
| [import_validation_more.py](import_validation_more.py) | Import additional historical validation matches |
| [import_mirage_train_expansion.py](import_mirage_train_expansion.py) | Import the supplemental training matches |
| [reparse_consistent.py](reparse_consistent.py) | Reparse a corpus with one Awpy version |
| [enrich_corpus.py](enrich_corpus.py), [context_audit_batch.py](context_audit_batch.py) | Add causal context to parsed replays |

## Model experiments

| Experiment | Data and fitting | Scoring and plots |
| --- | --- | --- |
| Matched 34-map comparison | [fit_matched34_transformers.py](fit_matched34_transformers.py), [temporal_seed_sensitivity.py](temporal_seed_sensitivity.py) | `cs2_pipeline.matched34_score` |
| Training duration | [fit_mirage_snapshot_epochs.py](fit_mirage_snapshot_epochs.py) | [score](score_mirage_snapshot_epochs.py), [plot](plot_mirage_snapshot_epochs.py) |
| Training set size | [fit_mirage_train_size.py](fit_mirage_train_size.py) | [score](score_mirage_train_size.py), [plot](plot_mirage_train_size.py) |
| Training expansion and Singapore freeze | [fit_mirage_train_expansion.py](fit_mirage_train_expansion.py) | Included in the fitting script |
| Dropout | [fit_mirage_dropout.py](fit_mirage_dropout.py) | [score](score_mirage_dropout.py), [plot](plot_mirage_dropout.py) |
| Rolling retraining | [fit_mirage_retrain.py](fit_mirage_retrain.py) | [score](score_mirage_retrain.py), [plot](plot_mirage_retrain.R), [replay export](replay_mirage_retrain.py) |
| Grouped attention | [mirage_grouped_data.py](mirage_grouped_data.py), [fit_mirage_grouped.py](fit_mirage_grouped.py) | [score](score_mirage_grouped.py), [plot](plot_mirage_grouped.R) |
| Player-level models | [mirage_player_data.py](mirage_player_data.py), [fit_mirage_player.py](fit_mirage_player.py) | [score](score_mirage_player.py), [plot](plot_mirage_player.R) |
| 50-match holdout | Frozen models | [evaluate](evaluate_holdout_50.py), [error analysis](explore_phase2.py) |

## Audits

| Script | Checks |
| --- | --- |
| [audit_phase2_data.py](audit_phase2_data.py) | Labels, combat windows, identities and context alignment |
| [audit_expanded_data.py](audit_expanded_data.py), [audit_expanded_model.py](audit_expanded_model.py) | Expanded corpus, event split and model metrics |
| [audit_holdout_50.py](audit_holdout_50.py) | 50-match artifacts and scores |
| [audit_cologne.py](audit_cologne.py) | Cologne predictions and source quality |
| [audit_phase2_gpu.py](audit_phase2_gpu.py) | GPU model scores |
| [audit_parser_changes.py](audit_parser_changes.py) | Differences between parser versions |
