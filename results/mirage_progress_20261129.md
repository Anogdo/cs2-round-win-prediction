# Mirage experiment progress through November 29, 2026

The three follow-up experiments compare models on matched Mirage snapshots in four rolling historical folds. The 34 evaluation maps contain 14,166 prediction ticks. The 50-map retrospective check uses 20,180 ticks and the locked 47-map fits for the main fold. Those 50 maps had already been observed. Each round receives equal weight. Neural model results average metrics from seeds 42, 7, and 2026. The intervals resample whole matches in 2,000 paired draws.

| Experiment | Main finding | Frozen plan and entry points |
| --- | --- | --- |
| Rolling retraining | At the same two-epoch budget, the small eight-snapshot Transformer had higher 34-map log loss than the single-snapshot model by 0.00757 (95% CI [0.00381, 0.01180]). | [Plan](../configs/mirage_retrain_20261129.json), [fit](../scripts/fit_mirage_retrain.py), [score](../scripts/score_mirage_retrain.py) |
| Grouped models | At 512 optimizer steps, the four-token Transformer had higher 34-map log loss than the single-token Transformer by 0.0108 and the similarly sized grouped MLP by 0.0137. | [Plan](../configs/mirage_grouped_20261129.json), [fit](../scripts/fit_mirage_grouped.py), [score](../scripts/score_mirage_grouped.py) |
| Player-level models | With the same inputs, the player Transformer had higher log loss than the pooled MLP by 0.02280 at 512 steps. With earlier-fold checkpoint selection, the gap was 0.00523 (95% CI [−0.00045, 0.01100]). | [Plan](../configs/mirage_player_20261129.json), [fit](../scripts/fit_mirage_player.py), [score](../scripts/score_mirage_player.py) |

## Player-level comparison

The historical estimates combine four held-out folds. Checkpoint steps come from earlier data. The retrospective column uses the checkpoints locked for the 47-map main fold. Lower log loss is better.

| Model | 34-map outer log loss | 50-map retrospective log loss |
| --- | ---: | ---: |
| V1 logistic regression | 0.44625 | 0.42711 |
| V1 small MLP | **0.44374** | **0.42590** |
| Player-level pooled MLP | 0.44682 | 0.43000 |
| Player-level Transformer | 0.45206 | 0.43475 |

The V1 small MLP had the lowest point estimate in both cohorts. Its paired difference from logistic regression was −0.00252 (95% CI [−0.01065, 0.00539]) on the historical outer folds and −0.00120 (95% CI [−0.00475, 0.00262]) in the retrospective check. Logistic regression remains the baseline. The [results appendix](../report/mirage_results_appendix.pdf) includes the fixed-step comparisons, coordinate ablation, learning curves, and event-level results.

Use the pinned project environment and [archived inputs](../data/README.md#archived-temporal-inputs) when reproducing the runs. The project checks passed with 155 pytest tests and a clean Ruff check.

## Singapore Stage 1

At the November 29 checkpoint, the first intake batch had **10 verified Mirage maps, 195 rounds, and 3,457 prediction ticks**. The [intake manifest](../configs/mirage_singapore_stage1_20261129.json) records the source match identities, expected scores, and replay archive checksums. The [November 21 freeze](mirage_singapore_freeze_20261121.json) covers the 49-map logistic regression and single-snapshot Transformer comparison across the full Major. Bucharest remains held out.

The December update adds [interim scoring on all three Swiss stages](../docs/mirage_december_followups.md#singapore-swiss-stages-13).

## Course materials

The [presentation](../poster/README.md) includes the deck, an offline demo of the verified forecasts, and the speaker script. The [report and appendix](../report/README.md) cover the study design, results, and limitations. Formal author details and the group ID are pending.
