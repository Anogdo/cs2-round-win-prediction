# Documentation

Start with the [final report](../report/mirage_final_report.pdf) and the [result tables](../results/README.md). The pages below hold the details. Pages marked (中文) are in Chinese.

## Final study

- [December follow-ups](mirage_december_followups.md): ablations, equipment split, Singapore Swiss evaluation and reproduction commands
- [Data sources and attribution](DATA_SOURCES.md) (中文)

## Guides

- [Data preparation](../data/README.md)
- [Parsing and training pipeline](pipeline_guide.zh-CN.md) (中文)
- [Dataset construction and baseline](phase2.md) (中文)
- [Local training monitor](training_ui.md) (中文)
- [Script index](../scripts/README.md)

## Experiment log

| Stage | Notes |
| --- | --- |
| Rio pilot | [Match-level evaluation and causal context](phase2_pilot.md) (中文) |
| Cologne | [Event holdout and calibration](phase2_cologne.md) (中文) |
| Expanded 2026 corpus | [Multi-event training](phase2_expanded_2026.md) (中文) |
| 50-match evaluation | [Fixed-model results](holdout_50_results.md) (中文) · [Match list](holdout_download_list_50.md) (中文) |
| November 17 | [Data audit and model comparison](phase2_mirage_audit_20261117.md) (中文) |
| November 18 | [Historical validation on two more events](mirage_historical_validation_20261118.md) |
| November 21 | [Temporal models, training size, dropout and the Singapore freeze](mirage_temporal_experiment.md) |
| November 29 | [Retraining, grouped and player-level models](../results/mirage_progress_20261129.md) |
| December | [Final follow-ups](mirage_december_followups.md) |

[`demo_source.json`](demo_source.json) records the provenance of the public sample replay and is read by the download script and tests.
