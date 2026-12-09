# What Predicts a Mirage Round Win?

A Columbia University STAT UN3108 study of Counter-Terrorist (CT) round-win probabilities in professional Counter-Strike 2. It revisits the probability-estimation step of Xenopoulos, Doraiswamy, and Silva's CS:GO player-action study. [Original paper](https://arxiv.org/html/2011.01324v2) · [中文说明](README.zh-CN.md)

## Course deliverables

- [December 8 presentation PDF](poster/mirage_columbia_presentation.pdf) · [Editable PowerPoint with speaker notes](poster/mirage_columbia_presentation.pptx)
- [Two-page project report](report/group_mirage_2page_report.pdf) · [Results and figures](results/README.md)

## Live demo

Download the live prediction HTML and open it in a browser. It starts at 115 seconds in a held-out FaZe vs The MongolZ round. Select **Run team model** to compute the defender win probability from the recorded snapshot, then advance in five-second steps. The forecast comparison replay shows all three archived model predictions. [Live team-model demo](poster/mirage_live_prediction.html) · [Forecast comparison replay](poster/mirage_replay.html) · [Static fallback](poster/mirage_replay_fallback.pdf)

## Chosen result

Figure 6 of the original paper shows forecasts improving later in rounds. To check that pattern in CS2, we hold the round sample fixed at five times from freeze end to 60 seconds. Equipment ablations follow the paper's Figure 7 observation about equipment value. [Original paper, Section V](https://arxiv.org/html/2011.01324v2#S5) · [Matched timing results](results/mirage_matched_timing_20261207.json)

## Repository contents

| Location | Contents |
| --- | --- |
| [`code/`](code/README.md), [`configs/`](configs/), [`scripts/`](scripts/) | Pipeline, pinned experiment plans and command-line entry points |
| [`data/`](data/README.md), [`docs/`](docs/) | Replay provenance, archive instructions, methodology and audit notes |
| [`results/`](results/README.md) | Compact results, figures and paired intervals |
| [`poster/`](poster/README.md), [`report/`](report/README.md) | Course slides, replay and summary report |

## Re-implementation details

Awpy, Polars, and PyArrow convert replays to five-second snapshots. The scikit-learn logistic baseline uses 47 contemporaneous features. The PyTorch comparisons test a small MLP and Transformers under matched splits. Historical fits train on earlier events and score held-out matches. Singapore Swiss stages 1–3 use two models frozen before the event. Round-weighted log loss is the primary metric, with Brier score and ROC AUC also reported for the frozen comparison. [Methodology and split details](docs/mirage_december_followups.md) · [Replay sources](data/README.md)

## Reproduction

Use Python 3.11+ and the locked environment. The public fixture is a CPU check. The archive commands verify the original data and model hashes and write to new local paths.

```sh
uv sync --frozen --extra dev --extra ml --extra context
uv run --frozen python scripts/download_sample.py
uv run --frozen cs2-parse --demo data/raw/match.dem --source docs/demo_source.json --out data/processed/match --interval 5
uv run --frozen cs2-validate --input data/processed/match
uv run --frozen cs2-build-dataset --manifest configs/phase2.json --out data/datasets/sample_v1
uv run --frozen cs2-train --dataset data/datasets/sample_v1 --out models/sample_v1 --smoke-test
uv run --frozen cs2-predict --model models/sample_v1/model.json --features data/datasets/sample_v1/features.parquet --out models/sample_v1/predicted_all.parquet
uv run --frozen python -m pytest -q
uv run --frozen ruff check code/src scripts tests
```

The fixture download is 347 MB. It should produce 18 rounds and 295 prediction ticks, a JSON model, and a Parquet file of win probabilities. Run with fresh output paths. Install the `temporal` extra on Windows or Linux with a compatible NVIDIA CUDA driver for the archived Transformer studies. Historical V1 scoring uses CPU. The frozen Swiss scorer uses the recorded CUDA environment. [Archived inputs](data/README.md#december-archived-inputs) · [Full experiment commands](docs/mirage_december_followups.md#reproduction)

## Results and insights

| Evaluation | Coverage | Measured result |
| --- | --- | --- |
| Historical out-of-fold | 34 Mirage maps, 776 rounds, 14,166 ticks | On the same 644 rounds, V1 log loss fell from 0.644 at freeze end to 0.421 at 60 s. Removing equipment increased full-round loss by 0.05274. |
| Frozen Singapore Swiss, interim | A separate 34 Mirage maps, 711 rounds, 12,840 ticks | Logistic regression and the primary single-snapshot Transformer scored 0.42352 and 0.42817. The paired 95% interval for the difference includes zero. |

These CS2 results reproduce the direction of the paper's timing result under a fixed sampling grid. [Result tables and comparisons](results/README.md)

## Conclusion

Equipment value is a compact predictor on the historical holdout. Extra weapon counts and the more complex models show uncertain incremental gains. The original Singapore protocol includes playoffs. An opening-specific fit is future work. [Interpretation and limitations](docs/mirage_december_followups.md)

## References

- Xenopoulos, Doraiswamy, and Silva (2020), *Valuing Player Actions in Counter-Strike: Global Offensive*. [Full text](https://arxiv.org/html/2011.01324v2)
- [Replay and software sources](docs/DATA_SOURCES.md) · [Dependencies](pyproject.toml)

## Acknowledgements

Prepared for Applied Deep Learning and AI at Columbia University. OpenAI Codex assisted with implementation, verification and documentation. [Contribution history](https://github.com/Anogdo/cs2-round-win-prediction/commits/main/)

The MIT License covers the original project software and its accompanying documentation. Third-party assets, including the replay data and the map overview, are attributed where used. [License](LICENSE) · [Data sources](docs/DATA_SOURCES.md) · [Demo credits](poster/README.md#demos)
