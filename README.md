# What Predicts a Mirage Round Win?

Haonan Gong · Columbia University, STAT UN3108 Applied Deep Learning and AI, Fall 2026 · [中文说明](README.zh-CN.md)

We estimate the probability that the defending side (CT) wins a round in professional Counter-Strike 2 on Mirage. We then ask which state features contribute most at a common forecast tick. The project revisits the probability-estimation step of Xenopoulos, Doraiswamy, and Silva, *Valuing Player Actions in Counter-Strike: Global Offensive* ([arXiv:2011.01324](https://arxiv.org/html/2011.01324v2)).

## Final deliverables

| Deliverable | Files |
| --- | --- |
| Final report (2 pages) | [PDF](report/mirage_final_report.pdf) |
| Final presentation (December 8, 10 slides) | [PDF](poster/mirage_columbia_presentation.pdf) · [PowerPoint with speaker notes](poster/mirage_columbia_presentation.pptx) |
| Live demo | [Team-model demo](poster/mirage_live_prediction.html) · [Three-model forecast replay](poster/mirage_replay.html) · [Static fallback](poster/mirage_replay_fallback.pdf) |
| Results | [Result tables and figures](results/README.md) · [December analysis and reproduction](docs/mirage_december_followups.md) |

To use the demos, download the HTML files and open them in a browser. Both start 115 seconds into round 9 of the held-out FaZe vs. The MongolZ match (BLAST Bounty). Select **Run team model** to compute the logistic forecast from the recorded snapshot, then step forward five seconds at a time.

## Chosen result

Figure 6 in Section V-B of the original paper shows that log loss and Brier score improve as a round develops. Model reliability therefore depends on when a forecast is made. We check whether that timing pattern holds in CS2. Every round is scored at all five timestamps, so a changing set of rounds cannot explain the comparison.

The paper's Figure 7 also reports high equipment-value importance. That result motivates our group ablation and the equipment-value split. The paper measures importance by tree split gain. We instead measure the increase in held-out loss after refitting with fewer inputs.

## Methodology

- **Data.** [Awpy 3.3.0](https://awpy.readthedocs.io/) parses professional replays attributed to OpenCS2 and HLTV into snapshots taken every five seconds of play. [Replay sources](docs/DATA_SOURCES.md) · [Data guide](data/README.md)
- **Outcome.** Whether the defending side (CT) wins the round.
- **V1 baseline.** L2 logistic regression (C = 1) on 47 features available at each snapshot: time, alive counts, health, equipment and player-position summaries. Median imputation and scaling are fit on the training partition only.
- **Neural models.** The small MLP uses the same V1 features. The pooled MLP adds living-player inputs and summarizes player embeddings by team with their mean and maximum. The player Transformer applies self-attention to the player tokens and a round token initialized from V1 features, then predicts from the round token.
- **Splits.** Each historical block is fit on earlier events and scored on later held-out matches. Each round carries one unit of weight, divided across its prediction ticks.
- **Metrics.** Round-weighted log loss (primary), winner accuracy at a 0.50 threshold, and, for the timing analysis, Brier score. Intervals use 2,000 paired whole-match bootstrap resamples.

| Evaluation | Maps | Rounds | Ticks |
| --- | ---: | ---: | ---: |
| Historical holdout | 34 | 776 | 14,166 |
| Singapore Major, Swiss stages 1–3 (models frozen November 21) | 34 | 711 | 12,840 |

The two cohorts contain different matches.

## Results

### Forecasts improve as the round progresses

On the same 644 historical held-out rounds, V1 log loss falls from 0.644 at freeze end to 0.421 at 60 s. [Exact metrics](results/mirage_matched_timing_20261207.json)

| Seconds since freeze end | 0 | 15 | 30 | 45 | 60 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Log loss | 0.644 | 0.615 | 0.573 | 0.504 | 0.421 |
| Brier score | 0.228 | 0.215 | 0.198 | 0.172 | 0.139 |
| Accuracy | 59.8% | 63.7% | 67.7% | 73.1% | 80.0% |

The 60 s minus freeze-end difference is −0.224 (paired 95% CI [−0.266, −0.179]). Both loss metrics move in the direction reported in Figure 6 of the paper, despite differences in game version, map coverage and sampling. Rounds that ended before 60 s are excluded, so the trend applies only to rounds observed at all five times.

### Equipment drives the largest ablation effect

Each row refits V1 without one feature group (full model: 0.44625). Cash stays in the model as an economy feature when equipment is removed. [Ablation figure](results/figures/mirage-v1-feature-ablation.png)

| Group removed | Δ log loss | 95% CI |
| --- | ---: | ---: |
| Equipment | +0.05274 | [+0.03633, +0.07037] |
| Player positions | +0.00556 | [+0.00162, +0.00951] |
| Health | +0.00390 | [+0.00003, +0.00769] |

On all 776 round openings (all ten players alive), equipment value alone scores 0.60492, compared with 0.67712 with no equipment information. With value present, adding the remaining equipment changes loss by +0.01027 (95% CI [−0.00259, +0.02229]). Adding the CT-minus-T rifle and AWP counts changes it by +0.00231 (95% CI [−0.00301, +0.00821]). Both intervals include zero. [Equipment split figure](results/figures/mirage-v1-equipment-split.png)

### More complex models show uncertain benefit

| Comparison | Log loss | Paired Δ [95% CI] |
| --- | --- | ---: |
| Historical: small MLP vs. logistic regression | 0.44374 vs. 0.44625 | −0.00252 [−0.01065, +0.00539] |
| Historical: player Transformer vs. pooled MLP | — | +0.00523 [−0.00045, +0.01100] |
| Singapore Swiss 1–3: Transformer vs. logistic regression | 0.42817 vs. 0.42352 | +0.00464 [−0.00249, +0.01210] |

For the Singapore evaluation, logistic regression and a single-snapshot Transformer were fit on 49 maps and frozen on November 21. The original event protocol also includes playoffs. [Swiss scores](results/mirage_singapore_swiss_20261206.json) · [Freeze receipt](results/mirage_singapore_freeze_20261121.json)

### Replay and error analysis

In the FaZe replay, all three models raise their estimates after the last T falls while the bomb remains planted. The most confident 60 s error in the matched timing set comes from the Cologne Major: V1 gives the CT side a 97.9% chance to win with five CTs and four Ts alive, and the T side wins. Individual examples help inspect forecast updates but do not estimate average model quality.

## Conclusions and future work

- The clearest gains came from informative match state. Equipment value and round time are practical, compact predictors. The simple logistic model is a strong baseline.
- Matching samples, training windows and round weights matters because snapshots from the same match share context. Checking identities against replay manifests and keeping the prospective evaluation separate made the results easier to audit.
- These results cover professional Mirage and the available equipment and positional summaries. Next steps are a model fit specifically at freeze end, tests on new events and other maps, and more spatial context.
- Round-level forecasts could be extended to match-win probabilities and checked for calibration on unseen matches. An out-of-sample backtest with executable prediction-market quotes (for example on Kalshi) could then test whether gaps between model and market prices give positive returns after fees and realistic delays. This is proposed research, not a tested strategy.

## Repository layout

| Location | Contents |
| --- | --- |
| [`report/`](report/README.md) | Final report; earlier drafts in `report/archive/` |
| [`poster/`](poster/README.md) | Final presentation and browser demos; rehearsal materials in `poster/archive/` |
| [`results/`](results/README.md) | Compact result files, figures and paired intervals |
| [`code/`](code/README.md) | `cs2_pipeline` package: parsing, validation, features, models, scoring |
| [`scripts/`](scripts/README.md) | Import, fitting, scoring, plotting and audit commands, indexed by purpose |
| [`configs/`](configs/) | Pinned data manifests and evaluation plans |
| [`docs/`](docs/README.md) | Methodology, guides and the experiment log by stage |
| [`reports/`](reports/) | Machine-readable audits from the October–November experiments |
| [`data/`](data/README.md) | Data preparation guide (replays and generated data are not committed) |
| [`tests/`](tests/) | Unit and integration tests |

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

The fixture download is 347 MB. It should produce 18 rounds and 295 prediction ticks, a JSON model, and a Parquet file of win probabilities. Use fresh output paths for each run. The archived Transformer studies need the `temporal` extra on Windows or Linux with a compatible NVIDIA CUDA driver. Historical V1 scoring runs on CPU. [Archived inputs](data/README.md#december-archived-inputs) · [Full experiment commands](docs/mirage_december_followups.md#reproduction)

## References

1. P. Xenopoulos, H. Doraiswamy, and C. Silva, "Valuing Player Actions in Counter-Strike: Global Offensive," [arXiv:2011.01324](https://arxiv.org/abs/2011.01324), 2020.
2. Awpy contributors, [Awpy](https://awpy.readthedocs.io/), version 3.3.0.
3. OpenCS2 / blanchon, HLTV CS2 Demos Dataset. See [data sources](docs/DATA_SOURCES.md).
4. HLTV, professional match demos and scores. See [data sources](docs/DATA_SOURCES.md).
5. scikit-learn and PyTorch. See the [pinned environment](pyproject.toml).

## Acknowledgements

Prepared for Applied Deep Learning and AI at Columbia University. OpenAI Codex assisted with implementation, testing and documentation. Claude (Anthropic) assisted with organizing this GitHub repository around the final report and presentation.

The MIT License covers the original project software and documentation. Third-party assets, including the replay data and the map overview, are attributed where used. [License](LICENSE) · [Data sources](docs/DATA_SOURCES.md) · [Demo credits](poster/README.md#demos)
