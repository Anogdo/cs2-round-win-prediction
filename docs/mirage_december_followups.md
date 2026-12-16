# Mirage follow-ups and Singapore Swiss evaluation

| Evaluation | Mirage maps | Rounds | Prediction ticks |
| --- | ---: | ---: | ---: |
| Historical out-of-fold comparisons | 34 | 776 | 14,166 |
| PGL Major Singapore 2026, Swiss stages 1–3 | 34 | 711 | 12,840 |

These are separate cohorts. The historical comparisons fit logistic regression on four earlier event blocks and assess how features and training weights affect predictions. The Singapore comparison uses two models frozen before the event. [Historical scores](../results/mirage_v1_followups_20261207.json) · [Singapore scores](../results/mirage_singapore_swiss_20261206.json)

## Historical design

Each fold trains on events that ended before its evaluation block. Every held-out tick receives one prediction from the fit for its fold. The models use L2 logistic regression with `C=1.0`, LBFGS, fit-only median imputation and round-weighted standardization. The standard fit and every evaluation give each round equal weight. Winner accuracy assigns a CT win at probability 0.50 or higher and uses the same round weights.

| Historical block | Fit maps | Held-out maps | Held-out rounds |
| --- | ---: | ---: | ---: |
| May (Astana and Atlanta) | 25 | 8 | 185 |
| Cologne | 33 | 14 | 333 |
| BLAST Bounty and Esports World Cup | 47 | 10 | 214 |
| Porto | 57 | 2 | 44 |

The opening slice takes exactly one archived tick at freeze end from each of the 776 5v5 rounds. It uses the models fitted on all training ticks, and each opening has unit scoring weight. An opening-specific fit is future work.

In the tables, Δ is candidate minus reference log loss, so a negative value favors the candidate. Each 95% interval uses 2,000 paired bootstrap draws of whole matches with seed 42.

## Rechecking the paper's timing result

Figure 6 of Xenopoulos, Doraiswamy, and Silva's CS:GO study shows stronger forecasts later in a round. We keep the same 644 historical Mirage rounds with observations at 0, 15, 30, 45 and 60 seconds. V1 log loss falls from 0.64413 at freeze end to 0.42052 at 60 seconds. The paired difference is −0.22360 (95% CI [−0.26641, −0.17883]). The comparison applies to rounds observed at all five times. [Original paper](https://arxiv.org/html/2011.01324v2) · [Exact scores](../results/mirage_matched_timing_20261207.json)

## Training recency

The recency arms multiply each round-equal fit weight by `2**(-age_days / half_life_days)`. Age is measured relative to the latest training match in that fold. Rescaling preserves total training weight, and evaluation continues to weight every round equally. Both half-life estimates have paired intervals that include zero.

| Training weights | Log loss | Δ vs round-equal fit [95% CI] |
| --- | ---: | ---: |
| Round-equal V1 | 0.44625 | Reference |
| 180-day half-life | 0.44634 | +0.00008 [−0.00063, +0.00071] |
| 90-day half-life | 0.44661 | +0.00035 [−0.00107, +0.00160] |

## Feature groups and time interaction

The three ablations remove both side columns and the corresponding differences or derived columns, including the centroid distance for position. The equipment group includes current armor, equipment value, grenades, helmets, defuse kits, and the carried bomb. Cash remains a separate economy feature. The interaction arm adds `(CT alive − T alive) × seconds since freeze end` to all 47 V1 columns. [Ablation figure](../results/figures/mirage-v1-feature-ablation.png)

| Change to V1 | Log loss | Winner accuracy | Δ vs full V1 [95% CI] |
| --- | ---: | ---: | ---: |
| Full V1 | 0.44625 | 76.49% | Reference |
| Remove equipment | 0.49900 | 73.08% | +0.05274 [+0.03633, +0.07037] |
| Remove position | 0.45182 | 76.12% | +0.00556 [+0.00162, +0.00951] |
| Remove health | 0.45016 | 76.02% | +0.00390 [+0.00003, +0.00769] |
| Add alive gap × time | 0.44613 | 76.51% | −0.00012 [−0.00050, +0.00027] |

Removing equipment produced the largest log-loss increase in every fold. The time interaction's paired interval includes zero.

## Equipment value and remaining gear

All arms retain the same 20 non-equipment V1 inputs. The value-only arm adds the two team equipment totals and their CT-minus-T difference. The other-equipment arm adds the remaining 24 equipment columns. [Equipment split figure](../results/figures/mirage-v1-equipment-split.png)

| Equipment inputs | Full-round log loss | Full-round accuracy | 0 s log loss | 0 s accuracy |
| --- | ---: | ---: | ---: | ---: |
| No equipment (20 features) | 0.49900 | 73.08% | 0.67712 | 57.73% |
| Value only (23 features) | 0.44605 | 76.50% | 0.60492 | 64.05% |
| Other equipment only (44 features) | 0.44838 | 76.30% | 0.61606 | 63.66% |
| Full V1 (47 features) | 0.44625 | 76.49% | 0.61520 | 63.02% |

| Contrast | Full-round Δ [95% CI] | 0 s Δ [95% CI] |
| --- | ---: | ---: |
| Value only − no equipment | −0.05294 [−0.07065, −0.03567] | −0.07220 [−0.09899, −0.04477] |
| Other equipment only − no equipment | −0.05061 [−0.06675, −0.03475] | −0.06107 [−0.08483, −0.03739] |
| Full V1 − value only | +0.00020 [−0.00696, +0.00705] | +0.01027 [−0.00259, +0.02229] |

Equipment value alone reached the lowest log-loss point estimate in both slices. Other equipment reduced loss when added on its own, and its incremental intervals with value already included span zero.

## Rifle and AWP composition

The 25-feature candidate adds two CT-minus-T counts to the 23-feature equipment-value baseline. It counts living players holding an `ak47`, `m4`, or `other_rifle` in one column and `awp` in the other. The current primary-weapon categories come from the archived player nodes. Verified sample IDs, player slots, and side counts align with V1 across all four folds, covering 23,405 distinct targets and 187,535 living-player rows.

| Model or contrast | 0 s log loss | 0 s accuracy | Full-round log loss | Full-round accuracy |
| --- | ---: | ---: | ---: | ---: |
| Equipment value (23 features) | 0.60492 | 64.05% | 0.44605 | 76.50% |
| Value and weapon counts (25 features) | 0.60724 | 63.53% | 0.44799 | 75.98% |
| Full V1 reference (47 features) | 0.61520 | 63.02% | 0.44625 | 76.49% |
| 25 minus 23 [95% CI] | +0.00231 [−0.00301, +0.00821] | | +0.00193 [−0.00165, +0.00565] | |

At the primary 0 s slice, the two weapon counts raised the log-loss point estimate and the paired interval includes zero. The full-round result has the same direction and uncertainty.

## Singapore Swiss stages 1–3

The November 21 freeze fits both models on 49 pre-event maps (1,079 rounds and 19,460 ticks). It locks the primary single-snapshot Transformer at seed 42, epoch 1, and dropout 0.10, alongside `C=1.0` logistic regression. Stage identities, published scores and archived input hashes were checked. Singapore is reserved for scoring. The primary contrast is Transformer minus logistic round-weighted log loss, with the same paired match-bootstrap procedure. [Freeze receipt](../results/mirage_singapore_freeze_20261121.json) · [Swiss intake](../configs/mirage_singapore_swiss_20261206.json)

| Swiss stage | Maps | Rounds | Ticks |
| --- | ---: | ---: | ---: |
| Stage 1 | 10 | 195 | 3,457 |
| Stage 2 | 7 | 155 | 2,826 |
| Stage 3 | 17 | 361 | 6,557 |
| Total | **34** | **711** | **12,840** |

| Frozen model | Log loss | Brier score | ROC AUC |
| --- | ---: | ---: | ---: |
| Matched logistic regression | 0.42352 | 0.13983 | 0.87605 |
| Primary single-snapshot Transformer | 0.42817 | 0.14108 | 0.87322 |

The primary difference was **+0.00464** with a paired 95% interval of **[−0.00249, +0.01210]**. This is the interim Swiss readout. The original full-event protocol also includes playoffs. The compact scores include sensitivity checkpoints separately from the primary comparison. [Presentation slide](../poster/archive/mirage_singapore_swiss_interim.pptx) · [Scores by stage and checkpoint](../results/mirage_singapore_swiss_20261206.json)

## Reproduction

From the repository root, use the locked environment and the verified [archived inputs](../data/README.md#december-archived-inputs). The historical fits run on CPU. The Swiss scorer uses the CUDA environment and saved weights specified in the freeze. Each command writes its detailed output to a fresh local directory.

```sh
uv sync --frozen --extra dev --extra ml --extra context --extra temporal
uv run --frozen --no-sync python -m scripts.evaluate_mirage_v1_followups --out runs/mirage_v1_followups_recheck
uv run --frozen --no-sync python -m scripts.score_mirage_course_timing --predictions runs/mirage_v1_followups_recheck/predictions.parquet --out runs/mirage_v1_followups_recheck/matched_timing.json
uv run --frozen --no-sync python -m scripts.evaluate_mirage_singapore_swiss --out runs/mirage_swiss_recheck
```

The historical entry point verifies the archived folds and refits all four sets of comparisons at the same ticks. The Swiss entry point verifies the frozen fits and Stage 1–3 dataset digests before inference. [Historical plan](../configs/mirage_v1_followups_20261207.json) · [Historical evaluator](../scripts/evaluate_mirage_v1_followups.py) · [Swiss scorer](../scripts/evaluate_mirage_singapore_swiss.py)
