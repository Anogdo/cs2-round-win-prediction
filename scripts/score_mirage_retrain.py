"""Score aligned Mirage probabilities without accessing training or reserved data."""

from __future__ import annotations

from statistics import fmean
from typing import Any

import numpy as np
import polars as pl
from sklearn.metrics import brier_score_loss, roc_auc_score

from cs2_pipeline.phase2_compare import counts
from cs2_pipeline.schema import PipelineError
from scripts.score_mirage_train_size import interval, match_bootstrap_scores

SCHEDULES = ("selected", "epoch_1", "epoch_2")


def probability_column(model: str, seed: int, schedule: str) -> str:
    return f"{model}__{seed}__{schedule}"


def score_cohort(
    frame: pl.DataFrame, plan: dict[str, Any], cohort: str, event: str = "all"
) -> tuple[list[dict], list[dict]]:
    if frame["sample_id"].n_unique() != frame.height:
        raise PipelineError(f"Repeated scoring targets in {cohort}/{event}.")
    if not np.isclose(frame["round_weight"].sum(), counts(frame)["rounds"], atol=1e-10):
        raise PipelineError(f"Expected one weight per recorded round in {cohort}/{event}.")
    columns = ["logistic", *(name for name in frame.columns if "__" in name)]
    arms = list(dict.fromkeys(name.split("__")[0] for name in columns[1:]))
    seeds = plan["seeds"]
    points, draws = match_bootstrap_scores(frame, columns, plan["bootstrap"])
    y, w = frame["y_ct_win"].to_numpy(), frame["round_weight"].to_numpy()
    auc = frame["y_ct_win"].n_unique() == 2
    by_column = {}
    for name in columns:
        p = frame[name].to_numpy()
        by_column[name] = {
            "log_loss": points[name],
            "brier_score": float(brier_score_loss(y, p, sample_weight=w)),
            "roc_auc": float(roc_auc_score(y, p, sample_weight=w)) if auc else None,
        }
    matches = frame["match_id"].n_unique()
    base = {
        "cohort": cohort,
        "event": event,
        "matches": matches,
        "rounds": counts(frame)["rounds"],
        "samples": frame.height,
    }

    def ci(delta: np.ndarray) -> dict[str, float | None]:
        if matches < 2:
            return {"ci95_low": None, "ci95_high": None}
        return interval(delta)

    scores = [
        {
            **base,
            "model": "logistic",
            "seed": "deterministic",
            "schedule": "all",
            **by_column["logistic"],
            "delta_vs_logistic": 0.0,
            **ci(np.zeros_like(draws["logistic"])),
        }
    ]
    contrasts = []

    def names(model: str, schedule: str, seed: int | None) -> list[str]:
        return [probability_column(model, s, schedule) for s in (seeds if seed is None else [seed])]

    def mean_draws(group: list[str]) -> np.ndarray:
        return np.mean([draws[name] for name in group], axis=0)

    def mean_metric(group: list[str], metric: str) -> float | None:
        values = [by_column[name][metric] for name in group]
        return None if any(value is None for value in values) else fmean(values)

    pairs = (
        ("history_minus_current", "small8", "small1"),
        ("small_minus_original", "small1", "original1"),
        ("dropout20_minus10", "small1_d20", "small1"),
        ("attention_minus_history_mlp", "small8", "mlp8"),
    )

    def add_contrast(
        comparison: str, model: str, schedule: str, label: str, left: list[str], right: list[str]
    ) -> None:
        contrasts.append(
            {
                **base,
                "comparison": comparison,
                "model": model,
                "seed": label,
                "schedule": schedule,
                "delta_log_loss": fmean(points[name] for name in left)
                - fmean(points[name] for name in right),
                **ci(mean_draws(left) - mean_draws(right)),
            }
        )

    for seed in [*seeds, None]:
        label = str(seed) if seed is not None else "mean"
        for schedule in SCHEDULES:
            for arm in arms:
                group = names(arm, schedule, seed)
                average = {metric: mean_metric(group, metric) for metric in by_column["logistic"]}
                scores.append(
                    {
                        **base,
                        "model": arm,
                        "seed": label,
                        "schedule": schedule,
                        **average,
                        "delta_vs_logistic": average["log_loss"] - points["logistic"],
                        **ci(mean_draws(group) - draws["logistic"]),
                    }
                )
            for comparison, left, right in pairs:
                if left in arms and right in arms:
                    add_contrast(
                        comparison,
                        left,
                        schedule,
                        label,
                        names(left, schedule, seed),
                        names(right, schedule, seed),
                    )
        for arm in arms:
            for schedule in ("epoch_2", "selected"):
                add_contrast(
                    f"{schedule}_minus_epoch_1",
                    arm,
                    schedule,
                    label,
                    names(arm, schedule, seed),
                    names(arm, "epoch_1", seed),
                )
    return scores, contrasts


def score_groups(
    cohorts: dict[str, pl.DataFrame], plan: dict[str, Any]
) -> tuple[pl.DataFrame, pl.DataFrame]:
    scores, contrasts = [], []
    for cohort, frame in cohorts.items():
        groups = {group["event"][0]: group for group in frame.partition_by("event")}
        for event, rows in {"all": frame, **dict(sorted(groups.items()))}.items():
            new_scores, new_contrasts = score_cohort(rows, plan, cohort, event)
            scores.extend(new_scores)
            contrasts.extend(new_contrasts)
    return pl.DataFrame(scores), pl.DataFrame(contrasts)


def history_gate(contrasts: pl.DataFrame, plan: dict[str, Any]) -> dict[str, Any]:
    history = contrasts.filter(
        (pl.col("comparison") == "history_minus_current") & (pl.col("event") == "all")
    )
    fixed = history.filter(pl.col("schedule") == f"epoch_{plan['history_gate']['fixed_epoch']}")
    means = fixed.filter(pl.col("seed") == "mean")
    fold_results = {
        name: means.filter(pl.col("cohort") == name)["delta_log_loss"].item()
        for name in (fold["name"] for fold in plan["folds"])
    }
    pooled = means.filter(pl.col("cohort") == "rolling").row(0, named=True)
    pooled_seeds = fixed.filter((pl.col("cohort") == "rolling") & (pl.col("seed") != "mean"))
    selected = history.filter(
        (pl.col("schedule") == "selected")
        & (pl.col("cohort") == "rolling")
        & (pl.col("seed") == "mean")
    )["delta_log_loss"].item()
    criteria = {
        "primary_fold_improves": fold_results[plan["primary_fold"]] < 0,
        "enough_folds_improve": sum(value < 0 for value in fold_results.values())
        >= plan["history_gate"]["minimum_improving_folds"],
        "all_pooled_seeds_improve": bool((pooled_seeds["delta_log_loss"] < 0).all()),
        "pooled_ci_below_zero": pooled["ci95_high"] < 0,
        "pooled_selected_improves": selected < 0,
    }
    return {
        "train_history_mlp": all(criteria.values()),
        "criteria": criteria,
        "fixed_fold_means": fold_results,
        "fixed_pooled_mean": pooled,
        "fixed_pooled_seeds": pooled_seeds.to_dicts(),
        "selected_pooled_mean_delta": selected,
    }
