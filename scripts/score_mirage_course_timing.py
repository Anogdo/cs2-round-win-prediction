"""Recheck the paper's timing pattern on identical held-out Mirage rounds."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

from cs2_pipeline.temporal_data import ROUND_KEY
from scripts.score_mirage_train_size import interval, match_bootstrap_scores

TIMES = (0, 15, 30, 45, 60)
BOOTSTRAP = {"unit": "match_id", "draws": 2000, "seed": 42, "confidence": 0.95}


def score(path: Path) -> dict:
    frame = pl.read_parquet(path)
    if (frame["match_id"].n_unique(), frame.select(*ROUND_KEY).n_unique(), frame.height) != (
        34, 776, 14166,
    ) or frame["sample_id"].n_unique() != frame.height:
        raise ValueError("Expected the December historical held-out forecasts.")
    at_times = frame.filter(pl.col("elapsed_seconds").is_in(list(map(float, TIMES)))).with_columns(
        pl.col("elapsed_seconds").cast(pl.Int32).cast(pl.String).alias("second")
    )
    columns = [str(second) for second in TIMES]
    wide = (
        at_times.select(*ROUND_KEY, "y_ct_win", "second", "full_v1")
        .pivot(on="second", index=[*ROUND_KEY, "y_ct_win"], values="full_v1")
        .drop_nulls(columns)
        .sort(*ROUND_KEY)
        .with_columns(pl.lit(1.0).alias("round_weight"))
    )
    if not wide.height or wide.select(*ROUND_KEY).n_unique() != wide.height:
        raise ValueError("Expected unique rounds with all five prediction times.")
    points, draws = match_bootstrap_scores(wide, columns, BOOTSTRAP)
    labels = wide["y_ct_win"].to_numpy()
    scores = []
    for time in columns:
        p = wide[time].to_numpy()
        check = log_loss(labels, p)
        if not np.isclose(check, points[time], atol=1e-12, rtol=0):
            raise ValueError("The matched-tick log loss failed its independent check.")
        scores.append(
            {
                "elapsed_seconds": int(time),
                "log_loss": points[time],
                "brier_score": float(brier_score_loss(labels, p)),
                "roc_auc": float(roc_auc_score(labels, p)),
                "accuracy_at_0_5": float(accuracy_score(labels, p >= 0.5)),
                "delta_log_loss_vs_opening": points[time] - points["0"],
                **interval(draws[time] - draws["0"]),
            }
        )
    late = at_times.filter(pl.col("second") == "60").join(
        wide.select(*ROUND_KEY), on=list(ROUND_KEY), how="semi"
    ).with_columns(
        pl.when(pl.col("y_ct_win") == 1).then(pl.col("full_v1")).otherwise(
            1 - pl.col("full_v1")
        ).alias("probability_of_actual_winner")
    )
    example = late.sort("probability_of_actual_winner", "sample_id").select(
        "event", "match_id", "map_id", "round_id", "tick", "ct_alive_count", "t_alive_count",
        "full_v1", "y_ct_win",
    ).row(0, named=True)
    return {
        "scope": "Four historical time folds, from the 34-map, 776-round out-of-fold evaluation",
        "model": "47-column V1 logistic regression",
        "selection": "Keep the same rounds at 0, 15, 30, 45 and 60 seconds after freeze end.",
        "match_count": wide["match_id"].n_unique(),
        "round_count": wide.height,
        "bootstrap": BOOTSTRAP,
        "predictions_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "scores": scores,
        "most_confident_error_at_60_seconds": example,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    results = score(args.predictions)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
