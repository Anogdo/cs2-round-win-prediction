"""Reproduce the matched V1 feature and training-weight follow-ups on historical Mirage folds."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from threadpoolctl import threadpool_limits

from cs2_pipeline.dataset import write_json
from cs2_pipeline.features import PRIMARY_GROUPS, feature_columns
from cs2_pipeline.parse import sha256_file
from cs2_pipeline.phase2_compare import counts
from cs2_pipeline.phase2_data import ROOT
from cs2_pipeline.phase2_temporal import (
    fit_logistic,
    fit_preprocessing,
    logistic_predict,
    transform,
)
from cs2_pipeline.schema import PipelineError
from cs2_pipeline.temporal_data import ELAPSED, ROUND_KEY
from scripts.fit_matched34_transformers import read_json
from scripts.fit_mirage_retrain import load_folds, recording_roster
from scripts.fit_mirage_snapshot_epochs import target_index, verify_hashes, write_parquet
from scripts.score_mirage_train_size import interval, match_bootstrap_scores

PLAN = ROOT / "configs/mirage_v1_followups_20261207.json"
FULL = "full_v1"
NONE = "without_equipment"
VALUE = "equipment_value_only"
OTHER = "other_equipment_only"
WEAPONS = "equipment_value_plus_weapons"
INTERACTION = "with_time_interaction"
COUNT_COLS = ("ct_alive_count", "t_alive_count")
WEAPON_COLS = ("ct_minus_t_alive_rifle_count", "ct_minus_t_alive_awp_count")
EXTRA = ("alive_difference_x_elapsed_seconds", *WEAPON_COLS)
OPENING_ARMS = (NONE, VALUE, OTHER, WEAPONS, FULL)


def side_columns(metrics: tuple[str, ...]) -> list[str]:
    return [f"{side}_{metric}" for metric in metrics for side in ("ct", "t", "ct_minus_t")]


def model_columns(half_lives: list[int]) -> dict[str, list[str]]:
    v1 = feature_columns(1)
    value = side_columns(("alive_equipment_value_sum",))
    other = side_columns(
        (
            "alive_armor_sum",
            "alive_smoke_grenades_sum",
            "alive_flashbangs_sum",
            "alive_he_grenades_sum",
            "alive_fire_grenades_sum",
            "alive_has_helmet_sum",
            "alive_has_defuser_sum",
            "alive_has_bomb_sum",
        )
    )
    groups = {
        "without_health": side_columns(("alive_health_sum",)),
        NONE: [*value, *other],
        "without_position": [
            *side_columns(("alive_x_mean", "alive_y_mean", "alive_z_mean")),
            "alive_centroid_distance_xy",
        ],
    }
    controls = [ELAPSED, *side_columns(("alive_count", "alive_money_sum"))]
    if sorted(v1) != sorted([*controls, *(name for group in groups.values() for name in group)]):
        raise PipelineError("The feature groups must cover the exact 47-column V1 specification.")
    kept = {arm: [key for key in v1 if key not in group] for arm, group in groups.items()}
    value_only = [key for key in v1 if key not in other]
    return {
        FULL: v1,
        **kept,
        INTERACTION: [*v1, EXTRA[0]],
        VALUE: value_only,
        OTHER: [key for key in v1 if key not in value],
        WEAPONS: [*value_only, *WEAPON_COLS],
        **{f"half_life_{days}d": v1 for days in half_lives},
    }


def weapon_counts(folds: dict, plan: dict) -> pl.DataFrame:
    expected = pl.concat(
        [part.select("sample_id", *COUNT_COLS) for pair in folds.values() for part in pair]
    ).unique()
    nodes = pl.read_parquet(
        ROOT / plan["player_nodes"], columns=["sample_id", "side", "slot", "primary_category"]
    ).join(expected.select("sample_id"), on="sample_id", how="semi")
    categories = set(PRIMARY_GROUPS) - {"unknown"}
    valid = pl.all_horizontal(
        pl.col("side").is_in(["CT", "T"]),
        pl.col("slot").is_not_null(),
        pl.col("primary_category").is_in(categories),
    ).fill_null(False)
    if nodes.filter(~valid).height:
        raise PipelineError("A living player is missing a side, slot or known primary category.")
    rifle = pl.col("primary_category").is_in(plan["rifle_categories"])
    awp = pl.col("primary_category") == plan["awp_category"]
    ct, t = pl.col("side") == "CT", pl.col("side") == "T"
    counts_by_sample = nodes.group_by("sample_id").agg(
        ct.sum().alias("ct_nodes"),
        t.sum().alias("t_nodes"),
        pl.len().alias("players"),
        pl.col("slot").n_unique().alias("unique_slots"),
        pl.col("slot").min().alias("first_slot"),
        pl.col("slot").max().alias("last_slot"),
        ((ct & rifle).sum().cast(pl.Int8) - (t & rifle).sum().cast(pl.Int8)).alias(WEAPON_COLS[0]),
        ((ct & awp).sum().cast(pl.Int8) - (t & awp).sum().cast(pl.Int8)).alias(WEAPON_COLS[1]),
    )
    verified = expected.join(counts_by_sample, on="sample_id", how="left", validate="1:1")
    consistent = pl.all_horizontal(
        pl.col("ct_nodes") == pl.col(COUNT_COLS[0]),
        pl.col("t_nodes") == pl.col(COUNT_COLS[1]),
        pl.col("players") == pl.col("unique_slots"),
        pl.col("first_slot") == 0,
        pl.col("last_slot") + 1 == pl.col("players"),
    ).fill_null(False)
    if verified.filter(~consistent).height:
        raise PipelineError("A target has missing, repeated or mismatched living-player nodes.")
    return verified.select("sample_id", "players", *WEAPON_COLS)


def augment(frame: pl.DataFrame, weapons: pl.DataFrame, base: np.ndarray) -> np.ndarray:
    aligned = frame.select("sample_id").join(
        weapons, on="sample_id", how="left", maintain_order="left", validate="1:1"
    )
    weapons_only = aligned.select(*WEAPON_COLS).to_numpy()
    time_product = (frame["ct_minus_t_alive_count"] * frame[ELAPSED]).to_numpy()
    values = np.column_stack((base, time_product, weapons_only))
    if not aligned["sample_id"].equals(frame["sample_id"]) or not np.isfinite(values).all():
        raise PipelineError("Missing or misaligned weapon-count or time inputs.")
    return values


def recency_predictions(
    fit: pl.DataFrame,
    train: np.ndarray,
    valid: np.ndarray,
    weights: np.ndarray,
    days: int,
    historical: dict,
) -> np.ndarray:
    dates = np.asarray(fit["match_date"].to_list(), dtype="datetime64[D]")
    if np.isnat(dates).any():
        raise PipelineError("Recency fit contains an unknown training date.")
    age = (dates.max() - dates).astype(np.int64)
    weighted = weights * np.exp2(-age / days)
    weighted *= weights.sum() / weighted.sum()
    model = LogisticRegression(
        C=historical["logistic_c"],
        max_iter=2000,
        solver="lbfgs",
        random_state=historical["training"]["seed"],
    )
    model.fit(train, fit["y_ct_win"].to_numpy(), sample_weight=weighted)
    if model.n_iter_[0] >= model.max_iter:
        raise PipelineError(f"The {days}-day fit failed to converge.")
    return model.predict_proba(valid)[:, 1]


def fit_fold(
    fit: pl.DataFrame,
    test: pl.DataFrame,
    weapons: pl.DataFrame,
    columns: dict,
    historical: dict,
    half_lives: list[int],
) -> dict[str, np.ndarray]:
    pre = fit_preprocessing(fit)
    weights = target_index(fit)["round_weight"].to_numpy()
    train = augment(fit, weapons, transform(fit, pre))
    valid = augment(test, weapons, transform(test, pre))
    v1_count = len(pre["columns"])
    raw = train[:, v1_count:]
    mean = np.average(raw, axis=0, weights=weights)
    scale = np.sqrt(np.average((raw - mean) ** 2, axis=0, weights=weights))
    scale[scale == 0] = 1.0
    train[:, v1_count:] = (raw - mean) / scale
    valid[:, v1_count:] = (valid[:, v1_count:] - mean) / scale
    indices = {name: index for index, name in enumerate([*pre["columns"], *EXTRA])}
    result = {}
    for arm, used in columns.items():
        if not arm.startswith("half_life_"):
            take = [indices[name] for name in used]
            fitted = fit_logistic(fit, train[:, take], historical)
            result[arm] = logistic_predict(fitted, valid[:, take])
    for days in half_lives:
        result[f"half_life_{days}d"] = recency_predictions(
            fit, train[:, :v1_count], valid[:, :v1_count], weights, days, historical
        )
    return result


def opening_slice(frame: pl.DataFrame) -> pl.DataFrame:
    opening = frame.filter(pl.col("elapsed_seconds") == 0.0)
    if (
        opening.select(*ROUND_KEY).n_unique() != opening.height
        or not opening.select(*ROUND_KEY)
        .sort(*ROUND_KEY)
        .equals(frame.select(*ROUND_KEY).unique().sort(*ROUND_KEY))
        or opening.filter(~pl.all_horizontal(pl.col(*COUNT_COLS) == 5).fill_null(False)).height
    ):
        raise PipelineError("Expected one exact 0-second 5v5 target for each held-out round.")
    return opening.with_columns(pl.lit(1.0).alias("round_weight"))


def summarize(
    cohort: str,
    scope: str,
    frame: pl.DataFrame,
    columns: dict,
    bootstrap: dict,
) -> tuple[list[dict], list[dict]]:
    y, w = frame["y_ct_win"].to_numpy(), frame["round_weight"].to_numpy()
    if not np.isclose(w.sum(), counts(frame)["rounds"], rtol=0, atol=1e-10):
        raise PipelineError(f"Expected round-equal weights for {cohort}/{scope}.")
    available = list(OPENING_ARMS) if scope == "opening_0s" else list(columns)
    points, draws = match_bootstrap_scores(frame, available, bootstrap)
    common = {"cohort": cohort, "scope": scope}
    scores = [
        {
            **common,
            "model": arm,
            "features": len(columns[arm]),
            "log_loss": loss,
            "brier_score": float(np.average((frame[arm].to_numpy() - y) ** 2, weights=w)),
            "accuracy_at_0_5": float(
                accuracy_score(y, frame[arm].to_numpy() >= 0.5, sample_weight=w)
            ),
        }
        for arm, loss in points.items()
    ]
    pairs = [
        ("all_equipment", FULL, NONE),
        ("value_only", VALUE, NONE),
        ("other_only", OTHER, NONE),
        ("other_given_value", FULL, VALUE),
        ("value_given_other", FULL, OTHER),
        ("value_only_vs_other_only", VALUE, OTHER),
        ("weapon_composition", WEAPONS, VALUE),
    ]
    if scope == "all_ticks":
        pairs += [
            (arm, arm, FULL)
            for arm in available
            if arm.startswith("half_life_")
            or arm in ("without_health", NONE, "without_position", INTERACTION)
        ]
    contrasts = [
        {
            **common,
            "comparison": key,
            "candidate": candidate,
            "reference": reference,
            "delta_log_loss": points[candidate] - points[reference],
            **interval(draws[candidate] - draws[reference]),
        }
        for key, candidate, reference in pairs
    ]
    return scores, contrasts


def run(out: Path) -> None:
    plan = read_json(PLAN)
    archive = ROOT / plan["reference_run"]
    verify_hashes(archive, plan["reference_sha256"])
    verify_hashes(
        ROOT, {plan["player_nodes"]: plan["player_nodes_sha256"], "uv.lock": plan["uv_lock_sha256"]}
    )
    historical = read_json(archive / "plan.json")
    splits = read_json(archive / "splits.json")
    artifacts = read_json(archive / "selection_lock.json")["artifacts"]
    columns = model_columns(plan["recency_half_life_days"])
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "plan.json", {**plan, "columns_by_model": columns})
    folds = load_folds(historical)
    weapons = weapon_counts(folds, plan)
    predictions, receipts = {}, {}
    with threadpool_limits(limits=1, user_api="blas"):
        for name, (fit, test) in folds.items():
            fit_index, test_index = target_index(fit), target_index(test)
            fit_path = f"folds/{name}/fit_targets.parquet"
            test_path = f"folds/{name}/predictions.parquet"
            verify_hashes(archive, {path: artifacts[path] for path in (fit_path, test_path)})
            old_test = pl.read_parquet(
                archive / test_path, columns=[*test_index.columns, "logistic"]
            )
            if not (
                fit_index.equals(pl.read_parquet(archive / fit_path))
                and test_index.equals(old_test.select(test_index.columns))
                and recording_roster(fit).to_dicts() == splits[name]["fit"]["recordings"]
                and recording_roster(test).to_dicts() == splits[name]["development"]["recordings"]
            ):
                raise PipelineError(f"Archived targets or roster differed for {name}.")
            p = fit_fold(fit, test, weapons, columns, historical, plan["recency_half_life_days"])
            error = float(np.max(np.abs(p[FULL] - old_test["logistic"].to_numpy())))
            if error > 1e-8:
                raise PipelineError(
                    f"The V1 baseline differed from the archive in {name}: {error:.3g}."
                )
            predictions[name] = test_index.with_columns(
                pl.lit(name).alias("fold"),
                test["elapsed_seconds"],
                *(test[c] for c in COUNT_COLS),
                *(pl.Series(arm, values) for arm, values in p.items()),
            )
            receipts[name] = {
                "fit": counts(fit),
                "evaluation": counts(test),
                "baseline_max_error": error,
            }
            print(f"Verified and scored {name}.", flush=True)

    pooled = pl.concat(list(predictions.values()))
    opening = opening_slice(pooled)
    coverage = counts(pooled)
    observed = {key: coverage[key] for key in ("matches", "rounds", "samples")}
    if (
        {**observed, "opening_5v5_rounds": opening.height} != plan["expected"]
        or pooled["map_id"].n_unique() != observed["matches"]
        or pooled["sample_id"].n_unique() != pooled.height
    ):
        raise PipelineError("The historical holdout does not match its registered coverage.")

    scores, contrasts = [], []
    for cohort, frame in {"rolling": pooled, **predictions}.items():
        for scope, subset in (("all_ticks", frame), ("opening_0s", opening_slice(frame))):
            a, b = summarize(cohort, scope, subset, columns, historical["bootstrap"])
            scores.extend(a)
            contrasts.extend(b)
    write_parquet(pooled, out / "predictions.parquet")
    pl.DataFrame(scores).write_csv(out / "scores.csv")
    pl.DataFrame(contrasts).write_csv(out / "contrasts.csv")
    write_json(
        out / "results.json",
        {
            "created_at_utc": datetime.now(UTC).isoformat(),
            "plan_sha256": sha256_file(PLAN),
            "evaluation": {"all_ticks": coverage, "opening_0s": counts(opening)},
            "folds": receipts,
            "bootstrap": historical["bootstrap"],
            "comparison_metric": "Candidate minus reference log loss. Negative favors candidate.",
            "player_alignment": {
                "targets": weapons.height,
                "living_players": weapons["players"].sum(),
            },
            "scores": [row for row in scores if row["cohort"] == "rolling"],
            "contrasts": [row for row in contrasts if row["cohort"] == "rolling"],
        },
    )
    print(f"Published-scope scores written to {out / 'results.json'}.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    run(parser.parse_args().out)


if __name__ == "__main__":
    main()
