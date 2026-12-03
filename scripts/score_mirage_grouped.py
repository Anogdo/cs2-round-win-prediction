"""Score the locked outer predictions, paired ablations, calibration, and replay example."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import brier_score_loss, roc_auc_score

from cs2_pipeline.dataset import write_json
from cs2_pipeline.parse import sha256_file
from cs2_pipeline.phase2_bomb import BOMB
from cs2_pipeline.phase2_compare import counts, sigmoid
from cs2_pipeline.phase2_data import ROOT
from cs2_pipeline.schema import PipelineError
from scripts.fit_matched34_transformers import read_json
from scripts.fit_mirage_grouped import arm_seeds, logit_column
from scripts.fit_mirage_snapshot_epochs import verify_hashes
from scripts.replay_mirage_retrain import read_events
from scripts.score_mirage_train_size import interval, match_bootstrap_scores

REFERENCES = ("logistic", "small_fixed", "group_mlp")
ABLATIONS = (
    ("four_tokens", "group_fixed", "small_fixed"),
    ("attention", "group_fixed", "group_mlp"),
    ("warmup_one_token", "small_warm", "small_fixed"),
    ("warmup_grouped", "group_warm", "group_fixed"),
    ("history_transformer", "group_hist", "group_fixed"),
    ("history_mlp", "group_mlp_hist", "group_mlp"),
    ("attention_history", "group_hist", "group_mlp_hist"),
)


def probabilities(logits: pl.DataFrame) -> pl.DataFrame:
    return logits.with_columns(
        *(pl.Series(col, sigmoid(logits[col].to_numpy())) for col in logits.columns if "__" in col)
    )


def score_cohort(
    frame: pl.DataFrame,
    plan: dict,
    cohort: str,
    event: str,
    parameters: dict,
) -> tuple[list[dict], list[dict], list[dict]]:
    if frame["sample_id"].n_unique() != frame.height:
        raise PipelineError(f"Repeated evaluation targets in {cohort}/{event}")
    cov = counts(frame)
    if not np.isclose(frame["round_weight"].sum(), cov["rounds"], atol=1e-12, rtol=0):
        raise PipelineError(f"Round-weight coverage changed in {cohort}/{event}")
    summary = {
        **{key: cov[key] for key in ("matches", "rounds", "samples")},
        "cohort": cohort,
        "event": event,
    }
    y, w = frame["y_ct_win"].to_numpy(), frame["round_weight"].to_numpy()
    columns = [column for column in frame.columns if "__" in column]
    points, draws = match_bootstrap_scores(frame, columns, plan["bootstrap"])
    both_classes = len(set(y)) == 2
    metrics = {
        name: np.array(
            [
                points[name],
                brier_score_loss(y, frame[name].to_numpy(), sample_weight=w),
                roc_auc_score(y, frame[name].to_numpy(), sample_weight=w)
                if both_classes
                else np.nan,
            ]
        )
        for name in columns
    }
    seed_map = {**arm_seeds(plan), "best_group": plan["seeds"]}
    policies = (
        "selected",
        "calibrated",
        *(f"step_{step}" for step in plan["training"]["fixed_steps"]),
    )

    def keys(model: str, seed: str, policy: str) -> list[str]:
        if model == "logistic":
            return [
                logit_column(model, "det", "calibrated" if policy == "calibrated" else "selected")
            ]
        seeds = seed_map[model] if seed in {"mean", "det"} else [seed]
        return [logit_column(model, s, policy) for s in seeds]

    def difference(left: list[str], right: list[str]) -> dict:
        def average(names: list[str]) -> np.ndarray:
            return np.mean([draws[name] for name in names], axis=0)

        delta = np.mean([points[name] for name in left]) - np.mean([points[name] for name in right])
        bounds = (
            interval(average(left) - average(right))
            if cov["matches"] >= 2
            else {
                "ci95_low": None,
                "ci95_high": None,
            }
        )
        return {"delta_log_loss": float(delta), **bounds}

    scores, contrasts, cal = [], [], []
    for arm, seeds in seed_map.items():
        labels = ["det"] if arm == "logistic" else [*map(str, seeds), "mean"]
        own_policies = policies[:2] if arm in {"logistic", "best_group"} else policies
        for seed in labels:
            for policy in own_policies:
                group = keys(arm, seed, policy)
                ll, brier, auc = np.mean([metrics[name] for name in group], axis=0)
                record = {
                    **summary,
                    "model": arm,
                    "seed": seed,
                    "policy": policy,
                    "parameters_min": parameters[arm][0],
                    "parameters_max": parameters[arm][1],
                    "log_loss": ll,
                    "brier": brier,
                    "roc_auc": auc if both_classes else None,
                }
                for reference in REFERENCES:
                    comparison = difference(group, keys(reference, seed, policy))
                    record.update(
                        {
                            f"{measure}_vs_{reference}": value
                            for measure, value in comparison.items()
                        }
                    )
                scores.append(record)
            before, after = keys(arm, seed, "selected"), keys(arm, seed, "calibrated")
            before_ll, before_brier, _ = np.mean([metrics[name] for name in before], axis=0)
            after_ll, after_brier, _ = np.mean([metrics[name] for name in after], axis=0)
            cal.append(
                {
                    **summary,
                    "model": arm,
                    "seed": seed,
                    "raw_log_loss": before_ll,
                    "calibrated_log_loss": after_ll,
                    "raw_brier": before_brier,
                    "calibrated_brier": after_brier,
                    "delta_brier": after_brier - before_brier,
                    **difference(after, before),
                }
            )
    for label, arm, reference in ABLATIONS:
        for seed in [*map(str, plan["seeds"]), "mean"]:
            for policy in policies:
                contrasts.append(
                    {
                        **summary,
                        "comparison": label,
                        "model": arm,
                        "reference": reference,
                        "seed": seed,
                        "policy": policy,
                        **difference(keys(arm, seed, policy), keys(reference, seed, policy)),
                    }
                )
    return scores, contrasts, cal


def reliability(
    frame: pl.DataFrame,
    plan: dict,
    cohort: str,
    event: str,
) -> list[dict]:
    y, w = frame["y_ct_win"].to_numpy(), frame["round_weight"].to_numpy()
    bins = plan["calibration"]["reliability_bins"]
    records = []
    for column in frame.columns:
        if not column.endswith(("__selected", "__calibrated")):
            continue
        arm, seed, policy = column.split("__")
        p = frame[column].to_numpy()
        bucket = np.minimum((p * bins).astype(int), bins - 1)
        for i in np.unique(bucket):
            has = bucket == i
            records.append(
                {
                    "cohort": cohort,
                    "event": event,
                    "model": arm,
                    "seed": seed,
                    "policy": policy,
                    "bin": int(i),
                    "bin_lower": i / bins,
                    "bin_upper": (i + 1) / bins,
                    "samples": int(has.sum()),
                    "round_weight": float(w[has].sum()),
                    "mean_probability": float(np.average(p[has], weights=w[has])),
                    "ct_win_frequency": float(np.average(y[has], weights=w[has])),
                }
            )
    return records


def sliced_errors(
    frame: pl.DataFrame,
    plan: dict,
    cohort: str,
    event: str,
) -> tuple[list[dict], list[dict]]:
    y, w, tick_seconds = (
        frame[name].to_numpy() for name in ("y_ct_win", "round_weight", "elapsed_seconds")
    )
    boundaries = plan["error_slices"]["elapsed_boundaries_seconds"]
    phases = np.digitize(tick_seconds, boundaries)
    alive = frame["ct_alive_count"].to_numpy() - frame["t_alive_count"].to_numpy()
    planted = frame[BOMB].to_numpy() == 1.0
    slices = {
        "overall": {"all": np.ones(len(y), dtype=bool)},
        "time": {
            label: phases == i for i, label in enumerate(("0-<30", "30-<60", "60-<90", "90+"))
        },
        "alive_difference": {
            "<=-2": alive <= -2,
            "-1": alive == -1,
            "0": alive == 0,
            "+1": alive == 1,
            ">=+2": alive >= 2,
        },
        "plant_state": {"pre_plant": ~planted, "post_plant": planted},
    }
    threshold = plan["error_slices"]["confidence_threshold"]
    eps = np.finfo(np.float64).eps
    records, examples = [], []
    for column in frame.columns:
        if not column.endswith(("__selected", "__calibrated")):
            continue
        arm, seed, policy = column.split("__")
        p = frame[column].to_numpy().clip(eps, 1 - eps)
        loss = np.where(y == 1, -np.log(p), -np.log1p(-p))
        confidence = (p >= threshold) | (p <= 1 - threshold)
        false = confidence & ((p >= 0.5) != y)
        for axis, categories in slices.items():
            for category, mask in categories.items():
                if not mask.any():
                    continue
                confident, wrong = mask & confidence, mask & false
                confident_mass, wrong_mass, mass = w[confident].sum(), w[wrong].sum(), w[mask].sum()
                records.append(
                    {
                        "cohort": cohort,
                        "event": event,
                        "model": arm,
                        "seed": seed,
                        "policy": policy,
                        "slice_axis": axis,
                        "slice": category,
                        "samples": int(mask.sum()),
                        "round_weight": mass,
                        "ct_win_frequency": float(np.average(y[mask], weights=w[mask])),
                        "mean_probability": float(np.average(p[mask], weights=w[mask])),
                        "log_loss": float(np.average(loss[mask], weights=w[mask])),
                        "brier": float(np.average((p[mask] - y[mask]) ** 2, weights=w[mask])),
                        "confident_samples": int(confident.sum()),
                        "confident_errors": int(wrong.sum()),
                        "confident_weight": confident_mass,
                        "confident_error_weight": wrong_mass,
                        "confident_error_pct_all": 100 * wrong_mass / mass,
                        "confident_error_pct_given_confident": 100 * wrong_mass / confident_mass
                        if confident_mass
                        else None,
                        "confident_error_share_of_loss": float(
                            (loss[wrong] * w[wrong]).sum() / (loss[mask] * w[mask]).sum()
                        ),
                    }
                )
        if cohort == "rolling" and event == "all" and seed in {str(plan["primary_seed"]), "det"}:
            cols = [
                "sample_id",
                "event",
                "match_id",
                "map_id",
                "demo_sha256",
                "round_id",
                "round_num",
                "tick",
                "elapsed_seconds",
                "ct_alive_count",
                "t_alive_count",
                BOMB,
                "y_ct_win",
                "round_weight",
            ]
            cases = (
                frame.select(cols)
                .with_columns(
                    pl.Series("probability", p),
                    pl.Series("log_loss", loss),
                    pl.Series("confident_error", false),
                )
                .filter("confident_error")
                .sort("log_loss", descending=True)
                .unique(subset=["demo_sha256", "round_id"], maintain_order=True)
                .head(plan["error_slices"]["largest_errors_per_model"])
            )
            examples.extend(
                {"model": arm, "seed": seed, "policy": policy, **row} for row in cases.to_dicts()
            )
    return records, examples


def verify_timeline(out: Path, plan: dict, raw: pl.DataFrame) -> None:
    prior = ROOT / plan["baseline"]["run"]
    evidence = read_json(prior / "presentation/round_evidence.json")
    if (
        sha256_file(prior / "folds/bounty_ewc/predictions.parquet")
        != evidence["predictions_sha256"]
    ):
        raise PipelineError(
            "The previous replay example is not sourced from the archived predictions."
        )
    old_ticks = pl.read_csv(prior / "presentation/round_timeline.csv").sort("tick")
    out_ticks = raw.join(
        old_ticks.select("sample_id"), on="sample_id", how="inner", validate="1:1"
    ).sort("tick")
    if not out_ticks["sample_id"].equals(old_ticks["sample_id"]) or not out_ticks[
        "elapsed_seconds"
    ].equals(old_ticks["elapsed_seconds"].cast(pl.Float64)):
        raise PipelineError("New timeline targets differ from the original presentation round.")
    replay = ROOT / evidence["replay"]
    if sha256_file(replay) != evidence["match"]["demo_sha256"]:
        raise PipelineError("Original demonstration reel changed.")
    from demoparser2 import DemoParser

    events = read_events(DemoParser(str(replay)))
    mapping = {
        "freeze_end": "round_freeze_end",
        "first_kill": "player_death",
        "plant": "bomb_planted",
        "last_t_kill": "player_death",
        "defuse": "bomb_defused",
        "round_end": "round_end",
    }
    markers = []
    for marker in evidence["display_markers"]:
        event, tick = marker["event"], marker["tick"]
        if tick not in {row["tick"] for row in events[mapping[event]]}:
            raise PipelineError(f"Could not reproduce replay marker: {event} at {tick}")
        markers.append(
            {key: marker[key] for key in ("event", "tick", "elapsed_seconds", "attacker", "player")}
        )
    choice = read_json(out / "folds/bounty_ewc/selection.json")
    best = choice["best_group"]
    nicknames = {"logistic": "logistic", "small_fixed": "one_token", "best_group": "four_token"}
    expressions = []
    for arm, alias in nicknames.items():
        seed = "det" if arm == "logistic" else plan["primary_seed"]
        for policy in ("selected", "calibrated"):
            expressions.append(pl.col(logit_column(arm, seed, policy)).alias(f"{alias}_{policy}"))
    presentation = out / "presentation"
    presentation.mkdir(exist_ok=True)
    out_ticks.select(
        "sample_id",
        "tick",
        "elapsed_seconds",
        "ct_alive_count",
        "t_alive_count",
        BOMB,
        *expressions,
    ).write_csv(presentation / "round_timeline.csv")
    pl.DataFrame(markers).write_csv(presentation / "round_events.csv")
    write_json(
        presentation / "round_evidence.json",
        {
            "match": evidence["match"],
            "replay": evidence["replay"],
            "match_url": evidence["match_url"],
            "round_num": evidence["round_num"],
            "result": evidence["round_result"],
            "markers": markers,
            "four_token_model": best,
            "four_token_step": choice["arms"][best]["step"],
            "one_token_step": choice["arms"]["small_fixed"]["step"],
            "seed": plan["primary_seed"],
            "prediction_ticks": out_ticks.height,
        },
    )


def analyze(out: Path) -> None:
    lock = read_json(out / "selection_lock.json")
    verify_hashes(out, lock["artifacts"])
    plan = read_json(out / "plan.json")
    retro = read_json(out / "retrospective/receipt.json")
    if retro["selection_lock_sha256"] != sha256_file(out / "selection_lock.json"):
        raise PipelineError("Retrospective predictions do not identify the frozen model bundle.")
    verify_hashes(out / "retrospective", retro["artifacts"])
    baseline = ROOT / plan["baseline"]["run"]
    folds = list(plan["inner"]["parent_by_fold"])
    tables = {}
    choices = {}
    for name in folds:
        path = out / "folds" / name
        table = pl.read_parquet(path / "predictions.parquet")
        original = pl.read_parquet(baseline / "folds" / name / "predictions.parquet")
        if not table["sample_id"].equals(original["sample_id"]):
            raise PipelineError(f"The scoring targets differ from the baseline for {name}.")
        # Different checkpoint steps can change column construction order across folds.
        identity = [c for c in table.columns if "__" not in c]
        tables[name] = table.select(*identity, *sorted(set(table.columns) - set(identity)))
        choices[name] = read_json(path / "selection.json")
    retro_table = pl.read_parquet(out / "retrospective/predictions.parquet")
    old_retro = pl.read_parquet(baseline / "retrospective/predictions.parquet")
    if not retro_table["sample_id"].equals(old_retro["sample_id"]):
        raise PipelineError("The 50-map retrospective sample IDs differ from the baseline run.")
    ckpts = read_json(out / "folds/bounty_ewc/checkpoints.json")
    params = {
        arm: ckpts[f"{arm}/{plan['primary_seed']}"]["parameters"] for arm in plan["candidates"]
    }
    params["logistic"] = plan["feature_count"] + 1
    cohorts = {**tables, "rolling": pl.concat(tables.values()), "observed_50": retro_table}
    scores, contrasts, cal, reliability_rows, slice_rows, wrong = [], [], [], [], [], []
    for cohort, logits in cohorts.items():
        frame = probabilities(logits)
        selection_folds = (
            folds if cohort == "rolling" else ["bounty_ewc" if cohort == "observed_50" else cohort]
        )
        chosen = [params[choices[name]["best_group"]] for name in selection_folds]
        sizes = {
            **{key: (n, n) for key, n in params.items()},
            "best_group": (min(chosen), max(chosen)),
        }
        groups = {g["event"][0]: g for g in frame.partition_by("event")}
        for event, group in {"all": frame, **dict(sorted(groups.items()))}.items():
            a, b, c = score_cohort(group, plan, cohort, event, sizes)
            scores.extend(a)
            contrasts.extend(b)
            cal.extend(c)
            if cohort in {"rolling", "bounty_ewc", "observed_50"}:
                reliability_rows.extend(reliability(group, plan, cohort, event))
            if cohort != "observed_50":
                slices, cases = sliced_errors(group, plan, cohort, event)
                slice_rows.extend(slices)
                wrong.extend(cases)
    result = out / "analysis"
    result.mkdir(exist_ok=True)
    selection_rows, temperatures = [], []
    for fold, choice in choices.items():
        for arm, point in choice["arms"].items():
            selection_rows.append(
                {
                    "fold": fold,
                    "inner_fold": choice["inner_fold"],
                    "model": arm,
                    "step": point["step"],
                    "inner_log_loss": point["inner_log_loss"],
                    "chosen_group": arm == choice["best_group"],
                }
            )
        for name, values in choice["temperatures"].items():
            arm, seed, _ = name.split("__")
            temperatures.append(
                {
                    "fold": fold,
                    "model": arm,
                    "seed": seed,
                    "calibration_matches": choice["calibration"]["matches"],
                    **values,
                }
            )
    for name, records in (
        ("scores", scores),
        ("paired_contrasts", contrasts),
        ("calibration", cal),
        ("reliability_bins", reliability_rows),
        ("error_slices", slice_rows),
        ("confident_errors", wrong),
        ("selection_steps", selection_rows),
        ("temperatures", temperatures),
    ):
        pl.DataFrame(records, infer_schema_length=None).write_csv(result / f"{name}.csv")
    verify_timeline(out, plan, probabilities(tables[plan["timeline"]["fold"]]))
    write_json(
        result / "audit.json",
        {
            "verified_frozen_artifacts": len(lock["artifacts"]) + len(retro["artifacts"]),
            "outer_matches": counts(cohorts["rolling"])["matches"],
            "outer_targets": cohorts["rolling"].height,
            "retro_matches": counts(retro_table)["matches"],
            "retro_targets": retro_table.height,
            "score_rows": len(scores),
            "contrast_rows": len(contrasts),
            "calibration_rows": len(cal),
            "calibration_step_locks": {
                name: {k: record[k] for k in ("best_group", "calibration", "inner_fold")}
                for name, record in choices.items()
            },
        },
    )
    print(
        f"Audited {len(scores)} score rows and {len(contrasts)} paired contrasts. "
        "The real-round ticks match the archive.",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    analyze(parser.parse_args().out.resolve())
