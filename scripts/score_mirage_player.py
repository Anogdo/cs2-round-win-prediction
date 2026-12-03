"""Score matched player-level predictions and reproduce the presentation replay ticks."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import brier_score_loss, roc_auc_score

from cs2_pipeline.dataset import write_json
from cs2_pipeline.parse import sha256_file
from cs2_pipeline.phase2_compare import counts
from cs2_pipeline.phase2_data import ROOT
from cs2_pipeline.schema import PipelineError
from scripts.fit_matched34_transformers import read_json
from scripts.fit_mirage_grouped import logit_column as prediction_column
from scripts.fit_mirage_player import LOGISTIC, NEURAL
from scripts.fit_mirage_snapshot_epochs import verify_hashes
from scripts.replay_mirage_retrain import read_events
from scripts.score_mirage_train_size import interval, match_bootstrap_scores

POLICIES = ("selected", "step_512")
BASES = ("v1_logistic", "v1_mlp", "player_pool")


def score_cohort(
    frame: pl.DataFrame,
    plan: dict,
    cohort: str,
    event: str,
    parameters: dict,
) -> tuple[list[dict], list[dict]]:
    if frame["sample_id"].n_unique() != frame.height:
        raise PipelineError(f"Duplicate scoring targets in {cohort}/{event}.")
    summary = {k: v for k, v in counts(frame).items() if k in ("matches", "rounds", "samples")}
    if not np.isclose(frame["round_weight"].sum(), summary["rounds"], rtol=0, atol=1e-12):
        raise PipelineError(f"Round weights changed in {cohort}/{event}.")
    cohort_keys = {"cohort": cohort, "event": event, **summary}
    y, weight = frame["y_ct_win"].to_numpy(), frame["round_weight"].to_numpy()
    columns = [c for c in frame.columns if "__" in c]
    points, samples = match_bootstrap_scores(frame, columns, plan["bootstrap"])
    both_classes = len(set(y)) == 2
    metrics = {}
    for name in columns:
        p = frame[name].to_numpy()
        auc = roc_auc_score(y, p, sample_weight=weight) if both_classes else np.nan
        metrics[name] = np.array([points[name], brier_score_loss(y, p, sample_weight=weight), auc])

    def keys(arm: str, seed: str, policy: str) -> list[str]:
        if arm in LOGISTIC:
            return [prediction_column(arm, "det", "all")]
        seeds = plan["seeds"] if seed in ("det", "mean") else [seed]
        return [prediction_column(arm, s, policy) for s in seeds]

    def compare(left: list[str], right: list[str]) -> dict:
        point = float(np.mean([points[k] for k in left]) - np.mean([points[k] for k in right]))
        ci = {"ci95_low": None, "ci95_high": None}
        if summary["matches"] > 1:
            ci = interval(
                np.mean([samples[k] for k in left], axis=0)
                - np.mean([samples[k] for k in right], axis=0)
            )
        return {"delta_log_loss": point, **ci}

    seed_labels = [*map(str, plan["seeds"]), "mean"]
    scores, contrasts = [], []
    for policy in POLICIES:
        for arm in (*plan["candidates"], "best_player"):
            for seed in ["det"] if arm in LOGISTIC else seed_labels:
                own = keys(arm, seed, policy)
                loss, brier, auc = np.mean([metrics[name] for name in own], axis=0)
                row = {
                    **cohort_keys,
                    "policy": policy,
                    "model": arm,
                    "seed": seed,
                    "parameters_min": parameters[arm][0],
                    "parameters_max": parameters[arm][1],
                    "log_loss": loss,
                    "brier": brier,
                    "roc_auc": auc if both_classes else None,
                }
                for ref in BASES:
                    row.update(
                        {
                            f"{key}_vs_{ref}": value
                            for key, value in compare(own, keys(ref, seed, policy)).items()
                        }
                    )
                scores.append(row)
        for label, (left, right) in plan["comparisons"].items():
            for seed in ["det"] if left in LOGISTIC and right in LOGISTIC else seed_labels:
                contrasts.append(
                    {
                        **cohort_keys,
                        "policy": policy,
                        "contrast": label,
                        "model": left,
                        "reference": right,
                        "seed": seed,
                        **compare(keys(left, seed, policy), keys(right, seed, policy)),
                    }
                )
    return scores, contrasts


def export_timeline(out: Path, plan: dict, predictions: pl.DataFrame) -> None:
    spec = plan["timeline"]
    archive = ROOT / plan["baseline"]["run"] / "presentation"
    verify_hashes(
        archive,
        {
            "round_evidence.json": spec["evidence_sha256"],
            "round_timeline.csv": spec["ticks_sha256"],
        },
    )
    old = read_json(archive / "round_evidence.json")
    targets = pl.read_csv(archive / "round_timeline.csv").sort("tick")
    aligned = predictions.join(targets.select("sample_id"), on="sample_id", validate="1:1").sort(
        "tick"
    )
    if (
        not aligned["sample_id"].equals(targets["sample_id"])
        or not aligned["tick"].equals(targets["tick"])
        or not aligned["elapsed_seconds"].equals(targets["elapsed_seconds"].cast(pl.Float64))
        or set(aligned["match_id"]) != {spec["match_id"]}
        or set(aligned["round_num"]) != {spec["round_num"]}
        or aligned["elapsed_seconds"].to_list() != list(range(0, 126, 5))
    ):
        raise PipelineError(
            "The three-model timeline is not the archived display round on the exact V1 grid."
        )
    replay = ROOT / old["replay"]
    if sha256_file(replay) != old["match"]["demo_sha256"]:
        raise PipelineError("The timeline replay file hash changed.")

    from demoparser2 import DemoParser

    parser = DemoParser(str(replay))
    if parser.parse_header()["map_name"] != "de_mirage":
        raise PipelineError("The timeline archive has the wrong map.")
    events = read_events(parser)
    match_events = {
        "freeze_end": "round_freeze_end",
        "first_kill": "player_death",
        "plant": "bomb_planted",
        "last_t_kill": "player_death",
        "defuse": "bomb_defused",
    }
    for marker in old["markers"]:
        rows = events[match_events[marker["event"]]]
        if not any(
            row["tick"] == marker["tick"]
            and (marker["player"] is None or row.get("user_name") == marker["player"])
            and (marker["attacker"] is None or row.get("attacker_name") == marker["attacker"])
            for row in rows
        ):
            raise PipelineError(f"Could not verify replay marker {marker['event']}.")
    if not any(
        x["tick"] == old["result"]["tick"] and x["winner"] == "CT" for x in events["round_end"]
    ):
        raise PipelineError("The verified presentation round did not match the archived winner.")
    folder = out / "presentation"
    folder.mkdir(exist_ok=True)
    checkpoint = read_json(out / "folds" / spec["fold"] / "selection.json")
    seed = plan["primary_seed"]
    names = {
        "v1_logistic": "logistic",
        "player_pool": "pooled_mlp",
        "player_transformer": "transformer",
    }
    probs = [
        pl.col(
            prediction_column(
                arm, "det" if arm in LOGISTIC else seed, "all" if arm in LOGISTIC else "selected"
            )
        ).alias(label)
        for arm, label in names.items()
    ]
    aligned.select(
        "sample_id", "tick", "elapsed_seconds", "ct_alive_count", "t_alive_count", *probs
    ).write_csv(folder / "round_timeline.csv")
    pl.DataFrame(old["markers"]).write_csv(folder / "round_events.csv")
    write_json(
        folder / "round_evidence.json",
        {
            **{
                key: old[key]
                for key in ("match", "replay", "match_url", "round_num", "result", "markers")
            },
            "seed": seed,
            "prediction_ticks": aligned.height,
            "selection_event": checkpoint["inner_fold"],
            "neural_steps": {
                arm: checkpoint["arms"][arm]["step"] for arm in names if arm in NEURAL
            },
        },
    )


def analyze(out: Path) -> None:
    lock = read_json(out / "selection_lock.json")
    verify_hashes(out, lock["artifacts"])
    verify_hashes(ROOT, lock["source_sha256"])
    plan = read_json(out / "plan.json")
    after = read_json(out / "retrospective/data_audit.json")
    if sha256_file(out / "selection_lock.json") != after["selection_lock_sha256"]:
        raise PipelineError("The retrospective receipt points to a different selection lock.")
    verify_hashes(out / "retrospective", after["artifacts"])
    result = out / "analysis"
    result.mkdir(exist_ok=True)
    folds, params, choices, selection_rows, checks = {}, {}, {}, [], []
    for name in plan["outer_folds"]:
        folder = out / "folds" / name
        folds[name] = pl.read_parquet(folder / "predictions.parquet")
        checks.extend({"cohort": name, **row} for row in read_json(folder / "permutation.json"))
        saved = read_json(folder / "checkpoints.json")
        params[name] = {
            "v1_logistic": plan["feature_count"] + 1,
            "space_logistic": plan["feature_count"] + len(plan["spatial_columns"]) + 1,
            **{arm: saved[f"{arm}/{plan['primary_seed']}"]["parameters"] for arm in NEURAL},
        }
        choice = read_json(folder / "selection.json")
        choices[name] = choice["best_player"]
        params[name]["best_player"] = params[name][choices[name]]
        for arm, selection in choice["arms"].items():
            selection_rows.append(
                {
                    "fold": name,
                    "model": arm,
                    "inner_fold": choice["inner_fold"],
                    "selected_player_model": arm == choices[name],
                    **selection,
                }
            )
    event_fold = {event: name for name, rows in folds.items() for event in rows["event"].unique()}
    retro = pl.read_parquet(out / "retrospective/predictions.parquet")
    checks.extend(
        {"cohort": "observed_50", **row}
        for row in read_json(out / "retrospective/permutation.json")
    )
    raw = {**folds, "rolling": pl.concat(folds.values()), "observed_50": retro}
    scores, contrasts = [], []
    for cohort, frame in raw.items():
        events = {key[0]: table for key, table in frame.partition_by("event", as_dict=True).items()}
        for event, rows in {"all": frame, **dict(sorted(events.items()))}.items():
            if cohort == "rolling":
                fitted_keys = list(folds) if event == "all" else [event_fold[event]]
            else:
                fitted_keys = [plan["primary_fold"] if cohort == "observed_50" else cohort]
            sizes = {}
            for arm in (*plan["candidates"], "best_player"):
                values = [params[key][arm] for key in fitted_keys]
                sizes[arm] = (min(values), max(values))
            a, b = score_cohort(rows, plan, cohort, event, sizes)
            scores.extend(a)
            contrasts.extend(b)
    for name, rows in (
        ("scores", scores),
        ("paired_contrasts", contrasts),
        ("selection_steps", selection_rows),
        ("permutation", checks),
    ):
        pl.DataFrame(rows, infer_schema_length=None).write_csv(result / f"{name}.csv")
    export_timeline(out, plan, folds[plan["timeline"]["fold"]])
    write_json(
        result / "audit.json",
        {
            "historical_and_retrospective_hashes_verified": len(lock["artifacts"])
            + len(after["artifacts"]),
            "score_rows": len(scores),
            "paired_comparison_rows": len(contrasts),
            "rolling": counts(raw["rolling"]),
            "retrospective": counts(retro),
            "best_player_by_fold": choices,
            "maximum_abs_shuffled_player_logit_delta": max(
                record["max_abs_logit_delta"] for record in checks
            ),
            "maximum_abs_shuffled_player_probability_delta": max(
                record["max_abs_probability_delta"] for record in checks
            ),
            "checkpoint_permutation_checks": len(checks),
            "parameters_by_fold": params,
        },
    )
    print(f"Exported {len(scores)} score rows and {len(contrasts)} matched contrasts.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    analyze(parser.parse_args().out.resolve())
