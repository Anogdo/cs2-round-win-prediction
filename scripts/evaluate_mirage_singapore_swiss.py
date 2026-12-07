"""Score the frozen Singapore candidates on the completed Swiss stages as an interim evaluation."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
import torch
from sklearn.metrics import roc_auc_score

from cs2_pipeline.dataset import read_dataset, write_json
from cs2_pipeline.parse import sha256_file
from cs2_pipeline.phase2_compare import counts, sigmoid
from cs2_pipeline.phase2_data import ROOT
from cs2_pipeline.phase2_temporal import logistic_predict, network_arrays, transform
from cs2_pipeline.schema import PipelineError
from cs2_pipeline.temporal_data import load_v1, verify_partition_order, window_indices
from cs2_pipeline.temporal_net import DeviceWindows, WindowTransformer
from cs2_pipeline.temporal_net import predict as network_predict
from scripts.fit_matched34_transformers import read_json
from scripts.fit_mirage_snapshot_epochs import (
    cuda_device,
    target_index,
    verify_hashes,
    write_parquet,
)
from scripts.score_mirage_train_size import interval, match_bootstrap_scores

FROZEN = ROOT / "results/mirage_singapore_freeze_20261121.json"
ANCHOR = ROOT / "results/mirage_followup_20261121.json"
FIT = ROOT / "models/mirage_train_expansion_20261121"
INTAKE = ROOT / "configs/mirage_singapore_swiss_20261206.json"
LOGISTIC = "logistic"
SWISS_SCOPE = "PGL Major Singapore 2026 Swiss stages 1–3 only, pre-playoffs interim readout."


def verify_file(path: Path, expected: str) -> None:
    if sha256_file(path) != expected:
        raise PipelineError(f"File SHA-256 differs from the verified input: {path}")


def load_prior_sources(freeze: dict) -> tuple[dict, str, str]:
    split_path = FIT / "split_manifest.json"
    targets_path = FIT / "final_fit/fit_targets.parquet"
    verify_file(split_path, freeze["split_manifest_sha256"])
    verify_file(targets_path, freeze["artifacts"]["fit_targets.parquet"])
    split = read_json(split_path)
    fit = pl.read_parquet(
        targets_path, columns=["event", "match_id", "map_id", "demo_sha256", "match_date"]
    ).unique()
    development_spec = read_json(ROOT / "configs/mirage_snapshot_epochs.json")["development"]
    development_root = (ROOT / development_spec["dataset"]).resolve()
    if not development_root.is_relative_to(ROOT):
        raise PipelineError("The historical development dataset is outside the project.")
    verify_file(development_root / "dataset.json", development_spec["dataset_sha256"])
    development_meta, development_tables = read_dataset(development_root)
    development = development_tables["samples"].select(fit.columns).unique()
    if (
        set(fit["match_id"]) != set(split["final_fit"])
        or fit["match_id"].n_unique() != 49
        or set(development["match_id"]) != set(split["development"])
        or development["match_id"].n_unique() != 10
        or set(fit["match_id"]) & set(development["match_id"])
    ):
        raise PipelineError("The training and development identities differ from the freeze.")

    fixed = pl.concat([fit, development])
    prior = {column: set(fixed[column]) for column in fixed.columns if column != "match_date"}
    prior["archive_sha256"] = {source["archive_sha256"] for source in development_meta["sources"]}
    intake_path = (
        ROOT / "runs/mirage_train_expansion_20261121/mirage_train_expand_20261121_intake.json"
    )
    verify_file(intake_path, split["intake_sha256"])
    supplement = read_json(intake_path)["matches"]
    prior["archive_sha256"].update(entry["archive_sha256"] for entry in supplement)

    base_path = ROOT / "data/datasets/mirage_expanded_2026_v1/dataset.json"
    verify_file(base_path, read_json(ROOT / "configs/phase2_temporal_plan.json")["dataset_sha256"])
    fit_recordings = set(fit["demo_sha256"])
    base_sources = [
        source
        for source in read_json(base_path)["sources"]
        if source["demo_sha256"] in fit_recordings
    ]
    provenance_recordings = {source["demo_sha256"] for source in base_sources}
    provenance_recordings.update(sha for entry in supplement for sha in entry["demo_sha256"])
    if provenance_recordings != fit_recordings:
        raise PipelineError("Archived source identities do not cover the frozen training set.")
    for source in base_sources:
        relative = Path(source["path"])
        base = ROOT / "configs" if relative.parts[0] == ".." else ROOT
        metadata_path = (base / relative / "metadata.json").resolve()
        if not metadata_path.is_relative_to(ROOT):
            raise PipelineError(f"Prior recording metadata is outside the project: {metadata_path}")
        verify_file(metadata_path, source["source_file_sha256"]["metadata.json"])
        external = read_json(metadata_path).get("external_source") or {}
        if external.get("archive_sha256"):
            prior["archive_sha256"].add(external["archive_sha256"])
    return prior, max(fixed["match_date"]), development_spec["dataset_sha256"]


def checkpoint_name(seed: int, epoch: int) -> str:
    return f"seed_{seed}_epoch_{epoch}"


def open_swiss(verification: dict, freeze: dict) -> dict[str, pl.DataFrame]:
    prior, previous_date, development_hash = load_prior_sources(freeze)
    if verification["reference_development_dataset_sha256"] != development_hash:
        raise PipelineError("Swiss intake does not match the frozen development roster.")
    frames = {}
    for batch in verification["batches"]:
        stage = batch["stage"]
        path = ROOT / batch["dataset"]
        data, frame = load_v1(ROOT, path, batch["dataset_sha256"])
        metrics = counts(frame)
        expected = {
            "matches": batch["match_count"],
            "rounds": batch["round_count"],
            "samples": batch["sample_count"],
        }
        event = f"pgl-major-singapore-2026-stage-{stage}"
        if (
            {key: metrics[key] for key in expected} != expected
            or data["stage"] != stage
            or data["prospective_freeze_sha256"] != verification["prospective_freeze_sha256"]
            or data["reference_fit_targets_sha256"] != freeze["artifacts"]["fit_targets.parquet"]
            or data["event_complete"]
            or frame["match_date"].min() <= previous_date
            or set(frame["event"]) != {event}
            or any(
                {row[key] for row in data["sources"]} & prior[key]
                for key in ("event", "match_id", "map_id", "demo_sha256", "archive_sha256")
            )
        ):
            raise PipelineError(f"Stage {stage} held-out data does not match the intake.")
        for key, used in prior.items():
            used.update(row[key] for row in data["sources"])
        frames[f"stage_{stage}"] = frame
    verify_partition_order(frames)
    return frames


def score_groups(
    predictions: pl.DataFrame, names: list[str], freeze: dict
) -> dict[str, list[dict]]:
    results = {}
    groups = {"swiss_all": predictions}
    for stage in (1, 2, 3):
        groups[f"stage_{stage}"] = predictions.filter(pl.col("stage") == stage)
    for label, rows in groups.items():
        points, draws = match_bootstrap_scores(rows, names, freeze["bootstrap"])
        y = rows["y_ct_win"].to_numpy()
        w = rows["round_weight"].to_numpy()
        results[label] = []
        for name in names:
            p = rows[name].to_numpy()
            results[label].append(
                {
                    "model": name,
                    "log_loss": points[name],
                    "brier_score": float(np.average((p - y) ** 2, weights=w)),
                    "roc_auc": float(roc_auc_score(y, p, sample_weight=w)),
                    "delta_log_loss": points[name] - points[LOGISTIC],
                    **interval(draws[name] - draws[LOGISTIC]),
                }
            )
    return results


def run(out: Path) -> None:
    plan_path = out / "plan.json"
    freeze_sha = read_json(ANCHOR)["singapore"]["freeze_sha256"]
    verify_file(FROZEN, freeze_sha)
    verify_file(FIT / "prospective_freeze.json", freeze_sha)
    freeze = read_json(FROZEN)
    verification = read_json(INTAKE)
    if (
        verification["prospective_freeze_sha256"] != freeze_sha
        or [batch["stage"] for batch in verification["batches"]] != [1, 2, 3]
        or verification["event_complete"]
        or verification["evaluation_ready"]
    ):
        raise PipelineError("The Swiss coverage does not match the interim scoring request.")
    verify_hashes(
        FIT,
        {
            "plan.json": freeze["plan_sha256"],
            "selection.json": freeze["selection_sha256"],
            "split_manifest.json": freeze["split_manifest_sha256"],
        },
    )
    verify_file(ROOT / "uv.lock", freeze["uv_lock_sha256"])
    verify_hashes(FIT / "final_fit", freeze["artifacts"])
    primary = checkpoint_name(freeze["primary_seed"], freeze["primary_epoch"])
    candidates = [primary]
    candidates.extend(checkpoint_name(seed, 1) for seed in freeze["sensitivity_seeds"])
    candidates.extend(
        checkpoint_name(int(seed), epoch)
        for seed, epoch in freeze["secondary_development_selected_epoch"].items()
        if epoch != 1
    )
    if set(freeze["artifacts"]).intersection({f"{name}.pt" for name in candidates}) != {
        f"{name}.pt" for name in candidates
    }:
        raise PipelineError("The frozen checkpoint roster is incomplete.")
    plan = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "scope": SWISS_SCOPE,
        "full_event": False,
        "purpose": "Interim Swiss-only scores for the class presentation before playoffs.",
        "prospective_freeze_sha256": freeze_sha,
        "source_intake_sha256": sha256_file(INTAKE),
        "coverage": verification["batches"],
        "primary_model": primary,
        "baseline": LOGISTIC,
        "candidate_checkpoints": candidates,
        "bootstrap": freeze["bootstrap"],
    }
    out.mkdir(parents=True, exist_ok=False)
    write_json(plan_path, plan)
    partitions = open_swiss(verification, freeze)
    frame = pl.concat(list(partitions.values()))
    if {key: counts(frame)[key] for key in ("matches", "rounds", "samples")} != {
        "matches": 34,
        "rounds": 711,
        "samples": 12840,
    }:
        raise PipelineError("The Swiss pool differs from the independently verified coverage.")
    print("Verified 34 Swiss Mirage maps against the frozen fit and development.", flush=True)
    device, device_receipt = cuda_device({"training": {"device": freeze["device"]["device"]}})
    for key in ("gpu_name", "compute_capability", "torch", "torch_cuda_runtime"):
        if device_receipt[key] != freeze["device"][key]:
            raise PipelineError(f"The inference environment differs from the freeze: {key}.")
    weights_dir = FIT / "final_fit"
    preprocessing = read_json(weights_dir / "preprocessing.json")
    values = transform(frame, preprocessing)
    window = freeze["single_snapshot_window"]
    windows = DeviceWindows.from_arrays(
        *network_arrays(frame, values, window_indices(frame, window), window), device
    )
    p = {LOGISTIC: logistic_predict(read_json(weights_dir / "logistic.json"), values)}
    for name in candidates:
        model = WindowTransformer(
            len(preprocessing["columns"]),
            freeze["relative_position_max_length"],
            freeze["transformer"],
        ).to(device)
        checkpoint = torch.load(weights_dir / f"{name}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint)
        logits = network_predict(model, windows, freeze["inference_batch_size"])
        p[name] = sigmoid(logits)
        print(f"Scored frozen checkpoint {name}.", flush=True)
    predictions = target_index(frame).with_columns(
        frame["event"].str.extract(r"stage-(\d)$").cast(pl.UInt8).alias("stage"),
        *(pl.Series(name, probabilities) for name, probabilities in p.items()),
    )
    if not np.isclose(predictions["round_weight"].sum(), 711, atol=1e-10, rtol=0):
        raise PipelineError("The frozen round weighting does not sum to all Swiss rounds.")
    path = out / "predictions.parquet"
    write_parquet(predictions, path)
    scored = score_groups(predictions, [LOGISTIC, *candidates], freeze)
    report = {
        "scope": SWISS_SCOPE,
        "full_event": False,
        "plan_sha256": sha256_file(plan_path),
        "prospective_freeze_sha256": freeze_sha,
        "primary_model": primary,
        "primary_metric": freeze["primary_metric"],
        "bootstrap": freeze["bootstrap"],
        "training": {"matches": 49, "rounds": 1079, "samples": 19460},
        "evaluation": counts(frame),
        "by_stage": {key: counts(value) for key, value in partitions.items()},
        "inference_device": device_receipt,
        "predictions_sha256": sha256_file(path),
        "scores": scored,
    }
    write_json(out / "results.json", report)
    print(pl.DataFrame(scored["swiss_all"]).write_csv(), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    run(parser.parse_args().out)


if __name__ == "__main__":
    main()
