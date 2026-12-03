"""Run a matched CUDA Mirage study on expanding historical folds, then score observed maps."""

from __future__ import annotations

import argparse
import hashlib
import platform
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import sklearn
import torch
from sklearn.metrics import log_loss
from torch import nn

from cs2_pipeline.dataset import held_out_event, write_json
from cs2_pipeline.parse import sha256_file
from cs2_pipeline.phase2_compare import counts, sigmoid
from cs2_pipeline.phase2_data import ROOT
from cs2_pipeline.phase2_temporal import (
    fit_logistic,
    fit_preprocessing,
    logistic_predict,
    network_arrays,
    transform,
)
from cs2_pipeline.progress import ProgressReporter
from cs2_pipeline.schema import PipelineError
from cs2_pipeline.temporal_data import load_v1, verify_partition_order, window_indices
from cs2_pipeline.temporal_net import DeviceWindows, WindowTransformer, predict, train_epoch
from scripts.fit_matched34_transformers import read_json
from scripts.fit_mirage_dropout import load_inputs as load_archived_inputs
from scripts.fit_mirage_snapshot_epochs import cuda_device, hashes, target_index, verify_hashes
from scripts.fit_mirage_train_expansion import extend_fit
from scripts.score_mirage_retrain import SCHEDULES, history_gate, probability_column, score_groups

PLAN = ROOT / "configs/mirage_retrain_20261129.json"
IDENTITY = ("event", "match_id", "map_id", "part_index", "demo_sha256", "match_date")


class WindowMLP(nn.Module):
    def __init__(self, n_features: int, config: dict[str, Any]) -> None:
        super().__init__()
        self.window = config["window"]
        input_dim = n_features if self.window == 1 else (n_features + 1) * self.window
        self.hidden = nn.Sequential(
            nn.Linear(input_dim, config["hidden_dim"]), nn.GELU(), nn.Dropout(config["dropout"])
        )
        self.readout = nn.Linear(config["hidden_dim"], 1)

    def forward(self, snapshots: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
        values = snapshots.flatten(1)
        if self.window > 1:
            values = torch.cat((values, (~padding).to(snapshots.dtype)), dim=1)
        return self.readout(self.hidden(values)).squeeze(-1)


def build_model(plan: dict, arm: str, seed: int, device: torch.device) -> nn.Module:
    config = (plan["candidates"] | plan["conditional_candidate"])[arm]
    torch.manual_seed(seed)
    if config["kind"] == "mlp":
        return WindowMLP(plan["feature_count"], config).to(device)
    return WindowTransformer(plan["feature_count"], plan["max_window"], config).to(device)


def optimizer_for(model: nn.Module, plan: dict) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        model.parameters(),
        lr=plan["training"]["learning_rate"],
        weight_decay=plan["training"]["weight_decay"],
        foreach=False,
        fused=False,
    )


def recording_roster(frame: pl.DataFrame) -> pl.DataFrame:
    roster = frame.select(*IDENTITY).unique().sort(*IDENTITY)
    for identity, depends_on in (
        ("match_id", ("event", "match_date")),
        ("map_id", ("match_id",)),
        ("demo_sha256", ("match_id", "map_id", "part_index")),
    ):
        mapping = roster.select(identity, *depends_on).unique()
        if mapping[identity].n_unique() != mapping.height:
            raise PipelineError(f"Ambiguous archived recording identity for {identity}.")
    if any(held_out_event(event) or "singapore" in event for event in roster["event"]):
        raise PipelineError("A reserved event is present in a new-model partition.")
    return roster


def load_folds(plan: dict) -> dict[str, tuple[pl.DataFrame, pl.DataFrame]]:
    spec_path = ROOT / plan["archived_split_plan"]
    verify_hashes(
        ROOT,
        {
            plan["archived_split_plan"]: plan["archived_split_plan_sha256"],
            plan["reserved"]["singapore_freeze"]: plan["reserved"]["singapore_freeze_sha256"],
        },
    )
    temporal, fit47, dev10, fit49 = load_archived_inputs(read_json(spec_path))
    original = plan["candidates"]["original1"]
    if any(original[key] != value for key, value in temporal["transformer"].items()):
        raise PipelineError(
            "The original-size architecture differs from the archived configuration."
        )
    historical = extend_fit(fit49, dev10)
    recording_roster(historical)
    dates = historical.group_by("event").agg(pl.col("match_date").max().alias("end"))
    folds = {}
    for spec in plan["folds"]:
        development = historical.filter(pl.col("event").is_in(spec["development_events"]))
        eligible = dates.filter(pl.col("end") < development["match_date"].min())["event"].to_list()
        fit = historical.filter(pl.col("event").is_in(eligible))
        verify_partition_order({"fit": fit, "development": development})
        if (fit["match_id"].n_unique(), development["match_id"].n_unique()) != (
            spec["fit_matches"],
            spec["development_matches"],
        ):
            raise PipelineError(f"Unexpected match counts in fold {spec['name']}.")
        if spec["name"] == plan["primary_fold"] and (
            not fit.equals(fit47) or not development.equals(dev10)
        ):
            raise PipelineError("Primary fold differs from the exact archived 47/10 snapshots.")
        folds[spec["name"]] = (fit, development)
    verify_partition_order({name: dev for name, (_, dev) in folds.items()})
    return folds


def loss_function(index: pl.DataFrame) -> Callable[[np.ndarray], float]:
    labels = index["y_ct_win"].to_numpy()
    weights = index["round_weight"].to_numpy()

    def evaluate(probabilities: np.ndarray) -> float:
        return float(log_loss(labels, probabilities, labels=[0, 1], sample_weight=weights))

    return evaluate


def make_windows(
    frame: pl.DataFrame, values: np.ndarray, rows: np.ndarray, device: torch.device
) -> dict[int, DeviceWindows]:
    return {
        length: DeviceWindows.from_arrays(*network_arrays(frame, values, rows, length), device)
        for length in (1, rows.shape[1])
    }


def diagnose(
    plan: dict, frame: pl.DataFrame, out: Path, device: torch.device, reporter: ProgressReporter
) -> None:
    config = plan["diagnostic"]
    index = target_index(frame)
    labels = index["y_ct_win"].to_numpy()
    rng = np.random.default_rng(config["seed"])
    sample = np.sort(
        np.concatenate(
            [
                rng.choice(
                    np.flatnonzero(labels == outcome), config["targets_per_outcome"], replace=False
                )
                for outcome in (0, 1)
            ]
        )
    )
    small_index = index[sample.tolist()]
    check_loss = loss_function(small_index)
    rows = window_indices(frame, plan["max_window"])
    values = transform(frame, fit_preprocessing(frame))
    windows = make_windows(frame, values, rows, device)
    records = {}
    for arm, candidate in plan["candidates"].items():
        data = windows[candidate["window"]]
        data = DeviceWindows(
            data.values, data.rows[sample], data.targets[sample], data.weights[sample]
        )
        model = build_model(plan, arm, config["seed"], device)
        optimizer = optimizer_for(model, plan)
        shuffle = torch.Generator().manual_seed(config["seed"])
        batch = small_index.height
        losses = {0: check_loss(sigmoid(predict(model, data, batch)))}
        first_step = None
        for step in range(1, config["steps"] + 1):
            evidence = train_epoch(model, optimizer, data, batch, shuffle, verify_step=step == 1)
            if step == 1:
                first_step = evidence["first_step"]
            if step in config["loss_steps"]:
                losses[step] = check_loss(sigmoid(predict(model, data, batch)))
        ratio = losses[config["steps"]] / losses[0]
        records[arm] = {"losses": losses, "first_step": first_step, "final_to_initial_loss": ratio}
        write_json(
            out / "diagnostic.json",
            {"target_ids": small_index["sample_id"].to_list(), "models": records},
        )
        if ratio > config["maximum_final_to_initial_loss"]:
            raise PipelineError(f"{arm} failed to learn the fixed diagnostic batch: {losses}")
        reporter.emit(
            "diagnostic",
            "active",
            f"{arm}: {losses[0]:.5f} to {losses[config['steps']]:.5f}",
            model=arm,
            first_step=first_step,
        )


def fit_network(
    plan: dict,
    fold: str,
    arm: str,
    seed: int,
    fit_data: DeviceWindows,
    dev_data: DeviceWindows,
    fit_index: pl.DataFrame,
    dev_index: pl.DataFrame,
    folder: Path,
    reporter: ProgressReporter,
) -> tuple[list[dict], dict[str, np.ndarray], dict]:
    train = plan["training"]
    device, batch = fit_data.values.device, train["batch_size"]
    evaluation_batch = train["eval_batch_size"]
    model = build_model(plan, arm, seed, device)
    initial_digest = hashlib.sha256()
    for parameter in model.state_dict().values():
        initial_digest.update(parameter.detach().cpu().numpy().tobytes())
    optimizer = optimizer_for(model, plan)
    shuffle = torch.Generator().manual_seed(seed)
    steps_per_epoch = (fit_index.height + batch - 1) // batch
    train_loss, development_loss = loss_function(fit_index), loss_function(dev_index)
    masks = {
        event: (dev_index["event"] == event).to_numpy() for event in sorted(set(dev_index["event"]))
    }
    event_losses = {event: loss_function(dev_index.filter(mask)) for event, mask in masks.items()}
    curve, telemetry, checkpoints = [], [], {}
    best = float("inf")

    def record(epoch: int, steps: int, phase: str) -> None:
        nonlocal best
        probabilities = sigmoid(predict(model, dev_data, evaluation_batch))
        dev_loss = development_loss(probabilities)
        fit_loss = train_loss(sigmoid(predict(model, fit_data, evaluation_batch)))
        point = {
            "fold": fold,
            "model": arm,
            "seed": seed,
            "epoch": epoch,
            "phase": phase,
            "optimizer_steps": steps,
            "epoch_progress": steps / steps_per_epoch,
            "train_log_loss": fit_loss,
            "development_log_loss": dev_loss,
            **{f"dev_{e}": event_losses[e](probabilities[mask]) for e, mask in masks.items()},
        }
        curve.append(point)
        save_as = []
        if steps > 0 and dev_loss < best:
            best = dev_loss
            save_as.append("selected")
        if phase == "epoch" and epoch in train["fixed_epochs"]:
            save_as.append(f"epoch_{epoch}")
        if save_as:
            state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
            for name in save_as:
                checkpoints[name] = (state, probabilities, point)

    def first_epoch_check(step: int) -> None:
        if step < steps_per_epoch and step % train["first_epoch_eval_interval_steps"] == 0:
            record(1, step, "within_epoch_1")

    started = time.perf_counter()
    record(0, 0, "initial")
    patience_reference, stale = float("inf"), 0
    stop_reason = "max_epochs"
    for epoch in range(1, train["max_epochs"] + 1):
        evidence = train_epoch(
            model,
            optimizer,
            fit_data,
            batch,
            shuffle,
            verify_step=epoch == 1,
            on_step=first_epoch_check if epoch == 1 else None,
        )
        telemetry.append(evidence)
        if evidence["steps"] != steps_per_epoch:
            raise PipelineError("The recorded optimizer step count differs from the fit plan.")
        record(epoch, steps_per_epoch * epoch, "epoch")
        current = curve[-1]["development_log_loss"]
        if epoch == 1:
            patience_reference = best
        elif current <= patience_reference - train["min_improvement"]:
            patience_reference, stale = current, 0
        else:
            stale += 1
        reporter.emit(
            "fit",
            "active",
            f"{fold}/{arm}/{seed} epoch {epoch} dev {current:.6f}",
            **curve[-1],
            stale_epochs=stale,
            first_step=evidence["first_step"],
        )
        if epoch >= train["minimum_epochs"] and stale >= train["patience_full_epochs"]:
            stop_reason = "patience"
            break

    predictions, chosen = {}, {}
    for schedule in SCHEDULES:
        state, expected, point = checkpoints[schedule]
        path = folder / f"seed_{seed}_{schedule}.pt"
        torch.save(state, path)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        restored = sigmoid(predict(model, dev_data, evaluation_batch))
        if not np.array_equal(expected, restored):
            raise PipelineError(f"Saved checkpoint predictions changed on reload: {path}")
        predictions[probability_column(arm, seed, schedule)] = restored
        chosen[schedule] = {
            **point,
            "checkpoint": path.name,
            "checkpoint_sha256": sha256_file(path),
        }
    minimum = min(curve[1:], key=lambda row: row["development_log_loss"])
    if chosen["selected"]["optimizer_steps"] != minimum["optimizer_steps"]:
        raise PipelineError("Selected checkpoint does not match the first minimum in the curve.")
    summary = {
        "initial_weights_sha256": initial_digest.hexdigest(),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "steps_per_epoch": steps_per_epoch,
        "epochs_run": len(telemetry),
        "stop_reason": stop_reason,
        "checkpoints": chosen,
        "elapsed_seconds": time.perf_counter() - started,
        "peak_allocated_mib": max(row["peak_allocated_mib"] for row in telemetry),
        "first_optimizer_step": telemetry[0]["first_step"],
    }
    return curve, predictions, summary


def fit_fold(
    out: Path,
    plan: dict,
    name: str,
    fit: pl.DataFrame,
    dev: pl.DataFrame,
    arms: dict,
    device: torch.device,
    reporter: ProgressReporter,
    *,
    existing: pl.DataFrame | None = None,
) -> pl.DataFrame:
    folder = out / "folds" / name
    folder.mkdir(parents=True, exist_ok=existing is not None)
    preprocessing = fit_preprocessing(fit)
    fit_values, dev_values = transform(fit, preprocessing), transform(dev, preprocessing)
    fit_index = target_index(fit)
    dev_rows = window_indices(dev, plan["max_window"])
    dev_index = target_index(dev).with_columns(
        dev["elapsed_seconds"],
        dev["round_num"],
        dev["part_index"],
        pl.Series("available_snapshots", (dev_rows >= 0).sum(axis=1)),
    )
    if existing is None:
        write_json(folder / "preprocessing.json", preprocessing)
        logistic = fit_logistic(fit, fit_values, plan)
        write_json(folder / "logistic.json", logistic)
        fit_index.write_parquet(folder / "fit_targets.parquet")
        predictions = dev_index.with_columns(
            pl.Series("logistic", logistic_predict(logistic, dev_values))
        )
        curves, summaries = [], {}
    else:
        if not dev_index.equals(existing.select(dev_index.columns)):
            raise PipelineError(
                "The conditional history MLP received different development targets."
            )
        predictions = existing
        curves = pl.read_csv(folder / "curves.csv").to_dicts()
        summaries = read_json(folder / "checkpoints.json")
    fit_windows = make_windows(fit, fit_values, window_indices(fit, plan["max_window"]), device)
    dev_windows = make_windows(dev, dev_values, dev_rows, device)
    for arm, config in arms.items():
        candidate_folder = folder / arm
        candidate_folder.mkdir()
        for seed in plan["seeds"]:
            curve, p, summary = fit_network(
                plan,
                name,
                arm,
                seed,
                fit_windows[config["window"]],
                dev_windows[config["window"]],
                fit_index,
                dev_index,
                candidate_folder,
                reporter,
            )
            curves.extend(curve)
            predictions = predictions.with_columns(
                *(pl.Series(column, values) for column, values in p.items())
            )
            summaries[f"{arm}/{seed}"] = summary
            pl.DataFrame(curves).write_csv(folder / "curves.csv")
            write_json(folder / "checkpoints.json", summaries)
    for seed in plan["seeds"]:
        initials = {
            summaries[f"{arm}/{seed}"]["initial_weights_sha256"]
            for arm in ("small1", "small8", "small1_d20")
        }
        if len(initials) != 1:
            raise PipelineError(
                "The small Transformer ablations started with different parameters."
            )
    predictions.write_parquet(folder / "predictions.parquet")
    return predictions


def fit(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    (out / "plan.json").write_bytes(PLAN.read_bytes())
    plan = read_json(out / "plan.json")
    reporter = ProgressReporter(out / "progress.jsonl")
    reporter.emit(
        "load", "active", "Locked the plan. Verifying exact archived data and historical folds."
    )
    started = time.perf_counter()
    folds = load_folds(plan)
    device, hardware = cuda_device(plan)
    split = {}
    for name, (train, development) in folds.items():
        split[name] = {
            role: {**counts(frame), "recordings": recording_roster(frame).to_dicts()}
            for role, frame in (("fit", train), ("development", development))
        }
    write_json(out / "splits.json", split)
    reporter.emit(
        "load",
        "completed",
        "Verified archive hashes, chronological events and disjoint identities.",
    )
    diagnose(plan, folds[plan["primary_fold"]][0], out, device, reporter)
    reporter.emit(
        "diagnostic", "completed", "All models learned the fixed batch. Starting fresh formal fits."
    )
    predictions = {
        name: fit_fold(out, plan, name, train, development, plan["candidates"], device, reporter)
        for name, (train, development) in folds.items()
    }
    scores, contrasts = score_groups(
        {**predictions, "rolling": pl.concat(predictions.values())}, plan
    )
    gate = history_gate(contrasts, plan)
    write_json(out / "history_gate.json", gate)
    reporter.emit(
        "evaluate",
        "active",
        f"Fixed history gate: train history MLP = {gate['train_history_mlp']}.",
    )
    if gate["train_history_mlp"]:
        predictions = {
            name: fit_fold(
                out,
                plan,
                name,
                train,
                development,
                plan["conditional_candidate"],
                device,
                reporter,
                existing=predictions[name],
            )
            for name, (train, development) in folds.items()
        }
        scores, contrasts = score_groups(
            {**predictions, "rolling": pl.concat(predictions.values())}, plan
        )
    scores.write_csv(out / "development_scores.csv")
    contrasts.write_csv(out / "development_contrasts.csv")
    source_files = (
        Path(__file__),
        ROOT / "scripts/score_mirage_retrain.py",
        ROOT / "code/src/cs2_pipeline/temporal_net.py",
        ROOT / "uv.lock",
    )
    artifacts = {path: digest for path, digest in hashes(out).items() if path != "progress.jsonl"}
    write_json(
        out / "selection_lock.json",
        {
            "locked_at_utc": datetime.now(UTC).isoformat(),
            "elapsed_seconds": time.perf_counter() - started,
            "device": hardware,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "polars": pl.__version__,
            "source_sha256": {
                path.resolve().relative_to(ROOT).as_posix(): sha256_file(path)
                for path in source_files
            },
            "artifacts": artifacts,
            "history_mlp_trained": gate["train_history_mlp"],
            "evaluated_scope": "Historical development folds only. Reserved events were absent.",
        },
    )
    reporter.emit("save", "completed", "Locked model choices, predictions and checkpoint digests.")


def score_retrospective(out: Path) -> None:
    lock_path = out / "selection_lock.json"
    lock = read_json(lock_path)
    verify_hashes(out, lock["artifacts"])
    verify_hashes(ROOT, lock["source_sha256"])
    plan = read_json(out / "plan.json")
    scope = plan["retrospective"]
    folder = out / "retrospective"
    folder.mkdir()
    reporter = ProgressReporter(folder / "progress.jsonl")
    reporter.emit(
        "load", "active", "Historical selection verified. Opening the observed 50-map data."
    )
    _, frame = load_v1(ROOT, ROOT / scope["dataset"], scope["dataset_sha256"])
    cohort = counts(frame)
    if any(cohort[key] != scope[key] for key in ("matches", "rounds", "samples")):
        raise PipelineError("The observed 50-map targets differ from the archived receipt.")
    roster = recording_roster(frame)
    development_splits = read_json(out / "splits.json")
    for fold in development_splits.values():
        for reference in fold.values():
            if reference["last_date"] >= cohort["first_date"]:
                raise PipelineError("Nonchronological 50-map retrospective scope.")
            reference_roster = pl.DataFrame(reference["recordings"])
            for key in ("event", "match_id", "map_id", "demo_sha256"):
                if set(roster[key]) & set(reference_roster[key]):
                    raise PipelineError(f"Historical development overlaps retrospective {key}.")
    device, hardware = cuda_device(plan)
    model_dir = out / "folds" / plan["primary_fold"]
    scaled = transform(frame, read_json(model_dir / "preprocessing.json"))
    rows = window_indices(frame, plan["max_window"])
    windows = make_windows(frame, scaled, rows, device)
    predictions = {"logistic": logistic_predict(read_json(model_dir / "logistic.json"), scaled)}
    arms = dict(plan["candidates"])
    if lock["history_mlp_trained"]:
        arms.update(plan["conditional_candidate"])
    for arm, config in arms.items():
        for seed in plan["seeds"]:
            model = build_model(plan, arm, seed, device)
            for schedule in SCHEDULES:
                checkpoint = model_dir / arm / f"seed_{seed}_{schedule}.pt"
                model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
                logits = predict(
                    model, windows[config["window"]], plan["training"]["eval_batch_size"]
                )
                predictions[probability_column(arm, seed, schedule)] = sigmoid(logits)
    table = target_index(frame).with_columns(
        *(pl.Series(column, p) for column, p in predictions.items())
    )
    scores, contrasts = score_groups({"observed_50": table}, plan)
    table.write_parquet(folder / "predictions.parquet")
    scores.write_csv(folder / "scores.csv")
    contrasts.write_csv(folder / "contrasts.csv")
    write_json(
        folder / "report.json",
        {
            "scored_at_utc": datetime.now(UTC).isoformat(),
            "selection_lock_sha256": sha256_file(lock_path),
            "device": hardware,
            "scope": scope["policy"],
            "counts": cohort,
            "recordings": roster.to_dicts(),
            "artifacts": {
                path.name: sha256_file(path)
                for path in sorted(folder.glob("*"))
                if path.name != "progress.jsonl"
            },
        },
    )
    reporter.emit(
        "evaluate", "completed", "Scored the observed 50 maps with locked 47-map checkpoints."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "retrospective"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.phase == "fit":
        fit(args.out.resolve())
    else:
        score_retrospective(args.out.resolve())


if __name__ == "__main__":
    main()
