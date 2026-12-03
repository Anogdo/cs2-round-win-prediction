"""Fit nested historical Mirage comparisons and score the separately locked retrospective."""

from __future__ import annotations

import argparse
import hashlib
import math
import platform
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from scipy.optimize import minimize_scalar
from torch import nn
from torch.nn import functional as F

from cs2_pipeline.dataset import write_json
from cs2_pipeline.grouped_net import GroupedMLP, GroupedTransformer
from cs2_pipeline.parse import sha256_file
from cs2_pipeline.phase2_bomb import BOMB
from cs2_pipeline.phase2_compare import counts
from cs2_pipeline.phase2_data import ROOT
from cs2_pipeline.phase2_temporal import fit_logistic, network_arrays, transform
from cs2_pipeline.progress import ProgressReporter
from cs2_pipeline.schema import PipelineError
from cs2_pipeline.temporal_data import load_v1, window_indices
from cs2_pipeline.temporal_net import DeviceWindows, WindowTransformer, predict
from scripts.fit_matched34_transformers import read_json
from scripts.fit_mirage_retrain import WindowMLP, recording_roster
from scripts.fit_mirage_snapshot_epochs import cuda_device, hashes, target_index, verify_hashes
from scripts.mirage_grouped_data import (
    attach,
    causal_features,
    collect_replay_states,
    fit_scalers,
    historical_folds,
    names_by_group,
    verify_earlier,
)

GROUP_ARMS = ("group_fixed", "group_warm", "group_hist")


def logit_column(arm: str, seed: str | int, policy: str) -> str:
    return f"{arm}__{seed}__{policy}"


def arm_seeds(plan: dict) -> dict[str, list]:
    return {"logistic": ["det"], **{arm: plan["seeds"] for arm in plan["candidates"]}}


def make_model(
    plan: dict, arm: str, seed: int, columns: list[str], device: torch.device
) -> nn.Module:
    torch.manual_seed(seed)
    settings = plan["candidates"][arm]
    kind = settings["kind"]
    arch = plan["transformer"]
    if kind == "plain_mlp":
        return WindowMLP(len(columns), {"window": 1, "hidden_dim": 32, "dropout": 0.1}).to(device)
    if kind == "plain_transformer":
        return WindowTransformer(len(columns), plan["max_window"], arch).to(device)
    base, extra = names_by_group(plan)
    indices = [[columns.index(column) for column in names] for names in base.values()]
    if kind == "group_transformer":
        model = GroupedTransformer(indices, arch)
    else:
        model = GroupedMLP(indices, arch["hidden_dim"], plan["group_mlp"])
    if settings["history"]:
        model.projection.add_history(
            [[columns.index(column) for column in names] for names in extra.values()]
        )
    return model.to(device)


def learning_rate(spec: dict, schedule: str, step: int) -> float:
    peak, warm = spec["learning_rate"], spec["warmup_steps"]
    if schedule == "fixed":
        return peak
    if step <= warm:
        return peak * step / warm
    progress = (step - warm) / (spec["max_steps"] - warm)
    final = spec["final_learning_rate"]
    return final + 0.5 * (peak - final) * (1 + math.cos(math.pi * progress))


def model_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu() for key, value in model.state_dict().items()}


def fingerprint(state: dict[str, torch.Tensor], prefix: str = "") -> str:
    digest = hashlib.sha256()
    for key, value in state.items():
        if key.startswith(prefix) and not key.startswith("projection.history."):
            digest.update(key.encode())
            digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def binary_loss(y: np.ndarray, logits: np.ndarray, w: np.ndarray) -> float:
    signed = np.where(y == 1, -logits, logits)
    return float(np.average(np.logaddexp(0, signed), weights=w))


def weighted_targets(frame: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return frame["y_ct_win"].to_numpy(), frame["round_weight"].to_numpy()


def fit_temperature(table: pl.DataFrame, column: str, bounds: list[float]) -> dict[str, float]:
    y, w = weighted_targets(table)
    logits = table[column].to_numpy()
    result = minimize_scalar(
        lambda log_t: binary_loss(y, logits / math.exp(log_t), w),
        method="bounded",
        bounds=tuple(map(math.log, bounds)),
        options={"xatol": 1e-10},
    )
    if not result.success or not math.isfinite(result.fun):
        raise PipelineError(f"Temperature fitting failed for {column}.")
    return {
        "temperature": math.exp(result.x),
        "fit_log_loss_raw": binary_loss(y, logits, w),
        "fit_log_loss_temperature": float(result.fun),
    }


def score_index(frame: pl.DataFrame) -> pl.DataFrame:
    return target_index(frame).with_columns(
        frame["elapsed_seconds"],
        frame["round_num"],
        frame["ct_alive_count"],
        frame["t_alive_count"],
        frame[BOMB],
    )


def tensorize(
    frame: pl.DataFrame,
    preprocs: tuple[dict, dict],
    device: torch.device,
) -> tuple[DeviceWindows, DeviceWindows]:
    rows = window_indices(frame, 1)
    return tuple(
        DeviceWindows.from_arrays(*network_arrays(frame, transform(frame, pre), rows, 1), device)
        for pre in preprocs
    )


def fit_budget(
    plan: dict,
    arm: str,
    seed: int,
    fit_data: DeviceWindows,
    dev_data: DeviceWindows,
    fit_index: pl.DataFrame,
    dev_index: pl.DataFrame,
    columns: list[str],
    capture: set[int],
) -> tuple[list[dict], dict, dict]:
    started = time.perf_counter()
    batch = plan["training"]["batch_size"]
    spec = plan["training"]
    schedule = plan["candidates"][arm]["schedule"]
    device = fit_data.values.device
    evaluation_batch = spec["eval_batch_size"]
    checkpoints = set(spec["selection_grid"]) | capture
    total_steps = spec["max_steps"]
    steps_per_epoch = math.ceil(fit_index.height / batch)
    model = make_model(plan, arm, seed, columns, device)
    initial = model_state(model)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=spec["learning_rate"],
        weight_decay=spec["weight_decay"],
        foreach=False,
        fused=False,
    )
    shuffle = torch.Generator().manual_seed(seed)
    train_y, train_w = weighted_targets(fit_index)
    dev_y, dev_w = weighted_targets(dev_index)
    masks = {e: (dev_index["event"] == e).to_numpy() for e in sorted(set(dev_index["event"]))}
    normalizer = fit_data.weights.mean() * batch
    traces, retained = [], {}

    def evaluate(step: int, epoch: int, epoch_end: bool) -> None:
        z = predict(model, dev_data, evaluation_batch)
        train_z = predict(model, fit_data, evaluation_batch)
        row = {
            "model": arm,
            "seed": seed,
            "step": step,
            "epoch": epoch,
            "epoch_end": epoch_end,
            "epoch_fraction": step / steps_per_epoch,
            "learning_rate": learning_rate(spec, schedule, step) if step else None,
            "train_log_loss": binary_loss(train_y, train_z, train_w),
            "development_log_loss": binary_loss(dev_y, z, dev_w),
            **{f"dev_{event}": binary_loss(dev_y[m], z[m], dev_w[m]) for event, m in masks.items()},
        }
        if not all(math.isfinite(row[key]) for key in ("train_log_loss", "development_log_loss")):
            raise PipelineError(f"Nonfinite evaluation loss at {arm}/{seed}/{step}.")
        traces.append(row)
        if step in capture:
            retained[step] = (model_state(model), z)
        model.train()

    step, epoch = 0, 0
    first = None
    torch.cuda.reset_peak_memory_stats(device)
    evaluate(step, epoch, False)
    while step < total_steps:
        epoch += 1
        order = torch.randperm(len(fit_data.targets), generator=shuffle).to(device)
        for batch_index, ids in enumerate(order.split(batch), start=1):
            step += 1
            optimizer.param_groups[0]["lr"] = learning_rate(spec, schedule, step)
            if step == 1:
                before = model.readout.weight.detach().clone()
            optimizer.zero_grad(set_to_none=True)
            logits = model(*fit_data.batch(ids))
            losses = F.binary_cross_entropy_with_logits(
                logits, fit_data.targets[ids], reduction="none"
            )
            loss = (losses * fit_data.weights[ids]).sum() / normalizer
            loss.backward()
            optimizer.step()
            if step == 1:
                grad = model.readout.weight.grad
                if grad is None or grad.device != device or logits.dtype != torch.float32:
                    raise PipelineError("The first step did not run in CUDA FP32.")
                update = (model.readout.weight.detach() - before).abs().max().item()
                first = {
                    "loss": loss.item(),
                    "gradient_l2": grad.norm().item(),
                    "max_readout_update": update,
                    "device": str(logits.device),
                }
                if any(
                    not math.isfinite(first[key]) or first[key] <= 0
                    for key in ("loss", "gradient_l2", "max_readout_update")
                ):
                    raise PipelineError(f"No finite parameter update at {arm}/{seed}.")
            epoch_end = batch_index == steps_per_epoch
            if (
                epoch_end
                or step in checkpoints
                or step == total_steps
                or (epoch == 1 and step % spec["first_epoch_interval"] == 0)
            ):
                evaluate(step, epoch, epoch_end)
            if step == total_steps:
                break
    if set(retained) != capture:
        raise PipelineError("An allowed selection checkpoint was not reached.")
    summary = {
        "steps": step,
        "steps_per_epoch": steps_per_epoch,
        "completed_epochs": step // steps_per_epoch,
        "parameters": sum(p.numel() for p in model.parameters()),
        "initial_weights_sha256": fingerprint(initial),
        "initial_four_projections_sha256": fingerprint(initial, "projection.base."),
        "first_step": first,
        "elapsed_seconds": time.perf_counter() - started,
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
    }
    return traces, retained, summary


def choose_checkpoints(curves: pl.DataFrame, plan: dict) -> dict:
    grid = plan["training"]["selection_grid"]
    selected = {}
    for arm in plan["candidates"]:
        rows = curves.filter((pl.col("model") == arm) & pl.col("step").is_in(grid))
        grouped = (
            rows.group_by("step")
            .agg(
                pl.col("development_log_loss").mean().alias("loss"),
                pl.col("seed").n_unique().alias("seeds"),
            )
            .sort("step")
        )
        if (
            grouped["step"].to_list() != grid
            or set(grouped["seeds"]) != {len(plan["seeds"])}
            or rows.height != len(grid) * len(plan["seeds"])
        ):
            raise PipelineError(f"Missing inner checkpoint coverage for {arm}.")
        step, loss, _ = grouped.row(grouped["loss"].arg_min())
        selected[arm] = {"step": step, "inner_log_loss": loss}
    best = min(GROUP_ARMS, key=lambda arm: selected[arm]["inner_log_loss"])
    return {"arms": selected, "best_group": best}


def signature_check(summaries: dict, plan: dict) -> None:
    for seed in plan["seeds"]:
        for arms in (
            ("small_fixed", "small_warm"),
            ("group_fixed", "group_warm", "group_hist"),
            ("group_mlp", "group_mlp_hist"),
        ):
            if len({summaries[f"{arm}/{seed}"]["initial_weights_sha256"] for arm in arms}) != 1:
                raise PipelineError("An ablation changed the common initialized parameters.")
        grouped = (
            arm for arm, spec in plan["candidates"].items() if spec["kind"].startswith("group_")
        )
        if (
            len({summaries[f"{arm}/{seed}"]["initial_four_projections_sha256"] for arm in grouped})
            != 1
        ):
            raise PipelineError("Grouped candidates did not initialize the same four projections.")


def score_from_directory(
    folder: Path,
    frame: pl.DataFrame,
    plan: dict,
    step_choice: dict,
    device: torch.device,
    *,
    calibration_only: bool = False,
    expected: dict | None = None,
) -> pl.DataFrame:
    preprocessing = tuple(
        read_json(folder / fn) for fn in ("preprocessing.json", "history_preprocessing.json")
    )
    windows = tensorize(frame, preprocessing, device)
    logistic = read_json(folder / "logistic.json")
    z = transform(frame, preprocessing[0]) @ logistic["coefficients"] + logistic["intercept"]
    predictions = {logit_column("logistic", "det", "selected"): z}
    for arm, setting in plan["candidates"].items():
        has_history = int(setting["history"])
        policies = {"selected": step_choice["arms"][arm]["step"]}
        if not calibration_only:
            policies.update({f"step_{step}": step for step in plan["training"]["fixed_steps"]})
        for seed in plan["seeds"]:
            model = make_model(plan, arm, seed, preprocessing[has_history]["columns"], device)
            for step in sorted(set(policies.values())):
                path = folder / arm / f"seed_{seed}_step_{step}.pt"
                model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
                logits = predict(model, windows[has_history], plan["training"]["eval_batch_size"])
                if expected is not None and not np.array_equal(
                    logits, expected[arm, seed][step][1]
                ):
                    raise PipelineError(f"Checkpoint reload altered logits: {path}")
                for policy, saved_step in policies.items():
                    if step == saved_step:
                        predictions[logit_column(arm, seed, policy)] = logits
    if not calibration_only:
        for column, fit in step_choice["temperatures"].items():
            calibrated = column.replace("__selected", "__calibrated")
            predictions[calibrated] = predictions[column] / fit["temperature"]
        best = step_choice["best_group"]
        for seed in plan["seeds"]:
            for policy in ("selected", "calibrated"):
                predictions[logit_column("best_group", seed, policy)] = predictions[
                    logit_column(best, seed, policy)
                ]
    return score_index(frame).with_columns(*(pl.Series(name, z) for name, z in predictions.items()))


def train_fold(
    folder: Path,
    plan: dict,
    fit: pl.DataFrame,
    dev: pl.DataFrame,
    device: torch.device,
    reporter: ProgressReporter,
    choice: dict | None,
) -> tuple[dict, dict]:
    preprocs = fit_scalers(fit, plan)
    fit_index, dev_index = target_index(fit), target_index(dev)
    fit_index.write_parquet(folder / "fit_targets.parquet")
    fit_data, dev_data = tensorize(fit, preprocs, device), tensorize(dev, preprocs, device)
    write_json(folder / "preprocessing.json", preprocs[0])
    write_json(folder / "history_preprocessing.json", preprocs[1])
    write_json(folder / "logistic.json", fit_logistic(fit, transform(fit, preprocs[0]), plan))
    curves, summaries, cached = [], {}, {}
    for arm, spec in plan["candidates"].items():
        idx = int(spec["history"])
        targets = (
            set(plan["training"]["selection_grid"])
            if choice is None
            else {choice["arms"][arm]["step"], *plan["training"]["fixed_steps"]}
        )
        for seed in plan["seeds"]:
            trace, states, run = fit_budget(
                plan,
                arm,
                seed,
                fit_data[idx],
                dev_data[idx],
                fit_index,
                dev_index,
                preprocs[idx]["columns"],
                targets,
            )
            curves.extend(trace)
            cached[arm, seed] = states
            summaries[f"{arm}/{seed}"] = run
            reporter.emit(
                "fit",
                "active",
                f"{folder.name}/{arm}/{seed}: {run['steps']} CUDA steps",
                fold=folder.name,
                model=arm,
                seed=seed,
                **run,
            )
        pl.DataFrame(curves).write_csv(folder / "curves.csv")
    signature_check(summaries, plan)
    if choice is None:
        choice = choose_checkpoints(pl.DataFrame(curves), plan)
    for (arm, seed), states in cached.items():
        directory = folder / arm
        directory.mkdir(exist_ok=True)
        steps = {choice["arms"][arm]["step"]} if folder.name == "rio_inner" else set(states)
        checkpoint_rows = []
        for step in sorted(steps):
            path = directory / f"seed_{seed}_step_{step}.pt"
            torch.save(states[step][0], path)
            checkpoint_rows.append(
                {
                    "step": step,
                    "file": path.relative_to(folder).as_posix(),
                    "sha256": sha256_file(path),
                }
            )
        summaries[f"{arm}/{seed}"]["checkpoints"] = checkpoint_rows
    write_json(folder / "checkpoints.json", summaries)
    return choice, cached


def lock_outer_selection(
    plan: dict,
    parent: Path,
    calibration_tables: list[Path],
    outer: pl.DataFrame,
) -> dict[str, Any]:
    curves = parent / "curves.csv"
    choice = choose_checkpoints(pl.read_csv(curves), plan)
    columns = [
        logit_column(arm, seed, "selected")
        for arm, seeds in arm_seeds(plan).items()
        for seed in seeds
    ]
    index_cols = [*target_index(outer).columns, *columns]
    cal = pl.concat([pl.read_parquet(path, columns=index_cols) for path in calibration_tables])
    verify_earlier(cal, outer)
    if cal["sample_id"].n_unique() != cal.height:
        raise PipelineError("Cross-fitted temperature input contains repeated prediction targets.")
    choice.update(
        {
            "locked_at_utc": datetime.now(UTC).isoformat(),
            "inner_fold": parent.name,
            "inner_curves_sha256": sha256_file(curves),
            "calibration": counts(cal),
            "calibration_tables": {
                path.relative_to(parent.parent.parent).as_posix(): sha256_file(path)
                for path in calibration_tables
            },
            "temperatures": {
                column: fit_temperature(cal, column, plan["calibration"]["temperature_bounds"])
                for column in columns
            },
        }
    )
    return choice


def fit(out: Path) -> None:
    receipt = read_json(out / "data_receipt.json")
    verify_hashes(out, receipt["artifacts"])
    plan = read_json(out / "plan.json")
    progress = ProgressReporter(out / "training_progress.jsonl")
    started = time.perf_counter()
    _, folds, rio_late = historical_folds(plan)
    device, hardware = cuda_device(plan)
    history = pl.read_parquet(out / "history.parquet")
    (out / "folds").mkdir()
    previous_tables = []
    for name, (fit_part, dev_part) in folds.items():
        fit_part, dev_part = attach(fit_part, history), attach(dev_part, history)
        folder = out / "folds" / name
        folder.mkdir()
        choice = None
        if name != "rio_inner":
            parent = out / "folds" / plan["inner"]["parent_by_fold"][name]
            choice = lock_outer_selection(plan, parent, previous_tables, dev_part)
            write_json(folder / "selection.json", choice)
            progress.emit(
                "select",
                "completed",
                f"{name}: locked earlier selection from {parent.name}",
                fold=name,
                best_group=choice["best_group"],
                calibration=choice["calibration"],
            )
        selected, cached = train_fold(folder, plan, fit_part, dev_part, device, progress, choice)
        if name == "rio_inner":
            write_json(
                folder / "selection.json",
                {
                    **selected,
                    "selected_on": "Rio through April 14",
                    "calibration": "Later Rio only",
                },
            )
            table = score_from_directory(
                folder, attach(rio_late, history), plan, selected, device, calibration_only=True
            )
            path = folder / "calibration_predictions.parquet"
        else:
            table = score_from_directory(folder, dev_part, plan, selected, device, expected=cached)
            path = folder / "predictions.parquet"
        table.write_parquet(path)
        previous_tables.append(path)
        del cached
        progress.emit("evaluate", "completed", f"{name}: saved {table.height} aligned forecasts")
    baseline_dir = ROOT / plan["baseline"]["run"]
    old = pl.read_csv(baseline_dir / "folds/bounty_ewc/curves.csv").filter(
        (pl.col("model") == "small1") & (pl.col("phase") == "epoch") & (pl.col("epoch") == 1)
    )
    new = pl.read_csv(out / "folds/bounty_ewc/curves.csv").filter(
        (pl.col("model") == "small_fixed") & pl.col("epoch_end") & (pl.col("epoch") == 1)
    )
    drift = float(
        np.max(
            np.abs(
                old.sort("seed")["development_log_loss"].to_numpy()
                - new.sort("seed")["development_log_loss"].to_numpy()
            )
        )
    )
    if drift > 1e-7:
        raise PipelineError(
            "The matched one-token control did not reproduce the first-epoch curve."
        )
    code = (
        Path(__file__),
        ROOT / "scripts/mirage_grouped_data.py",
        ROOT / "scripts/fit_mirage_retrain.py",
        ROOT / "code/src/cs2_pipeline/grouped_net.py",
        ROOT / "code/src/cs2_pipeline/temporal_net.py",
        ROOT / "uv.lock",
    )
    write_json(
        out / "selection_lock.json",
        {
            "locked_at_utc": datetime.now(UTC).isoformat(),
            "device": hardware,
            "python": platform.python_version(),
            "training_and_scoring_seconds": time.perf_counter() - started,
            "outer_fits": len(folds) - 1,
            "neural_fits": len(folds) * len(plan["seeds"]) * len(plan["candidates"]),
            "max_first_epoch_small_control_log_loss_delta": drift,
            "source_sha256": {
                path.resolve().relative_to(ROOT).as_posix(): sha256_file(path) for path in code
            },
            "artifacts": {
                rel: digest
                for rel, digest in hashes(out).items()
                if rel != "training_progress.jsonl"
            },
        },
    )
    progress.emit(
        "save", "completed", "Historical selections, temperatures and checkpoints locked."
    )


def retrospective(out: Path, *, replay_compatibility: bool = False) -> None:
    lock_path = out / "selection_lock.json"
    lock = read_json(lock_path)
    verify_hashes(out, lock["artifacts"])
    code_hashes = lock["source_sha256"]
    recovery_digest = None
    if replay_compatibility:
        directory = out / "replay_compatibility"
        recovery_path = directory / "receipt.json"
        recovery = read_json(recovery_path)
        allowed = {"scripts/fit_mirage_grouped.py", "scripts/mirage_grouped_data.py"}
        if (
            recovery["selection_lock_sha256"] != sha256_file(lock_path)
            or set(recovery["retrospective_source_sha256"]) != allowed
        ):
            raise PipelineError(
                "The replay compatibility receipt does not identify this frozen run."
            )
        verify_hashes(directory / "frozen_sources", {path: code_hashes[path] for path in allowed})
        code_hashes = code_hashes | recovery["retrospective_source_sha256"]
        recovery_digest = sha256_file(recovery_path)
    verify_hashes(ROOT, code_hashes)
    plan = read_json(out / "plan.json")
    baseline = read_json(ROOT / plan["baseline"]["run"] / "plan.json")
    scope = baseline["retrospective"]
    dest = out / "retrospective"
    dest.mkdir()
    progress = ProgressReporter(dest / "progress.jsonl")
    metadata, frame = load_v1(ROOT, ROOT / scope["dataset"], scope["dataset_sha256"])
    cohort = counts(frame)
    if any(scope[key] != cohort[key] for key in ("matches", "rounds", "samples")):
        raise PipelineError("The retrospective targets differ from the baseline.")
    roster = recording_roster(frame)
    for fold in read_json(out / "splits.json").values():
        for earlier in fold.values():
            if earlier["last_date"] >= cohort["first_date"]:
                raise PipelineError("The 50-map cohort is not strictly later.")
            prior = pl.DataFrame(earlier["recordings"])
            for key in ("event", "match_id", "map_id", "demo_sha256"):
                if set(prior[key]) & set(roster[key]):
                    raise PipelineError(f"Overlap with the 50-map retrospective by {key}.")
    states, events, receipts = collect_replay_states(
        frame, metadata["sources"], progress, retrospective=True
    )
    history = causal_features(frame, states, plan)
    history.write_parquet(dest / "history.parquet")
    events.write_parquet(dest / "replay_events.parquet")
    device, _ = cuda_device(plan)
    folder = out / "folds" / baseline["primary_fold"]
    choice = read_json(folder / "selection.json")
    scores = score_from_directory(folder, attach(frame, history), plan, choice, device)
    scores.write_parquet(dest / "predictions.parquet")
    write_json(
        dest / "receipt.json",
        {
            "selection_lock_sha256": sha256_file(lock_path),
            "counts": cohort,
            "recordings": receipts,
            "scored_at_utc": datetime.now(UTC).isoformat(),
            "dataset_sha256": scope["dataset_sha256"],
            "replay_compatibility_receipt_sha256": recovery_digest,
            "artifacts": {
                name: sha256_file(dest / name)
                for name in ("history.parquet", "replay_events.parquet", "predictions.parquet")
            },
        },
    )
    progress.emit(
        "evaluate", "completed", f"Scored {scores.height} targets with the locked 47-map models."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "retrospective"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--replay-compatibility", action="store_true")
    args = parser.parse_args()
    if args.phase == "fit":
        if args.replay_compatibility:
            parser.error("--replay-compatibility applies to locked retrospective replay intake")
        fit(args.out.resolve())
    else:
        retrospective(args.out.resolve(), replay_compatibility=args.replay_compatibility)
