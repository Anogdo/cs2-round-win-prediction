"""Train the matched player-level models, then evaluate the frozen 50-map retrospective."""

from __future__ import annotations

import argparse
import math
import platform
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F

from cs2_pipeline.dataset import write_json
from cs2_pipeline.parse import sha256_file
from cs2_pipeline.phase2_compare import sigmoid
from cs2_pipeline.phase2_data import ROOT
from cs2_pipeline.phase2_temporal import fit_logistic, logistic_predict, network_arrays
from cs2_pipeline.player_net import PlayerPoolingMLP, PlayerTransformer
from cs2_pipeline.progress import ProgressReporter
from cs2_pipeline.schema import PipelineError
from cs2_pipeline.temporal_data import load_v1
from cs2_pipeline.temporal_net import DeviceWindows, predict, train_epoch
from scripts.fit_matched34_transformers import read_json
from scripts.fit_mirage_grouped import (
    binary_loss,
    fingerprint,
    logit_column,
    model_state,
    weighted_targets,
)
from scripts.fit_mirage_retrain import WindowMLP, optimizer_for, recording_roster
from scripts.fit_mirage_snapshot_epochs import cuda_device, hashes, target_index, verify_hashes
from scripts.mirage_player_data import (
    attach_spatial,
    encode_values,
    fit_preprocessors,
    ingest,
    inherited_folds,
)

NEURAL = {
    "v1_mlp": "v1",
    "player_pool": "full",
    "player_transformer": "full",
    "player_no_xyz": "no_xyz",
}
LOGISTIC = {"v1_logistic": "v1", "space_logistic": "spatial"}


def model_for(arm: str, seed: int, plan: dict, fitted: dict, device: torch.device) -> nn.Module:
    torch.manual_seed(seed)
    width = plan["feature_count"]
    arch = plan["transformer"]
    if arm == "v1_mlp":
        return WindowMLP(width, {"window": 1, "hidden_dim": 32, "dropout": 0.1}).to(device)
    player = fitted["player"]
    args = (width, player["player_width"], player["max_players"])
    if arm == "player_pool":
        return PlayerPoolingMLP(*args, arch["hidden_dim"], plan["pool_mlp"]).to(device)
    return PlayerTransformer(*args, arch).to(device)


def windows(
    frame: pl.DataFrame, values: dict[str, np.ndarray], device: torch.device
) -> dict[str, DeviceWindows]:
    rows = np.arange(frame.height).reshape(-1, 1)
    return {
        name: DeviceWindows.from_arrays(*network_arrays(frame, values[name], rows, 1), device)
        for name in dict.fromkeys(NEURAL.values())
    }


def diagnostics(
    out: Path,
    plan: dict,
    frame: pl.DataFrame,
    alive: pl.DataFrame,
    device: torch.device,
    progress: ProgressReporter,
) -> None:
    spec = plan["diagnostic"]
    seed = plan["primary_seed"]
    fitted = fit_preprocessors(frame, alive, plan)
    values, _ = encode_values(frame, alive, fitted)
    all_targets = target_index(frame)
    outcomes, _ = weighted_targets(all_targets)
    rng = np.random.default_rng(seed)
    chosen = sorted(
        np.concatenate(
            [
                rng.choice(
                    np.flatnonzero(outcomes == label), spec["targets_per_class"], replace=False
                )
                for label in (0, 1)
            ]
        ).tolist()
    )
    small = frame[chosen]
    y, w = weighted_targets(all_targets[chosen])
    mini = windows(small, {k: array[chosen] for k, array in values.items()}, device)
    evidence = {}
    for arm, input_kind in NEURAL.items():
        model = model_for(arm, seed, plan, fitted, device)
        optimizer = optimizer_for(model, plan)
        shuffle = torch.Generator().manual_seed(seed)
        data = mini[input_kind]
        losses = {0: binary_loss(y, predict(model, data, len(chosen)), w)}
        first = None
        for step in range(1, spec["steps"] + 1):
            stats = train_epoch(model, optimizer, data, len(chosen), shuffle, verify_step=step == 1)
            if step == 1:
                first = stats["first_step"]
            if step in spec["check_steps"]:
                losses[step] = binary_loss(y, predict(model, data, len(chosen)), w)
        ratio = losses[spec["steps"]] / losses[0]
        evidence[arm] = {
            "batch_log_loss": losses,
            "first_cuda_step": first,
            "final_to_initial": ratio,
        }
        progress.emit(
            "diagnostic",
            "active",
            f"{arm}: {losses[0]:.5f} to {losses[spec['steps']]:.5f}",
            **evidence[arm],
        )
        if ratio > spec["max_loss_ratio"]:
            raise PipelineError(f"{arm} failed to learn the fixed diagnostic batch.")
    write_json(
        out / "diagnostic.json", {"sample_ids": small["sample_id"].to_list(), "models": evidence}
    )


def fit_budget(
    model: nn.Module,
    arm: str,
    seed: int,
    plan: dict,
    fit: DeviceWindows,
    dev: DeviceWindows,
    fit_index: pl.DataFrame,
    dev_index: pl.DataFrame,
    capture: set[int],
) -> tuple[list[dict], dict, dict]:
    spec = plan["training"]
    batch, eval_batch, budget = spec["batch_size"], spec["eval_batch_size"], spec["max_steps"]
    grid = set(spec["selection_grid"]) | capture
    steps_per_epoch = math.ceil(fit_index.height / batch)
    device = fit.values.device
    optimizer = optimizer_for(model, plan)
    shuffle = torch.Generator().manual_seed(seed)
    initial = model_state(model)
    y_fit, w_fit = weighted_targets(fit_index)
    y_dev, w_dev = weighted_targets(dev_index)
    event_masks = {
        event: (dev_index["event"] == event).to_numpy() for event in sorted(set(dev_index["event"]))
    }
    normalizer = fit.weights.mean() * batch
    curves, states = [], {}

    def evaluate(step: int, epoch: int, epoch_end: bool) -> None:
        logits = predict(model, dev, eval_batch)
        train_logits = predict(model, fit, eval_batch)
        train_loss, dev_loss = (
            binary_loss(y_fit, train_logits, w_fit),
            binary_loss(y_dev, logits, w_dev),
        )
        if not math.isfinite(train_loss) or not math.isfinite(dev_loss):
            raise PipelineError(f"Nonfinite eval-mode loss at {arm}/{seed}/{step}.")
        curves.append(
            {
                "model": arm,
                "seed": seed,
                "step": step,
                "epoch": epoch,
                "epoch_end": epoch_end,
                "epoch_fraction": step / steps_per_epoch,
                "train_log_loss": train_loss,
                "development_log_loss": dev_loss,
                **{
                    f"dev_{event}": binary_loss(y_dev[m], logits[m], w_dev[m])
                    for event, m in event_masks.items()
                },
            }
        )
        if step in capture:
            states[step] = (model_state(model), logits)
        model.train()

    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    step, epoch = 0, 0
    first_step = None
    evaluate(0, 0, False)
    while step < budget:
        epoch += 1
        order = torch.randperm(len(fit.targets), generator=shuffle).to(device)
        for batch_number, selection in enumerate(order.split(batch), start=1):
            step += 1
            if step == 1:
                before = model.readout.weight.detach().clone()
            optimizer.zero_grad(set_to_none=True)
            logits = model(*fit.batch(selection))
            loss = F.binary_cross_entropy_with_logits(
                logits, fit.targets[selection], reduction="none"
            )
            loss = (loss * fit.weights[selection]).sum() / normalizer
            loss.backward()
            optimizer.step()
            if step == 1:
                grad = model.readout.weight.grad
                if grad is None or grad.device != device or logits.dtype != torch.float32:
                    raise PipelineError("The first step did not run in CUDA FP32.")
                first_step = {
                    "device": str(device),
                    "loss": loss.item(),
                    "gradient_l2": grad.norm().item(),
                    "max_parameter_change": (model.readout.weight.detach() - before)
                    .abs()
                    .max()
                    .item(),
                }
                if any(
                    not math.isfinite(v) or v <= 0 for k, v in first_step.items() if k != "device"
                ):
                    raise PipelineError(
                        f"The initial pass has no finite optimizer update at {arm}/{seed}."
                    )
            epoch_end = batch_number == steps_per_epoch
            if (
                step in grid
                or epoch_end
                or step == budget
                or (epoch == 1 and step % spec["first_epoch_interval"] == 0)
            ):
                evaluate(step, epoch, epoch_end)
            if step == budget:
                break
    if set(states) != capture:
        raise PipelineError("Training did not reach an expected checkpoint.")
    return (
        curves,
        states,
        {
            "optimizer_steps": step,
            "steps_per_epoch": steps_per_epoch,
            "parameters": sum(value.numel() for value in model.parameters()),
            "initial_model_sha256": fingerprint(initial),
            "initial_player_encoder_sha256": fingerprint(initial, "encoder."),
            "first_optimizer_step": first_step,
            "seconds": time.perf_counter() - started,
            "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
        },
    )


def select_from(curves: pl.DataFrame, plan: dict) -> dict:
    grid = plan["training"]["selection_grid"]
    picked = {}
    for arm in NEURAL:
        rows = curves.filter((pl.col("model") == arm) & pl.col("step").is_in(grid))
        aggregate = (
            rows.group_by("step")
            .agg(pl.col("development_log_loss").mean(), pl.col("seed").n_unique())
            .sort("step")
        )
        if (
            aggregate["step"].to_list() != grid
            or set(aggregate["seed"]) != {len(plan["seeds"])}
            or rows.height != len(grid) * len(plan["seeds"])
        ):
            raise PipelineError(f"Missing candidate results in the inner grid: {arm}.")
        step, value, _ = aggregate.row(aggregate["development_log_loss"].arg_min())
        picked[arm] = {"step": step, "inner_log_loss": value}
    best = min(plan["player_selection_order"], key=lambda name: picked[name]["inner_log_loss"])
    return {"arms": picked, "best_player": best}


@torch.inference_mode()
def verify_permutation(model: nn.Module, data: DeviceWindows, plan: dict, fitted: dict) -> dict:
    cfg = plan["permutation"]
    random = torch.Generator().manual_seed(cfg["seed"])
    n = min(cfg["maximum_targets"], len(data.targets))
    selected = torch.randperm(len(data.targets), generator=random)[:n].to(data.values.device)
    batch, ignored_mask = data.batch(selected)
    v1_width = plan["feature_count"]
    width, max_players = (fitted["player"][key] for key in ("player_width", "max_players"))
    players = batch[:, :, v1_width:].reshape(n, max_players, width)
    model.eval()
    reference = model(batch, ignored_mask)
    result = {
        "targets": n,
        "max_abs_logit_delta": 0.0,
        "max_abs_probability_delta": 0.0,
        "repetitions": cfg["repetitions"],
    }
    for _ in range(cfg["repetitions"]):
        order = torch.rand(n, max_players, generator=random).argsort(dim=1).to(data.values.device)
        shuffled = players.gather(1, order[..., None].expand(-1, -1, width))
        mixed = torch.cat((batch[:, :, :v1_width], shuffled.reshape(n, 1, -1)), dim=-1)
        logits = model(mixed, ignored_mask)
        result["max_abs_logit_delta"] = max(
            result["max_abs_logit_delta"], (reference - logits).abs().max().item()
        )
        result["max_abs_probability_delta"] = max(
            result["max_abs_probability_delta"],
            (reference.sigmoid() - logits.sigmoid()).abs().max().item(),
        )
    if result["max_abs_logit_delta"] > cfg["max_logit_delta"]:
        raise PipelineError("Shuffling player slots changed eval-mode logits beyond tolerance.")
    return result


def scan_predictions(
    folder: Path,
    frame: pl.DataFrame,
    plan: dict,
    choice: dict,
    fitted: dict,
    matrices: dict[str, np.ndarray],
    device: torch.device,
    *,
    expected: dict | None = None,
) -> tuple[pl.DataFrame, list[dict]]:
    result = {}
    for arm, kind in LOGISTIC.items():
        result[logit_column(arm, "det", "all")] = logistic_predict(
            read_json(folder / f"{arm}.json"), matrices[kind]
        )
    data = windows(frame, matrices, device)
    fixed = plan["training"]["fixed_step"]
    audit = []
    for arm, kind in NEURAL.items():
        routes = {"selected": choice["arms"][arm]["step"], "step_512": fixed}
        for seed in plan["seeds"]:
            model = model_for(arm, seed, plan, fitted, device)
            for step in sorted(set(routes.values())):
                path = folder / arm / f"seed_{seed}_step_{step}.pt"
                model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
                logits = predict(model, data[kind], plan["training"]["eval_batch_size"])
                if expected is not None and not np.array_equal(
                    logits, expected[arm, seed][step][1]
                ):
                    raise PipelineError(f"Saved-checkpoint logits changed on reload: {path}.")
                if kind != "v1":
                    audit.append(
                        {
                            "model": arm,
                            "seed": seed,
                            "step": step,
                            **verify_permutation(model, data[kind], plan, fitted),
                        }
                    )
                for label, target in routes.items():
                    if step == target:
                        result[logit_column(arm, seed, label)] = sigmoid(logits)
    for seed in plan["seeds"]:
        for label in ("selected", "step_512"):
            result[logit_column("best_player", seed, label)] = result[
                logit_column(choice["best_player"], seed, label)
            ]
    output = target_index(frame).with_columns(
        frame["elapsed_seconds"],
        frame["round_num"],
        frame["ct_alive_count"],
        frame["t_alive_count"],
    )
    return output.with_columns(
        *[pl.Series(name, values) for name, values in sorted(result.items())]
    ), audit


def train_fold(
    folder: Path,
    plan: dict,
    fit: pl.DataFrame,
    dev: pl.DataFrame,
    alive: pl.DataFrame,
    device: torch.device,
    progress: ProgressReporter,
    choice: dict | None,
) -> None:
    fit_index, dev_index = target_index(fit), target_index(dev)
    fit_index.write_parquet(folder / "fit_targets.parquet")
    fitted = fit_preprocessors(fit, alive, plan)
    write_json(folder / "preprocessing.json", fitted)
    fit_matrices, fit_encoding = encode_values(fit, alive, fitted)
    dev_matrices, dev_encoding = encode_values(dev, alive, fitted)
    write_json(
        folder / "weapon_encoding_coverage.json", {"fit": fit_encoding, "held_out": dev_encoding}
    )
    fit_data, dev_data = windows(fit, fit_matrices, device), windows(dev, dev_matrices, device)
    for arm, kind in LOGISTIC.items():
        write_json(folder / f"{arm}.json", fit_logistic(fit, fit_matrices[kind], plan))
    retained, curves, receipts = {}, [], {}
    fixed = plan["training"]["fixed_step"]
    for arm, kind in NEURAL.items():
        selected = (
            set(plan["training"]["selection_grid"])
            if choice is None
            else {fixed, choice["arms"][arm]["step"]}
        )
        for seed in plan["seeds"]:
            model = model_for(arm, seed, plan, fitted, device)
            trace, checkpoints, stats = fit_budget(
                model,
                arm,
                seed,
                plan,
                fit_data[kind],
                dev_data[kind],
                fit_index,
                dev_index,
                selected,
            )
            curves.extend(trace)
            retained[arm, seed] = checkpoints
            receipts[f"{arm}/{seed}"] = stats
            progress.emit(
                "fit",
                "active",
                f"{folder.name}/{arm}/{seed}: {stats['optimizer_steps']} CUDA steps",
                **stats,
            )
        pl.DataFrame(curves).write_csv(folder / "curves.csv")
    for seed in plan["seeds"]:
        models = [receipts[f"{arm}/{seed}"] for arm in plan["player_selection_order"]]
        if len({model["initial_player_encoder_sha256"] for model in models}) != 1:
            raise PipelineError("The player-level comparisons changed the shared initialization.")
        if (
            receipts[f"player_transformer/{seed}"]["initial_model_sha256"]
            != receipts[f"player_no_xyz/{seed}"]["initial_model_sha256"]
        ):
            raise PipelineError("The XYZ comparison changed Transformer initialization.")
    if choice is None:
        choice = select_from(pl.DataFrame(curves), plan)
        write_json(folder / "inner_minima.json", choice)
    for (arm, seed), states in retained.items():
        directory = folder / arm
        directory.mkdir(exist_ok=True)
        checkpoints = []
        for step in sorted({fixed, choice["arms"][arm]["step"]}):
            path = directory / f"seed_{seed}_step_{step}.pt"
            torch.save(states[step][0], path)
            checkpoints.append(
                {
                    "step": step,
                    "file": path.relative_to(folder).as_posix(),
                    "sha256": sha256_file(path),
                }
            )
        receipts[f"{arm}/{seed}"]["checkpoints"] = checkpoints
    write_json(folder / "checkpoints.json", receipts)
    predictions, audit = scan_predictions(
        folder, dev, plan, choice, fitted, dev_matrices, device, expected=retained
    )
    predictions.write_parquet(folder / "predictions.parquet")
    write_json(folder / "permutation.json", audit)


def fit(out: Path) -> None:
    data_receipt = read_json(out / "data_audit.json")
    verify_hashes(out, data_receipt["artifacts"])
    plan = read_json(out / "plan.json")
    progress = ProgressReporter(out / "training_progress.jsonl")
    started = time.perf_counter()
    inherited, _, folds = inherited_folds(plan)
    device, hardware = cuda_device(plan)
    alive, spatial = (
        pl.read_parquet(out / name) for name in ("player_nodes.parquet", "spatial.parquet")
    )
    diagnostics(
        out, plan, attach_spatial(folds[plan["primary_fold"]][0], spatial), alive, device, progress
    )
    (out / "folds").mkdir()
    for name, (fit_frame, held) in folds.items():
        folder = out / "folds" / name
        folder.mkdir()
        choice = None
        if name != "rio_inner":
            inner = inherited["inner"]["parent_by_fold"][name]
            curves = out / "folds" / inner / "curves.csv"
            choice = select_from(pl.read_csv(curves), plan)
            choice.update(
                {
                    "inner_fold": inner,
                    "inner_curves_sha256": sha256_file(curves),
                    "locked_at_utc": datetime.now(UTC).isoformat(),
                }
            )
            write_json(folder / "selection.json", choice)
            progress.emit(
                "select",
                "completed",
                f"{name}: locked {choice['best_player']} using {inner}.",
                **choice,
            )
        train_fold(
            folder,
            plan,
            attach_spatial(fit_frame, spatial),
            attach_spatial(held, spatial),
            alive,
            device,
            progress,
            choice,
        )
        progress.emit(
            "evaluate", "completed", f"{name}: evaluated {held.height} common prediction ticks."
        )

    archive = ROOT / plan["baseline"]["run"]
    control_check = {}
    for name in plan["outer_folds"]:
        old = pl.read_parquet(archive / "folds" / name / "predictions.parquet")
        new = pl.read_parquet(out / "folds" / name / "predictions.parquet")
        difference = {
            "logistic": float(
                np.max(
                    np.abs(
                        sigmoid(old["logistic__det__selected"].to_numpy())
                        - new["v1_logistic__det__all"].to_numpy()
                    )
                )
            )
        }
        for seed in plan["seeds"]:
            key = logit_column("v1_mlp", seed, "step_512")
            prev = logit_column("mlp1", seed, "step_512")
            difference[str(seed)] = float(
                np.max(np.abs(sigmoid(old[prev].to_numpy()) - new[key].to_numpy()))
            )
        if max(difference.values()) > 1e-7:
            raise PipelineError(
                f"The matched V1 controls changed relative to the previous round: {name}."
            )
        control_check[name] = difference
    code = [
        Path(__file__),
        ROOT / "scripts/mirage_player_data.py",
        ROOT / "scripts/mirage_grouped_data.py",
        ROOT / "scripts/fit_mirage_retrain.py",
        ROOT / "scripts/fit_mirage_grouped.py",
        ROOT / "code/src/cs2_pipeline/player_net.py",
        ROOT / "code/src/cs2_pipeline/temporal_net.py",
        ROOT / "uv.lock",
    ]
    write_json(
        out / "selection_lock.json",
        {
            "locked_at_utc": datetime.now(UTC).isoformat(),
            "device": hardware,
            "python": platform.python_version(),
            "runtime_seconds": time.perf_counter() - started,
            "neural_fits": len(folds) * len(NEURAL) * len(plan["seeds"]),
            "frozen_v1_control_max_probability_delta": control_check,
            "source_sha256": {
                p.resolve().relative_to(ROOT).as_posix(): sha256_file(p) for p in code
            },
            "artifacts": {
                key: digest
                for key, digest in hashes(out).items()
                if key != "training_progress.jsonl"
            },
        },
    )
    progress.emit(
        "save", "completed", "Saved the pre-retrospective model, selection and data lock."
    )


def retrospective(out: Path) -> None:
    lock = read_json(out / "selection_lock.json")
    verify_hashes(out, lock["artifacts"])
    verify_hashes(ROOT, lock["source_sha256"])
    plan = read_json(out / "plan.json")
    archive = ROOT / plan["baseline"]["run"]
    verify_hashes(
        archive,
        {"retrospective/receipt.json": plan["baseline"]["retrospective_replay_receipt_sha256"]},
    )
    previous = read_json(archive / "retrospective/receipt.json")
    previous_pred = archive / "retrospective/predictions.parquet"
    verify_hashes(
        previous_pred.parent, {previous_pred.name: previous["artifacts"][previous_pred.name]}
    )
    earlier_plan = read_json(
        ROOT / read_json(archive / "plan.json")["baseline"]["run"] / "plan.json"
    )
    scope = earlier_plan["retrospective"]
    folder = out / "retrospective"
    folder.mkdir()
    progress = ProgressReporter(folder / "progress.jsonl")
    dataset = ROOT / scope["dataset"]
    _, frame = load_v1(ROOT, dataset, scope["dataset_sha256"])
    index = target_index(frame)
    if not pl.read_parquet(previous_pred, columns=index.columns).equals(index):
        raise PipelineError("The 50-map targets differ from the previous matched evaluation.")
    roster = recording_roster(frame)
    for fold in read_json(out / "splits.json").values():
        for spec in fold.values():
            if spec["last_date"] >= frame["match_date"].min():
                raise PipelineError("The retrospective cohort is not chronologically later.")
            used = pl.DataFrame(spec["recordings"])
            for key in ("event", "match_id", "map_id", "demo_sha256"):
                if set(roster[key]) & set(used[key]):
                    raise PipelineError(f"Overlap with the retrospective cohort by {key}.")
    alive, spatial, audit = ingest(folder, plan, frame, [dataset], previous["recordings"], progress)
    joined = attach_spatial(frame, spatial)
    main = out / "folds" / plan["primary_fold"]
    choice, fitted = (
        read_json(main / filename) for filename in ("selection.json", "preprocessing.json")
    )
    matrices, encoding = encode_values(joined, alive, fitted)
    device, _ = cuda_device(plan)
    predictions, order = scan_predictions(main, joined, plan, choice, fitted, matrices, device)
    predictions.write_parquet(folder / "predictions.parquet")
    write_json(folder / "permutation.json", order)
    write_json(
        folder / "data_audit.json",
        {
            **audit,
            "role": plan["retrospective"],
            "scored_at_utc": datetime.now(UTC).isoformat(),
            "selection_lock_sha256": sha256_file(out / "selection_lock.json"),
            "weapon_encoding_coverage": encoding,
            "artifacts": {
                path: digest for path, digest in hashes(folder).items() if path != "progress.jsonl"
            },
        },
    )
    progress.emit("evaluate", "completed", f"Evaluated {frame.height} exact retrospective targets.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "retrospective"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    (fit if args.phase == "fit" else retrospective)(args.out.resolve())
