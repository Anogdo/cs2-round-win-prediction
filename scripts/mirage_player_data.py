"""Align archived live-player snapshots with the exact Mirage V1 targets."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from sklearn.impute import SimpleImputer

from cs2_pipeline.dataset import write_json
from cs2_pipeline.features import PRIMARY_GROUPS, SECONDARY_GROUPS
from cs2_pipeline.parse import sha256_file
from cs2_pipeline.phase2_compare import counts
from cs2_pipeline.phase2_data import ROOT
from cs2_pipeline.phase2_temporal import fit_preprocessing, transform
from cs2_pipeline.progress import ProgressReporter
from cs2_pipeline.schema import PipelineError
from cs2_pipeline.train import round_weights
from scripts.fit_matched34_transformers import read_json
from scripts.fit_mirage_retrain import recording_roster
from scripts.fit_mirage_snapshot_epochs import target_index, verify_hashes
from scripts.mirage_grouped_data import historical_folds, verify_earlier

PLAN = ROOT / "configs/mirage_player_20261129.json"
NUMERIC = ("x", "y", "z", "health", "armor")
WEAPON_GROUPS = {"primary": PRIMARY_GROUPS, "secondary": SECONDARY_GROUPS}
SLOTS = tuple(WEAPON_GROUPS)
STATE_COLUMNS = ("side", "is_alive", "state_source", *NUMERIC, "primary_weapon", "secondary_weapon")
NODE_COLUMNS = (
    "sample_id",
    "tick",
    "steamid",
    *STATE_COLUMNS,
    "primary_slot_observed",
    "secondary_slot_observed",
)
MAX_PLAYERS = 10


def inherited_folds(plan: dict) -> tuple[dict, dict, dict[str, tuple[pl.DataFrame, pl.DataFrame]]]:
    spec = plan["baseline"]
    archive = ROOT / spec["run"]
    verify_hashes(
        archive,
        {
            "plan.json": spec["plan_sha256"],
            "splits.json": spec["splits_sha256"],
            "selection_lock.json": spec["selection_lock_sha256"],
            "data_receipt.json": spec["historical_replay_receipt_sha256"],
        },
    )
    verify_hashes(ROOT, {plan["reserved"]["singapore_receipt"]: plan["reserved"]["sha256"]})
    inherited = read_json(archive / "plan.json")
    if (
        inherited["transformer"] != plan["transformer"]
        or list(inherited["inner"]["parent_by_fold"]) != plan["outer_folds"]
    ):
        raise PipelineError("The frozen fold order or Transformer dimensions differ.")
    old_plan, folds, _ = historical_folds(inherited)
    split = read_json(archive / "splits.json")
    lock = read_json(archive / "selection_lock.json")
    for name, (fit, held_out) in folds.items():
        paths = [f"folds/{name}/fit_targets.parquet"]
        if name != "rio_inner":
            paths.append(f"folds/{name}/predictions.parquet")
        verify_hashes(archive, {path: lock["artifacts"][path] for path in paths})
        for role, frame in (("fit", fit), ("held_out", held_out)):
            if recording_roster(frame).to_dicts() != split[name][role]["recordings"]:
                raise PipelineError(
                    f"Recorded {name}/{role} roster does not match the archived split."
                )
        for path, frame in zip(paths, (fit, held_out), strict=name != "rio_inner"):
            expected = target_index(frame)
            if not pl.read_parquet(archive / path, columns=expected.columns).equals(expected):
                raise PipelineError(f"Archived target IDs, outcomes or ticks differ in {path}.")
        if name != "rio_inner":
            prior = inherited["inner"]["parent_by_fold"][name]
            verify_earlier(folds[prior][1], held_out)
    return inherited, old_plan, folds


def historical_directories(old_plan: dict) -> list[Path]:
    archived = read_json(ROOT / old_plan["archived_split_plan"])
    intake = read_json(ROOT / archived["source_intake"])
    return [
        ROOT / directory
        for directory in (
            "data/datasets/mirage_expanded_2026_v1",
            intake["dataset"],
            "data/datasets/mirage_validation_more_v1",
        )
    ]


def weapon_category(value: str | None, observed: bool, groups: dict[str, set[str]]) -> str:
    if not observed:
        return "unknown"
    if value is None:
        return "empty"
    name = value.lower().removeprefix("weapon_")
    return next((label for label, weapons in groups.items() if name in weapons), "unknown")


def align_nodes(
    frame: pl.DataFrame,
    directories: list[Path],
    previous_receipts: list[dict],
    progress: ProgressReporter,
) -> tuple[pl.DataFrame, list[dict], dict]:
    sources, tables, dataset_hashes = {}, [], {}
    ids = frame.select("sample_id")
    if ids["sample_id"].n_unique() != ids.height:
        raise PipelineError("Duplicate targets before player-state alignment.")
    for directory in directories:
        meta = read_json(directory / "dataset.json")
        digests = {name: meta["file_sha256"][name] for name in ("nodes.parquet", "samples.parquet")}
        verify_hashes(directory, digests)
        dataset_hashes[directory.relative_to(ROOT).as_posix()] = {
            "dataset.json": sha256_file(directory / "dataset.json"),
            **digests,
        }
        sources.update({source["demo_sha256"]: source for source in meta["sources"]})
        tables.append(
            pl.read_parquet(directory / "nodes.parquet", columns=list(NODE_COLUMNS)).join(
                ids, on="sample_id", how="semi"
            )
        )
    receipts = {row["demo_sha256"]: row for row in previous_receipts}
    nodes = pl.concat(tables).join(
        frame.select(
            "sample_id",
            "demo_sha256",
            "match_id",
            "map_id",
            "event",
            "part_index",
            "round_id",
            "round_num",
            pl.col("tick").alias("target_tick"),
        ),
        on="sample_id",
        validate="m:1",
    )
    grouped = nodes.group_by("sample_id").agg(
        pl.len().alias("rows"),
        pl.col("steamid").n_unique().alias("identities"),
        (pl.col("side") == "CT").sum().alias("ct"),
        (pl.col("side") == "T").sum().alias("t"),
        pl.col("is_alive").is_not_null().all().alias("known_alive"),
        (pl.col("tick") == pl.col("target_tick")).all().alias("tick_aligned"),
    )
    invalid = grouped.filter(
        ~(
            (pl.col("rows") == MAX_PLAYERS)
            & (pl.col("identities") == MAX_PLAYERS)
            & (pl.col("ct") == 5)
            & (pl.col("t") == 5)
            & pl.col("known_alive")
            & pl.col("tick_aligned")
        )
    )
    if grouped.height != frame.height or invalid.height or nodes["steamid"].null_count():
        raise PipelineError(
            f"Player coverage missed {frame.height - grouped.height} ticks. "
            f"Malformed rosters: {invalid.height}."
        )

    def verify_recording(item: tuple) -> dict[str, Any]:
        (digest,), part = item
        source, prior = sources[digest], receipts[digest]
        for key in ("match_id", "map_id", "demo_sha256"):
            if part[key].unique().to_list() != [source[key]] or source[key] != prior[key]:
                raise PipelineError(
                    f"Wrong player snapshot identity for recording {digest}: {key}."
                )
        for key in ("part_index", "event"):
            if part[key].unique().to_list() != [source[key]]:
                raise PipelineError(f"Wrong recording part or event for {digest}.")
        relative = Path(source["path"])
        processed = ((ROOT / "configs" if relative.parts[0] == ".." else ROOT) / relative).resolve()
        demo = (ROOT / prior["replay"]).resolve()
        if (
            not processed.is_relative_to(ROOT)
            or not demo.is_relative_to(ROOT)
            or sha256_file(demo) != digest
        ):
            raise PipelineError(f"The raw recording does not have its archived digest: {demo}.")
        digests = {
            name: source["source_file_sha256"][name]
            for name in ("metadata.json", "rounds.parquet", "snapshots.parquet")
        }
        verify_hashes(processed, digests)
        key = ["round_id", "round_num", "tick", "steamid"]
        expected = part.select(*key, *STATE_COLUMNS).sort(key)
        archived = (
            pl.read_parquet(processed / "snapshots.parquet", columns=[*key, *STATE_COLUMNS])
            .join(expected.select(key), on=key, how="semi")
            .sort(key)
        )
        if not archived.equals(expected):
            raise PipelineError(
                f"Dataset node states differ from archived snapshots: {source['match_id']}."
            )
        return {
            "match_id": source["match_id"],
            "map_id": source["map_id"],
            "demo_sha256": digest,
            "replay": prior["replay"],
            "processed": processed.relative_to(ROOT).as_posix(),
            "source_hashes": digests,
            "targets": part["sample_id"].n_unique(),
            "player_rows": part.height,
        }

    records = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        parts = sorted(nodes.partition_by("demo_sha256", as_dict=True).items())
        for i, record in enumerate(pool.map(verify_recording, parts), start=1):
            records.append(record)
            progress.emit(
                "data",
                "active",
                f"Verified player data and replay {i}/{len(parts)}: {record['match_id']}",
                **record,
            )
    return nodes, records, dataset_hashes


def check_aggregates(nodes: pl.DataFrame, frame: pl.DataFrame) -> dict:
    terms = []
    for side in ("CT", "T"):
        alive = (pl.col("side") == side) & pl.col("is_alive")
        live_health = pl.col("health").filter(alive)
        terms.extend(
            [
                alive.sum().cast(pl.Float64).alias(f"{side.lower()}_alive_count"),
                pl.when(live_health.null_count() == 0)
                .then(live_health.sum())
                .otherwise(None)
                .cast(pl.Float64)
                .alias(f"{side.lower()}_alive_health_sum"),
            ]
        )
    computed = nodes.group_by("sample_id").agg(*terms).sort("sample_id")
    expected = frame.select(computed.columns).sort("sample_id")
    if not computed.equals(expected):
        raise PipelineError(
            "Recomputed living-player counts or health sums disagree with the frozen V1 values."
        )
    return {
        "targets_checked": frame.height,
        "team_count_values_checked": 2 * frame.height,
        "team_health_values_checked": 2 * frame.height,
        "mismatched_values": 0,
    }


def live_players(nodes: pl.DataFrame) -> pl.DataFrame:
    alive = nodes.filter("is_alive").sort("sample_id", "steamid")
    if alive.filter(pl.col("state_source") != "snapshot").height:
        raise PipelineError("A living player's model input must come from a current snapshot.")
    for slot in SLOTS:
        codes = [
            weapon_category(name, observed, WEAPON_GROUPS[slot])
            for name, observed in alive.select(
                f"{slot}_weapon", f"{slot}_slot_observed"
            ).iter_rows()
        ]
        alive = alive.with_columns(pl.Series(f"{slot}_category", codes))
    return alive.with_columns(
        (pl.col("sample_id").cum_count().over("sample_id") - 1).alias("slot")
    ).select(
        "sample_id",
        "slot",
        "side",
        *NUMERIC,
        *(f"{slot}_category" for slot in SLOTS),
    )


def align_players(frame: pl.DataFrame, alive: pl.DataFrame) -> pl.DataFrame:
    return (
        frame.select("sample_id")
        .with_row_index("row")
        .join(
            alive,
            on="sample_id",
            validate="1:m",
            maintain_order="left",
        )
        .sort("row", "slot")
    )


def spatial_statistics(xyz: np.ndarray, sides: np.ndarray) -> np.ndarray:
    finite = np.isfinite(xyz).all(axis=2)
    distances = np.linalg.norm(xyz[:, :, None] - xyz[:, None, :], axis=-1)
    positions = []
    ct, t = sides == 0, sides == 1
    for members in (ct, t):
        enough = (members.sum(axis=1) >= 2) & (~members | finite).all(axis=1)
        valid = (members[:, :, None] & members[:, None, :]) & ~np.eye(MAX_PLAYERS, dtype=bool)
        nearest = np.where(valid, distances, np.inf).min(axis=2)
        total = np.where(members, nearest, 0).sum(axis=1)
        positions.append(np.where(enough, total / members.sum(axis=1).clip(min=1), np.nan))
    have_both = ct.any(axis=1) & t.any(axis=1) & ((~(ct | t)) | finite).all(axis=1)
    cross = np.where(ct[:, :, None] & t[:, None, :], distances, np.inf).min(axis=(1, 2))
    return np.column_stack([*positions, np.where(have_both, cross, np.nan)])


def make_spatial(frame: pl.DataFrame, alive: pl.DataFrame, plan: dict) -> pl.DataFrame:
    aligned = align_players(frame, alive)
    row, slot = aligned["row"].to_numpy(), aligned["slot"].to_numpy()
    xyz = np.full((frame.height, MAX_PLAYERS, 3), np.nan)
    side = np.full((frame.height, MAX_PLAYERS), -1, dtype=np.int8)
    xyz[row, slot] = aligned.select("x", "y", "z").to_numpy()
    side[row, slot] = np.where(aligned["side"].to_numpy() == "CT", 0, 1)
    stats = spatial_statistics(xyz, side)
    return frame.select("sample_id").with_columns(
        *(
            pl.Series(name, stats[:, i], nan_to_null=True)
            for i, name in enumerate(plan["spatial_columns"])
        )
    )


def coverage(frame: pl.DataFrame, alive: pl.DataFrame, spatial: pl.DataFrame, plan: dict) -> dict:
    aligned = align_players(frame, alive)
    scope = frame.select("sample_id").join(spatial, on="sample_id", validate="1:1")
    return {
        **counts(frame),
        "complete_roster_targets": frame.height,
        "coverage": 1.0,
        "roster_player_rows": MAX_PLAYERS * frame.height,
        "living_player_rows": aligned.height,
        "targets_with_live_tokens": aligned["sample_id"].n_unique(),
        "numeric_missing_live": {
            c: int((~np.isfinite(aligned[c].to_numpy())).sum()) for c in NUMERIC
        },
        "fully_observed_xyz_live": int(
            np.isfinite(aligned.select("x", "y", "z").to_numpy()).all(axis=1).sum()
        ),
        "weapon_category_counts": {
            slot: dict(aligned[f"{slot}_category"].value_counts().iter_rows()) for slot in SLOTS
        },
        "undefined_distance_targets": {c: scope[c].null_count() for c in plan["spatial_columns"]},
    }


def fit_numeric(values: np.ndarray, weights: np.ndarray) -> tuple[list, list, list]:
    values = np.where(np.isfinite(values), values, np.nan)
    impute = SimpleImputer(strategy="median", keep_empty_features=True)
    filled = impute.fit_transform(values)
    center = np.average(filled, weights=weights, axis=0)
    scale = np.sqrt(np.average((filled - center) ** 2, weights=weights, axis=0))
    scale[(np.ptp(filled, axis=0) == 0) | (scale == 0)] = 1.0
    return impute.statistics_.tolist(), center.tolist(), scale.tolist()


def fit_preprocessors(frame: pl.DataFrame, alive: pl.DataFrame, plan: dict) -> dict:
    v1 = fit_preprocessing(frame)
    weights = np.asarray(round_weights(frame))
    space = plan["spatial_columns"]
    extra = fit_numeric(frame.select(space).to_numpy(), weights)
    space_stats = {**v1, "columns": [*v1["columns"], *space]}
    for key, stats in zip(
        ("medians", "round_weighted_mean", "round_weighted_scale"), extra, strict=True
    ):
        space_stats[key] = [*v1[key], *stats]
    live = align_players(frame, alive)
    index = live["row"].to_numpy()
    count = np.bincount(index, minlength=frame.height)
    medians, center, scale = fit_numeric(
        live.select(*NUMERIC).to_numpy(), weights[index] / count[index]
    )
    vocab = {
        slot: ["unknown", *sorted(set(live[f"{slot}_category"]) - {"unknown"})] for slot in SLOTS
    }
    player = {
        "columns": list(NUMERIC),
        "medians": medians,
        "center": center,
        "scale": scale,
        "weapon_vocab": vocab,
        "player_width": 2 + len(NUMERIC) + sum(map(len, vocab.values())),
        "max_players": MAX_PLAYERS,
    }
    return {"v1": v1, "spatial": space_stats, "player": player}


def encode_values(
    frame: pl.DataFrame, alive: pl.DataFrame, fitted: dict
) -> tuple[dict[str, np.ndarray], dict]:
    v1 = transform(frame, fitted["v1"])
    aligned = align_players(frame, alive)
    rule = fitted["player"]
    raw = aligned.select(rule["columns"]).to_numpy()
    filled = np.where(np.isfinite(raw), raw, rule["medians"])
    numeric = (filled - rule["center"]) / rule["scale"]
    ct = aligned["side"].to_numpy() == "CT"
    fields = [np.column_stack([ct, ~ct]), numeric]
    missing_codes = {}
    for slot, categories in rule["weapon_vocab"].items():
        lut = {category: i for i, category in enumerate(categories)}
        observed = aligned[f"{slot}_category"].to_list()
        code = np.asarray([lut.get(value, 0) for value in observed])
        fields.append(np.eye(len(categories), dtype=np.float32)[code])
        missing_codes[slot] = {
            "unknown_after_encoding": int((code == 0).sum()),
            "unseen_fit_category_rows": sum(value not in lut for value in observed),
        }
    players = np.zeros((frame.height, MAX_PLAYERS, rule["player_width"]), dtype=np.float32)
    players[aligned["row"].to_numpy(), aligned["slot"].to_numpy()] = np.concatenate(fields, axis=1)
    full = np.concatenate([v1.astype(np.float32), players.reshape(frame.height, -1)], axis=1)
    players[:, :, 2:5] = 0.0
    no_xyz = np.concatenate([v1.astype(np.float32), players.reshape(frame.height, -1)], axis=1)
    if not np.isfinite(full).all() or not np.isfinite(no_xyz).all():
        raise PipelineError("An encoded player input was nonfinite.")
    return {
        "v1": v1,
        "spatial": transform(frame, fitted["spatial"]),
        "full": full,
        "no_xyz": no_xyz,
    }, missing_codes


def attach_spatial(frame: pl.DataFrame, spatial: pl.DataFrame) -> pl.DataFrame:
    result = frame.join(spatial, on="sample_id", how="left", validate="1:1", maintain_order="left")
    if result.height != frame.height or not result["sample_id"].equals(frame["sample_id"]):
        raise PipelineError("Spatial features changed the frozen sample index.")
    return result


def ingest(
    out: Path,
    plan: dict,
    frame: pl.DataFrame,
    directories: list[Path],
    records: list[dict],
    progress: ProgressReporter,
) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    nodes, receipts, datasets = align_nodes(frame, directories, records, progress)
    aggregation = check_aggregates(nodes, frame)
    alive = live_players(nodes)
    space = make_spatial(frame, alive, plan)
    alive.write_parquet(out / "player_nodes.parquet")
    space.write_parquet(out / "spatial.parquet")
    events = {
        event: coverage(group, alive, space, plan)
        for (event,), group in frame.partition_by("event", as_dict=True).items()
    }
    return (
        alive,
        space,
        {
            "aggregate_reconstruction": aggregation,
            "overall": coverage(frame, alive, space, plan),
            "by_event": events,
            "recordings": receipts,
            "dataset_hashes": datasets,
        },
    )


def prepare(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    (out / "plan.json").write_bytes(PLAN.read_bytes())
    plan = read_json(out / "plan.json")
    progress = ProgressReporter(out / "data_progress.jsonl")
    _, old_plan, folds = inherited_folds(plan)
    union = pl.concat(folds["porto"]).sort("sample_id")
    archive = ROOT / plan["baseline"]["run"]
    receipts = read_json(archive / "data_receipt.json")["raw_recordings"]
    alive, spatial, data = ingest(
        out, plan, union, historical_directories(old_plan), receipts, progress
    )
    split = {
        name: {
            role: {
                **coverage(frame, alive, spatial, plan),
                "recordings": recording_roster(frame).to_dicts(),
            }
            for role, frame in (("fit", fit), ("held_out", test))
        }
        for name, (fit, test) in folds.items()
    }
    write_json(out / "splits.json", split)
    write_json(
        out / "data_audit.json",
        {
            **data,
            "artifacts": {
                name: sha256_file(out / name)
                for name in (
                    "plan.json",
                    "splits.json",
                    "player_nodes.parquet",
                    "spatial.parquet",
                )
            },
        },
    )
    progress.emit(
        "data",
        "completed",
        f"Verified all {union.height} exact historical V1 targets and player rosters.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    prepare(parser.parse_args().out.resolve())
