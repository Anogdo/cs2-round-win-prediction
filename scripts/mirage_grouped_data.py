"""Audit baseline splits and derive causal replay features for the grouped study."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from demoparser2 import DemoParser
from sklearn.impute import SimpleImputer

from cs2_pipeline.context import verify_event_only_coverage
from cs2_pipeline.dataset import write_json
from cs2_pipeline.features import feature_columns
from cs2_pipeline.parse import associate_rounds, sha256_file
from cs2_pipeline.phase2_bomb import BOMB, bomb_feature, locate_demo
from cs2_pipeline.phase2_compare import counts
from cs2_pipeline.phase2_data import ROOT
from cs2_pipeline.phase2_temporal import fit_preprocessing
from cs2_pipeline.progress import ProgressReporter
from cs2_pipeline.schema import PipelineError
from cs2_pipeline.temporal_data import ROUND_KEY
from cs2_pipeline.train import round_weights
from scripts.fit_matched34_transformers import read_json
from scripts.fit_mirage_retrain import load_folds, recording_roster
from scripts.fit_mirage_snapshot_epochs import target_index, verify_hashes

PLAN = ROOT / "configs/mirage_grouped_20261129.json"
KILL_RECENCY = "seconds_since_kill_capped30"


def names_by_group(plan: dict) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    base: dict[str, list[str]] = {group: [] for group in plan["group_order"]}
    for column in feature_columns(plan["feature_version"]):
        if column.startswith("ct_minus_t_"):
            group = "difference"
        elif column.startswith("ct_"):
            group = "ct"
        elif column.startswith("t_"):
            group = "t"
        else:
            group = "global"
        base[group].append(column)
    if [len(columns) for columns in base.values()] != [15, 15, 15, 2]:
        raise PipelineError("The grouped model requires the archived 47-column V1 partition.")
    history = {group: [] for group in base}
    for side in ("ct", "t"):
        history[side] = [
            f"{side}_{metric}_delta_{seconds}s"
            for seconds in plan["history"]["lag_seconds"]
            for metric in ("alive_count", "alive_health_sum")
        ]
    history["global"] = [KILL_RECENCY]
    return base, history


def verify_earlier(early: pl.DataFrame, later: pl.DataFrame) -> None:
    if (
        early.is_empty()
        or later.is_empty()
        or early["match_date"].max() >= later["match_date"].min()
    ):
        raise PipelineError("The inner blocks must be strictly chronological and nonempty.")
    for key in ("sample_id", "match_id", "map_id", "demo_sha256"):
        if set(early[key]) & set(later[key]):
            raise PipelineError(f"Nested fold overlap by {key}.")


def historical_folds(
    plan: dict,
) -> tuple[dict, dict[str, tuple[pl.DataFrame, pl.DataFrame]], pl.DataFrame]:
    baseline = plan["baseline"]
    directory = ROOT / baseline["run"]
    verify_hashes(
        directory,
        {
            "plan.json": baseline["plan_sha256"],
            "splits.json": baseline["splits_sha256"],
            "selection_lock.json": baseline["selection_lock_sha256"],
        },
    )
    baseline_plan = read_json(directory / "plan.json")
    if plan["transformer"] != {
        key: baseline_plan["candidates"]["small1"][key] for key in plan["transformer"]
    }:
        raise PipelineError("The small one-token control differs from the baseline architecture.")
    folds = load_folds(baseline_plan)
    lock = read_json(directory / "selection_lock.json")
    split = read_json(directory / "splits.json")
    for name, (fit, test) in folds.items():
        files = {
            f"folds/{name}/{file}": lock["artifacts"][f"folds/{name}/{file}"]
            for file in ("fit_targets.parquet", "predictions.parquet")
        }
        verify_hashes(directory, files)
        indexes = [pl.read_parquet(directory / rel) for rel in files]
        for role, frame, archived in zip(("fit", "development"), (fit, test), indexes, strict=True):
            index = target_index(frame)
            if not index.equals(archived.select(index.columns)) or (
                recording_roster(frame).to_dicts() != split[name][role]["recordings"]
            ):
                raise PipelineError(
                    f"Targets or recording roster differ from the baseline: {name}/{role}."
                )
    first = folds["may"][0]
    inner = plan["inner"]
    rotterdam = first.filter(pl.col("event") == inner["fit_event"])
    rio = first.filter(pl.col("event") == inner["rio_event"])
    rio_early = rio.filter(pl.col("match_date") <= inner["rio_cutoff"])
    rio_late = rio.filter(pl.col("match_date") > inner["rio_cutoff"])
    for role, frame in (("fit", rotterdam), ("select", rio_early), ("calibration", rio_late)):
        if frame["match_id"].n_unique() != inner["earliest_counts"][role]:
            raise PipelineError(f"Unexpected first inner partition size: {role}.")
    verify_earlier(rotterdam, rio_early)
    verify_earlier(rio_early, rio_late)
    return baseline_plan, {"rio_inner": (rotterdam, rio_early), **folds}, rio_late


def historical_sources(baseline_plan: dict) -> list[dict]:
    archived = read_json(ROOT / baseline_plan["archived_split_plan"])
    intake = read_json(ROOT / archived["source_intake"])
    directories = (
        "data/datasets/mirage_expanded_2026_v1",
        intake["dataset"],
        "data/datasets/mirage_validation_more_v1",
    )
    return [
        source
        for directory in directories
        for source in read_json(ROOT / directory / "dataset.json")["sources"]
    ]


def native_replay_events(demo: Path) -> pl.DataFrame:
    """Decode the same event types with Awpy's native parser for newer replay builds."""
    from awpy import Demo

    replay = Demo(demo)
    sides = ["counter-terrorist", "terrorist"]
    kills = replay.kills.filter(
        pl.col("attacker_side").is_in(sides)
        & pl.col("victim_side").is_in(sides)
        & (pl.col("attacker_side") != pl.col("victim_side"))
    ).select(pl.col("tick").cast(pl.Int64), pl.lit("enemy_kill").alias("event"))
    bomb = replay.bomb.filter(pl.col("event").is_in(["finish_plant", "defuse"])).select(
        pl.col("tick").cast(pl.Int64), "event"
    )
    return pl.concat([kills, bomb])


def replay_events(
    parser: DemoParser, demo: Path, *, compatibility: bool
) -> tuple[pl.DataFrame, dict]:
    names = {"player_death": "enemy_kill", "bomb_planted": "finish_plant", "bomb_defused": "defuse"}
    try:
        decoded = parser.parse_events(list(names), player=["team_num"])
    except Exception as error:
        if not compatibility or type(error).__module__ != "DemoParser":
            raise
        return native_replay_events(demo), {"parser": "awpy_native", "fallback_reason": str(error)}
    raw = []
    for name, events in decoded:
        if name == "player_death":
            attacker, victim = events["attacker_team_num"], events["user_team_num"]
            events = events.loc[attacker.isin([2, 3]) & victim.isin([2, 3]) & (attacker != victim)]
        if not events.empty:
            ticks = pl.Series("tick", events["tick"].to_numpy(), dtype=pl.Int64)
            raw.append(pl.DataFrame(ticks).with_columns(pl.lit(names[name]).alias("event")))
    return (
        pl.concat(raw) if raw else pl.DataFrame(schema={"tick": pl.Int64, "event": pl.String}),
        {"parser": "demoparser2", "fallback_reason": None},
    )


def collect_replay_states(
    frame: pl.DataFrame,
    source_rows: list[dict],
    reporter: ProgressReporter,
    *,
    retrospective: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame, list[dict]]:
    sources = {row["demo_sha256"]: row for row in source_rows}
    demo_index: dict[str, list[Path]] = defaultdict(list)
    directories = [
        directory
        for directory in (ROOT / "data/raw").iterdir()
        if directory.is_dir()
        and "singapore" not in directory.name
        and "bucharest" not in directory.name
        and (retrospective or not directory.name.startswith("holdout_50"))
    ]
    directories.append(ROOT / "data/datasets/mirage demo")
    for directory in directories:
        for path in directory.rglob("*.dem"):
            demo_index[path.name].append(path)
    public = ROOT / "data/raw/match.dem"
    if public.is_file():
        demo_index[public.name].append(public)
    recordings = frame.partition_by("demo_sha256", as_dict=True)

    def parse_recording(item: tuple) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
        (checksum,), part = item
        source = sources[checksum]
        relative = Path(source["path"])
        processed = ((ROOT / "configs" if relative.parts[0] == ".." else ROOT) / relative).resolve()
        manifest = {
            name: source["source_file_sha256"][name] for name in ("metadata.json", "rounds.parquet")
        }
        verify_hashes(processed, manifest)
        meta = read_json(processed / "metadata.json")
        demo = locate_demo(demo_index, meta["demo_filename"], checksum)
        parser = DemoParser(str(demo))
        if (
            parser.parse_header()["map_name"] != "de_mirage"
            or source["match_id"] != part["match_id"][0]
        ):
            raise PipelineError(f"Raw replay identity differs from the frozen roster: {demo}")
        rounds = pl.read_parquet(processed / "rounds.parquet")
        raw_events, parser_receipt = replay_events(parser, demo, compatibility=retrospective)
        events = associate_rounds(raw_events, rounds).filter(pl.col("is_valid_round"))
        verify_event_only_coverage(rounds, events)
        bomb = bomb_feature(part, events)
        kills = events.filter(pl.col("event") == "enemy_kill").select("round_id", "tick").unique()
        previous = (
            part.select("sample_id", "round_id", "tick")
            .sort("tick")
            .join_asof(
                kills.rename({"tick": "last_kill_tick"}).sort("last_kill_tick"),
                left_on="tick",
                right_on="last_kill_tick",
                by="round_id",
                check_sortedness=False,
            )
            .select("sample_id", "last_kill_tick", pl.lit(meta["tick_rate"]).alias("tick_rate"))
            .join(bomb, on="sample_id", how="left", validate="1:1")
        )
        events = events.select(
            "round_id", "round_num", "tick", pl.col("event").alias("replay_event")
        ).with_columns(
            pl.lit(checksum).alias("demo_sha256"), pl.lit(source["match_id"]).alias("match_id")
        )
        evidence = {
            "match_id": source["match_id"],
            "map_id": source["map_id"],
            "demo_sha256": checksum,
            "replay": demo.relative_to(ROOT).as_posix(),
            "rounds_sha256": manifest["rounds.parquet"],
            "tick_rate": meta["tick_rate"],
            "enemy_kills": kills.height,
            "planted_targets": int(bomb[BOMB].sum()),
            "targets": part.height,
            **parser_receipt,
        }
        return previous, events, evidence

    states, events, receipts = [], [], []
    with ThreadPoolExecutor(max_workers=2) as pool:
        work = sorted(recordings.items())
        for index, (state, event, receipt) in enumerate(pool.map(parse_recording, work), start=1):
            states.append(state)
            events.append(event)
            receipts.append(receipt)
            reporter.emit(
                "replay",
                "active",
                f"Verified replay {index}/{len(work)}: {receipt['match_id']}",
                **receipt,
            )
    joined = frame.select("sample_id", "tick").join(
        pl.concat(states), on="sample_id", how="left", validate="1:1", maintain_order="left"
    )
    if (
        joined["tick_rate"].null_count()
        or joined[BOMB].null_count()
        or joined.filter(pl.col("last_kill_tick") > pl.col("tick")).height
    ):
        raise PipelineError("Replay events did not causally cover the frozen targets.")
    return joined, pl.concat(events).sort("demo_sha256", "tick", "replay_event"), receipts


def causal_features(frame: pl.DataFrame, states: pl.DataFrame, plan: dict) -> pl.DataFrame:
    if not frame["sample_id"].equals(states["sample_id"]):
        raise PipelineError("Replay states and V1 targets lost alignment.")
    spec = plan["history"]
    lags = spec["lag_seconds"]
    if lags != [5, 10]:
        raise PipelineError("The compact history requires five- and ten-second lags.")
    metrics = [
        f"{side}_{metric}" for side in ("ct", "t") for metric in ("alive_count", "alive_health_sum")
    ]
    timeline = frame.select(*ROUND_KEY, "elapsed_seconds").with_row_index("row")
    previous = timeline.rename({"row": "prior_row", "elapsed_seconds": "prior_time"}).sort(
        "prior_time"
    )
    columns = []
    for horizon in lags:
        # An absent 5 s snapshot does not prevent the 10 s snapshot from being available.
        nearest = (
            timeline.with_columns((pl.col("elapsed_seconds") - horizon).alias("lag_time"))
            .sort("lag_time")
            .join_asof(
                previous,
                left_on="lag_time",
                right_on="prior_time",
                by=list(ROUND_KEY),
                strategy="nearest",
                tolerance=spec["lag_tolerance_seconds"],
                check_sortedness=False,
            )
            .sort("row")
        )
        available = nearest["prior_row"].is_not_null().to_numpy()
        prior_rows = nearest["prior_row"].fill_null(0).to_numpy()
        if nearest.filter(pl.col("prior_time") >= pl.col("elapsed_seconds")).height:
            raise PipelineError(
                "The history lookup used a snapshot at or after the prediction tick."
            )
        for metric in metrics:
            current = frame[metric].to_numpy()
            delta = np.where(available, current - current[prior_rows], 0.0)
            columns.append(pl.Series(f"{metric}_delta_{horizon}s", delta))
        columns.append(pl.Series(f"lag_{horizon}s_present", available))
    cap = float(spec["kill_time_cap_seconds"])
    return states.with_columns(
        *columns,
        ((pl.col("tick") - pl.col("last_kill_tick")) / pl.col("tick_rate"))
        .clip(0, cap)
        .fill_null(cap)
        .alias(KILL_RECENCY),
    )


def attach(frame: pl.DataFrame, history: pl.DataFrame) -> pl.DataFrame:
    result = frame.join(
        history.drop("tick"), on="sample_id", how="left", validate="1:1", maintain_order="left"
    )
    if not result["sample_id"].equals(frame["sample_id"]) or result[KILL_RECENCY].null_count():
        raise PipelineError("Missing or misaligned compact history features.")
    return result


def fit_scalers(frame: pl.DataFrame, plan: dict) -> tuple[dict[str, Any], dict[str, Any]]:
    base = fit_preprocessing(frame)
    _, history = names_by_group(plan)
    columns = [column for group in history.values() for column in group]
    values = frame.select(columns).to_numpy()
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    filled = imputer.fit_transform(values)
    weights = round_weights(frame)
    center = np.average(filled, axis=0, weights=weights)
    scale = np.sqrt(np.average((filled - center) ** 2, axis=0, weights=weights))
    scale[(np.ptp(filled, axis=0) == 0) | (scale == 0)] = 1.0
    history_preproc = {
        key: [*base[key], *extra]
        for key, extra in (
            ("columns", columns),
            ("medians", imputer.statistics_),
            ("round_weighted_mean", center),
            ("round_weighted_scale", scale),
        )
    }
    return base, {**history_preproc, "missing_indicators": False}


def prepare(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    (out / "plan.json").write_bytes(PLAN.read_bytes())
    plan = read_json(out / "plan.json")
    reporter = ProgressReporter(out / "data_progress.jsonl")
    baseline, folds, late = historical_folds(plan)
    historical = pl.concat([folds["porto"][0], folds["porto"][1]]).sort("sample_id")
    if historical["sample_id"].n_unique() != historical.height:
        raise PipelineError("Duplicate targets across historical replay inputs.")
    recording_roster(historical)
    parts = {
        name: {
            role: {**counts(frame), "recordings": recording_roster(frame).to_dicts()}
            for role, frame in (("fit", fit), ("held_out", test))
        }
        for name, (fit, test) in folds.items()
    }
    parts["rio_inner"]["initial_calibration"] = {
        **counts(late),
        "recordings": recording_roster(late).to_dicts(),
    }
    write_json(out / "splits.json", parts)
    states, events, receipts = collect_replay_states(
        historical, historical_sources(baseline), reporter
    )
    history = causal_features(historical, states, plan)
    history.write_parquet(out / "history.parquet")
    events.write_parquet(out / "replay_events.parquet")
    base, extras = names_by_group(plan)
    write_json(
        out / "data_receipt.json",
        {
            "historical_targets": counts(historical),
            "raw_recordings": receipts,
            "base_groups": base,
            "history_groups": extras,
            "artifacts": {
                name: sha256_file(out / name)
                for name in ("plan.json", "splits.json", "history.parquet", "replay_events.parquet")
            },
        },
    )
    reporter.emit(
        "replay", "completed", "Locked the causal features and historical recording audit."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    prepare(parser.parse_args().out.resolve())
