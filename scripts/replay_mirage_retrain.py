"""Check a presentation round against the original .dem and export aligned probabilities."""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl
from demoparser2 import DemoParser

from cs2_pipeline.dataset import write_json
from cs2_pipeline.parse import sha256_file
from cs2_pipeline.phase2_data import ROOT
from cs2_pipeline.schema import PipelineError
from scripts.fit_matched34_transformers import read_json
from scripts.fit_mirage_snapshot_epochs import verify_hashes
from scripts.score_mirage_retrain import probability_column

EVENTS = ("round_freeze_end", "player_death", "bomb_planted", "bomb_defused", "round_end")
EVENT_COLUMNS = (
    "tick",
    "attacker_name",
    "attacker_team_num",
    "user_name",
    "user_team_num",
    "site",
    "winner",
    "reason",
    "ct_team_clan_name",
    "t_team_clan_name",
)


def read_events(parser: DemoParser) -> dict[str, list[dict]]:
    events = {}
    for name, table in parser.parse_events(list(EVENTS), player=["team_num", "team_clan_name"]):
        fields = [field for field in EVENT_COLUMNS if field in table.columns]
        events[name] = table.sort_values("tick")[fields].to_dict("records")
    return events


def choose_round(
    rounds: pl.DataFrame, targets: pl.DataFrame, events: dict[str, list[dict]]
) -> tuple[dict, dict]:
    preferred, eligible = [], []
    for round_info in rounds.filter(pl.col("is_valid_round")).sort("round_num").to_dicts():
        start, stop = round_info["freeze_end_tick"], round_info["end_tick"]
        starts = [event for event in events["round_freeze_end"] if event["tick"] == start]
        ends = [event for event in events["round_end"] if event["tick"] == stop]
        if len(starts) != 1 or len(ends) != 1 or ends[0]["winner"] != round_info["winner_side"]:
            raise PipelineError(f"Round {round_info['round_num']} differs from the source demo.")
        plants = [event for event in events["bomb_planted"] if start <= event["tick"] < stop]
        if len(plants) != 1:
            continue
        plant = plants[0]
        ticks = targets.filter(pl.col("round_id") == round_info["round_id"])["tick"]
        if (ticks > plant["tick"]).sum() < 2:
            continue
        deaths = [event for event in events["player_death"] if start <= event["tick"] <= stop]
        defuses = [event for event in events.get("bomb_defused", []) if event["tick"] == stop]
        chosen = {
            "freeze_end": starts[0],
            "plant": plant,
            "terminal": ends[0],
            "deaths": deaths,
            "defuse": defuses[0] if defuses else None,
        }
        eligible.append((round_info, chosen))
        if (
            defuses
            and ends[0]["winner"] == "CT"
            and ends[0]["reason"] == "bomb_defused"
            and any(death["tick"] < plant["tick"] for death in deaths)
        ):
            preferred.append((round_info, chosen))
    if not eligible:
        raise PipelineError("The archived match has no eligible planted round.")
    return (preferred or eligible)[0]


def export(run: Path) -> None:
    lock = read_json(run / "selection_lock.json")
    verify_hashes(run, lock["artifacts"])
    plan = read_json(run / "plan.json")
    spec = plan["timeline"]
    roster = read_json(run / "splits.json")[spec["fold"]]["development"]["recordings"]
    match = [row for row in roster if row["match_id"] == spec["match_id"]]
    if len(match) != 1:
        raise PipelineError("The timeline expects the pinned single-part historical map.")
    identity = match[0]
    dataset = ROOT / "data/datasets/mirage_validation_more_v1"
    data = read_json(dataset / "dataset.json")
    verify_hashes(dataset, {"features.parquet": data["file_sha256"]["features.parquet"]})
    source = next(
        source for source in data["sources"] if source["demo_sha256"] == identity["demo_sha256"]
    )
    processed = ROOT / source["path"]
    source_files = source["source_file_sha256"]
    verify_hashes(
        processed, {name: source_files[name] for name in ("metadata.json", "rounds.parquet")}
    )
    metadata = read_json(processed / "metadata.json")
    stem = spec["match_id"].replace(":", "-")
    raw = ROOT / "data/raw/phase2_validation_more/extracted_v1" / stem / metadata["demo_filename"]
    if (
        sha256_file(raw) != identity["demo_sha256"]
        or metadata["demo_sha256"] != identity["demo_sha256"]
    ):
        raise PipelineError("The archived source demo digest changed.")
    parser = DemoParser(str(raw))
    if parser.parse_header()["map_name"] != "de_mirage":
        raise PipelineError("The timeline demo is not Mirage.")
    events = read_events(parser)
    rounds = pl.read_parquet(processed / "rounds.parquet")
    model_dir = run / "folds" / spec["fold"]
    targets_path = model_dir / "predictions.parquet"
    match_targets = pl.scan_parquet(targets_path).filter(
        pl.col("demo_sha256") == identity["demo_sha256"]
    )
    round_info, witnessed = choose_round(
        rounds, match_targets.select("round_id", "tick").collect(), events
    )
    p_column = probability_column("small1", plan["primary_seed"], "selected")
    samples = (
        match_targets.filter(pl.col("round_id") == round_info["round_id"])
        .select(
            "sample_id",
            "tick",
            "elapsed_seconds",
            "y_ct_win",
            "logistic",
            p_column,
        )
        .collect()
        .sort("tick")
        .rename({p_column: "transformer"})
    )
    interval = metadata["sampling_interval_seconds"]
    grid_seconds = [index * interval for index in range(samples.height)]
    if samples["elapsed_seconds"].to_list() != grid_seconds:
        raise PipelineError("The chosen round does not have all its aligned five-second targets.")
    alive = pl.scan_parquet(dataset / "features.parquet").select(
        "sample_id", "ct_alive_count", "t_alive_count"
    )
    samples = samples.join(
        alive.collect(), on="sample_id", how="left", validate="1:1", maintain_order="left"
    )

    first_kill = next(iter(witnessed["deaths"]), None)
    last_t_kill = next(
        (
            death
            for death in reversed(witnessed["deaths"])
            if death["tick"] > witnessed["plant"]["tick"]
            and death["user_team_num"] == 2
            and death["attacker_team_num"] == 3
            and death != first_kill
        ),
        None,
    )
    markers = [
        ("freeze_end", witnessed["freeze_end"]),
        ("first_kill", first_kill),
        ("plant", witnessed["plant"]),
        ("last_t_kill", last_t_kill),
        (
            "defuse" if witnessed["defuse"] else "round_end",
            witnessed["defuse"] or witnessed["terminal"],
        ),
    ]
    keys = [
        f"{side}_{field}"
        for side in ("before", "after")
        for field in (
            "elapsed_seconds",
            "logistic",
            "transformer",
            "ct_alive_count",
            "t_alive_count",
        )
    ]
    evidence = []
    for name, event in markers:
        if event is None:
            continue
        tick = int(event["tick"])
        before = samples.filter(pl.col("tick") < tick).tail(1).to_dicts()
        after = samples.filter(pl.col("tick") > tick).head(1).to_dicts()
        evidence.append(
            {
                "event": name,
                "tick": tick,
                "elapsed_seconds": (tick - round_info["freeze_end_tick"]) / metadata["tick_rate"],
                "attacker": event.get("attacker_name"),
                "player": event.get("user_name"),
                "site_entity": event.get("site"),
                "winner": event.get("winner"),
                **dict.fromkeys(keys),
                **{
                    f"{side}_{key}": row[0][key]
                    for side, row in (("before", before), ("after", after))
                    if row
                    for key in row[0]
                    if f"{side}_{key}" in keys
                },
            }
        )
    folder = run / "presentation"
    folder.mkdir(exist_ok=True)
    samples.write_csv(folder / "round_timeline.csv")
    pl.DataFrame(evidence).write_csv(folder / "round_events.csv")
    selected = read_json(model_dir / "checkpoints.json")[f"small1/{plan['primary_seed']}"][
        "checkpoints"
    ]["selected"]
    write_json(
        folder / "round_evidence.json",
        {
            "match": identity,
            "match_url": metadata["external_source"]["match_url"],
            "replay": raw.relative_to(ROOT).as_posix(),
            "map": "de_mirage",
            "round_num": round_info["round_num"],
            "ct_team": witnessed["freeze_end"]["ct_team_clan_name"],
            "t_team": witnessed["freeze_end"]["t_team_clan_name"],
            "round_result": witnessed["terminal"],
            "freeze_end_tick": round_info["freeze_end_tick"],
            "end_tick": round_info["end_tick"],
            "tick_rate": metadata["tick_rate"],
            "selection_rule": spec["policy"],
            "fold": spec["fold"],
            "transformer": selected,
            "raw_events": witnessed,
            "display_markers": evidence,
            "predictions_sha256": sha256_file(targets_path),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    export(parser.parse_args().run)


if __name__ == "__main__":
    main()
