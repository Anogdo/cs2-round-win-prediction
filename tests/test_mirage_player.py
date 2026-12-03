"""Regression tests for player masking, spatial distances, and fit-only encoding."""

import numpy as np
import polars as pl
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("demoparser2")
pytest.importorskip("sklearn")

from cs2_pipeline.features import feature_columns  # noqa: E402
from scripts.fit_matched34_transformers import read_json  # noqa: E402
from scripts.fit_mirage_player import model_for  # noqa: E402
from scripts.mirage_player_data import (  # noqa: E402
    MAX_PLAYERS,
    PLAN,
    encode_values,
    fit_preprocessors,
    spatial_statistics,
)


def test_spatial_statistics_respect_self_exclusion_and_minimum_counts():
    xyz = np.full((2, MAX_PLAYERS, 3), np.nan)
    sides = np.full((2, MAX_PLAYERS), -1)
    xyz[0, :3] = [[0, 0, 0], [0, 3, 4], [4, 0, 0]]
    sides[0, :3] = [0, 0, 1]
    xyz[1, :2] = [[0, 0, 0], [0, 1, 0]]
    sides[1, :3] = [0, 0, 0]
    np.testing.assert_allclose(
        spatial_statistics(xyz, sides), [[5, np.nan, 4], [np.nan] * 3], equal_nan=True
    )


def test_player_models_ignore_slot_order_and_padding_in_eval():
    config = read_json(PLAN)
    player_width = 11
    fitted = {"player": {"player_width": player_width, "max_players": MAX_PLAYERS}}
    device = torch.device("cpu")
    transformer = model_for("player_transformer", 42, config, fitted, device).eval()
    pooled = model_for("player_pool", 42, config, fitted, device).eval()
    assert all(
        torch.equal(a, b)
        for a, b in zip(transformer.encoder.parameters(), pooled.encoder.parameters(), strict=True)
    )
    assert (
        sum(p.numel() for p in transformer.parameters())
        - sum(p.numel() for p in pooled.parameters())
        == 54
    )
    gen = torch.Generator().manual_seed(7)
    context = torch.randn(4, 1, 47, generator=gen)
    players = torch.randn(4, 10, player_width, generator=gen)
    players[:, :, :2] = 0
    players[:3, :2, 0] = 1
    players[:3, 3:6, 1] = 1
    empty = players[:, :, :2].sum(dim=2) == 0
    order = torch.randperm(10, generator=gen)
    mask = torch.zeros((4, 1), dtype=torch.bool)

    def pack(a):
        return torch.cat((context, a.reshape(4, 1, -1)), dim=2)

    shuffled = players.clone()
    shuffled[:, :, 2:] = torch.where(empty[:, :, None], 100, players[:, :, 2:])
    for model in (transformer, pooled):
        logits = model(pack(players), mask)
        assert torch.isfinite(logits).all()
        torch.testing.assert_close(logits, model(pack(shuffled[:, order]), mask), atol=2e-6, rtol=0)


def test_weapon_vocab_and_imputation_are_fit_only():
    plan = read_json(PLAN)
    frame = pl.DataFrame(
        {
            "sample_id": ["train", "test"],
            "demo_sha256": ["a", "b"],
            "round_id": [1, 1],
            **{name: [1.0, 2.0] for name in [*feature_columns(1), *plan["spatial_columns"]]},
        }
    )
    live = pl.DataFrame(
        {
            "sample_id": ["train", "test"],
            "slot": [0, 0],
            "side": ["CT", "T"],
            "x": [13.0, None],
            "y": [7.0, -7.0],
            "z": [4.0, 20.0],
            "health": [20.0, 51.0],
            "armor": [12.0, 32.0],
            "primary_category": ["awp", "ak47"],
            "secondary_category": ["empty", "empty"],
        }
    )
    fitted = fit_preprocessors(frame.head(1), live, plan)
    stats = fitted["player"]
    assert stats["weapon_vocab"]["primary"] == ["unknown", "awp"]
    assert stats["medians"][0] == 13
    values, counters = encode_values(frame.tail(1), live, fitted)
    full = values["full"][0, 47 : 47 + stats["player_width"]]
    ablated = values["no_xyz"][0, 47 : 47 + stats["player_width"]]
    assert list(full[:3]) == [0, 1, 0]
    assert list(full[7:9]) == [1, 0]
    assert counters["primary"]["unseen_fit_category_rows"] == 1
    np.testing.assert_array_equal(full[5:], ablated[5:])
    np.testing.assert_array_equal(ablated[2:5], 0)
