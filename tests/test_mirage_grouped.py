import math

import polars as pl
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("demoparser2")
pytest.importorskip("sklearn")

from cs2_pipeline.features import feature_columns  # noqa: E402
from scripts.fit_matched34_transformers import read_json  # noqa: E402
from scripts.fit_mirage_grouped import fit_temperature, learning_rate, make_model  # noqa: E402
from scripts.mirage_grouped_data import PLAN, causal_features, names_by_group  # noqa: E402


def test_lags_stay_in_the_recording_local_round():
    plan = read_json(PLAN)
    frame = pl.DataFrame(
        {
            "sample_id": ["a0", "b0", "a5", "a10", "b10"],
            "match_id": ["m"] * 5,
            "map_id": ["map"] * 5,
            "demo_sha256": ["a", "b", "a", "a", "b"],
            "round_id": [1] * 5,
            "tick": [0, 0, 320, 640, 640],
            "elapsed_seconds": [0.0, 0.0, 5.0, 10.0, 10.0],
            "ct_alive_count": [5.0, 5.0, 4.0, 3.0, 5.0],
            "t_alive_count": [5.0, 5.0, 5.0, 4.0, 2.0],
            "ct_alive_health_sum": [500.0, 500.0, 370.0, 290.0, 400.0],
            "t_alive_health_sum": [500.0, 500.0, 450.0, 330.0, 200.0],
        }
    )
    states = frame.select("sample_id", "tick").with_columns(
        pl.Series("last_kill_tick", [None, None, 256, 608, 576]),
        pl.lit(64.0).alias("tick_rate"),
    )
    result = causal_features(frame, states, plan)
    assert result["ct_alive_health_sum_delta_5s"].to_list() == [0, 0, -130, -80, 0]
    assert result["t_alive_count_delta_10s"].to_list() == [0, 0, 0, -1, -3]
    assert result["seconds_since_kill_capped30"].to_list() == [30, 30, 1, 0.5, 1]
    assert result["lag_5s_present"].to_list() == [False, False, True, True, False]
    prefix = causal_features(frame.head(3), states.head(3), plan)
    assert prefix.equals(result.head(3))


def test_projection_partition_and_zero_history_initialization():
    plan = read_json(PLAN)
    columns = feature_columns(1)
    groups, extra = names_by_group(plan)
    assert sorted(column for group in groups.values() for column in group) == sorted(columns)
    assert groups["global"] == ["elapsed_since_freeze_end_seconds", "alive_centroid_distance_xy"]
    history = [column for group in extra.values() for column in group]
    device = torch.device("cpu")
    four = make_model(plan, "group_fixed", 42, columns, device).eval()
    mlp = make_model(plan, "group_mlp", 42, columns, device).eval()
    expanded = make_model(plan, "group_hist", 42, columns + history, device).eval()
    assert all(
        torch.equal(p, q)
        for p, q in zip(
            four.projection.base.parameters(), mlp.projection.base.parameters(), strict=True
        )
    )
    values = torch.randn((5, 1, 56), generator=torch.Generator().manual_seed(7))
    padding = torch.zeros((5, 1), dtype=torch.bool)
    torch.testing.assert_close(
        four(values[..., :47], padding), expanded(values, padding), rtol=0, atol=0
    )
    changed = values[..., :47].clone()
    changed[:, :, 1] += 2
    assert not torch.equal(four(values[..., :47], padding), four(changed, padding))


def test_warmup_budget_and_temperature_recover_expected_scale():
    plan = read_json(PLAN)
    spec = plan["training"]
    assert learning_rate(spec, "warm_cosine", 32) == learning_rate(spec, "fixed", 1)
    assert learning_rate(spec, "warm_cosine", 1536) == spec["final_learning_rate"]
    frame = pl.DataFrame(
        {
            "y_ct_win": [1] * 80 + [0] * 20,
            "round_weight": [1.0] * 100,
            "logit": [math.log(19)] * 100,
        }
    )
    t = fit_temperature(frame, "logit", [0.5, 3.0])
    assert t["temperature"] == pytest.approx(math.log(19) / math.log(4), abs=1e-5)
    assert t["fit_log_loss_temperature"] < t["fit_log_loss_raw"]
