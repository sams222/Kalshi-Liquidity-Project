"""Integration gates between the research, accounting, and simulation lanes."""

import math

import polars as pl
import pytest

from accounting import LIPProgram, lip_order_score, lip_side_share
from simulator import BID, MarketState


def test_simulator_history_restarts_after_temporary_invalid_book():
    state = MarketState("TEST-A")
    state.valid = True
    state.yes = {4800: 1000}
    state.no = {4800: 1000}
    state.note_mid(1000)
    state.note_trade(2000, 50, 1)
    state.no.clear()
    state.note_mid(3000)
    assert state.pretrade_mid(3500) is None
    state.no = {4800: 1000}
    state.note_mid(4000)
    assert state.pretrade_mid(4000) is None
    features = state.features(5000, BID)
    assert math.isnan(features["dir_ret_5s"])
    assert features["log_prior_30s_volume"] == 0
    assert state.last_mid == 50  # final valuation remains available


def test_simulated_markouts_reject_invalid_intervals_and_segment_end(tmp_path, monkeypatch):
    import backtest

    monkeypatch.setattr(backtest, "PROCESSED", tmp_path)
    date = "1970-01-01"
    part = tmp_path / "bbo" / f"date={date}"
    part.mkdir(parents=True)
    pl.DataFrame({
        "market_ticker": ["TEST-A"] * 3, "ts_ms": [1000, 3000, 4000],
        "segment_id": [1] * 3, "segment_end_ms": [20000] * 3,
        "valid_book": [True, False, True], "midpoint_cents": [50., None, 50.], "seq": [1, 2, 3],
    }).write_parquet(part / "data.parquet")
    fills = pl.DataFrame({
        "market": ["TEST-A"] * 3, "series": ["TEST"] * 3,
        "recv_ns": [2000000000, 5000000000, 15000000000],
        "px_cents": [52.] * 3, "contracts": [1.] * 3,
        "taker_direction": [1] * 3, "pretrade_mid_cents": [50.] * 3,
    })
    result = backtest.add_fill_markouts(fills, [date])
    assert result["mid_5s"].to_list() == [None, 50., None]
    assert result["mid_30s"].null_count() == 3
    assert result["rs_5s_cents"].to_list() == [None, 2., None]


def test_incentives_require_full_target_depth_and_ignore_deep_quotes():
    program = LIPProgram(500, 0.5, 10000)
    assert lip_order_score((48., 10.), None, [(48., 100.)], [(48., 100.)], program) == 0
    assert lip_side_share(1., 10., [(48., 400.), (47., 100.), (1., 1000.)], program) == 0


def test_obsolete_backtest_freeze_is_rejected(tmp_path, monkeypatch):
    import backtest

    path = tmp_path / "frozen.json"
    path.write_text("{}")
    monkeypatch.setattr(backtest, "FROZEN", path)
    with pytest.raises(ValueError, match="Obsolete backtest freeze"):
        backtest.frozen_specs()
