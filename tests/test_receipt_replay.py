"""Regression tests for collector availability and repeated subscription gaps."""

import json

import pytest

from batch import _bbo_df, _trades_df
from markouts import build_markouts
from reconstruct import reconstruct_stream


def frame(recv_ms, kind, seq, *, sid=7, market="TEST-A", **payload):
    return json.dumps({
        "recv_ts": recv_ms * 1_000_000,
        "kind": "msg",
        "msg": {"type": kind, "sid": sid, "seq": seq,
                "msg": {"market_ticker": market, **payload}},
    })


def snapshot(t, seq, **kwargs):
    return frame(t, "orderbook_snapshot", seq,
                 yes_dollars_fp=[["0.4800", "10.00"]],
                 no_dollars_fp=[["0.4800", "10.00"]], **kwargs)


def delta(t, seq, **kwargs):
    return frame(t, "orderbook_delta", seq, side="yes",
                 price_dollars="0.4800", delta_fp="1.00", **kwargs)


def trade(t, seq, **kwargs):
    return frame(t, "trade", seq, sid=8, trade_id=f"t{seq}",
                 yes_price_dollars="0.5200", count_fp="1.00",
                 taker_side="yes", **kwargs)


def stop(t):
    return json.dumps({"recv_ts": t * 1_000_000, "kind": "session", "event": "stop"})


def test_late_snapshot_and_deltas_cannot_be_backdated():
    day = reconstruct_stream([
        trade(1500, 1, ts_ms=500),
        snapshot(2000, 1),
        delta(2100, 2, ts_ms=1000),
        delta(2200, 3, ts_ms=900),  # exchange timestamp reverses
        trade(2300, 2, ts_ms=800),
        stop(10000),
    ])
    states = day.bbo_by_market["TEST-A"]
    assert [s.ts_ms for s in states] == [2000, 2100, 2200]
    assert [s.yes_bid_depth_units for s in states] == [1000, 1100, 1200]
    assert [s.event_ts_ms for s in states] == [None, 1000, 900]
    assert [s.record_index for s in states] == [1, 2, 3]
    rows, _ = build_markouts(day, horizons_sec=(5,))
    assert rows[0].exclusion_reason == "no_prior_book"
    assert rows[1].pretrade_valid
    assert rows[1].pretrade_bid_depth_contracts == 12
    assert rows[1].ts_ms == 2300
    # Exported provenance keeps availability distinct from the exchange clock.
    bbo = _bbo_df(day, "2026-10-03")
    trades = _trades_df(day, "2026-10-03")
    assert bbo["recv_ts_ns"].to_list() == [2000000000, 2100000000, 2200000000]
    assert trades["event_ts_ms"].to_list() == [500, 800]
    assert trades["record_index"].to_list() == [0, 4]


def test_equal_receipt_millisecond_is_excluded_from_pretrade_features():
    day = reconstruct_stream([
        snapshot(1000, 1),
        delta(2000, 2, ts_ms=500),
        trade(2000, 1, ts_ms=1500),
        stop(10000),
    ])
    rows, _ = build_markouts(day, horizons_sec=(5,))
    assert rows[0].pretrade_bid_depth_contracts == 10


@pytest.mark.parametrize("book_sid", [1, 7])
def test_every_gap_invalidates_all_books_on_its_subscription(book_sid):
    day = reconstruct_stream([
        snapshot(1000, 1, sid=book_sid),
        snapshot(1100, 2, sid=book_sid, market="TEST-B"),
        delta(2000, 4, sid=book_sid),  # first gap
        snapshot(3000, 5, sid=book_sid),
        snapshot(3100, 6, sid=book_sid, market="TEST-B"),
        trade(3200, 1),
        delta(4000, 8, sid=book_sid),  # second gap after recovery
        trade(4100, 2),
        delta(4200, 9, sid=book_sid),  # cannot restore a missing book
        snapshot(5000, 10, sid=book_sid),
        trade(5100, 3),
        stop(12000),
    ])
    assert day.stats.seq_gaps == 2
    for market in ("TEST-A", "TEST-B"):
        invalid = [s.ts_ms for s in day.bbo_by_market[market] if not s.valid_book]
        assert invalid == [2000, 4000]
    rows, _ = build_markouts(day, horizons_sec=(5,))
    assert rows[0].pretrade_valid
    assert not rows[0].horizon_valid[5]  # second gap ends recovered segment
    assert not rows[1].pretrade_valid
    assert rows[2].pretrade_valid
    assert rows[2].horizon_valid[5]


def test_gap_on_filtered_market_invalidates_tracked_subscription_only():
    day = reconstruct_stream([
        snapshot(1000, 1),
        snapshot(1100, 1, sid=9, market="TEST-B"),
        delta(2000, 3, market="UNSELECTED"),
        stop(10000),
    ], target_markets={"TEST-A", "TEST-B"})
    assert not day.bbo_by_market["TEST-A"][-1].valid_book
    assert day.bbo_by_market["TEST-B"][-1].valid_book


def test_invalid_receipt_clock_fails_explicitly():
    with pytest.raises(ValueError, match="Missing recv_ts"):
        reconstruct_stream([json.dumps({"kind": "msg"})])
    with pytest.raises(ValueError, match="moved backwards"):
        reconstruct_stream([snapshot(2000, 1), delta(1000, 2)])


def test_obsolete_partitions_are_rejected_before_research_or_features(tmp_path):
    import polars as pl
    from features import build_features_for_dates
    from research import load_partitioned_markouts

    part = tmp_path / "fills_with_markouts" / "date=2026-10-03"
    part.mkdir(parents=True)
    pl.DataFrame({"schema_version": ["v2_kalshi_dollars_fp"]}).write_parquet(part / "data.parquet")
    for load in (build_features_for_dates,):
        with pytest.raises(ValueError, match="Obsolete time basis"):
            load(["2026-10-03"], tmp_path)
    with pytest.raises(ValueError, match="Obsolete time basis"):
        load_partitioned_markouts(tmp_path, ["2026-10-03"])


def test_obsolete_model_is_rejected_before_loading_bundle(tmp_path):
    from evaluate import evaluate_test

    models = tmp_path / "models"
    models.mkdir()
    (models / "frozen_config.json").write_text("{}")
    with pytest.raises(ValueError, match="obsolete time basis"):
        evaluate_test(tmp_path / "processed", tmp_path)
