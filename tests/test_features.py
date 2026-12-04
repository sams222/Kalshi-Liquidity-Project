"""Unit tests for strictly historical feature extraction and anti-leakage guarantees."""

from __future__ import annotations

import math
import polars as pl
import pytest

from batch import BBO_SCHEMA, METADATA_SCHEMA, TRADES_SCHEMA, _markouts_schema
from features import compute_day_features


def test_features_strictly_prior_and_zero_fill_leakage() -> None:
    # Build two trades at t=10_000 and t=10_000 (tie) + a future trade at t=15_000
    # plus a BBO change at t=10_000 that must NOT leak into t=10_000 features.
    bbo = pl.DataFrame(
        [
            {
                "date_utc": "2026-10-13", "market_ticker": "MKT-1", "session_id": 1, "segment_id": 1,
                "segment_end_ms": 100_000, "ts_ms": 0, "seq": 1,
                "best_bid_cents": 48.0, "best_ask_cents": 52.0, "bid_depth_contracts": 10.0, "ask_depth_contracts": 30.0,
                "midpoint_cents": 50.0, "valid_book": True, "validity_reason": "ok",
            },
            {
                "date_utc": "2026-10-13", "market_ticker": "MKT-1", "session_id": 1, "segment_id": 1,
                "segment_end_ms": 100_000, "ts_ms": 6_000, "seq": 2,
                "best_bid_cents": 50.0, "best_ask_cents": 54.0, "bid_depth_contracts": 10.0, "ask_depth_contracts": 30.0,
                "midpoint_cents": 52.0, "valid_book": True, "validity_reason": "ok",
            },
            # At exact ts_ms=10_000: must NOT be seen by trade at ts_ms=10_000
            {
                "date_utc": "2026-10-13", "market_ticker": "MKT-1", "session_id": 1, "segment_id": 1,
                "segment_end_ms": 100_000, "ts_ms": 10_000, "seq": 3,
                "best_bid_cents": 80.0, "best_ask_cents": 82.0, "bid_depth_contracts": 999.0, "ask_depth_contracts": 1.0,
                "midpoint_cents": 81.0, "valid_book": True, "validity_reason": "ok",
            },
        ],
        schema=BBO_SCHEMA,
    )

    trades = pl.DataFrame(
        [
            {
                "date_utc": "2026-10-13", "trade_id": "t0", "market_ticker": "MKT-1", "series_ticker": "MKT",
                "session_id": 1, "ts_ms": 5_000, "recv_ts_ns": 5_000_000_000, "seq": 1,
                "yes_price_cents": 54.0, "size_contracts": 5.0, "taker_direction": 1, "is_block_trade": False,
            },
            {
                "date_utc": "2026-10-13", "trade_id": "t1", "market_ticker": "MKT-1", "series_ticker": "MKT",
                "session_id": 1, "ts_ms": 10_000, "recv_ts_ns": 10_000_000_000, "seq": 2,
                "yes_price_cents": 54.0, "size_contracts": 500.0, "taker_direction": 1, "is_block_trade": False,
            },
        ],
        schema=TRADES_SCHEMA,
    )

    markouts = pl.DataFrame(
        [
            {
                "date_utc": "2026-10-13", "schema_version": "v2", "trade_id": "t1",
                "market_ticker": "MKT-1", "series_ticker": "MKT", "session_id": 1, "ts_ms": 10_000,
                "yes_price_cents": 54.0, "size_contracts": 500.0, "taker_direction": 1, "is_block_trade": False,
                "pretrade_valid": True, "exclusion_reason": "ok", "pretrade_age_ms": 6000,
                "pretrade_bid_cents": 50.0, "pretrade_ask_cents": 54.0, "pretrade_spread_cents": 4.0,
                "pretrade_mid_cents": 52.0, "pretrade_bid_depth_contracts": 10.0, "pretrade_ask_depth_contracts": 30.0,
                "pretrade_imbalance": -0.5, "pretrade_microprice_cents": 51.0,
                "pretrade_mid_100ms_cents": 52.0, "pretrade_mid_1s_cents": 52.0,
                "es_cents": 2.0, "es_100ms_cents": 2.0, "es_1s_cents": 2.0,
                "valid_5s": True, "reason_5s": "ok", "future_mid_5s_cents": 55.0, "as_5s_cents": 3.0, "rs_5s_cents": -1.0,
                "valid_30s": True, "reason_30s": "ok", "future_mid_30s_cents": 56.0, "as_30s_cents": 4.0, "rs_30s_cents": -2.0,
                "valid_300s": False, "reason_300s": "beyond_segment_end", "future_mid_300s_cents": None, "as_300s_cents": None, "rs_300s_cents": None,
            }
        ],
        schema=_markouts_schema((5, 30, 300)),
    )

    meta = pl.DataFrame(
        [
            {
                "date_utc": "2026-10-13", "market_ticker": "MKT-1", "series_ticker": "MKT",
                "open_ts_ms": 0, "close_ts_ms": 50_000, "determined_ts_ms": None,
                "settled_ts_ms": None, "deactivated_ts_ms": None, "result": None, "metadata_observed_at_ms": 0,
            }
        ],
        schema=METADATA_SCHEMA,
    )

    feats = compute_day_features(markouts, bbo, trades, meta)
    assert feats.height == 1
    row = feats.to_dicts()[0]
    # Must see t=4_000 BBO (mid=52, spread=4), NOT t=10_000 BBO (mid=81)
    assert row["mid_cents"] == pytest.approx(52.0)
    assert row["spread_cents"] == pytest.approx(4.0)
    assert row["quote_side"] == -1.0  # maker on ask
    # At ts_ms=10_000, prior trades strictly < 10_000 only include t0 (size=5.0), NOT t1 itself (size=500.0)
    assert row["log_prior_30s_trades"] == pytest.approx(math.log1p(1))
    assert row["log_prior_30s_volume"] == pytest.approx(math.log1p(5.0))
    assert row["prior_30s_aligned_signed_vol"] == pytest.approx(5.0)
    assert row["dir_ret_5s"] == pytest.approx(2.0)  # mid moved 50 -> 52 in taker's (+1) direction
    assert math.isnan(row["dir_ret_30s"])  # no BBO at <= 10_000 - 30_000
    assert row["time_to_close_s"] == pytest.approx(40.0)


def test_ticker_close_ts_parses_eastern_time():
    from datetime import datetime, timezone
    from features import ticker_close_ts_ms

    # 2026-10-03 05:15 ET (EDT, UTC-4) -> 09:15 UTC
    ms = ticker_close_ts_ms("KXETH15M-26OCT030515-15")
    assert ms == int(datetime(2026, 10, 3, 9, 15, tzinfo=timezone.utc).timestamp() * 1000)
    # After DST ends: 2026-11-20 14:15 ET (EST, UTC-5) -> 19:15 UTC
    ms2 = ticker_close_ts_ms("KXBTC15M-26NOV201415-15")
    assert ms2 == int(datetime(2026, 11, 20, 19, 15, tzinfo=timezone.utc).timestamp() * 1000)
    # No time of day in the ticker -> unknown
    assert ticker_close_ts_ms("KXBTCY-26DEC31-B100000") is None
    assert ticker_close_ts_ms("KXATPDOUBLES-26NOV20SMITHJONES") is None
