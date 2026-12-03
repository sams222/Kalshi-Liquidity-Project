"""Synthetic accounting and edge-case tests for book reconstruction and markouts."""

from __future__ import annotations

import json
import pytest

from markouts import build_markouts, compute_markout_metrics
from reconstruct import MarketBook, reconstruct_stream


def _envelope(recv_ms: int, kind: str, **extra) -> str:
    obj = {"v": 2, "recv_ts": recv_ms * 1_000_000, "mono": recv_ms * 1_000_000, "kind": kind}
    obj.update(extra)
    return json.dumps(obj)


def _msg_line(recv_ms: int, mtype: str, sid: int, seq: int, inner: dict) -> str:
    return _envelope(
        recv_ms,
        "msg",
        msg={"type": mtype, "sid": sid, "seq": seq, "msg": inner},
    )


def test_accounting_spec_examples() -> None:
    # Buy YES at 52, prior mid 50, future mid 57 -> ES 2, AS 7, RS -5
    es, as_v, rs = compute_markout_metrics(1, 52.0, 50.0, 57.0)
    assert (es, as_v, rs) == (2.0, 7.0, -5.0)
    assert es - as_v == pytest.approx(rs)

    # Sell YES at 48, prior mid 50, future mid 43 -> ES 2, AS 7, RS -5
    es, as_v, rs = compute_markout_metrics(-1, 48.0, 50.0, 43.0)
    assert (es, as_v, rs) == (2.0, 7.0, -5.0)
    assert es - as_v == pytest.approx(rs)

    # Buy YES at 52, prior mid 50, future mid 49 -> ES 2, AS -1, RS 3
    es, as_v, rs = compute_markout_metrics(1, 52.0, 50.0, 49.0)
    assert (es, as_v, rs) == (2.0, -1.0, 3.0)
    assert es - as_v == pytest.approx(rs)


def test_no_side_normalization_and_one_sided_book() -> None:
    book = MarketBook()
    # YES bid at 0.48, NO bid at 0.48 => YES ask = 1 - 0.48 = 0.52
    book.reset_snapshot([("0.4800", "10.00")], [("0.4800", "15.00")], segment_id=1)
    bbo = book.to_bbo("MKT-1", session_id=1, ts_ms=1000, seq=1)
    assert bbo.valid_book is True
    assert bbo.best_yes_bid == 4800
    assert bbo.best_yes_ask == 5200
    assert bbo.midpoint_ticks == 5000.0
    assert bbo.yes_bid_depth_units == 1000
    assert bbo.yes_ask_depth_units == 1500

    # Remove all NO bids -> one-sided book, invalid
    book.apply_delta("no", "0.4800", "-20.00")  # clamped cleanly to removal (nonnegative depth)
    bbo2 = book.to_bbo("MKT-1", session_id=1, ts_ms=1010, seq=2)
    assert bbo2.valid_book is False
    assert bbo2.validity_reason == "one_sided"
    assert bbo2.yes_ask_depth_units == 0


def test_duplicate_trade_time_ties_missing_horizon_and_seq_gap() -> None:
    # UTC midnight crossing: base_ms near 23:59:50 -> +30s crosses 00:00:20
    base_ms = 1_790_985_590_000
    lines = [
        _envelope(base_ms, "session", event="connected"),
        _msg_line(
            base_ms,
            "orderbook_snapshot",
            sid=1,
            seq=1,
            inner={
                "market_ticker": "TEST-MKT",
                "yes_dollars_fp": [["0.4800", "50.00"]],
                "no_dollars_fp": [["0.4800", "50.00"]],
            },
        ),
        # Trade at base+1000ms (same ms as a delta that worsens the book to 47/53)
        _msg_line(
            base_ms + 1005,
            "trade",
            sid=2,
            seq=1,
            inner={
                "trade_id": "dup-id-1",
                "market_ticker": "TEST-MKT",
                "yes_price_dollars": "0.5200",
                "count_fp": "10.00",
                "taker_side": "yes",
                "ts_ms": base_ms + 1000,
            },
        ),
        # Duplicate trade_id should be ignored
        _msg_line(
            base_ms + 1006,
            "trade",
            sid=2,
            seq=2,
            inner={
                "trade_id": "dup-id-1",
                "market_ticker": "TEST-MKT",
                "yes_price_dollars": "0.5200",
                "count_fp": "10.00",
                "taker_side": "yes",
                "ts_ms": base_ms + 1000,
            },
        ),
        # Delta at exact same ts_ms as trade: must NOT pollute pretrade BBO (strictly < ts_ms)
        _msg_line(
            base_ms + 1005,
            "orderbook_delta",
            sid=1,
            seq=2,
            inner={
                "market_ticker": "TEST-MKT",
                "price_dollars": "0.4800",
                "delta_fp": "-50.00",
                "side": "no",
                "ts_ms": base_ms + 1000,
            },
        ),
        # Restore ask at 0.57 (NO bid 0.43) + new bid at 0.55 at base+5000ms (mid = 56)
        _msg_line(
            base_ms + 5005,
            "orderbook_delta",
            sid=1,
            seq=3,
            inner={
                "market_ticker": "TEST-MKT",
                "price_dollars": "0.4300",
                "delta_fp": "25.00",
                "side": "no",
                "ts_ms": base_ms + 5000,
            },
        ),
        _msg_line(
            base_ms + 5006,
            "orderbook_delta",
            sid=1,
            seq=4,
            inner={
                "market_ticker": "TEST-MKT",
                "price_dollars": "0.5500",
                "delta_fp": "25.00",
                "side": "yes",
                "ts_ms": base_ms + 5000,
            },
        ),
        # Sequence gap at base+20_000ms invalidates 30s and 300s horizons
        _msg_line(
            base_ms + 20_005,
            "orderbook_delta",
            sid=1,
            seq=99,  # gap from seq=4
            inner={
                "market_ticker": "TEST-MKT",
                "price_dollars": "0.5500",
                "delta_fp": "1.00",
                "side": "yes",
                "ts_ms": base_ms + 20_000,
            },
        ),
        # Resnapshot at base+25_000ms does NOT rescue trades from the invalidated segment
        _msg_line(
            base_ms + 25_000,
            "orderbook_snapshot",
            sid=1,
            seq=100,
            inner={
                "market_ticker": "TEST-MKT",
                "yes_dollars_fp": [["0.6000", "10.00"]],
                "no_dollars_fp": [["0.3800", "10.00"]],
            },
        ),
        _envelope(base_ms + 40_000, "session", event="disconnected"),
    ]

    day = reconstruct_stream(sorted(lines, key=lambda line: json.loads(line)["recv_ts"]))
    assert day.stats.duplicate_trade_ids == 1
    assert day.stats.seq_gaps == 1

    rows, _ex = build_markouts(day, horizons_sec=(5, 30, 300))
    assert len(rows) == 1
    r = rows[0]
    assert r.pretrade_valid is True
    assert r.pretrade_mid_cents == pytest.approx(50.0)
    assert r.es_cents == pytest.approx(2.0)

    # 5s horizon valid (mid at base+5000 -> 56.0? wait trade at base+1000, +5s = base+6000 -> mid=56.0)
    assert r.horizon_valid[5] is True
    assert r.future_mid_cents[5] == pytest.approx(56.0)
    assert r.as_cents[5] == pytest.approx(6.0)
    assert r.rs_cents[5] == pytest.approx(-4.0)

    # 30s and 300s horizons invalidated by sequence gap at +20s, never leaked from resnapshot
    assert r.horizon_valid[30] is False
    assert r.horizon_valid[300] is False
