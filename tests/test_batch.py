"""Tests for lifecycle metadata separation, pretrade features, and batch Parquet outputs."""

from __future__ import annotations

import compression.zstd as zstd
import json
from pathlib import Path
import pytest

from batch import process_day
from markouts import build_markouts
from reconstruct import reconstruct_stream


def _env(recv_ms: int, kind: str, **extra) -> str:
    obj = {"v": 2, "recv_ts": recv_ms * 1_000_000, "mono": recv_ms * 1_000_000, "kind": kind}
    obj.update(extra)
    return json.dumps(obj)


def _msg(recv_ms: int, mtype: str, sid: int, seq: int, inner: dict) -> str:
    return _env(recv_ms, "msg", msg={"type": mtype, "sid": sid, "seq": seq, "msg": inner})


def test_close_separate_from_settlement_and_depth_features(tmp_path: Path) -> None:
    base_ms = 1_791_000_000_000
    lines = [
        _env(base_ms, "session", event="connected"),
        _msg(
            base_ms,
            "market_lifecycle_v2",
            sid=4,
            seq=1,
            inner={
                "event_type": "created",
                "market_ticker": "KXTEST-26OCT03-A",
                "open_ts": (base_ms // 1000),
                "close_ts": (base_ms // 1000) + 20,
            },
        ),
        _msg(
            base_ms,
            "orderbook_snapshot",
            sid=1,
            seq=1,
            inner={
                "market_ticker": "KXTEST-26OCT03-A",
                "yes_dollars_fp": [["0.4800", "30.00"]],
                "no_dollars_fp": [["0.4800", "10.00"]],
            },
        ),
        _msg(
            base_ms + 1005,
            "trade",
            sid=2,
            seq=1,
            inner={
                "trade_id": "t1",
                "market_ticker": "KXTEST-26OCT03-A",
                "yes_price_dollars": "0.5200",
                "count_fp": "5.00",
                "taker_side": "yes",
                "ts_ms": base_ms + 1000,
            },
        ),
        _msg(
            base_ms + 25_000,
            "market_lifecycle_v2",
            sid=4,
            seq=2,
            inner={
                "event_type": "determined",
                "market_ticker": "KXTEST-26OCT03-A",
                "determination_ts": (base_ms // 1000) + 25,
                "result": "yes",
            },
        ),
        _msg(
            base_ms + 30_000,
            "market_lifecycle_v2",
            sid=4,
            seq=3,
            inner={
                "event_type": "settled",
                "market_ticker": "KXTEST-26OCT03-A",
                "settled_ts": (base_ms // 1000) + 30,
            },
        ),
        _env(base_ms + 40_000, "session", event="disconnected"),
    ]

    day = reconstruct_stream(lines)
    meta = day.metadata_by_market["KXTEST-26OCT03-A"]
    assert meta.close_ts_ms == base_ms + 20_000
    assert meta.determined_ts_ms == base_ms + 25_000
    assert meta.settled_ts_ms == base_ms + 30_000
    assert meta.result == "yes"

    rows, _ = build_markouts(day, horizons_sec=(5, 30, 300))
    r = rows[0]
    assert r.pretrade_bid_depth_contracts == pytest.approx(30.0)
    assert r.pretrade_ask_depth_contracts == pytest.approx(10.0)
    assert r.pretrade_imbalance == pytest.approx(0.5)
    # microprice = (52*30 + 48*10) / 40 = 51.0
    assert r.pretrade_microprice_cents == pytest.approx(51.0)
    assert r.horizon_valid[5] is True
    # 30s horizon crosses close_ts (+20s), so excluded
    assert r.horizon_valid[30] is False
    assert r.horizon_reason[30] == "beyond_segment_end"

    # Also test end-to-end batch Parquet write on tmp_path
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    with zstd.open(raw_dir / "2026-10-03.jsonl.zst", "wt", encoding="utf-8") as f:
        for ln in lines:
            f.write(ln + "\n")
    summary = process_day(
        "2026-10-03",
        raw_dir=raw_dir,
        processed_dir=tmp_path / "processed",
        results_dir=tmp_path / "results",
    )
    assert summary["valid_30s_overall"]["n_trades"] == 0
    assert (tmp_path / "processed" / "fills_with_markouts" / "date=2026-10-03" / "data.parquet").exists()
    assert (tmp_path / "processed" / "market_metadata" / "date=2026-10-03" / "data.parquet").exists()
