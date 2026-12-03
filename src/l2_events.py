"""Compact, receipt-ordered level-2 event log for the backtesting simulator.

The markout pipeline only keeps top-of-book. Queue simulation needs the resting size at
*every* price level we might quote at, plus every trade, in the exact order our collector
received them. This module streams one raw ``.jsonl.zst`` day and writes one Parquet file of
integer-coded events, preserving raw record order (``rec``) and receipt time (``recv_ns``).

Nothing here looks ahead: each row is a message exactly as received. Validity rules mirror
``reconstruct.py``: a session event invalidates every book, a sequence gap invalidates every
book on that subscription, and a book becomes valid again only on a fresh snapshot.

Event codes (column ``ev``):
    0 RESET       book invalid (``aux`` = 1 session event, 2 sequence gap); market "*" = all books
    1 SNAP        start of a snapshot (book cleared, then LEVEL rows follow with the same ``rec``)
    2 LEVEL       snapshot level: ``side`` (0 YES bids, 1 NO bids), ``px`` ticks, ``qty`` units
    3 DELTA       level change: ``side``, ``px``, signed ``qty`` units
    4 TRADE       public trade: ``side`` = taker direction (+1 bought YES, -1 sold YES),
                  ``px`` = YES price ticks, ``qty`` units
    5 LIFECYCLE   ``side`` = 0 info, 1 determined, 2 settled, 3 deactivated;
                  ``aux`` = close_ts_ms when announced (else -1); ``px`` = result (1 yes, 0 no, -1 none)

Prices are 1e-4 dollar ticks (100 ticks = 1 cent); sizes are 1e-2 contract units.
"""

from __future__ import annotations

import argparse
import compression.zstd as zstd
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from reconstruct import TICKS_PER_DOLLAR, price_str_to_ticks, size_str_to_units

L2_SCHEMA_VERSION = "l2_v1"
EV_RESET, EV_SNAP, EV_LEVEL, EV_DELTA, EV_TRADE, EV_LIFECYCLE = 0, 1, 2, 3, 4, 5
ALL_MARKETS = "*"

SCHEMA = pa.schema(
    [
        ("market", pa.string()),
        ("recv_ns", pa.int64()),
        ("rec", pa.int64()),
        ("ev", pa.int8()),
        ("side", pa.int8()),
        ("px", pa.int32()),
        ("qty", pa.int64()),
        ("aux", pa.int64()),
    ]
)


def series_of(market: str) -> str:
    return market.split("-")[0] if "-" in market else market


def extract_day(raw_path: Path, series: set[str] | None = None) -> pa.Table:
    """Stream one raw day into a receipt-ordered event table (optionally only some series)."""
    cols: dict[str, list] = {k: [] for k in SCHEMA.names}

    def emit(market: str, recv_ns: int, rec: int, ev: int, side: int = 0, px: int = 0, qty: int = 0, aux: int = -1) -> None:
        cols["market"].append(market)
        cols["recv_ns"].append(recv_ns)
        cols["rec"].append(rec)
        cols["ev"].append(ev)
        cols["side"].append(side)
        cols["px"].append(px)
        cols["qty"].append(qty)
        cols["aux"].append(aux)

    def keep(mt: str) -> bool:
        return series is None or series_of(mt) in series

    last_seq: dict[int, int] = {}
    markets_by_sid: dict[int, set[str]] = {}
    seen_trades: set[str] = set()
    last_recv: int | None = None

    with zstd.open(raw_path, "rt", encoding="utf-8") as f:
        for rec, line in enumerate(f):
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("recv_ts") is None:
                raise ValueError(f"Missing recv_ts at record {rec}")
            recv_ns = int(obj["recv_ts"])
            if last_recv is not None and recv_ns < last_recv:
                raise ValueError(f"Receipt clock moved backwards at record {rec}")
            last_recv = recv_ns
            kind = obj.get("kind")
            if kind == "session":
                if obj.get("event") in ("start", "connected", "refresh", "disconnected", "stop"):
                    emit(ALL_MARKETS, recv_ns, rec, EV_RESET, aux=1)
                    last_seq.clear()
                    markets_by_sid.clear()
                continue
            if kind != "msg":
                continue
            outer = obj.get("msg")
            if not isinstance(outer, dict):
                continue
            inner = outer.get("msg")
            if not isinstance(inner, dict):
                continue
            mtype = outer.get("type")
            sid = outer.get("sid")
            seq = outer.get("seq")
            mt = inner.get("market_ticker")

            if mtype in ("orderbook_snapshot", "orderbook_delta") and sid is not None and mt and keep(mt):
                markets_by_sid.setdefault(sid, set()).add(mt)
            if sid is not None and seq is not None:
                prev = last_seq.get(sid)
                if prev is not None and seq != prev + 1:
                    for m in sorted(markets_by_sid.get(sid, ())):
                        emit(m, recv_ns, rec, EV_RESET, aux=2)
                last_seq[sid] = seq
            if not mt or not keep(mt):
                continue

            if mtype == "orderbook_snapshot":
                emit(mt, recv_ns, rec, EV_SNAP)
                for side_i, key in ((0, "yes_dollars_fp"), (1, "no_dollars_fp")):
                    for px_s, sz_s in inner.get(key, ()) or ():
                        units = size_str_to_units(sz_s)
                        px = price_str_to_ticks(px_s)
                        if units > 0 and 0 < px < TICKS_PER_DOLLAR:
                            emit(mt, recv_ns, rec, EV_LEVEL, side_i, px, units)
            elif mtype == "orderbook_delta":
                side_i = 0 if inner["side"] == "yes" else 1
                emit(mt, recv_ns, rec, EV_DELTA, side_i, price_str_to_ticks(inner["price_dollars"]),
                     size_str_to_units(inner["delta_fp"]))
            elif mtype == "trade":
                tid = str(inner.get("trade_id", ""))
                if tid:
                    if tid in seen_trades:
                        continue
                    seen_trades.add(tid)
                ts = inner.get("taker_side")
                if ts not in ("yes", "no"):
                    continue
                emit(mt, recv_ns, rec, EV_TRADE, 1 if ts == "yes" else -1,
                     price_str_to_ticks(inner["yes_price_dollars"]), size_str_to_units(inner["count_fp"]))
            elif mtype == "market_lifecycle_v2":
                et = inner.get("event_type")
                sub = {"determined": 1, "settled": 2, "deactivated": 3}.get(et, 0)
                close_ms = int(inner["close_ts"]) * 1000 if inner.get("close_ts") is not None else -1
                res = inner.get("result")
                res_i = 1 if res == "yes" else 0 if res == "no" else -1
                emit(mt, recv_ns, rec, EV_LIFECYCLE, sub, res_i, 0, close_ms)
    tbl = pa.table(cols, schema=SCHEMA)
    # The lifecycle channel broadcasts ~50k exchange-wide markets; keep only markets with a book or
    # trades in this file (plus global resets). Pure storage filter: dropped rows are never used.
    import pyarrow.compute as pc

    traded = pc.unique(pc.filter(tbl["market"], pc.not_equal(tbl["ev"], EV_LIFECYCLE)))
    return tbl.filter(pc.is_in(tbl["market"], value_set=traded))


def l2_path(processed_dir: Path, d: str) -> Path:
    return processed_dir / "l2" / f"date={d}" / f"{L2_SCHEMA_VERSION}.parquet"


def build_day(d: str, raw_dir: Path, processed_dir: Path, overwrite: bool = False) -> str:
    out = l2_path(processed_dir, d)
    if out.exists() and not overwrite:
        return f"{d}: cached"
    tbl = extract_day(raw_dir / f"{d}.jsonl.zst")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    pq.write_table(tbl, tmp, compression="zstd")
    tmp.rename(out)
    return f"{d}: {tbl.num_rows:,} events"


def main() -> None:
    from download import iter_dates

    ap = argparse.ArgumentParser(description="Extract level-2 event logs for the simulator.")
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    ap.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    dates = iter_dates(a.start, a.end)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(build_day, d, a.raw_dir, a.processed_dir, a.overwrite) for d in dates]
        for fu in as_completed(futs):
            print(fu.result(), flush=True)


if __name__ == "__main__":
    main()
