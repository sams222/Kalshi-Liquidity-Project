"""Streaming Kalshi JSONL.zst parser and receipt-order book reconstructor."""

from __future__ import annotations

import compression.zstd as zstd
import json
from collections import defaultdict
from dataclasses import dataclass, field, replace
from decimal import Decimal
from pathlib import Path
from typing import Iterable

TICKS_PER_DOLLAR = 10_000  # 1 tick = $0.0001 = 0.01 cents
TICKS_PER_CENT = 100
SIZE_SCALE = 100  # 1 unit = 0.01 contracts


def _parse_fixed_int(value: str, decimals: int) -> int | None:
    """Fast exact parser for standard fixed-point strings like '0.9710' or '-3496.00'."""
    s = value.strip()
    if not s or "e" in s or "E" in s:
        return None
    neg = False
    if s[0] == "-":
        neg = True
        s = s[1:]
    elif s[0] == "+":
        s = s[1:]
    if "." in s:
        whole, frac = s.split(".", 1)
        if not (whole.isdigit() or whole == "") or not (frac.isdigit() or frac == ""):
            return None
        if len(frac) > decimals:
            return None
        w_int = int(whole) if whole else 0
        f_int = int(frac.ljust(decimals, "0"))
        res = w_int * (10 ** decimals) + f_int
    else:
        if not s.isdigit():
            return None
        res = int(s) * (10 ** decimals)
    return -res if neg else res


def price_str_to_ticks(value: str) -> int:
    """Convert a dollar string (e.g. '0.5200') to integer 1e-4 dollar ticks."""
    fast = _parse_fixed_int(value, 4)
    if fast is not None:
        return fast
    return int((Decimal(value) * TICKS_PER_DOLLAR).to_integral_exact())


def size_str_to_units(value: str) -> int:
    """Convert a fractional-contract string (e.g. '56.81') to integer 1e-2 units."""
    fast = _parse_fixed_int(value, 2)
    if fast is not None:
        return fast
    return int((Decimal(value) * SIZE_SCALE).to_integral_exact())


def ticks_to_cents(ticks: int | float) -> float:
    """Convert 1e-4 dollar ticks to cents."""
    return float(ticks) / TICKS_PER_CENT


@dataclass(frozen=True, slots=True)
class BBOState:
    """Point-in-time BBO snapshot in YES-normalized integer ticks."""

    market_ticker: str
    session_id: int
    segment_id: int
    ts_ms: int
    seq: int
    best_yes_bid: int | None
    best_yes_ask: int | None
    yes_bid_depth_units: int
    yes_ask_depth_units: int
    midpoint_ticks: float | None
    valid_book: bool
    validity_reason: str
    recv_ts_ns: int | None = None
    event_ts_ms: int | None = None
    record_index: int | None = None


@dataclass(frozen=True, slots=True)
class TradeRecord:
    """Normalized public execution record."""

    trade_id: str
    market_ticker: str
    series_ticker: str
    session_id: int
    ts_ms: int
    recv_ts_ns: int
    seq: int
    yes_price_ticks: int
    size_units: int
    taker_direction: int  # +1 = taker bought YES (hit YES ask), -1 = taker sold YES (hit YES bid)
    is_block_trade: bool
    event_ts_ms: int | None = None
    record_index: int | None = None


@dataclass(frozen=True, slots=True)
class TickerQuote:
    """Kalshi ticker feed quote used for independent reconstruction validation."""

    market_ticker: str
    session_id: int
    ts_ms: int
    yes_bid_ticks: int
    yes_ask_ticks: int


@dataclass(slots=True)
class MarketMetadata:
    """Lifecycle metadata observed for a market (close kept distinct from settlement)."""

    market_ticker: str
    series_ticker: str
    event_ticker: str | None = None
    open_ts_ms: int | None = None
    close_ts_ms: int | None = None
    determined_ts_ms: int | None = None
    settled_ts_ms: int | None = None
    deactivated_ts_ms: int | None = None
    result: str | None = None
    metadata_observed_at_ms: int | None = None

    def effective_end_ms(self) -> int | None:
        candidates = [
            x for x in (self.close_ts_ms, self.determined_ts_ms, self.settled_ts_ms, self.deactivated_ts_ms)
            if x is not None
        ]
        return min(candidates) if candidates else None


@dataclass(slots=True)
class MarketBook:
    """Mutable YES/NO resting book state for one market within a valid segment."""

    yes_bids: dict[int, int] = field(default_factory=dict)
    no_bids: dict[int, int] = field(default_factory=dict)
    valid: bool = False
    segment_id: int = 0

    def reset_snapshot(
        self,
        yes_levels: Iterable[tuple[str, str]],
        no_levels: Iterable[tuple[str, str]],
        segment_id: int,
    ) -> None:
        self.yes_bids.clear()
        self.no_bids.clear()
        for px_s, sz_s in yes_levels:
            units = size_str_to_units(sz_s)
            if units > 0:
                px = price_str_to_ticks(px_s)
                if 0 < px < TICKS_PER_DOLLAR:
                    self.yes_bids[px] = units
        for px_s, sz_s in no_levels:
            units = size_str_to_units(sz_s)
            if units > 0:
                px = price_str_to_ticks(px_s)
                if 0 < px < TICKS_PER_DOLLAR:
                    self.no_bids[px] = units
        self.valid = True
        self.segment_id = segment_id

    def apply_delta(self, side: str, price_str: str, delta_str: str) -> None:
        px = price_str_to_ticks(price_str)
        delta_units = size_str_to_units(delta_str)
        levels = self.yes_bids if side == "yes" else self.no_bids
        new_units = levels.get(px, 0) + delta_units
        if new_units <= 0:
            levels.pop(px, None)
        else:
            levels[px] = new_units

    def to_bbo(self, market_ticker: str, session_id: int, ts_ms: int, seq: int) -> BBOState:
        if not self.valid:
            return BBOState(
                market_ticker=market_ticker,
                session_id=session_id,
                segment_id=self.segment_id,
                ts_ms=ts_ms,
                seq=seq,
                best_yes_bid=None,
                best_yes_ask=None,
                yes_bid_depth_units=0,
                yes_ask_depth_units=0,
                midpoint_ticks=None,
                valid_book=False,
                validity_reason="invalidated",
            )

        best_yb = max(self.yes_bids) if self.yes_bids else None
        best_nb = max(self.no_bids) if self.no_bids else None
        best_ya = (TICKS_PER_DOLLAR - best_nb) if best_nb is not None else None
        yb_depth = self.yes_bids[best_yb] if best_yb is not None else 0
        ya_depth = self.no_bids[best_nb] if best_nb is not None else 0

        if best_yb is None and best_ya is None:
            return BBOState(
                market_ticker, session_id, self.segment_id, ts_ms, seq,
                None, None, 0, 0, None, False, "empty_book",
            )
        if best_yb is None or best_ya is None:
            return BBOState(
                market_ticker, session_id, self.segment_id, ts_ms, seq,
                best_yb, best_ya, yb_depth, ya_depth, None, False, "one_sided",
            )
        if best_yb >= best_ya:
            return BBOState(
                market_ticker, session_id, self.segment_id, ts_ms, seq,
                best_yb, best_ya, yb_depth, ya_depth, None, False, "crossed_or_locked",
            )
        if best_yb <= 0 or best_ya >= TICKS_PER_DOLLAR:
            return BBOState(
                market_ticker, session_id, self.segment_id, ts_ms, seq,
                best_yb, best_ya, yb_depth, ya_depth, None, False, "out_of_bounds",
            )

        mid = 0.5 * (best_yb + best_ya)
        return BBOState(
            market_ticker=market_ticker,
            session_id=session_id,
            segment_id=self.segment_id,
            ts_ms=ts_ms,
            seq=seq,
            best_yes_bid=best_yb,
            best_yes_ask=best_ya,
            yes_bid_depth_units=yb_depth,
            yes_ask_depth_units=ya_depth,
            midpoint_ticks=mid,
            valid_book=True,
            validity_reason="ok",
        )


@dataclass(slots=True)
class ReconstructionStats:
    """Counters summarizing parsing, sequence checks, and data anomalies."""

    total_lines: int = 0
    sessions_seen: int = 0
    snapshots_applied: int = 0
    deltas_applied: int = 0
    deltas_without_snapshot: int = 0
    seq_gaps: int = 0
    trades_parsed: int = 0
    duplicate_trade_ids: int = 0
    ticker_quotes_parsed: int = 0
    markets_closed_or_settled: int = 0


@dataclass(slots=True)
class ReconstructedDay:
    """Output of reconstructing one or more markets from a compressed JSONL stream."""

    bbo_by_market: dict[str, list[BBOState]]
    segment_end_ms: dict[tuple[str, int], int]
    trades: list[TradeRecord]
    ticker_quotes_by_market: dict[str, list[TickerQuote]]
    metadata_by_market: dict[str, MarketMetadata]
    stats: ReconstructionStats


def _bbo_signature(st: BBOState) -> tuple:
    return (
        st.segment_id,
        st.valid_book,
        st.validity_reason,
        st.best_yes_bid,
        st.best_yes_ask,
        st.yes_bid_depth_units,
        st.yes_ask_depth_units,
    )


def _flush_session(
    session_id: int,
    session_end_ms: int,
    book_events: dict[str, list[tuple[int, int, str, dict, int, int]]],
    segment_counter: list[int],
    bbo_by_market: dict[str, list[BBOState]],
    segment_end_ms: dict[tuple[str, int], int],
    metadata_by_market: dict[str, MarketMetadata],
    stats: ReconstructionStats,
) -> None:
    """Replay each market in original collector record order, never event time."""
    for mt, evs in book_events.items():
        book = MarketBook()
        active_seg: int | None = None
        last_ts_in_seg: int | None = None

        def close_active_segment(end_ts: int) -> None:
            nonlocal active_seg
            if active_seg is not None:
                prev = segment_end_ms.get((mt, active_seg))
                segment_end_ms[(mt, active_seg)] = end_ts if prev is None else min(prev, end_ts)
                active_seg = None

        meta = metadata_by_market.get(mt)
        mkt_end = meta.effective_end_ms() if meta is not None else None
        raw_states: list[BBOState] = []

        def state(ts_ms: int, seq: int, inner: dict, line_idx: int, recv_ns: int) -> BBOState:
            return replace(
                book.to_bbo(mt, session_id, ts_ms, seq),
                recv_ts_ns=recv_ns,
                event_ts_ms=int(inner["ts_ms"]) if inner.get("ts_ms") is not None else None,
                record_index=line_idx,
            )

        for ts_ms, seq, kind, inner, line_idx, recv_ns in evs:
            if kind == "orderbook_snapshot":
                close_active_segment(ts_ms)
                segment_counter[0] += 1
                active_seg = segment_counter[0]
                book.reset_snapshot(
                    inner.get("yes_dollars_fp", ()),
                    inner.get("no_dollars_fp", ()),
                    segment_id=active_seg,
                )
                stats.snapshots_applied += 1
                last_ts_in_seg = ts_ms
                raw_states.append(state(ts_ms, seq, inner, line_idx, recv_ns))
            elif kind == "orderbook_delta":
                if not book.valid:
                    stats.deltas_without_snapshot += 1
                    continue
                book.apply_delta(inner["side"], inner["price_dollars"], inner["delta_fp"])
                stats.deltas_applied += 1
                last_ts_in_seg = ts_ms
                raw_states.append(state(ts_ms, seq, inner, line_idx, recv_ns))
            elif kind == "seq_gap":
                if book.valid:
                    close_active_segment(ts_ms)
                    book.valid = False
                    raw_states.append(state(ts_ms, seq, inner, line_idx, recv_ns))

        if active_seg is not None:
            seg_end = session_end_ms if session_end_ms > 0 else (last_ts_in_seg or 0)
            if mkt_end is not None and (last_ts_in_seg is None or mkt_end >= last_ts_in_seg) and seg_end > mkt_end:
                seg_end = mkt_end
            close_active_segment(seg_end)

        # Collapse deltas at identical (segment_id, ts_ms), and also drop deep-level
        # updates that leave top-of-book (price, depth, validity) unchanged.
        collapsed: list[BBOState] = []
        for st in raw_states:
            if (
                collapsed
                and collapsed[-1].segment_id == st.segment_id
                and collapsed[-1].ts_ms == st.ts_ms
                and collapsed[-1].valid_book == st.valid_book
            ):
                collapsed[-1] = st
            elif collapsed and _bbo_signature(collapsed[-1]) == _bbo_signature(st):
                continue
            else:
                collapsed.append(st)
        bbo_by_market[mt].extend(collapsed)


def _derive_series_ticker(market_ticker: str) -> str:
    return market_ticker.split("-")[0] if "-" in market_ticker else market_ticker


def reconstruct_stream(
    lines: Iterable[str],
    target_markets: set[str] | None = None,
) -> ReconstructedDay:
    """Reconstruct BBO timelines, trades, and metadata from a Kalshi JSONL stream."""
    stats = ReconstructionStats()
    bbo_by_market: dict[str, list[BBOState]] = defaultdict(list)
    segment_end_ms: dict[tuple[str, int], int] = {}
    trades: list[TradeRecord] = []
    seen_trade_ids: set[str] = set()
    ticker_quotes_by_market: dict[str, list[TickerQuote]] = defaultdict(list)
    metadata_by_market: dict[str, MarketMetadata] = {}

    session_id = 0
    segment_counter = [0]
    last_seq_by_sid: dict[int, int] = {}
    book_events: dict[str, list[tuple[int, int, str, dict, int, int]]] = defaultdict(list)
    book_markets_by_sid: dict[int, set[str]] = defaultdict(set)
    session_max_ts_ms = 0
    last_recv_ts_ns: int | None = None

    def end_current_session(end_ts_ms: int) -> None:
        nonlocal session_max_ts_ms
        if book_events:
            _flush_session(
                session_id=session_id,
                session_end_ms=end_ts_ms,
                book_events=book_events,
                segment_counter=segment_counter,
                bbo_by_market=bbo_by_market,
                segment_end_ms=segment_end_ms,
                metadata_by_market=metadata_by_market,
                stats=stats,
            )
            book_events.clear()
        book_markets_by_sid.clear()
        last_seq_by_sid.clear()
        session_max_ts_ms = 0

    for line_idx, line in enumerate(lines):
        if not line.strip():
            continue
        stats.total_lines += 1
        obj = json.loads(line)
        if obj.get("recv_ts") is None:
            raise ValueError(f"Missing recv_ts at record {line_idx}")
        recv_ts_ns = int(obj["recv_ts"])
        if last_recv_ts_ns is not None and recv_ts_ns < last_recv_ts_ns:
            raise ValueError(f"Receipt clock moved backwards at record {line_idx}")
        last_recv_ts_ns = recv_ts_ns
        recv_ms = recv_ts_ns // 1_000_000
        if recv_ms > session_max_ts_ms:
            session_max_ts_ms = recv_ms

        kind = obj.get("kind")
        if kind == "session":
            ev = obj.get("event")
            if ev in ("start", "connected", "refresh", "disconnected", "stop"):
                end_current_session(recv_ms)
                if ev in ("start", "connected"):
                    session_id += 1
                    stats.sessions_seen += 1
            continue

        if kind != "msg":
            continue

        outer = obj.get("msg")
        if not isinstance(outer, dict):
            continue
        mtype = outer.get("type")
        sid = outer.get("sid")
        seq = outer.get("seq")
        inner = outer.get("msg")
        if not isinstance(inner, dict):
            continue

        mt = inner.get("market_ticker")
        if mtype in ("orderbook_snapshot", "orderbook_delta") and sid is not None and mt:
            if target_markets is None or mt in target_markets:
                book_markets_by_sid[sid].add(mt)

        if sid is not None and seq is not None:
            prev_seq = last_seq_by_sid.get(sid)
            if prev_seq is not None and seq != prev_seq + 1:
                stats.seq_gaps += 1
                # Every gap invalidates all tracked books on this subscription,
                # including gaps after a successful resnapshot and filtered markets.
                for mt_key in book_markets_by_sid.get(sid, ()):
                    book_events[mt_key].append((recv_ms, seq, "seq_gap", {}, line_idx, recv_ts_ns))
            last_seq_by_sid[sid] = seq

        mt = inner.get("market_ticker")
        if not mt:
            continue
        if target_markets is not None and mt not in target_markets:
            continue

        if mtype == "orderbook_snapshot":
            book_events[mt].append((recv_ms, int(seq or 0), mtype, inner, line_idx, recv_ts_ns))
        elif mtype == "orderbook_delta":
            book_events[mt].append((recv_ms, int(seq or 0), mtype, inner, line_idx, recv_ts_ns))
        elif mtype == "trade":
            tid = str(inner.get("trade_id", ""))
            if tid and tid in seen_trade_ids:
                stats.duplicate_trade_ids += 1
                continue
            if tid:
                seen_trade_ids.add(tid)

            tside = inner.get("taker_side")
            if tside == "yes":
                direction = 1
            elif tside == "no":
                direction = -1
            else:
                continue

            trades.append(
                TradeRecord(
                    trade_id=tid,
                    market_ticker=mt,
                    series_ticker=_derive_series_ticker(mt),
                    session_id=session_id,
                    ts_ms=recv_ms,
                    recv_ts_ns=recv_ts_ns,
                    event_ts_ms=int(inner["ts_ms"]) if inner.get("ts_ms") is not None else None,
                    record_index=line_idx,
                    seq=int(seq or 0),
                    yes_price_ticks=price_str_to_ticks(inner["yes_price_dollars"]),
                    size_units=size_str_to_units(inner["count_fp"]),
                    taker_direction=direction,
                    is_block_trade=bool(inner.get("is_block_trade", False)),
                )
            )
            stats.trades_parsed += 1
        elif mtype == "ticker":
            ts_ms = recv_ms
            yb = inner.get("yes_bid_dollars")
            ya = inner.get("yes_ask_dollars")
            if yb is not None and ya is not None:
                ticker_quotes_by_market[mt].append(
                    TickerQuote(
                        market_ticker=mt,
                        session_id=session_id,
                        ts_ms=ts_ms,
                        yes_bid_ticks=price_str_to_ticks(yb),
                        yes_ask_ticks=price_str_to_ticks(ya),
                    )
                )
                stats.ticker_quotes_parsed += 1
        elif mtype == "market_lifecycle_v2":
            meta = metadata_by_market.get(mt)
            if meta is None:
                meta = MarketMetadata(
                    market_ticker=mt,
                    series_ticker=_derive_series_ticker(mt),
                    metadata_observed_at_ms=recv_ms,
                )
                metadata_by_market[mt] = meta
            if inner.get("open_ts") is not None and meta.open_ts_ms is None:
                meta.open_ts_ms = int(inner["open_ts"]) * 1000
            if inner.get("close_ts") is not None:
                meta.close_ts_ms = int(inner["close_ts"]) * 1000
            ev_type = inner.get("event_type")
            if ev_type == "determined":
                stats.markets_closed_or_settled += 1
                if inner.get("determination_ts") is not None:
                    meta.determined_ts_ms = int(inner["determination_ts"]) * 1000
                if inner.get("result") is not None:
                    meta.result = str(inner["result"])
            elif ev_type == "settled":
                stats.markets_closed_or_settled += 1
                if inner.get("settled_ts") is not None:
                    meta.settled_ts_ms = int(inner["settled_ts"]) * 1000
            elif ev_type == "deactivated":
                meta.deactivated_ts_ms = recv_ms

    end_current_session(session_max_ts_ms)
    return ReconstructedDay(
        bbo_by_market=dict(bbo_by_market),
        segment_end_ms=segment_end_ms,
        trades=trades,
        ticker_quotes_by_market=dict(ticker_quotes_by_market),
        metadata_by_market=metadata_by_market,
        stats=stats,
    )


def reconstruct_zst_file(
    path: str | Path,
    target_markets: set[str] | None = None,
) -> ReconstructedDay:
    """Stream and reconstruct a `.jsonl.zst` file without materializing raw JSONL."""
    with zstd.open(Path(path), "rt", encoding="utf-8") as f:
        return reconstruct_stream(f, target_markets=target_markets)
