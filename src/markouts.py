"""Markout accounting, point-in-time BBO joins, and ticker cross-validation."""

from __future__ import annotations

import bisect
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

from reconstruct import (
    BBOState,
    ReconstructedDay,
    SIZE_SCALE,
    TICKS_PER_DOLLAR,
    TradeRecord,
    ticks_to_cents,
)

DEFAULT_HORIZONS_SEC: tuple[int, ...] = (5, 30, 300)


@dataclass(frozen=True, slots=True)
class MarkoutRow:
    """Trade enriched with pretrade BBO, sensitivity cutoffs, and multi-horizon markouts."""

    trade_id: str
    market_ticker: str
    series_ticker: str
    session_id: int
    ts_ms: int
    yes_price_cents: float
    size_contracts: float
    taker_direction: int
    is_block_trade: bool
    pretrade_valid: bool
    exclusion_reason: str
    pretrade_age_ms: int | None
    pretrade_bid_cents: float | None
    pretrade_ask_cents: float | None
    pretrade_spread_cents: float | None
    pretrade_mid_cents: float | None
    pretrade_bid_depth_contracts: float | None
    pretrade_ask_depth_contracts: float | None
    pretrade_imbalance: float | None
    pretrade_microprice_cents: float | None
    pretrade_mid_100ms_cents: float | None
    pretrade_mid_1s_cents: float | None
    es_cents: float | None
    es_100ms_cents: float | None
    es_1s_cents: float | None
    horizon_valid: dict[int, bool]
    horizon_reason: dict[int, str]
    future_mid_cents: dict[int, float | None]
    as_cents: dict[int, float | None]
    rs_cents: dict[int, float | None]


@dataclass(frozen=True, slots=True)
class TickerValidationSummary:
    """Receipt-time agreement between reconstructed BBO and Kalshi's ticker feed."""

    checked: int
    matched: int
    mismatched: int
    skipped_no_book: int
    skipped_empty_ticker: int


def compute_markout_metrics(
    taker_direction: int,
    exec_price: float,
    pretrade_mid: float,
    future_mid: float,
) -> tuple[float, float, float]:
    """Return one-way (ES, AS, RS) in consistent price units (e.g. cents).

    ES = d * (p - m_t)
    AS = d * (m_{t+h} - m_t)
    RS = d * (p - m_{t+h}) = ES - AS
    """
    es = taker_direction * (exec_price - pretrade_mid)
    as_val = taker_direction * (future_mid - pretrade_mid)
    rs = taker_direction * (exec_price - future_mid)
    return es, as_val, rs


def _lookup_asof(
    bbo_list: Sequence[BBOState],
    ts_index: Sequence[int],
    query_ts_ms: int,
    strictly_before: bool,
) -> BBOState | None:
    """Binary search for last BBO state < query_ts_ms (or <= query_ts_ms)."""
    if not bbo_list:
        return None
    pos = bisect.bisect_left(ts_index, query_ts_ms) if strictly_before else bisect.bisect_right(ts_index, query_ts_ms)
    idx = pos - 1
    if idx < 0:
        return None
    return bbo_list[idx]


def build_markouts(
    day: ReconstructedDay,
    horizons_sec: tuple[int, ...] = DEFAULT_HORIZONS_SEC,
) -> tuple[list[MarkoutRow], Counter[str]]:
    """Join trades to pretrade BBO and future midpoints within valid book segments."""
    ts_by_market: dict[str, list[int]] = {}
    invalid_prefix: dict[str, list[int]] = {}
    for mt, states in day.bbo_by_market.items():
        states.sort(key=lambda s: (s.ts_ms, s.segment_id, s.seq))
        ts_by_market[mt] = [s.ts_ms for s in states]
        counts = [0]
        for state in states:
            counts.append(counts[-1] + int(not state.valid_book))
        invalid_prefix[mt] = counts

    rows: list[MarkoutRow] = []
    exclusions: Counter[str] = Counter()

    for tr in sorted(day.trades, key=lambda t: (t.ts_ms, t.seq)):
        states = day.bbo_by_market.get(tr.market_ticker, [])
        ts_idx = ts_by_market.get(tr.market_ticker, [])
        size_contracts = tr.size_units / SIZE_SCALE
        exec_cents = ticks_to_cents(tr.yes_price_ticks)

        if not (0 < tr.yes_price_ticks < TICKS_PER_DOLLAR) or tr.size_units <= 0:
            exclusions["invalid_trade_bounds"] += 1
            rows.append(_invalid_row(tr, exec_cents, size_contracts, "invalid_trade_bounds", horizons_sec))
            continue

        pre = _lookup_asof(states, ts_idx, tr.ts_ms, strictly_before=True)
        if pre is None:
            exclusions["no_prior_book"] += 1
            rows.append(_invalid_row(tr, exec_cents, size_contracts, "no_prior_book", horizons_sec))
            continue

        if pre.session_id != tr.session_id:
            exclusions["cross_session_pretrade"] += 1
            rows.append(_invalid_row(tr, exec_cents, size_contracts, "cross_session_pretrade", horizons_sec))
            continue

        seg_end = day.segment_end_ms.get((tr.market_ticker, pre.segment_id), pre.ts_ms)
        if tr.ts_ms >= seg_end:
            exclusions["after_segment_end"] += 1
            rows.append(_invalid_row(tr, exec_cents, size_contracts, "after_segment_end", horizons_sec))
            continue

        if not pre.valid_book or pre.midpoint_ticks is None or pre.best_yes_bid is None or pre.best_yes_ask is None:
            reason = f"pretrade_{pre.validity_reason}"
            exclusions[reason] += 1
            rows.append(_invalid_row(tr, exec_cents, size_contracts, reason, horizons_sec))
            continue

        exclusions["matched_pretrade"] += 1
        m0 = ticks_to_cents(pre.midpoint_ticks)
        yb_c = ticks_to_cents(pre.best_yes_bid)
        ya_c = ticks_to_cents(pre.best_yes_ask)
        b_depth = pre.yes_bid_depth_units / SIZE_SCALE
        a_depth = pre.yes_ask_depth_units / SIZE_SCALE
        tot_depth = b_depth + a_depth
        imbalance = ((b_depth - a_depth) / tot_depth) if tot_depth > 0 else None
        microprice = ((ya_c * b_depth + yb_c * a_depth) / tot_depth) if tot_depth > 0 else None
        es0 = tr.taker_direction * (exec_cents - m0)

        pre_idx = bisect.bisect_left(ts_idx, tr.ts_ms) - 1
        counts = invalid_prefix[tr.market_ticker]
        m100 = _sensitivity_mid(states, ts_idx, tr.ts_ms - 100, pre.segment_id, counts, pre_idx)
        m1s = _sensitivity_mid(states, ts_idx, tr.ts_ms - 1000, pre.segment_id, counts, pre_idx)
        es100 = tr.taker_direction * (exec_cents - m100) if m100 is not None else None
        es1s = tr.taker_direction * (exec_cents - m1s) if m1s is not None else None

        h_valid: dict[int, bool] = {}
        h_reason: dict[int, str] = {}
        f_mid: dict[int, float | None] = {}
        as_map: dict[int, float | None] = {}
        rs_map: dict[int, float | None] = {}

        for h in horizons_sec:
            target_ts = tr.ts_ms + h * 1000
            if target_ts >= seg_end:
                h_valid[h] = False
                h_reason[h] = "beyond_segment_end"
                f_mid[h] = as_map[h] = rs_map[h] = None
                continue
            fut = _lookup_asof(states, ts_idx, target_ts, strictly_before=False)
            if fut is None or fut.segment_id != pre.segment_id:
                h_valid[h] = False
                h_reason[h] = "segment_changed"
                f_mid[h] = as_map[h] = rs_map[h] = None
                continue
            if not fut.valid_book or fut.midpoint_ticks is None:
                h_valid[h] = False
                h_reason[h] = f"future_{fut.validity_reason}"
                f_mid[h] = as_map[h] = rs_map[h] = None
                continue

            # Both endpoints can be valid while a one-sided/crossed book lies
            # between them. Keep receipt-order transitions, including same-ms
            # interruptions, and require continuous validity over the label.
            fut_idx = bisect.bisect_right(ts_idx, target_ts) - 1
            if counts[fut_idx + 1] != counts[pre_idx + 1]:
                h_valid[h] = False
                h_reason[h] = "invalid_interval"
                f_mid[h] = as_map[h] = rs_map[h] = None
                continue

            mh = ticks_to_cents(fut.midpoint_ticks)
            es_val, as_val, rs_val = compute_markout_metrics(tr.taker_direction, exec_cents, m0, mh)
            h_valid[h] = True
            h_reason[h] = "ok"
            f_mid[h] = mh
            as_map[h] = as_val
            rs_map[h] = rs_val
            assert abs(es_val - es0) < 1e-12

        rows.append(
            MarkoutRow(
                trade_id=tr.trade_id,
                market_ticker=tr.market_ticker,
                series_ticker=tr.series_ticker,
                session_id=tr.session_id,
                ts_ms=tr.ts_ms,
                yes_price_cents=exec_cents,
                size_contracts=size_contracts,
                taker_direction=tr.taker_direction,
                is_block_trade=tr.is_block_trade,
                pretrade_valid=True,
                exclusion_reason="ok",
                pretrade_age_ms=tr.ts_ms - pre.ts_ms,
                pretrade_bid_cents=yb_c,
                pretrade_ask_cents=ya_c,
                pretrade_spread_cents=ya_c - yb_c,
                pretrade_mid_cents=m0,
                pretrade_bid_depth_contracts=b_depth,
                pretrade_ask_depth_contracts=a_depth,
                pretrade_imbalance=imbalance,
                pretrade_microprice_cents=microprice,
                pretrade_mid_100ms_cents=m100,
                pretrade_mid_1s_cents=m1s,
                es_cents=es0,
                es_100ms_cents=es100,
                es_1s_cents=es1s,
                horizon_valid=h_valid,
                horizon_reason=h_reason,
                future_mid_cents=f_mid,
                as_cents=as_map,
                rs_cents=rs_map,
            )
        )

    return rows, exclusions


def _sensitivity_mid(
    states: Sequence[BBOState],
    ts_idx: Sequence[int],
    cutoff_ms: int,
    segment_id: int,
    invalid_counts: Sequence[int],
    end_index: int,
) -> float | None:
    st = _lookup_asof(states, ts_idx, cutoff_ms, strictly_before=False)
    if st is None or st.segment_id != segment_id or not st.valid_book or st.midpoint_ticks is None:
        return None
    idx = bisect.bisect_right(ts_idx, cutoff_ms) - 1
    if invalid_counts[end_index + 1] != invalid_counts[idx + 1]:
        return None
    return ticks_to_cents(st.midpoint_ticks)


def _invalid_row(
    tr: TradeRecord,
    exec_cents: float,
    size_contracts: float,
    reason: str,
    horizons_sec: tuple[int, ...],
) -> MarkoutRow:
    return MarkoutRow(
        trade_id=tr.trade_id,
        market_ticker=tr.market_ticker,
        series_ticker=tr.series_ticker,
        session_id=tr.session_id,
        ts_ms=tr.ts_ms,
        yes_price_cents=exec_cents,
        size_contracts=size_contracts,
        taker_direction=tr.taker_direction,
        is_block_trade=tr.is_block_trade,
        pretrade_valid=False,
        exclusion_reason=reason,
        pretrade_age_ms=None,
        pretrade_bid_cents=None,
        pretrade_ask_cents=None,
        pretrade_spread_cents=None,
        pretrade_mid_cents=None,
        pretrade_bid_depth_contracts=None,
        pretrade_ask_depth_contracts=None,
        pretrade_imbalance=None,
        pretrade_microprice_cents=None,
        pretrade_mid_100ms_cents=None,
        pretrade_mid_1s_cents=None,
        es_cents=None,
        es_100ms_cents=None,
        es_1s_cents=None,
        horizon_valid={h: False for h in horizons_sec},
        horizon_reason={h: reason for h in horizons_sec},
        future_mid_cents={h: None for h in horizons_sec},
        as_cents={h: None for h in horizons_sec},
        rs_cents={h: None for h in horizons_sec},
    )


def validate_against_ticker(day: ReconstructedDay) -> TickerValidationSummary:
    """Compare reconstructed BBO against Kalshi ticker quotes at receipt time."""
    checked = matched = mismatched = skipped_no_book = skipped_empty_ticker = 0
    for mt, quotes in day.ticker_quotes_by_market.items():
        states = day.bbo_by_market.get(mt, [])
        if not states:
            skipped_no_book += len(quotes)
            continue
        states.sort(key=lambda s: (s.ts_ms, s.segment_id, s.seq))
        ts_idx = [s.ts_ms for s in states]
        for q in quotes:
            if q.yes_bid_ticks == 0 and q.yes_ask_ticks == TICKS_PER_DOLLAR:
                skipped_empty_ticker += 1
                continue
            st = _lookup_asof(states, ts_idx, q.ts_ms, strictly_before=False)
            if st is None or st.session_id != q.session_id or not st.valid_book:
                skipped_no_book += 1
                continue
            checked += 1
            if st.best_yes_bid == q.yes_bid_ticks and st.best_yes_ask == q.yes_ask_ticks:
                matched += 1
            else:
                mismatched += 1
    return TickerValidationSummary(
        checked=checked,
        matched=matched,
        mismatched=mismatched,
        skipped_no_book=skipped_no_book,
        skipped_empty_ticker=skipped_empty_ticker,
    )
