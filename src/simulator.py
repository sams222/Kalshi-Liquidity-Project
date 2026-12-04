"""Event-driven fill simulator for hypothetical resting quotes on Kalshi.

The simulator replays the level-2 event log (``l2_events.py``) in raw receipt order and lets
one or more strategies rest limit orders against the historical book. It answers: if our
order had been resting at price x with ``ahead`` contracts in front of it, which historical
trades would have filled it, and when?

Point-in-time guarantees (see ``tests/test_simulator.py``):
- A strategy sees the book, trades and features only after the simulator has applied every
  event up to and including the current record; it never sees a later record.
- An order (or cancel) decided at receipt time t is live only from ``t + latency_ms``. Events
  received before that instant are applied to the old order state.
- Fill evaluation uses future data (later trades), as any simulator must, but nothing derived
  from it is passed back into decisions except through the strategy's own position, which a
  real trader would also know.

Mechanics (all assumptions are explicit in :class:`SimConfig`):
- Prices are YES ticks (1e-4 dollars). A YES bid at b rests in the YES-bid book at b; a YES ask
  at a rests in the NO-bid book at 10000 - a.
- Post-only: an order that would cross the opposite best when it goes live is rejected.
- Queue: we join behind the displayed size at our price. ``queue_model``:
    ``prorata``      trades at our price consume the queue ahead first; cancels shrink the queue
                     ahead in proportion to its share of the level (default).
    ``pessimistic``  only trades move us forward; cancels are assumed to sit behind us (the
                     queue ahead is still capped at the displayed level size).
    ``optimistic``   any trade at our price fills us immediately (queue ignored).
  Level decreases arrive just before the trade print that caused them. A decrease is held for
  ``cancel_window_ms``; trade volume at that level absorbs it first, and only the unexplained
  remainder counts as a cancel.
- A trade strictly through our price (taker paid more than our ask / sold below our bid) fills
  us first, up to the printed size.
- No market impact: our fills do not remove historical liquidity or change later prints.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Callable, Iterable, Protocol, Sequence

import numpy as np
import pyarrow.parquet as pq

from accounting import OFFICIAL_SCHEDULE, FeeSchedule, trade_fee_cents
from l2_events import (
    ALL_MARKETS,
    EV_DELTA,
    EV_LEVEL,
    EV_LIFECYCLE,
    EV_RESET,
    EV_SNAP,
    EV_TRADE,
    l2_path,
    series_of,
)

TICKS_PER_DOLLAR = 10_000
TICKS_PER_CENT = 100
UNITS_PER_CONTRACT = 100
NS_PER_MS = 1_000_000

BID, ASK = 1, -1  # our quote side: BID buys YES, ASK sells YES


@dataclass(frozen=True)
class SimConfig:
    queue_model: str = "prorata"
    latency_ms: int = 100
    cancel_window_ms: int = 50
    min_requote_ms: int = 250
    heartbeat_ms: int = 5_000
    stop_before_close_s: float = 60.0
    fee_schedule: FeeSchedule = OFFICIAL_SCHEDULE

    def __post_init__(self) -> None:
        if self.queue_model not in ("prorata", "pessimistic", "optimistic"):
            raise ValueError(f"unknown queue_model {self.queue_model!r}")
        if self.latency_ms < 0 or self.cancel_window_ms < 0:
            raise ValueError("latency and cancel window must be non-negative")


# ---------------------------------------------------------------------------
# Market state and point-in-time features
# ---------------------------------------------------------------------------


class MarketState:
    """Book, validity and trailing statistics for one market, as of the last applied record."""

    __slots__ = (
        "market", "series", "yes", "no", "valid", "close_ms", "determined", "result",
        "bbo_sig", "bbo_hist", "last_bbo_ms", "trades", "last_mid", "mid_before_ms",
        "mid_before_val", "segment", "history_start_ms",
    )

    def __init__(self, market: str) -> None:
        self.market = market
        self.series = series_of(market)
        self.yes: dict[int, int] = {}
        self.no: dict[int, int] = {}
        self.valid = False
        self.close_ms: int | None = None
        self.determined = False
        self.result: int | None = None
        self.bbo_sig: tuple | None = None
        self.bbo_hist: deque = deque()  # (ts_ms, mid_cents, segment)
        self.last_bbo_ms: int | None = None
        self.trades: deque = deque()  # (ts_ms, size_contracts, taker_dir)
        self.last_mid: float | None = None  # last valid mid (cents), kept across invalid spells
        self.mid_before_ms: tuple[int, float | None] = (-1, None)  # (ms, mid valid at end of an earlier ms)
        self.mid_before_val: float | None = None
        self.segment = 0
        self.history_start_ms = -1

    # --- book -----------------------------------------------------------
    def best_bid(self) -> int | None:
        return max(self.yes) if self.yes else None

    def best_ask(self) -> int | None:
        return TICKS_PER_DOLLAR - max(self.no) if self.no else None

    def level_units(self, book_side: int, level_px: int) -> int:
        return (self.yes if book_side == 0 else self.no).get(level_px, 0)

    def bbo(self) -> tuple[int, int, int, int] | None:
        """(bid, ask, bid_units, ask_units) when the book is valid and two-sided, else None."""
        if not self.valid or not self.yes or not self.no:
            return None
        b = max(self.yes)
        nb = max(self.no)
        a = TICKS_PER_DOLLAR - nb
        if b >= a:
            return None
        return b, a, self.yes[b], self.no[nb]

    def mid_cents(self) -> float | None:
        q = self.bbo()
        return None if q is None else (q[0] + q[1]) / 2 / TICKS_PER_CENT

    def pretrade_mid(self, ts_ms: int) -> float | None:
        """Last valid mid observed in a receipt millisecond strictly before ``ts_ms``."""
        if self.last_bbo_ms is None:
            return None
        ms, val = self.mid_before_ms
        if ms < ts_ms:
            return self.last_mid
        return self.mid_before_val

    def reset_history(self) -> None:
        """Drop unavailable feature history while retaining last_mid for final valuation."""
        self.segment += 1
        self.bbo_hist.clear()
        self.trades.clear()
        self.bbo_sig = None
        self.last_bbo_ms = None
        self.mid_before_val = None
        self.mid_before_ms = (-1, None)
        self.history_start_ms = -1

    def note_mid(self, ts_ms: int) -> None:
        """Record the mid after applying a record at ``ts_ms`` (for pre-trade mids and features)."""
        ms, _ = self.mid_before_ms
        if ms != ts_ms:
            # Entering a new millisecond: the value at the end of the previous one becomes the
            # strictly-earlier mid for any trade received in this millisecond.
            self.mid_before_val = self.last_mid if self.last_bbo_ms is not None else None
            self.mid_before_ms = (ts_ms, None)
        q = self.bbo()
        if q is None:
            if self.last_bbo_ms is not None:
                self.reset_history()
            return
        if self.history_start_ms < 0:
            self.history_start_ms = ts_ms
            self.trades.clear()
        sig = q
        mid = (q[0] + q[1]) / 2 / TICKS_PER_CENT
        self.last_mid = mid
        if sig != self.bbo_sig:
            self.bbo_sig = sig
            if self.bbo_hist and self.bbo_hist[-1][0] == ts_ms and self.bbo_hist[-1][2] == self.segment:
                self.bbo_hist[-1] = (ts_ms, mid, self.segment)
            else:
                self.bbo_hist.append((ts_ms, mid, self.segment))
            self.last_bbo_ms = ts_ms
            while self.bbo_hist and self.bbo_hist[0][0] < ts_ms - 65_000:
                self.bbo_hist.popleft()

    def note_trade(self, ts_ms: int, size: float, d: int) -> None:
        self.trades.append((ts_ms, size, d))
        while self.trades and self.trades[0][0] < ts_ms - 31_000:
            self.trades.popleft()

    # --- features (strictly from already-applied records) ---------------
    def features(self, now_ms: int, quote_side: int) -> dict[str, float] | None:
        """Markout-model feature row for a maker quote on ``quote_side`` at ``now_ms``.

        Mirrors ``features.compute_day_features`` but evaluated at a decision time instead of a
        trade time, from records received at or before ``now_ms`` (the decision happens after
        the current record is applied).
        """
        q = self.bbo()
        if q is None:
            return None
        b, a, bu, au = q
        yb, ya = b / TICKS_PER_CENT, a / TICKS_PER_CENT
        bd, ad = bu / UNITS_PER_CONTRACT, au / UNITS_PER_CONTRACT
        m = (yb + ya) / 2
        tot = bd + ad
        imb = (bd - ad) / tot if tot > 0 else 0.0
        micro = (ya * bd + yb * ad) / tot if tot > 0 else m
        maker_d, opp_d = (bd, ad) if quote_side == BID else (ad, bd)
        hist = [h for h in self.bbo_hist if h[2] == self.segment]

        def mid_at(t: int) -> float | None:
            v = None
            for ts, mm, _ in hist:
                if ts <= t:
                    v = mm
                else:
                    break
            return v

        out = {
            "quote_side": float(quote_side),
            "spread_cents": ya - yb,
            "mid_cents": m,
            "mid_dist_from_50": abs(m - 50.0),
            "log_maker_depth": math.log1p(maker_d),
            "log_opp_depth": math.log1p(opp_d),
            "maker_side_imbalance": quote_side * imb,
            "microprice_pressure": (-quote_side) * (micro - m),
            "log_pretrade_age_ms": math.log1p(max(now_ms - (self.last_bbo_ms or now_ms), 0)),
        }
        for lag, nm in ((5_000, "5s"), (30_000, "30s")):
            m0 = mid_at(now_ms - lag)
            if m0 is None:
                out[f"dir_ret_{nm}"] = float("nan")
                out[f"abs_ret_{nm}"] = float("nan")
            else:
                out[f"dir_ret_{nm}"] = (-quote_side) * (m - m0)
                out[f"abs_ret_{nm}"] = abs(m - m0)
        w = [mm for ts, mm, _ in hist if ts >= now_ms - 60_000]
        out["bbo_updates_60s"] = float(len(w))
        if len(w) >= 2:
            diffs = np.diff(np.asarray(w))
            out["vol_60s"] = float(math.sqrt(float(np.sum(diffs * diffs)) / (len(w) - 1)))
        else:
            out["vol_60s"] = 0.0
        tr = [t for t in self.trades if max(now_ms - 30_000, self.history_start_ms + 1) <= t[0] <= now_ms]
        vol = sum(t[1] for t in tr)
        out["log_prior_30s_trades"] = math.log1p(len(tr))
        out["log_prior_30s_volume"] = math.log1p(vol)
        out["prior_30s_aligned_signed_vol"] = (-quote_side) * sum(t[1] * t[2] for t in tr)
        out["prior_30s_aligned_signed_count"] = float((-quote_side) * sum(t[2] for t in tr))
        if self.close_ms is not None and self.close_ms >= now_ms:
            out["time_to_close_s"] = (self.close_ms - now_ms) / 1000.0
            out["has_time_to_close"] = 1.0
        else:
            out["time_to_close_s"] = float("nan")
            out["has_time_to_close"] = 0.0
        out["is_15m_series"] = 1.0 if self.series.endswith("15M") else 0.0
        return out


# ---------------------------------------------------------------------------
# Orders, accounts and strategy interface
# ---------------------------------------------------------------------------


class Order:
    __slots__ = ("account", "side", "px", "size", "rem", "ahead", "live_ns", "placed_ns", "book_side", "level_px",
                 "probe_id", "dead")

    def __init__(self, account: int, side: int, px: int, size: int, live_ns: int, placed_ns: int, probe_id: int = -1):
        self.account = account
        self.side = side
        self.px = px
        self.size = size
        self.rem = size
        self.ahead = 0.0
        self.live_ns = live_ns
        self.placed_ns = placed_ns
        self.book_side = 0 if side == BID else 1
        self.level_px = px if side == BID else TICKS_PER_DOLLAR - px
        self.probe_id = probe_id
        self.dead = False


@dataclass
class Quote:
    px: int  # YES ticks
    size: int  # contract units (1e-2 contracts)


@dataclass
class QuoteContext:
    """What a strategy may look at when deciding. Everything is as of ``now_ns``."""

    market: MarketState
    now_ns: int
    position: float  # contracts, + long YES
    bid: Quote | None  # our currently working (or pending) quotes
    ask: Quote | None
    sim: "Simulator"

    @property
    def now_ms(self) -> int:
        return self.now_ns // NS_PER_MS


class Strategy(Protocol):
    name: str

    def quote(self, ctx: QuoteContext) -> tuple[Quote | None, Quote | None]: ...


@dataclass
class Fill:
    account: str
    market: str
    series: str
    recv_ns: int
    side: int  # BID (we bought YES) or ASK (we sold YES)
    px_cents: float
    contracts: float
    taker_direction: int
    pretrade_mid_cents: float | None
    fee_cents: float
    queue_ahead_at_post: float
    order_age_ms: float
    through: bool


@dataclass
class Account:
    name: str
    strategy: Strategy
    position: dict[str, float] = field(default_factory=dict)  # contracts
    cash: dict[str, float] = field(default_factory=dict)  # cents
    fees: dict[str, float] = field(default_factory=dict)  # cents
    fills: list[Fill] = field(default_factory=list)
    quotes_posted: int = 0
    rejected: int = 0
    quote_seconds: float = 0.0


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------


class Simulator:
    def __init__(
        self,
        strategies: Sequence[Strategy],
        config: SimConfig = SimConfig(),
        markets: Callable[[str], bool] | None = None,
        probe: "ProbeRecorder | None" = None,
        record_decisions: bool = False,
    ) -> None:
        self.cfg = config
        self.decision_log: list[tuple] | None = [] if record_decisions else None
        self.accounts = [Account(s.name, s) for s in strategies]
        self.keep = markets or (lambda m: True)
        self.mkts: dict[str, MarketState] = {}
        self.orders: dict[str, list[Order]] = {}
        # Working order per (account, market, side) and pending replacements (activation_ns, Quote|None)
        self.working: dict[tuple[int, str, int], Order] = {}
        self.pending: dict[tuple[int, str, int], tuple[int, Quote | None]] = {}
        self.pending_heap: dict[str, list[tuple[int, int, int]]] = {}
        self.last_decision_ns: dict[str, int] = {}
        # Unexplained level decreases awaiting attribution: (market, book_side, level_px) -> deque[[ns, units, level_before]]
        self.dec_pending: dict[tuple[str, int, int], deque] = {}
        self.trade_credit: dict[tuple[str, int, int], list] = {}
        self.probe = probe
        self.now_ns = 0
        self.settlements: dict[str, float] = {}  # market -> settlement or final mark (cents)

    # --- helpers ----------------------------------------------------------
    def market(self, m: str) -> MarketState:
        st = self.mkts.get(m)
        if st is None:
            st = self.mkts[m] = MarketState(m)
            self.orders[m] = []
        return st

    def _kill_all(self, m: str) -> None:
        for o in self.orders.get(m, ()):
            o.dead = True
        self.orders[m] = []
        for key in [k for k in self.working if k[1] == m]:
            del self.working[key]
        for key in [k for k in self.pending if k[1] == m]:
            del self.pending[key]
        for cache in (self.dec_pending, self.trade_credit):
            for key in [key for key in cache if key[0] == m]:
                del cache[key]
        if self.probe is not None:
            self.probe.kill_market(m, self.now_ns)

    def can_quote(self, st: MarketState, now_ms: int) -> bool:
        if not st.valid or st.determined or st.bbo() is None:
            return False
        if st.close_ms is not None and now_ms >= st.close_ms - self.cfg.stop_before_close_s * 1000:
            return False
        return True

    # --- order activation --------------------------------------------------
    def _activate(self, m: str, now_ns: int) -> None:
        """Apply pending order changes whose latency has elapsed (before the current record)."""
        due = [k for k, (t, _) in self.pending.items() if k[1] == m and t <= now_ns]
        if not due:
            return
        st = self.mkts[m]
        q = st.bbo()
        for k in due:
            t, qt = self.pending.pop(k)
            acc_i, _, side = k
            old = self.working.pop(k, None)
            if old is not None:
                if qt is not None and old.px == qt.px and old.size == qt.size and not old.dead:
                    self.working[k] = old  # unchanged: keep queue position
                    continue
                old.dead = True
            if qt is None or q is None or not self.can_quote(st, t // NS_PER_MS):
                continue
            b, a, _, _ = q
            if (side == BID and qt.px >= a) or (side == ASK and qt.px <= b) or not (0 < qt.px < TICKS_PER_DOLLAR):
                self.accounts[acc_i].rejected += 1
                continue
            o = Order(acc_i, side, qt.px, qt.size, t, t)
            o.ahead = float(st.level_units(o.book_side, o.level_px))
            self.orders[m].append(o)
            self.working[k] = o
            self.accounts[acc_i].quotes_posted += 1
        self.orders[m] = [o for o in self.orders[m] if not o.dead]

    def submit(self, acc_i: int, m: str, side: int, quote: Quote | None, now_ns: int) -> None:
        key = (acc_i, m, side)
        cur = self.pending.get(key)
        target = cur[1] if cur is not None else (
            Quote(self.working[key].px, self.working[key].size) if key in self.working else None
        )
        if (target is None and quote is None) or (
            target is not None and quote is not None and target.px == quote.px and target.size == quote.size
        ):
            return
        self.pending[key] = (now_ns + self.cfg.latency_ms * NS_PER_MS, quote)

    # --- queue mechanics -------------------------------------------------
    def _finalize_cancels(self, m: str, now_ns: int, force_key: tuple | None = None) -> None:
        win = self.cfg.cancel_window_ms * NS_PER_MS
        for key in [k for k in self.dec_pending if k[0] == m]:
            dq = self.dec_pending[key]
            while dq and (dq[0][0] + win <= now_ns or key == force_key):
                _, units, level_before = dq.popleft()
                if units > 0:
                    self._apply_cancel(m, key[1], key[2], units, level_before)
            if not dq:
                del self.dec_pending[key]

    def _apply_cancel(self, m: str, book_side: int, level_px: int, units: int, level_before: int) -> None:
        st = self.mkts[m]
        now_level = st.level_units(book_side, level_px)
        for o in self._orders_at(m, book_side, level_px):
            if self.cfg.queue_model == "prorata" and level_before > 0:
                o.ahead -= units * (o.ahead / level_before)
            o.ahead = max(0.0, min(o.ahead, float(now_level)))
        if self.probe is not None:
            self.probe.on_cancel(m, book_side, level_px, units, level_before, now_level, self.cfg.queue_model)

    def _orders_at(self, m: str, book_side: int, level_px: int) -> list[Order]:
        return [o for o in self.orders[m] if o.book_side == book_side and o.level_px == level_px and not o.dead]

    def _has_interest(self, m: str, book_side: int, level_px: int) -> bool:
        if any(o.book_side == book_side and o.level_px == level_px for o in self.orders[m]):
            return True
        return self.probe is not None and self.probe.has_interest(m, book_side, level_px)

    def _on_delta(self, st: MarketState, book_side: int, px: int, d_units: int, now_ns: int) -> None:
        book = st.yes if book_side == 0 else st.no
        before = book.get(px, 0)
        after = before + d_units
        if after <= 0:
            book.pop(px, None)
        else:
            book[px] = after
        if d_units >= 0 or self.cfg.queue_model == "optimistic":
            return
        if not self._has_interest(st.market, book_side, px):
            return
        key = (st.market, book_side, px)
        dec = min(-d_units, before)
        credit = self.trade_credit.get(key)
        if credit and credit[1] + self.cfg.cancel_window_ms * NS_PER_MS >= now_ns:
            used = min(credit[0], dec)
            credit[0] -= used
            dec -= used
        if dec > 0:
            self.dec_pending.setdefault(key, deque()).append([now_ns, dec, before])

    def _on_trade(self, st: MarketState, d: int, yes_px: int, units: int, now_ns: int) -> None:
        m = st.market
        ts_ms = now_ns // NS_PER_MS
        pre_mid = st.pretrade_mid(ts_ms)
        # The taker consumed this level of the opposite book.
        book_side = 1 if d == 1 else 0
        level_px = TICKS_PER_DOLLAR - yes_px if d == 1 else yes_px
        key = (m, book_side, level_px)
        # Attribute held decreases at this level to the trade first.
        left = units
        dq = self.dec_pending.get(key)
        while dq and left > 0:
            take = min(dq[0][1], left)
            dq[0][1] -= take
            left -= take
            if dq[0][1] <= 0:
                dq.popleft()
        if left > 0 and self.cfg.queue_model != "optimistic":
            self.trade_credit[key] = [left, now_ns]
        maker_side = ASK if d == 1 else BID
        for o in list(self.orders[m]):
            if o.dead or o.side != maker_side or o.live_ns > now_ns:
                continue
            through = (o.px < yes_px) if maker_side == ASK else (o.px > yes_px)
            at = o.px == yes_px
            if not (through or at):
                continue
            if through or self.cfg.queue_model == "optimistic":
                avail = units
            else:
                avail = units - o.ahead
                o.ahead = max(0.0, o.ahead - units)
            if avail <= 0:
                continue
            q = int(min(o.rem, avail))
            if q <= 0:
                continue
            o.rem -= q
            self._record_fill(o, st, q, d, pre_mid, now_ns, through)
            if o.rem <= 0:
                o.dead = True
                self.working.pop((o.account, m, o.side), None)
        self.orders[m] = [o for o in self.orders[m] if not o.dead]
        if self.probe is not None:
            self.probe.on_trade(st, d, yes_px, units, now_ns, pre_mid)

    def _record_fill(self, o: Order, st: MarketState, q_units: int, d: int, pre_mid: float | None, now_ns: int,
                     through: bool) -> None:
        acc = self.accounts[o.account]
        px_c = o.px / TICKS_PER_CENT
        c = q_units / UNITS_PER_CONTRACT
        fee = trade_fee_cents(px_c, c, "maker", st.series, self.cfg.fee_schedule)
        m = st.market
        acc.position[m] = acc.position.get(m, 0.0) + (c if o.side == BID else -c)
        acc.cash[m] = acc.cash.get(m, 0.0) + (-px_c * c if o.side == BID else px_c * c) - fee
        acc.fees[m] = acc.fees.get(m, 0.0) + fee
        acc.fills.append(
            Fill(acc.name, m, st.series, now_ns, o.side, px_c, c, d, pre_mid, fee, o.ahead,
                 (now_ns - o.placed_ns) / NS_PER_MS, through)
        )

    # --- decisions -------------------------------------------------------
    def _decide(self, st: MarketState, now_ns: int, force: bool) -> None:
        m = st.market
        last = self.last_decision_ns.get(m, -(10**18))
        gap = now_ns - last
        if not force and gap < self.cfg.heartbeat_ms * NS_PER_MS:
            return
        if gap < self.cfg.min_requote_ms * NS_PER_MS:
            return
        self.last_decision_ns[m] = now_ns
        ok = self.can_quote(st, now_ns // NS_PER_MS)
        for i, acc in enumerate(self.accounts):
            if not ok:
                self.submit(i, m, BID, None, now_ns)
                self.submit(i, m, ASK, None, now_ns)
                continue

            def cur(side: int) -> Quote | None:
                k = (i, m, side)
                if k in self.pending:
                    return self.pending[k][1]
                w = self.working.get(k)
                return Quote(w.px, w.size) if w is not None else None

            ctx = QuoteContext(st, now_ns, acc.position.get(m, 0.0), cur(BID), cur(ASK), self)
            bid, ask = acc.strategy.quote(ctx)
            if self.decision_log is not None:
                self.decision_log.append((now_ns, m, i, None if bid is None else (bid.px, bid.size),
                                          None if ask is None else (ask.px, ask.size)))
            self.submit(i, m, BID, bid, now_ns)
            self.submit(i, m, ASK, ask, now_ns)
        if self.probe is not None and ok:
            self.probe.maybe_sample(st, now_ns, self)

    # --- main loop -------------------------------------------------------
    def run_day(self, path: Path, until_ns: int | None = None) -> None:
        tbl = pq.read_table(path)
        if until_ns is not None:
            import pyarrow.compute as pc

            tbl = tbl.filter(pc.less(tbl["recv_ns"], until_ns))
        self.run_table(tbl)

    def run_table(self, tbl) -> None:
        """Replay a level-2 event table (``l2_events.SCHEMA``) in row order."""
        mk = tbl["market"].to_pylist()
        ns = tbl["recv_ns"].to_numpy()
        ev = tbl["ev"].to_numpy()
        side = tbl["side"].to_numpy()
        px = tbl["px"].to_numpy()
        qty = tbl["qty"].to_numpy()
        aux = tbl["aux"].to_numpy()
        keep_cache: dict[str, bool] = {}
        n = len(mk)
        i = 0
        while i < n:
            m = mk[i]
            t = int(ns[i])
            e = int(ev[i])
            self.now_ns = t
            if m == ALL_MARKETS:
                for mm, st in self.mkts.items():
                    if st.valid:
                        st.valid = False
                        st.reset_history()
                        self._kill_all(mm)
                i += 1
                continue
            k = keep_cache.get(m)
            if k is None:
                k = keep_cache[m] = self.keep(m)
            if not k:
                i += 1
                continue
            st = self.market(m)
            ts_ms = t // NS_PER_MS
            self._activate(m, t)
            self._finalize_cancels(m, t)
            if self.probe is not None:
                self.probe.arm_all(st, t)
                self.probe.expire(m, t)
            force = False
            if e == EV_SNAP:
                st.yes.clear()
                st.no.clear()
                j = i + 1
                while j < n and int(ev[j]) == EV_LEVEL and mk[j] == m:
                    (st.yes if side[j] == 0 else st.no)[int(px[j])] = int(qty[j])
                    j += 1
                st.valid = True
                st.reset_history()
                self._kill_all(m)
                st.note_mid(ts_ms)
                i = j
                self._decide(st, t, True)
                continue
            if e == EV_RESET:
                if st.valid:
                    st.valid = False
                    st.reset_history()
                    self._kill_all(m)
            elif e == EV_DELTA:
                if st.valid:
                    self._on_delta(st, int(side[i]), int(px[i]), int(qty[i]), t)
                    sig = st.bbo_sig
                    st.note_mid(ts_ms)
                    force = st.bbo_sig != sig
            elif e == EV_TRADE:
                c = int(qty[i]) / UNITS_PER_CONTRACT
                if st.valid:
                    self._on_trade(st, int(side[i]), int(px[i]), int(qty[i]), t)
                st.note_trade(ts_ms, c, int(side[i]))
                force = True
            elif e == EV_LIFECYCLE:
                sub = int(side[i])
                if int(aux[i]) > 0:
                    st.close_ms = int(aux[i])
                if sub == 1:
                    st.determined = True
                    if int(px[i]) in (0, 1):
                        st.result = int(px[i])
                    self._kill_all(m)
                elif sub in (2, 3):
                    st.determined = True
                    if int(px[i]) in (0, 1) and st.result is None:
                        st.result = int(px[i])
                    self._kill_all(m)
            if st.valid:
                self._decide(st, t, force)
            i += 1

    def final_marks(self) -> dict[str, tuple[float | None, str]]:
        """Settlement value (100/0) when known, else the last valid mid (cents)."""
        out = {}
        for m, st in self.mkts.items():
            if st.result is not None:
                out[m] = (100.0 * st.result, "settled")
            else:
                out[m] = (st.last_mid, "mark_to_mid")
        return out


# ---------------------------------------------------------------------------
# Probe orders: virtual quotes used to label fill probability
# ---------------------------------------------------------------------------


class ProbeRecorder:
    """Samples virtual 1-lot... N-lot orders at several price offsets and records whether they fill.

    Every ``interval_ms`` per market (on a decision), for each side and each offset in ``offsets``
    (in cents relative to our side's best: +1 improves, 0 joins, -1 sits one cent behind), it
    records the point-in-time features and then tracks a virtual order with the simulator's own
    queue rules for ``horizon_ms``. Labels: filled (bool), time to first fill, filled contracts,
    and the fill price/mid for markouts. Probes never touch any account.
    """

    def __init__(self, interval_ms: int = 10_000, horizon_ms: int = 30_000, offsets: Sequence[int] = (1, 0, -1, -2),
                 size_units: int = 100, latency_ms: int = 100) -> None:
        self.interval_ms = interval_ms
        self.horizon_ms = horizon_ms
        self.offsets = tuple(offsets)
        self.size = size_units
        self.latency_ms = latency_ms
        self.last_sample: dict[str, int] = {}
        self.live: dict[str, list] = {}  # market -> list of probe dicts
        self.rows: list[dict] = []

    def has_interest(self, m: str, book_side: int, level_px: int) -> bool:
        return any(p["book_side"] == book_side and p["level_px"] == level_px for p in self.live.get(m, ()))

    def maybe_sample(self, st: MarketState, now_ns: int, sim: Simulator) -> None:
        m = st.market
        now_ms = now_ns // NS_PER_MS
        if now_ms - self.last_sample.get(m, -(10**15)) < self.interval_ms:
            return
        q = st.bbo()
        if q is None:
            return
        self.last_sample[m] = now_ms
        b, a, _, _ = q
        for side in (BID, ASK):
            feats = st.features(now_ms, side)
            if feats is None:
                continue
            for off in self.offsets:
                px = b + off * TICKS_PER_CENT if side == BID else a - off * TICKS_PER_CENT
                if not (0 < px < TICKS_PER_DOLLAR) or (side == BID and px >= a) or (side == ASK and px <= b):
                    continue
                book_side = 0 if side == BID else 1
                level_px = px if side == BID else TICKS_PER_DOLLAR - px
                p = {
                    "market": m, "series": st.series, "t_ns": now_ns, "side": side, "offset_cents": off,
                    "px": px, "book_side": book_side, "level_px": level_px,
                    "live_ns": now_ns + self.latency_ms * NS_PER_MS, "ahead": None, "rem": self.size,
                    "filled_units": 0, "first_fill_ns": None, "through": False, "fill_value": 0.0,
                    "pre_mid": None, **feats,
                }
                p["dist_to_mid_cents"] = (feats["mid_cents"] - px / TICKS_PER_CENT) * side
                p["queue_at_decision"] = st.level_units(book_side, level_px) / UNITS_PER_CONTRACT
                self.live.setdefault(m, []).append(p)

    def _arm(self, st: MarketState, p: dict, now_ns: int) -> bool:
        if p["ahead"] is None:
            if now_ns < p["live_ns"]:
                return False
            q = st.bbo()
            if q is None or (p["side"] == BID and p["px"] >= q[1]) or (p["side"] == ASK and p["px"] <= q[0]):
                p["ahead"] = -1.0  # rejected as crossing at go-live
                return False
            p["ahead"] = float(st.level_units(p["book_side"], p["level_px"]))
            p["ahead_at_post"] = p["ahead"] / UNITS_PER_CONTRACT
        return p["ahead"] >= 0

    def on_cancel(self, m: str, book_side: int, level_px: int, units: int, level_before: int, now_level: int,
                  model: str) -> None:
        for p in self.live.get(m, ()):
            if p["book_side"] == book_side and p["level_px"] == level_px and p["ahead"] is not None and p["ahead"] >= 0:
                if model == "prorata" and level_before > 0:
                    p["ahead"] -= units * (p["ahead"] / level_before)
                p["ahead"] = max(0.0, min(p["ahead"], float(now_level)))

    def on_trade(self, st: MarketState, d: int, yes_px: int, units: int, now_ns: int, pre_mid: float | None) -> None:
        maker_side = ASK if d == 1 else BID
        for p in self.live.get(st.market, ()):
            if p["side"] != maker_side or p["rem"] <= 0:
                continue
            if not self._arm(st, p, now_ns):
                continue
            through = (p["px"] < yes_px) if maker_side == ASK else (p["px"] > yes_px)
            if not (through or p["px"] == yes_px):
                continue
            if through:
                avail = units
            else:
                avail = units - p["ahead"]
                p["ahead"] = max(0.0, p["ahead"] - units)
            if avail <= 0:
                continue
            q = min(p["rem"], avail)
            p["rem"] -= q
            p["filled_units"] += q
            if p["first_fill_ns"] is None:
                p["first_fill_ns"] = now_ns
                p["through"] = through
                p["pre_mid"] = pre_mid

    def expire(self, m: str, now_ns: int) -> None:
        lst = self.live.get(m)
        if not lst:
            return
        st_keep = []
        for p in lst:
            if now_ns - p["t_ns"] >= self.horizon_ms * NS_PER_MS:
                self._finish(p, censored=False)
            else:
                st_keep.append(p)
        self.live[m] = st_keep

    def arm_all(self, st: MarketState, now_ns: int) -> None:
        for p in self.live.get(st.market, ()):
            if p["ahead"] is None and now_ns >= p["live_ns"]:
                self._arm(st, p, now_ns)

    def kill_market(self, m: str, now_ns: int) -> None:
        for p in self.live.pop(m, []):
            self._finish(p, censored=True)

    def _finish(self, p: dict, censored: bool) -> None:
        if p["ahead"] is not None and p["ahead"] < 0:
            return  # rejected probes carry no label
        p["censored"] = censored and p["filled_units"] == 0
        p["filled"] = p["filled_units"] > 0
        p["time_to_fill_ms"] = (
            (p["first_fill_ns"] - p["t_ns"]) / NS_PER_MS if p["first_fill_ns"] is not None else float("nan")
        )
        for k in ("book_side", "level_px", "rem", "live_ns"):
            p.pop(k, None)
        self.rows.append(p)


def l2_day_paths(processed_dir: Path, dates: Iterable[str]) -> list[Path]:
    out = []
    for d in dates:
        p = l2_path(processed_dir, d)
        if not p.exists():
            raise FileNotFoundError(f"missing level-2 log for {d}: run src/l2_events.py first")
        out.append(p)
    return out
