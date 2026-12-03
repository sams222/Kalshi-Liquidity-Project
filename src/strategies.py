"""Quoting strategies for the simulator: naive, Avellaneda-Stoikov, and model-guided.

Every strategy decides from a :class:`simulator.QuoteContext` only, which exposes the book,
trailing features and our own position as of the decision instant. Strategy state (such as the
volatility estimate) is updated from the same context, so nothing can see later records.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable

from simulator import ASK, BID, TICKS_PER_CENT, TICKS_PER_DOLLAR, UNITS_PER_CONTRACT, Quote, QuoteContext

CENT = TICKS_PER_CENT


def _clamp_px(px: int) -> int:
    return max(CENT, min(TICKS_PER_DOLLAR - CENT, px))


def _size_for(side: int, position: float, size_contracts: float, max_position: float) -> int:
    """Quote size in units, shrunk so a full fill cannot breach the inventory limit."""
    room = max_position - position if side == BID else max_position + position
    q = min(size_contracts, room)
    return int(round(q * UNITS_PER_CONTRACT)) if q > 0 else 0


@dataclass
class NaiveJoin:
    """Join the best bid and best ask with a fixed size, subject to an inventory limit."""

    size_contracts: float = 10.0
    max_position: float = 100.0
    name: str = "naive"

    def quote(self, ctx: QuoteContext) -> tuple[Quote | None, Quote | None]:
        q = ctx.market.bbo()
        if q is None:
            return None, None
        b, a, _, _ = q
        out = []
        for side, px in ((BID, b), (ASK, a)):
            sz = _size_for(side, ctx.position, self.size_contracts, self.max_position)
            out.append(Quote(px, sz) if sz > 0 else None)
        return out[0], out[1]


@dataclass
class AvellanedaStoikov:
    """Avellaneda-Stoikov (2008) quotes, adapted to a binary contract with a known close.

    reservation r = mid - q * gamma * sigma^2 * tau
    half spread  = 0.5 * gamma * sigma^2 * tau + (1 / gamma) * ln(1 + gamma / k)

    Units: prices in cents, q in contracts, sigma^2 in cents^2 per second (EWMA of squared mid
    changes per second, from already-seen book updates), tau = seconds to close capped at
    ``tau_cap_s`` (or ``tau_cap_s`` when the close is unknown). Bid is floored and ask ceiled to
    the 1-cent grid, never inside the current best (post-only), and never crossing.
    """

    gamma: float = 0.01
    k: float = 1.0
    k_by_series: dict[str, float] = field(default_factory=dict)
    size_contracts: float = 10.0
    max_position: float = 100.0
    tau_cap_s: float = 900.0
    vol_halflife_s: float = 300.0
    min_sigma2: float = 1e-4
    name: str = "avellaneda_stoikov"
    _vol: dict[str, tuple[int, float, float]] = field(default_factory=dict, repr=False)

    def sigma2(self, ctx: QuoteContext) -> float | None:
        m = ctx.market
        mid = m.mid_cents()
        if mid is None:
            return None
        now = ctx.now_ms
        prev = self._vol.get(m.market)
        if prev is None:
            self._vol[m.market] = (now, mid, self.min_sigma2)
            return None
        t0, m0, v = prev
        dt = (now - t0) / 1000.0
        if dt <= 0:
            return v
        inst = (mid - m0) ** 2 / dt
        w = 1.0 - math.exp(-dt * math.log(2) / self.vol_halflife_s)
        v = max(self.min_sigma2, (1 - w) * v + w * inst)
        self._vol[m.market] = (now, mid, v)
        return v

    def quote(self, ctx: QuoteContext) -> tuple[Quote | None, Quote | None]:
        q = ctx.market.bbo()
        s2 = self.sigma2(ctx)
        if q is None or s2 is None:
            return None, None
        b, a, _, _ = q
        mid = (b + a) / 2 / CENT
        close = ctx.market.close_ms
        tau = self.tau_cap_s if close is None else min(self.tau_cap_s, max(0.0, (close - ctx.now_ms) / 1000.0))
        g = self.gamma
        r = mid - ctx.position * g * s2 * tau
        k = self.k_by_series.get(ctx.market.series, self.k)
        half = 0.5 * g * s2 * tau + math.log1p(g / k) / g
        bid_px = _clamp_px(int(math.floor(r - half)) * CENT)
        ask_px = _clamp_px(int(math.ceil(r + half)) * CENT)
        bid_px = min(bid_px, a - CENT)
        ask_px = max(ask_px, b + CENT)
        out = []
        for side, px in ((BID, bid_px), (ASK, ask_px)):
            sz = _size_for(side, ctx.position, self.size_contracts, self.max_position)
            out.append(Quote(px, sz) if sz > 0 and 0 < px < TICKS_PER_DOLLAR else None)
        return out[0], out[1]


@dataclass
class ModelGuided:
    """Pick, per side, the price that maximises expected net edge per quote, or stand aside.

    ``value_fn(ctx, side, candidates, features) -> list[float]`` gets ``[(offset_cents, px), ...]``
    (+1 improve, 0 join, -1 behind our side's best) and returns, for each, the expected net cents
    per contract of resting there, already including fill probability and fees. A side is quoted
    only when its best value exceeds ``min_value_cents``. Inventory skew subtracts
    ``inv_penalty_cents * position / max_position`` from the side that would grow the position.
    """

    value_fn: Callable[[QuoteContext, int, list, dict], list]
    offsets: tuple[int, ...] = (1, 0, -1)
    size_contracts: float = 10.0
    max_position: float = 100.0
    min_value_cents: float = 0.0
    inv_penalty_cents: float = 1.0
    name: str = "model_guided"

    def quote(self, ctx: QuoteContext) -> tuple[Quote | None, Quote | None]:
        q = ctx.market.bbo()
        if q is None:
            return None, None
        b, a, _, _ = q
        out: list[Quote | None] = []
        for side in (BID, ASK):
            feats = ctx.market.features(ctx.now_ms, side)
            sz = _size_for(side, ctx.position, self.size_contracts, self.max_position)
            if feats is None or sz <= 0:
                out.append(None)
                continue
            grows = (side == BID and ctx.position > 0) or (side == ASK and ctx.position < 0)
            skew = self.inv_penalty_cents * abs(ctx.position) / self.max_position if grows else 0.0
            best_v, best_px = -math.inf, None
            cands = []
            for off in self.offsets:
                px = b + off * CENT if side == BID else a - off * CENT
                if not (0 < px < TICKS_PER_DOLLAR) or (side == BID and px >= a) or (side == ASK and px <= b):
                    continue
                cands.append((off, px))
            if cands:
                for (off, px), v in zip(cands, self.value_fn(ctx, side, cands, feats)):
                    if v - skew > best_v:
                        best_v, best_px = v - skew, px
            out.append(Quote(best_px, sz) if best_px is not None and best_v > self.min_value_cents else None)
        return out[0], out[1]
