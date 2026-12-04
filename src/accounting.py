"""Single source of truth for fill accounting: markouts, Kalshi fees, and incentive credit.

Every module that turns a fill into cents (research tables, evaluation, and the
backtesting simulator) should import from here so the fill math lives in one place.

Conventions (match ``markouts.py`` and the README):
- Prices are YES-contract cents in ``(0, 100)``.
- ``d = +1`` when the taker bought YES, ``-1`` when the taker sold YES.
- All markout quantities are one-way, per contract, from the passive maker's side.
- Fees are returned as positive costs in cents.

Fee schedule source: Kalshi fee schedule effective July 7, 2026
(https://kalshi.com/docs/kalshi-fee-schedule.pdf):

    taker fee = round_up(M_taker * 0.07   * C * P * (1 - P))
    maker fee = round_up(M_maker * 0.0175 * C * P * (1 - P))

with P in dollars, C contracts, M_taker defaulting to 1 and M_maker defaulting
to 0 unless the series appears in the Non-Standard Fees table. Decisions taken
for this project (Sophia, Dec 3 2026):
- Headline maker fee follows the official per-series multipliers; a "stress"
  column charges the 0.0175 coefficient to every series (multiplier 1).
- Fees are rounded up to the centicent ($0.0001 = 0.01 cents) on the whole trade
  print, then divided by contract count to get a per-contract fee. The schedule rounds
  "fee + positionCost ... to a centicent", and Kalshi's per-order rounding accumulator
  rebates sub-cent overcharges across fills (docs.kalshi.com fee_rounding). This per-print model
  approximates account charges: signed execution revenue and per-order accumulator state are
  unknown from public prints. Cent
  rounding per print would grossly overcharge the ~15% of prints under 1 contract.
- Liquidity Incentive Program credit is scored for resting quotes only.
  Observed historical fills carry zero incentive credit.

Incentive rules source: https://help.kalshi.com/incentive-programs/liquidity-incentive-program
(program runs through January 1, 2027; Kalshi may change it at any time).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

import polars as pl

TAKER_FEE_COEF = 0.07
MAKER_FEE_COEF = 0.0175
FEE_SCHEDULE_EFFECTIVE = "2026-07-07"
FEE_ROUNDING_NOTE = (
    "Direct-member per-print approximation: round model fee to $0.0001. "
    "Actual balance rounding also depends on signed execution revenue and per-order "
    "rounding/rebates, which public prints do not identify. Not exact historical account charges. "
    "Source: https://docs.kalshi.com/getting_started/fee_rounding"
)
_CEIL_EPS = 1e-9  # guards ceil() against float noise such as 1.7500000000000002

# Non-Standard Fees table, Kalshi fee schedule effective 2026-07-07: series -> (maker, taker) multipliers.
# Series not listed use the defaults (maker 0, taker 1).
NON_STANDARD_MULTIPLIERS: dict[str, tuple[float, float]] = {
    **{
        s: (1.0, 1.0)
        for s in (
            "KXAAAGASM", "KXATPMATCH", "KXBALLONDOR", "KXBTCMAX150", "KXCPI", "KXCPIYOY", "KXEGGS",
            "KXEMMYCACTO", "KXEMMYCACTR", "KXEMMYCSERIES", "KXEMMYDACTO", "KXEMMYDACTR", "KXEMMYDSERIES",
            "KXFED", "KXFEDDECISION", "KXGDP", "KXHEISMAN", "KXINXY", "KXIPO", "KXLALIGA", "KXLLM1",
            "KXMARMAD", "KXMENWORLDCUP", "KXMLB", "KXMLBAL", "KXMLBASGAME", "KXMLBGAME", "KXMLBNL",
            "KXNASDAQ100Y", "KXNBA", "KXNBAEAST", "KXNBAMVP", "KXNBAROY", "KXNBAWEST", "KXNCAAF",
            "KXNCAAFACC", "KXNCAAFB10", "KXNCAAFB12", "KXNCAAFGAME", "KXNCAAFPLAYOFF", "KXNCAAFSEC",
            "KXNFLAFCCHAMP", "KXNFLAFCEAST", "KXNFLAFCNORTH", "KXNFLAFCSOUTH", "KXNFLAFCWEST", "KXNFLCOTY",
            "KXNFLCPOTY", "KXNFLDPOTY", "KXNFLDROTY", "KXNFLGAME", "KXNFLMVP", "KXNFLNFCCHAMP",
            "KXNFLNFCEAST", "KXNFLNFCNORTH", "KXNFLNFCSOUTH", "KXNFLNFCWEST", "KXNFLOPOTY", "KXNFLOROTY",
            "KXNHL", "KXNHLEAST", "KXNHLWEST", "KXPAYROLLS", "KXPGARYDER", "KXPGASOLHEIM", "KXPGATOUR",
            "KXRATECUTCOUNT", "KXSB", "KXSUPERBOWLHEADLINE", "KXU3", "KXUCL", "KXUCLGAME", "KXWCGAME",
            "KXWNBA", "KXWNBAGAME", "KXWTAMATCH",
        )
    },
    **{
        s: (0.0, 0.0)
        for s in (
            "KXBTCY", "KXCITRINI", "KXDOED", "KXELECTIRAN", "KXETHY", "KXGAMBLINGREPEAL", "KXGREENLAND",
            "KXIRANDEMOCRACY", "KXLAYOFFSYINFO", "KXPAHLAVIHEAD",
        )
    },
    "KXMVE": (2.0, 1.0),
}


# ---------------------------------------------------------------------------
# Fee schedule
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FeeSchedule:
    """Kalshi trading-fee model.

    ``rounding``: ``"trade"`` rounds the whole print up to ``round_unit_cents`` (default 0.01 cents,
    i.e. a centicent) and divides by C
    (project default); ``"contract"`` rounds each contract separately (the brief's literal formula);
    ``"none"`` returns the smooth fee.
    ``maker_multiplier_override``: when set, every series uses this maker multiplier (the stress
    scenario uses 1.0).
    """

    taker_coef: float = TAKER_FEE_COEF
    maker_coef: float = MAKER_FEE_COEF
    default_maker_multiplier: float = 0.0
    default_taker_multiplier: float = 1.0
    multipliers: Mapping[str, tuple[float, float]] = field(default_factory=lambda: dict(NON_STANDARD_MULTIPLIERS))
    rounding: str = "trade"
    round_unit_cents: float = 0.01
    maker_multiplier_override: float | None = None

    def __post_init__(self) -> None:
        if self.rounding not in ("trade", "contract", "none"):
            raise ValueError(f"unknown rounding mode {self.rounding!r}")
        if self.round_unit_cents <= 0:
            raise ValueError("round_unit_cents must be positive")

    def multiplier(self, series_ticker: str | None, role: str) -> float:
        if role not in ("maker", "taker"):
            raise ValueError(f"role must be 'maker' or 'taker', got {role!r}")
        if role == "maker" and self.maker_multiplier_override is not None:
            return self.maker_multiplier_override
        maker_m, taker_m = self.multipliers.get(
            series_ticker or "", (self.default_maker_multiplier, self.default_taker_multiplier)
        )
        return maker_m if role == "maker" else taker_m

    def coef(self, role: str) -> float:
        return self.maker_coef if role == "maker" else self.taker_coef


OFFICIAL_SCHEDULE = FeeSchedule()
STRESS_MAKER_SCHEDULE = FeeSchedule(maker_multiplier_override=1.0)


def _round_up(value_cents: float, unit_cents: float) -> float:
    if value_cents <= 0:
        return 0.0
    return math.ceil(value_cents / unit_cents - _CEIL_EPS) * unit_cents


def _check_price(price_cents: float) -> None:
    if not (0.0 < price_cents < 100.0):
        raise ValueError(f"price must be strictly between 0 and 100 cents, got {price_cents}")


def raw_fee_cents_per_contract(price_cents: float, coef: float, multiplier: float = 1.0) -> float:
    """Unrounded fee per contract in cents: M * coef * P * (1 - P) * 100."""
    _check_price(price_cents)
    p = price_cents / 100.0
    return multiplier * coef * p * (1.0 - p) * 100.0


def trade_fee_cents(
    price_cents: float,
    contracts: float,
    role: str,
    series_ticker: str | None = None,
    schedule: FeeSchedule = OFFICIAL_SCHEDULE,
) -> float:
    """Total fee in cents for one trade print of ``contracts`` at ``price_cents``."""
    if contracts <= 0:
        raise ValueError("contracts must be positive")
    per = raw_fee_cents_per_contract(price_cents, schedule.coef(role), schedule.multiplier(series_ticker, role))
    if schedule.rounding == "none":
        return per * contracts
    if schedule.rounding == "contract":
        return _round_up(per, schedule.round_unit_cents) * contracts
    return _round_up(per * contracts, schedule.round_unit_cents)


def fee_cents_per_contract(
    price_cents: float,
    contracts: float,
    role: str,
    series_ticker: str | None = None,
    schedule: FeeSchedule = OFFICIAL_SCHEDULE,
) -> float:
    """Per-contract fee in cents for a print of ``contracts`` (rounding depends on print size)."""
    return trade_fee_cents(price_cents, contracts, role, series_ticker, schedule) / contracts


def taker_fee_brief(price_cents: float) -> float:
    """The project brief's formula, ceil(0.07 * P * (1 - P) * 100) / 100, returned in cents."""
    return _round_up(raw_fee_cents_per_contract(price_cents, TAKER_FEE_COEF), 1.0)


# ---------------------------------------------------------------------------
# Markouts
# ---------------------------------------------------------------------------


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
    if taker_direction not in (1, -1):
        raise ValueError("taker_direction must be +1 or -1")
    es = taker_direction * (exec_price - pretrade_mid)
    as_val = taker_direction * (future_mid - pretrade_mid)
    rs = taker_direction * (exec_price - future_mid)
    return es, as_val, rs


@dataclass(frozen=True)
class FillAccounting:
    """Per-contract maker-side economics of one fill, all in cents."""

    es: float
    as_by_h: dict[int, float | None]
    rs_by_h: dict[int, float | None]
    maker_fee: float
    taker_fee: float
    incentive_credit: float
    net_edge_by_h: dict[int, float | None]


def account_fill(
    taker_direction: int,
    exec_price_cents: float,
    pretrade_mid_cents: float,
    future_mids_cents: Mapping[int, float | None],
    contracts: float,
    series_ticker: str | None = None,
    schedule: FeeSchedule = OFFICIAL_SCHEDULE,
    incentive_credit_cents: float = 0.0,
) -> FillAccounting:
    """Edge = spread captured - markout - fees + incentive, from the passive maker's side.

    ``net_edge_h = RS_h - maker_fee + incentive_credit`` (RS_h = ES - AS_h). A missing future mid
    yields ``None`` for that horizon. ``incentive_credit_cents`` is per contract and defaults to 0
    because LIP pays resting orders on snapshots, not fills; the backtester passes the credit it
    accrues from :func:`lip_order_score` while a simulated order rests.
    """
    maker_fee = fee_cents_per_contract(exec_price_cents, contracts, "maker", series_ticker, schedule)
    taker_fee = fee_cents_per_contract(exec_price_cents, contracts, "taker", series_ticker, schedule)
    es = taker_direction * (exec_price_cents - pretrade_mid_cents)
    as_by_h: dict[int, float | None] = {}
    rs_by_h: dict[int, float | None] = {}
    net: dict[int, float | None] = {}
    for h, mh in future_mids_cents.items():
        if mh is None:
            as_by_h[h] = rs_by_h[h] = net[h] = None
            continue
        _, a, r = compute_markout_metrics(taker_direction, exec_price_cents, pretrade_mid_cents, mh)
        as_by_h[h], rs_by_h[h] = a, r
        net[h] = r - maker_fee + incentive_credit_cents
    return FillAccounting(es, as_by_h, rs_by_h, maker_fee, taker_fee, incentive_credit_cents, net)


# ---------------------------------------------------------------------------
# Vectorized accounting for fills_with_markouts tables
# ---------------------------------------------------------------------------


def add_midpoint_markouts(df: pl.DataFrame, horizons_sec: Sequence[int] = (5, 30, 300)) -> pl.DataFrame:
    """Shared vector accounting after callers have validated future midpoint coverage."""
    d, price, mid = pl.col("taker_direction"), pl.col("yes_price_cents"), pl.col("pretrade_mid_cents")
    return df.with_columns(
        (d * (price - mid)).alias("es_cents"),
        *[(d * (pl.col(f"mid_{h}s") - mid)).alias(f"as_{h}s_cents") for h in horizons_sec],
        *[(d * (price - pl.col(f"mid_{h}s"))).alias(f"rs_{h}s_cents") for h in horizons_sec],
    )


def _fee_expr(price: pl.Expr, size: pl.Expr, coef: float, mult: pl.Expr, schedule: FeeSchedule) -> pl.Expr:
    p = price / 100.0
    per_raw = mult * coef * p * (1.0 - p) * 100.0
    unit = schedule.round_unit_cents
    if schedule.rounding == "none":
        return per_raw
    if schedule.rounding == "contract":
        return ((per_raw / unit - _CEIL_EPS).ceil().clip(lower_bound=0.0)) * unit
    total = per_raw * size
    return ((total / unit - _CEIL_EPS).ceil().clip(lower_bound=0.0)) * unit / size


def _mult_expr(series_col: str, schedule: FeeSchedule, role: str) -> pl.Expr:
    if role == "maker" and schedule.maker_multiplier_override is not None:
        return pl.lit(float(schedule.maker_multiplier_override))
    idx = 0 if role == "maker" else 1
    default = schedule.default_maker_multiplier if role == "maker" else schedule.default_taker_multiplier
    mapping = {s: float(m[idx]) for s, m in schedule.multipliers.items()}
    return pl.col(series_col).replace_strict(mapping, default=float(default), return_dtype=pl.Float64)


def add_fill_accounting(
    df: pl.DataFrame | pl.LazyFrame,
    horizons_sec: Sequence[int] = (5, 30, 300),
    schedule: FeeSchedule = OFFICIAL_SCHEDULE,
    stress_schedule: FeeSchedule | None = STRESS_MAKER_SCHEDULE,
    price_col: str = "yes_price_cents",
    size_col: str = "size_contracts",
    series_col: str = "series_ticker",
) -> pl.DataFrame | pl.LazyFrame:
    """Add per-contract fee, incentive and net-edge columns to a fills_with_markouts table.

    Adds ``maker_fee_cents``, ``taker_fee_cents``, ``incentive_credit_cents`` (0 for observed
    fills) and ``net_rs_{h}s_cents = rs_{h}s_cents - maker_fee_cents + incentive_credit_cents``.
    With ``stress_schedule`` it also adds ``maker_fee_stress_cents`` and ``net_rs_{h}s_stress_cents``.
    Rows with invalid prices or sizes get null fees.
    """
    price = pl.col(price_col)
    size = pl.col(size_col)
    ok = (price > 0) & (price < 100) & (size > 0)

    def fee(role: str, sched: FeeSchedule) -> pl.Expr:
        expr = _fee_expr(price, size, sched.coef(role), _mult_expr(series_col, sched, role), sched)
        return pl.when(ok).then(expr).otherwise(None)

    out = df.with_columns(
        fee("maker", schedule).alias("maker_fee_cents"),
        fee("taker", schedule).alias("taker_fee_cents"),
        pl.lit(0.0).alias("incentive_credit_cents"),
    )
    cols = [
        (pl.col(f"rs_{h}s_cents") - pl.col("maker_fee_cents") + pl.col("incentive_credit_cents")).alias(
            f"net_rs_{h}s_cents"
        )
        for h in horizons_sec
    ]
    out = out.with_columns(cols)
    if stress_schedule is not None:
        out = out.with_columns(fee("maker", stress_schedule).alias("maker_fee_stress_cents"))
        out = out.with_columns(
            [
                (pl.col(f"rs_{h}s_cents") - pl.col("maker_fee_stress_cents") + pl.col("incentive_credit_cents")).alias(
                    f"net_rs_{h}s_stress_cents"
                )
                for h in horizons_sec
            ]
        )
    return out


# ---------------------------------------------------------------------------
# Liquidity Incentive Program scoring (resting quotes)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LIPProgram:
    """Parameters of one Liquidity Incentive Program time period for a market.

    ``reward_cents`` is the period reward pool; ``discount_factor`` is in (0, 1];
    ``target_size`` is contracts per side; ``tick_cents`` is the price grid used to count
    distance (1 cent for standard markets).
    """

    target_size: float
    discount_factor: float
    reward_cents: float
    tick_cents: float = 1.0

    def __post_init__(self) -> None:
        if not (0.0 < self.discount_factor <= 1.0):
            raise ValueError("discount_factor must be in (0, 1]")
        if self.target_size <= 0 or self.tick_cents <= 0 or self.reward_cents < 0:
            raise ValueError("target_size and tick_cents must be positive, reward_cents nonnegative")


def lip_reference_price(bid_levels: Iterable[tuple[float, float]], target_size: float) -> float | None:
    """First bid price (descending) at which cumulative resting size reaches target_size / 5.

    ``bid_levels`` are ``(price_cents, size_contracts)`` for one side's bids (YES bids, or NO bids
    expressed in NO cents). Returns ``None`` when the side never reaches the threshold.
    """
    need = target_size / 5.0
    cum = 0.0
    for price, size in sorted(bid_levels, key=lambda x: -x[0]):
        cum += size
        if cum >= need - 1e-12:
            return price
    return None


def lip_distance_multiplier(order_price: float, reference_price: float, program: LIPProgram) -> float:
    """1.0 at or better than the reference price, else discount_factor ** ticks_below."""
    if order_price >= reference_price - 1e-12:
        return 1.0
    ticks = round((reference_price - order_price) / program.tick_cents)
    return program.discount_factor ** ticks


def lip_side_share(
    order_price: float,
    order_size: float,
    side_bid_levels: Iterable[tuple[float, float]],
    program: LIPProgram,
    order_in_book: bool = False,
) -> float:
    """Our share of one side's raw score on a single snapshot (0..1).

    ``side_bid_levels`` is the side's book. Set ``order_in_book=True`` when it already includes our
    order; otherwise our order is added before scoring. Resting orders on the side are scored as
    size x distance multiplier. Returns 0 if the side cannot form a reference price.
    """
    levels = [(p, s) for p, s in side_bid_levels if s > 0]
    if not order_in_book:
        levels.append((order_price, order_size))
    if sum(s for _, s in levels) < program.target_size - 1e-12:
        return 0.0
    # L2 aggregates do not identify individual orders at the boundary price.
    # Include the full boundary price level as an explicit scoring approximation.
    cumulative = 0.0
    cutoff = None
    for price, size in sorted(levels, reverse=True):
        cumulative += size
        if cumulative >= program.target_size - 1e-12:
            cutoff = price
            break
    levels = [(p, s) for p, s in levels if p >= cutoff]
    if order_price < cutoff:
        return 0.0
    ref = lip_reference_price(levels, program.target_size)
    if ref is None or order_size <= 0:
        return 0.0
    total = sum(s * lip_distance_multiplier(p, ref, program) for p, s in levels)
    ours = order_size * lip_distance_multiplier(order_price, ref, program)
    return ours / total if total > 0 else 0.0


def lip_order_score(
    yes_order: tuple[float, float] | None,
    no_order: tuple[float, float] | None,
    yes_bid_levels: Iterable[tuple[float, float]],
    no_bid_levels: Iterable[tuple[float, float]],
    program: LIPProgram,
    orders_in_book: bool = False,
) -> float:
    """Snapshot score = YES-side share + NO-side share (max 2.0 across all participants).

    Orders are ``(price_cents, size_contracts)`` on their own side (a YES ask at 55 is a NO bid at 45).
    Snapshots without two-sided liquidity are excluded by Kalshi; this returns 0.0 for them.
    """
    yes_levels = list(yes_bid_levels)
    no_levels = list(no_bid_levels)
    yes_depth = sum(s for _, s in yes_levels) + (yes_order[1] if yes_order and not orders_in_book else 0)
    no_depth = sum(s for _, s in no_levels) + (no_order[1] if no_order and not orders_in_book else 0)
    if min(yes_depth, no_depth) < program.target_size - 1e-12:
        return 0.0
    score = 0.0
    if yes_order is not None:
        score += lip_side_share(yes_order[0], yes_order[1], yes_levels, program, orders_in_book)
    if no_order is not None:
        score += lip_side_share(no_order[0], no_order[1], no_levels, program, orders_in_book)
    return score


def lip_period_reward_cents(
    our_snapshot_scores: Sequence[float],
    all_participants_total_score: float,
    program: LIPProgram,
    excluded_snapshots: int = 0,
) -> float:
    """Reward = (our total / everyone's total) x pool x (non-excluded / total snapshots), floored to the cent.

    ``all_participants_total_score`` includes our own score. Kalshi's $1.00 minimum payout per market
    program is applied (smaller rewards pay 0).
    """
    n_scored = len(our_snapshot_scores)
    n_total = n_scored + excluded_snapshots
    if n_total == 0 or all_participants_total_score <= 0:
        return 0.0
    share = sum(our_snapshot_scores) / all_participants_total_score
    reward = math.floor(share * program.reward_cents * (n_scored / n_total) + 1e-9)
    return float(reward) if reward >= 100 else 0.0
