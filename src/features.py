"""Strictly historical, quote-time feature extraction for 30s adverse-selection modeling.

``MarketFeatureIndex`` holds one market-day's valid BBO and trade timelines and
computes features for a hypothetical resting quote on either side at any decision
time. ``compute_day_features`` applies it at each observed public fill (training
labels); ``advisor.py`` applies it along the whole BBO timeline for both sides.
"""

from __future__ import annotations

import bisect
from datetime import datetime
import math
from pathlib import Path
import re
from typing import Sequence
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

FEATURES_VERSION = "f2_ticker_expiry"

FEATURE_COLUMNS: tuple[str, ...] = (
    "quote_side",
    "spread_cents",
    "mid_cents",
    "mid_dist_from_50",
    "log_maker_depth",
    "log_opp_depth",
    "maker_side_imbalance",
    "microprice_pressure",
    "log_pretrade_age_ms",
    "dir_ret_5s",
    "abs_ret_5s",
    "dir_ret_30s",
    "abs_ret_30s",
    "vol_60s",
    "bbo_updates_60s",
    "log_prior_30s_trades",
    "log_prior_30s_volume",
    "prior_30s_aligned_signed_vol",
    "prior_30s_aligned_signed_count",
    "time_to_close_s",
    "has_time_to_close",
    "min_to_close",
    "is_15m_series",
)

_MONTHS = {m: i for i, m in enumerate(
    ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"), start=1)}
_TICKER_TIME_RE = re.compile(r"-(\d{2})([A-Z]{3})(\d{2})(\d{2})(\d{2})(?:-|$)")
_ET = ZoneInfo("America/New_York")


def ticker_close_ts_ms(market_ticker: str) -> int | None:
    """Scheduled close time encoded in a Kalshi ticker, e.g. ``KXETH15M-26OCT030515-15``.

    The ``YYMONDDHHMM`` block is the contract's close in US Eastern time. Checked
    against exchange close timestamps on 35,757 markets (Oct 13-29): all matched
    exactly. Hour-only blocks (``YYMONDDHH``) are not parsed: several series use
    them with other date orders or half-hour closes, so they disagreed with the
    exchange's close time on ~1.6% of markets. It is
    part of the public contract terms, known from listing, so using it is
    point-in-time safe. Returns None when the ticker carries no time of day.
    """
    m = _TICKER_TIME_RE.search(market_ticker)
    if m is None:
        return None
    yy, mon, dd, hh, mm = m.groups()
    month = _MONTHS.get(mon)
    if month is None:
        return None
    try:
        dt = datetime(2000 + int(yy), month, int(dd), int(hh), int(mm), tzinfo=_ET)
    except ValueError:
        return None
    return int(dt.timestamp() * 1000)


class MarketFeatureIndex:
    """Point-in-time feature lookups for one market over one UTC day."""

    def __init__(
        self,
        market_ticker: str,
        series_ticker: str,
        bbo: pl.DataFrame,
        trades: pl.DataFrame,
        close_ts_ms: int | None = None,
        metadata_observed_at_ms: int | None = None,
    ) -> None:
        self.market_ticker = market_ticker
        self.series_ticker = series_ticker
        # All BBO states, invalid ones included, so backward searches cannot jump across an outage.
        self.b_ts: list[int] = bbo["ts_ms"].to_list()
        self.b_seg: list[int] = bbo["segment_id"].to_list()
        self.b_mid: list[float | None] = bbo["midpoint_cents"].to_list()
        self.b_bid: list[float | None] = bbo["best_bid_cents"].to_list()
        self.b_ask: list[float | None] = bbo["best_ask_cents"].to_list()
        self.b_bd: list[float] = bbo["bid_depth_contracts"].to_list()
        self.b_ad: list[float] = bbo["ask_depth_contracts"].to_list()
        self.b_end: list[int | None] = bbo["segment_end_ms"].to_list()
        self.b_valid: list[bool] = [
            bool(v) and m is not None for v, m in zip(bbo["valid_book"].to_list(), self.b_mid)
        ]
        self.t_ts: list[int] = trades["ts_ms"].to_list() if trades.height else []
        t_sz: list[float] = trades["size_contracts"].to_list() if trades.height else []
        t_dir: list[int] = trades["taker_direction"].to_list() if trades.height else []
        self.meta_close_ms = close_ts_ms
        self.meta_obs_ms = metadata_observed_at_ms
        self.ticker_close_ms = ticker_close_ts_ms(market_ticker)
        self.is_15m = 1.0 if series_ticker.endswith("15M") else 0.0

        n_b = len(self.b_ts)
        self.pref_b_sq = [0.0] * (n_b + 1)
        self.seg_first_idx: dict[int, int] = {}
        self.invalid_prefix = [0]
        self.last_invalid = [-1]
        for i in range(n_b):
            self.invalid_prefix.append(self.invalid_prefix[-1] + int(not self.b_valid[i]))
            self.last_invalid.append(i if not self.b_valid[i] else self.last_invalid[-1])
            seg_i = self.b_seg[i]
            if seg_i not in self.seg_first_idx:
                self.seg_first_idx[seg_i] = i
            if i > 0 and self.b_seg[i - 1] == seg_i and self.b_valid[i] and self.b_valid[i - 1]:
                d_m = self.b_mid[i] - self.b_mid[i - 1]
                self.pref_b_sq[i + 1] = self.pref_b_sq[i] + d_m * d_m
            else:
                self.pref_b_sq[i + 1] = self.pref_b_sq[i]

        n_t = len(self.t_ts)
        self.pref_sz = [0.0] * (n_t + 1)
        self.pref_signed_sz = [0.0] * (n_t + 1)
        self.pref_signed_cnt = [0] * (n_t + 1)
        for i in range(n_t):
            self.pref_sz[i + 1] = self.pref_sz[i] + t_sz[i]
            self.pref_signed_sz[i + 1] = self.pref_signed_sz[i] + t_dir[i] * t_sz[i]
            self.pref_signed_cnt[i + 1] = self.pref_signed_cnt[i] + t_dir[i]

    def state_index(self, decision_ts: int, decision_lag_ms: int = 0) -> tuple[int, int, int]:
        """Return (bbo index, trade upper bound, cutoff ms) for data strictly usable at ``decision_ts``."""
        if decision_lag_ms <= 0:
            b_idx = bisect.bisect_left(self.b_ts, decision_ts) - 1
            t_hi = bisect.bisect_left(self.t_ts, decision_ts)
            cutoff_ms = decision_ts - 1
        else:
            cutoff_ms = decision_ts - decision_lag_ms
            b_idx = bisect.bisect_right(self.b_ts, cutoff_ms) - 1
            t_hi = bisect.bisect_right(self.t_ts, cutoff_ms)
        return b_idx, t_hi, cutoff_ms

    def features_at(
        self,
        decision_ts: int,
        quote_side: int,
        decision_lag_ms: int = 0,
        state: tuple[int, int, int] | None = None,
    ) -> dict[str, float] | None:
        """Features for a resting quote on ``quote_side`` (+1 bid, -1 ask) at ``decision_ts``.

        Uses only BBO states and trades received strictly before the decision
        time (or at/before ``decision_ts - decision_lag_ms`` when lagged).
        Returns None unless the book was continuously valid, in one segment, from
        the decision state through ``decision_ts``. Trailing windows never reach
        back past the most recent invalid state.
        """
        b_idx, t_hi, cutoff_ms = state if state is not None else self.state_index(decision_ts, decision_lag_ms)
        if b_idx < 0:
            return None
        b_ts, b_seg, b_mid, b_valid = self.b_ts, self.b_seg, self.b_mid, self.b_valid

        act_idx = bisect.bisect_left(b_ts, decision_ts) - 1
        end_ms = self.b_end[b_idx]
        if (
            not b_valid[b_idx]
            or end_ms is None
            or decision_ts >= end_ms
            or act_idx < b_idx
            or b_seg[act_idx] != b_seg[b_idx]
            or self.invalid_prefix[act_idx + 1] != self.invalid_prefix[b_idx + 1]
        ):
            return None

        seg = b_seg[b_idx]
        history_start = max(self.seg_first_idx[seg], self.last_invalid[b_idx + 1] + 1)
        m_t = b_mid[b_idx]
        yb = self.b_bid[b_idx]
        ya = self.b_ask[b_idx]
        bd = self.b_bd[b_idx]
        ad = self.b_ad[b_idx]
        spread = ya - yb
        tot_d = bd + ad
        imb = ((bd - ad) / tot_d) if tot_d > 0 else 0.0
        micro = ((ya * bd + yb * ad) / tot_d) if tot_d > 0 else m_t
        age_ms = max(decision_ts - b_ts[b_idx], 0)

        maker_depth = bd if quote_side == 1 else ad
        opp_depth = ad if quote_side == 1 else bd

        idx_5s = bisect.bisect_right(b_ts, cutoff_ms - 5_000) - 1
        if idx_5s >= history_start and b_valid[idx_5s] and b_seg[idx_5s] == seg:
            ret_5s = m_t - b_mid[idx_5s]
            dir_ret_5s = (-quote_side) * ret_5s
            abs_ret_5s = abs(ret_5s)
        else:
            dir_ret_5s = float("nan")
            abs_ret_5s = float("nan")

        idx_30s = bisect.bisect_right(b_ts, cutoff_ms - 30_000) - 1
        if idx_30s >= history_start and b_valid[idx_30s] and b_seg[idx_30s] == seg:
            ret_30s = m_t - b_mid[idx_30s]
            dir_ret_30s = (-quote_side) * ret_30s
            abs_ret_30s = abs(ret_30s)
        else:
            dir_ret_30s = float("nan")
            abs_ret_30s = float("nan")

        idx_60s_lo = bisect.bisect_left(b_ts, cutoff_ms - 60_000)
        seg_lo = max(idx_60s_lo, history_start)
        n_updates = max(b_idx - seg_lo + 1, 0)
        if n_updates >= 2:
            sq_diffs = self.pref_b_sq[b_idx + 1] - self.pref_b_sq[seg_lo + 1]
            vol_60s = math.sqrt(max(sq_diffs, 0.0) / (n_updates - 1))
        else:
            vol_60s = 0.0

        t_lo = bisect.bisect_left(self.t_ts, max(cutoff_ms - 30_000, b_ts[history_start] + 1))
        t_lo = min(t_lo, t_hi)
        prior_cnt = t_hi - t_lo
        prior_vol = self.pref_sz[t_hi] - self.pref_sz[t_lo]
        prior_svol = self.pref_signed_sz[t_hi] - self.pref_signed_sz[t_lo]
        prior_scnt = self.pref_signed_cnt[t_hi] - self.pref_signed_cnt[t_lo]

        # Metadata close time only once observed (kept for continuity with v1 features)
        c_ms, o_ms = self.meta_close_ms, self.meta_obs_ms
        if c_ms is not None and o_ms is not None and o_ms <= cutoff_ms and c_ms >= decision_ts:
            ttc = (c_ms - decision_ts) / 1000.0
            has_ttc = 1.0
        else:
            ttc = float("nan")
            has_ttc = 0.0

        # Scheduled close from the ticker's public contract terms
        if self.ticker_close_ms is not None and self.ticker_close_ms >= decision_ts:
            min_to_close = (self.ticker_close_ms - decision_ts) / 60_000.0
        else:
            min_to_close = float("nan")

        return {
            "quote_side": float(quote_side),
            "spread_cents": float(spread),
            "mid_cents": float(m_t),
            "mid_dist_from_50": abs(float(m_t) - 50.0),
            "log_maker_depth": math.log1p(max(maker_depth, 0.0)),
            "log_opp_depth": math.log1p(max(opp_depth, 0.0)),
            "maker_side_imbalance": float(quote_side * imb),
            "microprice_pressure": float((-quote_side) * (micro - m_t)),
            "log_pretrade_age_ms": math.log1p(age_ms),
            "dir_ret_5s": dir_ret_5s,
            "abs_ret_5s": abs_ret_5s,
            "dir_ret_30s": dir_ret_30s,
            "abs_ret_30s": abs_ret_30s,
            "vol_60s": vol_60s,
            "bbo_updates_60s": float(n_updates),
            "log_prior_30s_trades": math.log1p(prior_cnt),
            "log_prior_30s_volume": math.log1p(max(prior_vol, 0.0)),
            "prior_30s_aligned_signed_vol": float((-quote_side) * prior_svol),
            "prior_30s_aligned_signed_count": float((-quote_side) * prior_scnt),
            "time_to_close_s": ttc,
            "has_time_to_close": has_ttc,
            "min_to_close": min_to_close,
            "is_15m_series": self.is_15m,
        }


def sorted_bbo(bbo_df: pl.DataFrame) -> pl.DataFrame:
    """All BBO states in time order. Invalid states are kept so lookups cannot bridge an outage."""
    return bbo_df.sort(["market_ticker", "ts_ms", "segment_id", "seq"])


def build_market_indexes(
    bbo_df: pl.DataFrame,
    trades_df: pl.DataFrame,
    metadata_df: pl.DataFrame,
    markets: Sequence[str] | None = None,
    series_by_market: dict[str, str] | None = None,
) -> dict[str, MarketFeatureIndex]:
    """Build a ``MarketFeatureIndex`` per market from one day's processed tables."""
    bbo_v = sorted_bbo(bbo_df)
    tr_sorted = trades_df.sort(["market_ticker", "ts_ms", "seq"])
    if markets is not None:
        keep = list(markets)
        bbo_v = bbo_v.filter(pl.col("market_ticker").is_in(keep))
        tr_sorted = tr_sorted.filter(pl.col("market_ticker").is_in(keep))

    tr_groups: dict[str, pl.DataFrame] = {}
    for mt, grp in tr_sorted.group_by("market_ticker", maintain_order=True):
        tr_groups[mt[0] if isinstance(mt, tuple) else mt] = grp

    series_map = dict(series_by_market or {})
    meta: dict[str, tuple[int | None, int | None]] = {}
    if metadata_df.height > 0:
        for row in metadata_df.iter_rows(named=True):
            meta[row["market_ticker"]] = (row["close_ts_ms"], row["metadata_observed_at_ms"])
            if row.get("series_ticker"):
                series_map.setdefault(row["market_ticker"], row["series_ticker"])
    for mt, grp in tr_groups.items():
        if grp.height and "series_ticker" in grp.columns:
            series_map.setdefault(mt, grp["series_ticker"][0])

    out: dict[str, MarketFeatureIndex] = {}
    empty_tr = tr_sorted.head(0)
    for mt, grp in bbo_v.group_by("market_ticker", maintain_order=True):
        key = mt[0] if isinstance(mt, tuple) else mt
        c_ms, o_ms = meta.get(key, (None, None))
        out[key] = MarketFeatureIndex(
            key,
            series_map.get(key, key.split("-")[0]),
            grp,
            tr_groups.get(key, empty_tr),
            close_ts_ms=c_ms,
            metadata_observed_at_ms=o_ms,
        )
    return out


def compute_day_features(
    markouts_df: pl.DataFrame,
    bbo_df: pl.DataFrame,
    trades_df: pl.DataFrame,
    metadata_df: pl.DataFrame,
    decision_lag_ms: int = 0,
    horizon_purge_end_ms: int | None = None,
) -> pl.DataFrame:
    """Build point-in-time feature rows for valid 30s fills in a single UTC day.

    All trailing BBO and trade statistics are evaluated strictly prior to
    ``ts_ms - decision_lag_ms``, never using future observations or execution
    properties (actual fill price or fill size).
    """
    valid = markouts_df.filter(pl.col("pretrade_valid") & pl.col("valid_30s"))
    if horizon_purge_end_ms is not None:
        valid = valid.filter(pl.col("ts_ms") + 30_000 <= horizon_purge_end_ms)
    if valid.height == 0:
        return pl.DataFrame()

    series_by_market = dict(zip(valid["market_ticker"].to_list(), valid["series_ticker"].to_list()))
    indexes = build_market_indexes(
        bbo_df, trades_df, metadata_df, markets=list(series_by_market), series_by_market=series_by_market
    )

    out_rows: list[dict] = []
    valid_sorted = valid.sort(["market_ticker", "ts_ms", "trade_id"])
    for mt_key, grp in valid_sorted.group_by("market_ticker", maintain_order=True):
        mt = mt_key[0] if isinstance(mt_key, tuple) else mt_key
        idx = indexes.get(mt)
        if idx is None:
            continue
        for r in grp.iter_rows(named=True):
            trade_ts = int(r["ts_ms"])
            quote_side = -int(r["taker_direction"])  # +1 maker bid, -1 maker ask
            feats = idx.features_at(trade_ts, quote_side, decision_lag_ms=decision_lag_ms)
            if feats is None:
                continue
            row = {
                "date_utc": r["date_utc"],
                "trade_id": r["trade_id"],
                "market_ticker": mt,
                "series_ticker": r["series_ticker"],
                "ts_ms": trade_ts,
                "yes_price_cents": float(r["yes_price_cents"]),
                "size_contracts": float(r["size_contracts"]),
                "es_cents": float(r["es_cents"]),
                "as_30s_cents": float(r["as_30s_cents"]),
                "rs_30s_cents": float(r["rs_30s_cents"]),
            }
            row.update(feats)
            out_rows.append(row)

    return pl.DataFrame(out_rows)


def build_features_for_dates(
    dates: Sequence[str],
    processed_dir: Path,
    decision_lag_ms: int = 0,
    split_end_ms: int | None = None,
) -> pl.DataFrame:
    """Load processed partitions and build historical feature tables across dates."""
    from batch import SCHEMA_VERSION

    frames: list[pl.DataFrame] = []
    for d in dates:
        m_path = processed_dir / "fills_with_markouts" / f"date={d}" / "data.parquet"
        b_path = processed_dir / "bbo" / f"date={d}" / "data.parquet"
        t_path = processed_dir / "trades" / f"date={d}" / "data.parquet"
        meta_path = processed_dir / "market_metadata" / f"date={d}" / "data.parquet"
        if not m_path.exists():
            continue
        markouts = pl.read_parquet(m_path)
        if set(markouts["schema_version"].unique().to_list()) != {SCHEMA_VERSION}:
            raise ValueError(f"Obsolete time basis in {m_path}; rebuild daily data first.")
        f_df = compute_day_features(
            markouts,
            pl.read_parquet(b_path),
            pl.read_parquet(t_path),
            pl.read_parquet(meta_path),
            decision_lag_ms=decision_lag_ms,
            horizon_purge_end_ms=split_end_ms,
        )
        if f_df.height > 0:
            frames.append(f_df)
    if not frames:
        return pl.DataFrame()
    return pl.concat(frames, how="diagonal_relaxed")
