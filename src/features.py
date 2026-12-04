"""Strictly historical, quote-time feature extraction for 30s adverse-selection modeling."""

from __future__ import annotations

import bisect
from collections import defaultdict, deque
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import polars as pl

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
    "is_15m_series",
)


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

    # Keep invalid states so backwards searches cannot jump across an outage.
    bbo_valid = (
        bbo_df
        .sort(["market_ticker", "ts_ms", "segment_id", "seq"])
    )
    bbo_by_mkt: dict[str, tuple] = {}
    for mt, grp in bbo_valid.group_by("market_ticker", maintain_order=True):
        key = mt[0] if isinstance(mt, tuple) else mt
        bbo_by_mkt[key] = (
            grp["ts_ms"].to_list(),
            grp["segment_id"].to_list(),
            grp["midpoint_cents"].to_list(),
            grp["best_bid_cents"].to_list(),
            grp["best_ask_cents"].to_list(),
            grp["bid_depth_contracts"].to_list(),
            grp["ask_depth_contracts"].to_list(),
            grp["valid_book"].to_list(),
            grp["segment_end_ms"].to_list(),
        )

    # Index trades per market for strictly-prior activity windows
    tr_sorted = trades_df.sort(["market_ticker", "ts_ms", "seq"])
    tr_by_mkt: dict[str, tuple[list[int], list[float], list[int]]] = {}
    for mt, grp in tr_sorted.group_by("market_ticker", maintain_order=True):
        key = mt[0] if isinstance(mt, tuple) else mt
        tr_by_mkt[key] = (
            grp["ts_ms"].to_list(),
            grp["size_contracts"].to_list(),
            grp["taker_direction"].to_list(),
        )

    # Point-in-time market close metadata (only when observed at or before trade)
    meta_by_mkt: dict[str, tuple[int | None, int | None]] = {}
    if metadata_df.height > 0:
        for row in metadata_df.iter_rows(named=True):
            meta_by_mkt[row["market_ticker"]] = (row["close_ts_ms"], row["metadata_observed_at_ms"])

    out_rows: list[dict] = []
    # Group valid fills by market so sliding windows are O(n)
    valid_sorted = valid.sort(["market_ticker", "ts_ms", "trade_id"])

    for mt_key, grp in valid_sorted.group_by("market_ticker", maintain_order=True):
        mt = mt_key[0] if isinstance(mt_key, tuple) else mt_key
        bbo_data = bbo_by_mkt.get(mt)
        if bbo_data is None:
            continue
        b_ts, b_seg, b_mid, b_bid, b_ask, b_bd, b_ad, b_valid, b_end = bbo_data
        t_data = tr_by_mkt.get(mt, ([], [], []))
        t_ts, t_sz, t_dir = t_data
        close_ts_ms, obs_ms = meta_by_mkt.get(mt, (None, None))

        # Precompute O(1) prefix sums for trailing 60s BBO volatility & update counts
        n_b = len(b_ts)
        pref_b_sq = [0.0] * (n_b + 1)
        seg_first_idx: dict[int, int] = {}
        invalid_prefix = [0]
        last_invalid = [-1]
        for i in range(n_b):
            invalid_prefix.append(invalid_prefix[-1] + int(not b_valid[i]))
            last_invalid.append(i if not b_valid[i] else last_invalid[-1])
            seg_i = b_seg[i]
            if seg_i not in seg_first_idx:
                seg_first_idx[seg_i] = i
            if i > 0 and b_seg[i - 1] == seg_i and b_valid[i] and b_valid[i - 1]:
                d_m = b_mid[i] - b_mid[i - 1]
                pref_b_sq[i + 1] = pref_b_sq[i] + d_m * d_m
            else:
                pref_b_sq[i + 1] = pref_b_sq[i]

        # Precompute cumulative trade sums per market for O(log N) window queries
        n_t = len(t_ts)
        pref_sz = [0.0] * (n_t + 1)
        pref_signed_sz = [0.0] * (n_t + 1)
        pref_signed_cnt = [0] * (n_t + 1)
        for i in range(n_t):
            pref_sz[i + 1] = pref_sz[i] + t_sz[i]
            pref_signed_sz[i + 1] = pref_signed_sz[i] + t_dir[i] * t_sz[i]
            pref_signed_cnt[i + 1] = pref_signed_cnt[i] + t_dir[i]

        for r in grp.iter_rows(named=True):
            trade_ts = int(r["ts_ms"])
            # Decision cutoff: strictly < trade_ts (or <= trade_ts - decision_lag_ms when lag > 0)
            if decision_lag_ms <= 0:
                b_idx = bisect.bisect_left(b_ts, trade_ts) - 1
                t_hi = bisect.bisect_left(t_ts, trade_ts)
                cutoff_ms = trade_ts - 1
            else:
                cutoff_ms = trade_ts - decision_lag_ms
                b_idx = bisect.bisect_right(b_ts, cutoff_ms) - 1
                t_hi = bisect.bisect_right(t_ts, cutoff_ms)

            if b_idx < 0:
                continue

            fill_idx = bisect.bisect_left(b_ts, trade_ts) - 1
            if (
                not b_valid[b_idx]
                or b_mid[b_idx] is None
                or b_end[b_idx] is None
                or trade_ts >= b_end[b_idx]
                or fill_idx < b_idx
                or b_seg[fill_idx] != b_seg[b_idx]
                or invalid_prefix[fill_idx + 1] != invalid_prefix[b_idx + 1]
            ):
                continue

            seg = b_seg[b_idx]
            history_start = max(seg_first_idx[seg], last_invalid[b_idx + 1] + 1)
            m_t = b_mid[b_idx]
            yb = b_bid[b_idx]
            ya = b_ask[b_idx]
            bd = b_bd[b_idx]
            ad = b_ad[b_idx]
            spread = ya - yb
            tot_d = bd + ad
            imb = ((bd - ad) / tot_d) if tot_d > 0 else 0.0
            micro = ((ya * bd + yb * ad) / tot_d) if tot_d > 0 else m_t
            age_ms = max(trade_ts - b_ts[b_idx], 0)

            quote_side = -int(r["taker_direction"])  # +1 maker bid, -1 maker ask
            maker_depth = bd if quote_side == 1 else ad
            opp_depth = ad if quote_side == 1 else bd

            # Trailing 5s and 30s midpoint in same segment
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

            # Trailing 60s volatility in same segment (O(1) via prefix sums)
            idx_60s_lo = bisect.bisect_left(b_ts, cutoff_ms - 60_000)
            seg_lo = max(idx_60s_lo, history_start)
            n_updates = max(b_idx - seg_lo + 1, 0)
            if n_updates >= 2:
                sq_diffs = pref_b_sq[b_idx + 1] - pref_b_sq[seg_lo + 1]
                vol_60s = math.sqrt(max(sq_diffs, 0.0) / (n_updates - 1))
            else:
                vol_60s = 0.0

            # Trailing 30s trade activity strictly before cutoff
            t_lo = bisect.bisect_left(t_ts, max(cutoff_ms - 30_000, b_ts[history_start] + 1))
            t_lo = min(t_lo, t_hi)
            prior_cnt = t_hi - t_lo
            prior_vol = pref_sz[t_hi] - pref_sz[t_lo]
            prior_svol = pref_signed_sz[t_hi] - pref_signed_sz[t_lo]
            prior_scnt = pref_signed_cnt[t_hi] - pref_signed_cnt[t_lo]

            # Point-in-time close time
            if close_ts_ms is not None and obs_ms is not None and obs_ms <= cutoff_ms and close_ts_ms >= trade_ts:
                ttc = (close_ts_ms - trade_ts) / 1000.0
                has_ttc = 1.0
            else:
                ttc = float("nan")
                has_ttc = 0.0

            series = r["series_ticker"]
            out_rows.append(
                {
                    "date_utc": r["date_utc"],
                    "trade_id": r["trade_id"],
                    "market_ticker": mt,
                    "series_ticker": series,
                    "ts_ms": trade_ts,
                    "size_contracts": float(r["size_contracts"]),
                    "es_cents": float(r["es_cents"]),
                    "as_30s_cents": float(r["as_30s_cents"]),
                    "rs_30s_cents": float(r["rs_30s_cents"]),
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
                    "is_15m_series": 1.0 if series.endswith("15M") else 0.0,
                }
            )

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
