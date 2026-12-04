"""Per-series adverse-selection cost tables, net of Kalshi fees.

Pools every expiring market of a series (e.g. all KXBTC15M contracts) and reports, per horizon,
the maker-side spread decomposition and net edge from ``accounting.add_fill_accounting``:

    ES (effective half-spread), AS_h (markout), RS_h = ES - AS_h, maker fee, net RS_h = RS_h - fee

Uncertainty is a cluster bootstrap over (date, market) clusters, reusing ``research.cluster_bootstrap_mean``.
All fee and edge math comes from ``accounting.py``; nothing here recomputes it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import polars.selectors  # noqa: F401

from accounting import (
    FEE_SCHEDULE_EFFECTIVE,
    OFFICIAL_SCHEDULE,
    STRESS_MAKER_SCHEDULE,
    FeeSchedule,
    add_fill_accounting,
)
from research import cluster_bootstrap_mean, load_partitioned_markouts

HORIZONS_SEC: tuple[int, ...] = (5, 30, 300)
LOW_SAMPLE_MIN_TRADES = 500
LOW_SAMPLE_MIN_DAYS = 5

_METRICS = ("es", "as", "rs", "maker_fee", "maker_fee_stress", "net_rs", "net_rs_stress")


def _metric_col(metric: str, h: int) -> str:
    return {
        "es": "es_cents",
        "as": f"as_{h}s_cents",
        "rs": f"rs_{h}s_cents",
        "maker_fee": "maker_fee_cents",
        "maker_fee_stress": "maker_fee_stress_cents",
        "net_rs": f"net_rs_{h}s_cents",
        "net_rs_stress": f"net_rs_{h}s_stress_cents",
    }[metric]


def compute_cost_table(
    df: pl.DataFrame,
    horizons_sec: Sequence[int] = HORIZONS_SEC,
    schedule: FeeSchedule = OFFICIAL_SCHEDULE,
    stress_schedule: FeeSchedule = STRESS_MAKER_SCHEDULE,
    min_trades: int = LOW_SAMPLE_MIN_TRADES,
    min_days: int = LOW_SAMPLE_MIN_DAYS,
    n_boot: int = 1000,
) -> pl.DataFrame:
    """One row per (series, horizon), plus an ``ALL_SERIES`` pooled row per horizon.

    Every series is included. ``low_sample`` is true when the series has fewer than ``min_trades``
    valid fills at that horizon or trades on fewer than ``min_days`` days. Means are reported both
    trade-weighted (``_tw``) and contract-weighted (``_cw``), with cluster-bootstrap SE and 95% CI.
    """
    acc = add_fill_accounting(df, horizons_sec=horizons_sec, schedule=schedule, stress_schedule=stress_schedule)
    assert isinstance(acc, pl.DataFrame)
    base = acc.filter(pl.col("pretrade_valid"))
    series_list = sorted(base["series_ticker"].unique().to_list())

    rows: list[dict] = []
    for name in ["ALL_SERIES", *series_list]:
        sub = base if name == "ALL_SERIES" else base.filter(pl.col("series_ticker") == name)
        for h in horizons_sec:
            v = sub.filter(pl.col(f"valid_{h}s") & pl.col("maker_fee_cents").is_not_null())
            if v.height == 0:
                continue
            clusters = (v["date_utc"] + "|" + v["market_ticker"]).to_numpy()
            w = v["size_contracts"].to_numpy()
            n_days = v["date_utc"].n_unique()
            row: dict = {
                "series": name,
                "horizon_s": h,
                "n_trades": v.height,
                "total_contracts": float(w.sum()),
                "n_markets": v["market_ticker"].n_unique(),
                "n_days": n_days,
                "low_sample": name != "ALL_SERIES" and (v.height < min_trades or n_days < min_days),
                "official_maker_multiplier": (
                    None if name == "ALL_SERIES" else schedule.multiplier(name, "maker")
                ),
            }
            for metric in _METRICS:
                vals = v[_metric_col(metric, h)].to_numpy().astype(float)
                for tag, weights in (("tw", None), ("cw", w)):
                    r = cluster_bootstrap_mean(vals, clusters, weights=weights, n_boot=n_boot)
                    row[f"{metric}_{tag}"] = r["mean"]
                    row[f"{metric}_{tag}_se"] = r["se"]
                    row[f"{metric}_{tag}_ci_low"] = r["ci_low"]
                    row[f"{metric}_{tag}_ci_high"] = r["ci_high"]
            row["n_clusters"] = int(len(np.unique(clusters)))
            rows.append(row)
    return pl.DataFrame(rows).sort(["horizon_s", "series"])


def plot_net_edge(table: pl.DataFrame, horizon_s: int, date_label: str, out_path: Path, top_n: int = 25) -> None:
    """Dot-and-CI chart of contract-weighted net RS per series at one horizon (official fees)."""
    t = (
        table.filter((pl.col("horizon_s") == horizon_s) & (pl.col("series") != "ALL_SERIES"))
        .sort("n_trades", descending=True)
        .head(top_n)
        .sort("net_rs_cw")
    )
    if t.height == 0:
        return
    fig, ax = plt.subplots(figsize=(9, max(3.0, 0.32 * t.height + 1.5)))
    y = np.arange(t.height)
    mean = t["net_rs_cw"].to_numpy()
    lo = t["net_rs_cw_ci_low"].to_numpy().astype(float)
    hi = t["net_rs_cw_ci_high"].to_numpy().astype(float)
    low = t["low_sample"].to_numpy()
    lo = np.where(np.isfinite(lo), lo, mean)  # single-cluster series have no CI
    hi = np.where(np.isfinite(hi), hi, mean)
    for i in range(t.height):
        color = "#9aa0a6" if low[i] else "#2a6fdb"
        ax.plot([lo[i], hi[i]], [y[i], y[i]], color=color, lw=2, solid_capstyle="round")
        ax.plot(mean[i], y[i], "o", color=color, ms=7, mec="white", mew=1.5)
    labels = [f"{s}  (n={n:,})" for s, n in zip(t["series"], t["n_trades"])]
    ax.set_yticks(y, labels, fontsize=8)
    ax.axvline(0, color="#444", lw=1)
    ax.grid(axis="x", color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel(f"Net realized spread at {horizon_s}s, cents per contract (contract-weighted, after maker fee)")
    ax.set_title(f"Maker net edge by series, {date_label}", loc="left", fontsize=11)
    fig.text(
        0.01,
        0.005,
        f"95% cluster-bootstrap CI by date x market. Gray = low sample (<{LOW_SAMPLE_MIN_TRADES} fills or "
        f"<{LOW_SAMPLE_MIN_DAYS} days). Kalshi fee schedule eff. {FEE_SCHEDULE_EFFECTIVE}. Mark-to-mid proxy, not cash P&L.",
        fontsize=7,
        color="#555",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_cost_tables(
    start: str,
    end: str,
    processed_dir: Path,
    results_dir: Path,
    label: str,
    n_boot: int = 1000,
) -> pl.DataFrame:
    from batch import _iter_dates

    dates = _iter_dates(start, end)
    df = load_partitioned_markouts(processed_dir, dates)
    table = compute_cost_table(df, n_boot=n_boot)
    results_dir.mkdir(parents=True, exist_ok=True)
    stem = f"cost_tables_{label}"
    table.with_columns(pl.selectors.float().round(4)).write_csv(results_dir / f"{stem}.csv")
    from batch import SCHEMA_VERSION
    from accounting import FEE_ROUNDING_NOTE

    meta = {
        "schema_version": SCHEMA_VERSION,
        "fee_rounding_limitation": FEE_ROUNDING_NOTE,
        "date_range": [start, end],
        "n_days": len(dates),
        "fee_schedule_effective": FEE_SCHEDULE_EFFECTIVE,
        "maker_fee": "official per-series multipliers; *_stress columns charge 0.0175*P*(1-P) to every series",
        "fee_rounding": "rounded up to the centicent ($0.0001) per trade print, then divided by contracts",
        "incentive_credit": "0 for observed fills (LIP pays resting orders, not fills)",
        "low_sample_rule": f"<{LOW_SAMPLE_MIN_TRADES} valid fills at the horizon or <{LOW_SAMPLE_MIN_DAYS} days",
        "uncertainty": "cluster bootstrap over date x market, 95% percentile CI",
        "csv": f"{stem}.csv (every series, all columns)",
        "rows_not_low_sample": table.filter(~pl.col("low_sample")).to_dicts(),
    }
    (results_dir / f"{stem}.json").write_text(json.dumps(meta, indent=2, default=float), encoding="utf-8")
    plot_net_edge(table, 30, f"{start} to {end}", results_dir / f"{stem}_net_edge_30s.png")
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description="Build per-series net-of-fee adverse-selection cost tables.")
    parser.add_argument("--start", default="2026-10-13")
    parser.add_argument("--end", default="2026-11-06")
    parser.add_argument("--label", default="train", help="Suffix for output files, e.g. train or full")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()

    table = run_cost_tables(args.start, args.end, args.processed_dir, args.results_dir, args.label, args.n_boot)
    view = table.filter(pl.col("horizon_s") == 30).sort("n_trades", descending=True).head(20)
    print(
        view.select(
            "series", "n_trades", "low_sample", "es_cw", "as_cw", "rs_cw", "maker_fee_cw", "net_rs_cw", "net_rs_stress_cw"
        )
    )


if __name__ == "__main__":
    main()
