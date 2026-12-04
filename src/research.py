"""Phase C empirical research: coverage inventory, block-bootstrapped markouts, and charts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from batch import SCHEMA_VERSION


def cluster_bootstrap_mean(
    values: np.ndarray,
    clusters: np.ndarray,
    weights: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute mean, cluster-bootstrap SE, and 95% percentile CI."""
    n = len(values)
    if n == 0:
        return {"mean": float("nan"), "se": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n_clusters": 0}

    if weights is None:
        w = np.ones(n, dtype=float)
    else:
        w = weights.astype(float)

    # Aggregate sums per cluster for O(n_clusters * n_boot) exact fast bootstrap
    uniq, inv = np.unique(clusters, return_inverse=True)
    k = len(uniq)
    c_wsum = np.bincount(inv, weights=w, minlength=k)
    c_vwsum = np.bincount(inv, weights=values * w, minlength=k)
    tot_w = float(c_wsum.sum())
    point_mean = float(c_vwsum.sum() / tot_w) if tot_w > 0 else float("nan")

    if k < 2:
        return {"mean": point_mean, "se": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n_clusters": int(k)}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(n_boot, k))
    boot_num = c_vwsum[idx].sum(axis=1)
    boot_den = c_wsum[idx].sum(axis=1)
    valid = boot_den > 0
    boot_means = boot_num[valid] / boot_den[valid]
    return {
        "mean": point_mean,
        "se": float(np.std(boot_means, ddof=1)),
        "ci_low": float(np.percentile(boot_means, 2.5)),
        "ci_high": float(np.percentile(boot_means, 97.5)),
        "n_clusters": int(k),
    }


def load_partitioned_markouts(processed_dir: Path, dates: Sequence[str]) -> pl.DataFrame:
    """Load fills_with_markouts Parquet partitions for the specified UTC dates."""
    paths = [
        processed_dir / "fills_with_markouts" / f"date={d}" / "data.parquet"
        for d in dates
    ]
    existing = [p for p in paths if p.exists()]
    if not existing:
        raise FileNotFoundError(f"No fills_with_markouts Parquet partitions found under {processed_dir}")
    from batch import SCHEMA_VERSION

    frames = [pl.read_parquet(p) for p in existing]
    for path, frame in zip(existing, frames):
        if set(frame["schema_version"].unique().to_list()) != {SCHEMA_VERSION}:
            raise ValueError(f"Obsolete time basis in {path}; rebuild daily data first.")
    return pl.concat(frames, how="diagonal_relaxed")


def select_series_inventory(df: pl.DataFrame, min_valid_30s: int = 500, top_k: int = 8) -> tuple[list[dict], list[str]]:
    """Summarize series coverage on training data and pick recurring active series."""
    summary = (
        df.group_by("series_ticker")
        .agg(
            pl.len().alias("total_trades"),
            pl.col("date_utc").n_unique().alias("active_days"),
            pl.col("market_ticker").n_unique().alias("unique_markets"),
            pl.col("pretrade_valid").sum().alias("pretrade_valid_trades"),
            (pl.col("pretrade_valid") & pl.col("valid_30s")).sum().alias("valid_30s_trades"),
            (pl.col("pretrade_valid") & pl.col("valid_5s") & pl.col("valid_30s") & pl.col("valid_300s")).sum().alias("common_all_horizons"),
            pl.col("size_contracts").filter(pl.col("pretrade_valid") & pl.col("valid_30s")).sum().alias("valid_30s_contracts"),
            pl.col("es_cents").filter(pl.col("pretrade_valid") & pl.col("valid_30s")).mean().alias("es_30s_mean"),
            pl.col("as_30s_cents").filter(pl.col("pretrade_valid") & pl.col("valid_30s")).mean().alias("as_30s_mean"),
            pl.col("rs_30s_cents").filter(pl.col("pretrade_valid") & pl.col("valid_30s")).mean().alias("rs_30s_mean"),
        )
        .sort("valid_30s_trades", descending=True)
    )
    rows = summary.to_dicts()
    eligible = [r for r in rows if r["valid_30s_trades"] >= min_valid_30s and r["active_days"] >= 5]
    chosen = [r["series_ticker"] for r in eligible[:top_k]]
    if len(chosen) < min(top_k, len(rows)):
        for r in rows:
            if r["series_ticker"] not in chosen:
                chosen.append(r["series_ticker"])
            if len(chosen) >= top_k:
                break
    return rows, chosen


def compute_series_table(df: pl.DataFrame, series_list: Sequence[str]) -> list[dict]:
    """Compute trade-weighted and contract-weighted ES/AS/RS with cluster-bootstrap SE/CI."""
    out: list[dict] = []
    groups = [("ALL_SERIES", df)] + [(s, df.filter(pl.col("series_ticker") == s)) for s in series_list]
    for name, sub in groups:
        for h in (5, 30, 300):
            valid_df = sub.filter(pl.col("pretrade_valid") & pl.col(f"valid_{h}s"))
            if valid_df.height == 0:
                continue
            clusters = (valid_df["date_utc"] + "|" + valid_df["market_ticker"]).to_numpy()
            w = valid_df["size_contracts"].to_numpy()
            es = valid_df["es_cents"].to_numpy()
            as_v = valid_df[f"as_{h}s_cents"].to_numpy()
            rs_v = valid_df[f"rs_{h}s_cents"].to_numpy()
            out.append(
                {
                    "series": name,
                    "horizon_s": h,
                    "n_trades": valid_df.height,
                    "total_contracts": float(w.sum()),
                    "es_tw": cluster_bootstrap_mean(es, clusters),
                    "as_tw": cluster_bootstrap_mean(as_v, clusters),
                    "rs_tw": cluster_bootstrap_mean(rs_v, clusters),
                    "es_cw": cluster_bootstrap_mean(es, clusters, weights=w),
                    "as_cw": cluster_bootstrap_mean(as_v, clusters, weights=w),
                    "rs_cw": cluster_bootstrap_mean(rs_v, clusters, weights=w),
                }
            )
    return out


def plot_spread_decomp(series_stats: list[dict], series_list: Sequence[str], date_label: str, out_path: Path) -> None:
    """Chart 1: 30s spread decomposition (ES, AS, RS) across chosen series with 95% cluster CIs."""
    rows_30 = [r for r in series_stats if r["horizon_s"] == 30 and r["series"] in series_list]
    rows_30.sort(key=lambda r: r["rs_tw"]["mean"])
    labels = [f"{r['series']}\n(n={r['n_trades']:,}, k={r['rs_tw']['n_clusters']})" for r in rows_30]
    y = np.arange(len(rows_30))

    fig, axes = plt.subplots(1, 2, figsize=(13, max(4.8, 0.55 * len(rows_30) + 1.5)), dpi=150, sharey=True)

    # Left: ES vs AS
    ax = axes[0]
    es_m = [r["es_tw"]["mean"] for r in rows_30]
    as_m = [r["as_tw"]["mean"] for r in rows_30]
    es_err = [[r["es_tw"]["mean"] - r["es_tw"]["ci_low"] for r in rows_30], [r["es_tw"]["ci_high"] - r["es_tw"]["mean"] for r in rows_30]]
    as_err = [[r["as_tw"]["mean"] - r["as_tw"]["ci_low"] for r in rows_30], [r["as_tw"]["ci_high"] - r["as_tw"]["mean"] for r in rows_30]]
    h_bar = 0.35
    ax.axvline(0, color="#666666", linestyle="--", linewidth=0.9)
    ax.barh(y + h_bar / 2, es_m, h_bar, xerr=es_err, capsize=3, label="Effective Spread (ES)", color="#2b6cb0", alpha=0.9)
    ax.barh(y - h_bar / 2, as_m, h_bar, xerr=as_err, capsize=3, label="Adverse Selection (AS 30s)", color="#c53030", alpha=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("Cents per contract (one-way, pre-fee)")
    ax.set_title("Effective Spread vs. 30s Adverse Selection")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="x", alpha=0.25)

    # Right: RS trade-weighted & contract-weighted
    ax2 = axes[1]
    rs_tw = [r["rs_tw"]["mean"] for r in rows_30]
    rs_cw = [r["rs_cw"]["mean"] for r in rows_30]
    rs_err = [[r["rs_tw"]["mean"] - r["rs_tw"]["ci_low"] for r in rows_30], [r["rs_tw"]["ci_high"] - r["rs_tw"]["mean"] for r in rows_30]]
    ax2.axvline(0, color="#666666", linestyle="--", linewidth=0.9)
    ax2.barh(y, rs_tw, 0.5, xerr=rs_err, capsize=3, label="Realized Spread (Trade-wtd, 95% cluster CI)", color="#2f855a", alpha=0.88)
    ax2.scatter(rs_cw, y, color="#1a202c", marker="D", s=32, zorder=5, label="Contract-weighted mean")
    ax2.set_xlabel("Cents per contract (one-way, pre-fee)")
    ax2.set_title("30s Realized Spread (RS = ES - AS)")
    ax2.legend(fontsize=8, loc="lower right")
    ax2.grid(axis="x", alpha=0.25)

    fig.suptitle(
        f"Kalshi Liquidity Spread Decomposition by Series — 30s Horizon ({date_label} UTC Training Set)\n"
        f"Error bars: 95% cluster-bootstrap CI by (UTC date, market); k = independent market-days",
        fontsize=10.5,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_markout_curves(df: pl.DataFrame, series_list: Sequence[str], date_label: str, out_path: Path) -> None:
    """Chart 2: Markout curves (5s, 30s, 300s) on common valid sample vs spread regimes."""
    common = df.filter(
        pl.col("pretrade_valid")
        & pl.col("valid_5s")
        & pl.col("valid_30s")
        & pl.col("valid_300s")
        & pl.col("series_ticker").is_in(list(series_list))
    )
    horizons = [5, 30, 300]
    x = np.arange(len(horizons))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5), dpi=150)

    # Panel A: By top series on common valid sample
    ax = axes[0]
    ax.axhline(0, color="#666666", linestyle="--", linewidth=0.9)
    for s in series_list[:6]:
        sub = common.filter(pl.col("series_ticker") == s)
        if sub.height < 50:
            continue
        rs_means = [float(sub[f"rs_{h}s_cents"].mean()) for h in horizons]
        ax.plot(x, rs_means, marker="o", linewidth=2, label=f"{s} (n={sub.height:,})")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{h}s" for h in horizons])
    ax.set_ylabel("Mean Realized Spread RS (cents/contract)")
    ax.set_title("RS Markout Curve by Series (Common Sample)")
    ax.legend(fontsize=7.5, loc="best")
    ax.grid(alpha=0.25)

    # Panel B: By pre-trade spread regime across ALL valid common trades
    ax2 = axes[1]
    all_common = df.filter(pl.col("pretrade_valid") & pl.col("valid_5s") & pl.col("valid_30s") & pl.col("valid_300s"))
    regimes = [
        ("Tight (<= 1c)", pl.col("pretrade_spread_cents") <= 1.0),
        ("Medium (1-3c)", (pl.col("pretrade_spread_cents") > 1.0) & (pl.col("pretrade_spread_cents") <= 3.0)),
        ("Wide (> 3c)", pl.col("pretrade_spread_cents") > 3.0),
    ]
    ax2.axhline(0, color="#666666", linestyle="--", linewidth=0.9)
    for label, cond in regimes:
        sub = all_common.filter(cond)
        if sub.height < 20:
            continue
        as_means = [float(sub[f"as_{h}s_cents"].mean()) for h in horizons]
        rs_means = [float(sub[f"rs_{h}s_cents"].mean()) for h in horizons]
        ax2.plot(x, as_means, marker="s", linestyle="--", linewidth=1.8, label=f"{label} AS (n={sub.height:,})")
        ax2.plot(x, rs_means, marker="o", linewidth=2.0, label=f"{label} RS")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{h}s" for h in horizons])
    ax2.set_ylabel("Cents per contract (trade-weighted)")
    ax2.set_title("AS & RS Curves by Pre-Trade Spread Regime")
    ax2.legend(fontsize=7.5, loc="best")
    ax2.grid(alpha=0.25)

    fig.suptitle(
        f"Post-Fill Markout Curves — Common Valid Sample Across 5s / 30s / 300s ({date_label} UTC)\n"
        f"Common sample holds fill composition fixed across horizons; pre-fee cents per contract",
        fontsize=10.5,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_state_dependence(df: pl.DataFrame, date_label: str, out_path: Path) -> dict:
    """Chart 3: State dependence of 30s AS and RS by spread, depth imbalance, and midpoint."""
    v30 = df.filter(pl.col("pretrade_valid") & pl.col("valid_30s"))
    v30 = v30.with_columns(
        # Aligned imbalance from the passive maker's filled side vs opposite side:
        # When d=+1 (taker hits ask), maker is on ask; maker-side depth ratio = (ask - bid)/(ask + bid) = -imbalance
        (-pl.col("taker_direction") * pl.col("pretrade_imbalance")).alias("maker_side_imbalance"),
    )

    def bucket_stats(frame: pl.DataFrame, col_expr: pl.Expr, labels_order: list[str]) -> list[dict]:
        tagged = frame.with_columns(col_expr.alias("bucket"))
        res = []
        for b in labels_order:
            sub = tagged.filter(pl.col("bucket") == b)
            if sub.height == 0:
                continue
            cl = (sub["date_utc"] + "|" + sub["market_ticker"]).to_numpy()
            es_s = cluster_bootstrap_mean(sub["es_cents"].to_numpy(), cl, n_boot=500)
            as_s = cluster_bootstrap_mean(sub["as_30s_cents"].to_numpy(), cl, n_boot=500)
            rs_s = cluster_bootstrap_mean(sub["rs_30s_cents"].to_numpy(), cl, n_boot=500)
            res.append({"bucket": b, "n": sub.height, "es": es_s, "as": as_s, "rs": rs_s})
        return res

    spread_expr = (
        pl.when(pl.col("pretrade_spread_cents") <= 1.0).then(pl.lit("<=1c"))
        .when(pl.col("pretrade_spread_cents") <= 2.0).then(pl.lit("1-2c"))
        .when(pl.col("pretrade_spread_cents") <= 5.0).then(pl.lit("2-5c"))
        .otherwise(pl.lit(">5c"))
    )
    mid_expr = (
        pl.when((pl.col("pretrade_mid_cents") < 15.0) | (pl.col("pretrade_mid_cents") > 85.0)).then(pl.lit("Tail (<15 or >85c)"))
        .when((pl.col("pretrade_mid_cents") < 35.0) | (pl.col("pretrade_mid_cents") > 65.0)).then(pl.lit("Mid-Tail (15-35/65-85)"))
        .otherwise(pl.lit("Center (35-65c)"))
    )
    imb_expr = (
        pl.when(pl.col("maker_side_imbalance") < -0.33).then(pl.lit("Heavy Opp. Book (<-0.33)"))
        .when(pl.col("maker_side_imbalance") <= 0.33).then(pl.lit("Balanced (-0.33..0.33)"))
        .otherwise(pl.lit("Heavy Maker Side (>0.33)"))
    )

    s_stats = bucket_stats(v30, spread_expr, ["<=1c", "1-2c", "2-5c", ">5c"])
    m_stats = bucket_stats(v30, mid_expr, ["Tail (<15 or >85c)", "Mid-Tail (15-35/65-85)", "Center (35-65c)"])
    i_stats = bucket_stats(v30.filter(pl.col("maker_side_imbalance").is_not_null()), imb_expr, ["Heavy Opp. Book (<-0.33)", "Balanced (-0.33..0.33)", "Heavy Maker Side (>0.33)"])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=150)
    for ax, st_list, title in (
        (axes[0], s_stats, "By Pre-Trade Spread"),
        (axes[1], m_stats, "By Midpoint Price Bucket"),
        (axes[2], i_stats, "By Maker-Aligned Depth Imbalance"),
    ):
        x = np.arange(len(st_list))
        w = 0.35
        as_m = [r["as"]["mean"] for r in st_list]
        rs_m = [r["rs"]["mean"] for r in st_list]
        as_err = [[r["as"]["mean"] - r["as"]["ci_low"] for r in st_list], [r["as"]["ci_high"] - r["as"]["mean"] for r in st_list]]
        rs_err = [[r["rs"]["mean"] - r["rs"]["ci_low"] for r in st_list], [r["rs"]["ci_high"] - r["rs"]["mean"] for r in st_list]]
        ax.axhline(0, color="#666666", linestyle="--", linewidth=0.9)
        ax.bar(x - w / 2, as_m, w, yerr=as_err, capsize=3, label="AS (30s)", color="#c53030", alpha=0.9)
        ax.bar(x + w / 2, rs_m, w, yerr=rs_err, capsize=3, label="RS (30s)", color="#2f855a", alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{r['bucket']}\n(n={r['n']:,})" for r in st_list], fontsize=8)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Cents per contract (one-way, pre-fee)")

    fig.suptitle(
        f"State Dependence of 30s Adverse Selection & Realized Spread ({date_label} UTC Training Set)\n"
        f"Error bars: 95% cluster-bootstrap CI by (UTC date, market)",
        fontsize=10.5,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return {"spread_buckets": s_stats, "midpoint_buckets": m_stats, "imbalance_buckets": i_stats}


def plot_quality_coverage(df: pl.DataFrame, day_summaries: list[dict], date_label: str, out_path: Path) -> None:
    """Chart 4: Daily trade counts, exclusion reasons, and ticker validation agreement."""
    daily = (
        df.group_by("date_utc")
        .agg(
            pl.len().alias("total"),
            (pl.col("pretrade_valid") & pl.col("valid_30s")).sum().alias("valid_30s"),
            (pl.col("pretrade_valid") & ~pl.col("valid_30s")).sum().alias("pretrade_only"),
            (~pl.col("pretrade_valid")).sum().alias("invalid_pretrade"),
        )
        .sort("date_utc")
    )
    dates = daily["date_utc"].to_list()
    x = np.arange(len(dates))
    v30 = daily["valid_30s"].to_numpy()
    pre_only = daily["pretrade_only"].to_numpy()
    inv = daily["invalid_pretrade"].to_numpy()

    fig, axes = plt.subplots(2, 1, figsize=(13, 7), dpi=150, sharex=True)
    ax = axes[0]
    ax.bar(x, v30, label="Valid pretrade + 30s horizon", color="#2f855a", alpha=0.9)
    ax.bar(x, pre_only, bottom=v30, label="Valid pretrade, missing 30s horizon", color="#d69e2e", alpha=0.9)
    ax.bar(x, inv, bottom=v30 + pre_only, label="Invalid/missing pretrade book", color="#c53030", alpha=0.9)
    ax.set_ylabel("Trades per UTC day")
    ax.set_title("Daily Trade Coverage & Horizon Exclusions")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    ax2 = axes[1]
    rates_by_date = {s["date_utc"]: (s["ticker_validation"]["match_rate"] or 0.0) * 100.0 for s in day_summaries}
    rates = [rates_by_date.get(d, float("nan")) for d in dates]
    ax2.plot(x, rates, marker="o", color="#2b6cb0", linewidth=2)
    finite_rates = [r for r in rates if np.isfinite(r)]
    ax2.set_ylim(max(0.0, min(finite_rates) - 0.5) if finite_rates else 0.0, 100.02)
    ax2.set_ylabel("Ticker feed match (%)")
    ax2.set_title("Daily Receipt-Time Reconstruction Agreement vs. Kalshi Ticker Feed")
    ax2.set_xticks(x)
    ax2.set_xticklabels([d[5:] for d in dates], rotation=45, ha="right", fontsize=8)
    ax2.grid(alpha=0.25)

    fig.suptitle(f"Dataset Quality, Coverage & Missingness Audit ({date_label} UTC Training Set)", fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def run_phase_c(
    start: str,
    end: str,
    processed_dir: Path,
    results_dir: Path,
) -> dict:
    from batch import _iter_dates

    dates = _iter_dates(start, end)
    df = load_partitioned_markouts(processed_dir, dates)
    series_rows, chosen_series = select_series_inventory(df)
    series_stats = compute_series_table(df, chosen_series)

    date_label = f"{start} to {end}"
    plot_spread_decomp(series_stats, chosen_series, date_label, results_dir / "phase_c_spread_decomp_by_series.png")
    plot_markout_curves(df, chosen_series, date_label, results_dir / "phase_c_markout_curves.png")
    state_stats = plot_state_dependence(df, date_label, results_dir / "phase_c_state_dependence.png")

    day_summaries = []
    for d in dates:
        p = results_dir / f"day_summary_{d}.json"
        if p.exists():
            day_summaries.append(json.loads(p.read_text(encoding="utf-8")))
    plot_quality_coverage(df, day_summaries, date_label, results_dir / "phase_c_quality_coverage.png")

    exclusion_counts = df.group_by("exclusion_reason").len().sort("len", descending=True).to_dicts()
    horizon30_reasons = df.filter(pl.col("pretrade_valid")).group_by("reason_30s").len().sort("len", descending=True).to_dicts()

    report = {
        "schema_version": SCHEMA_VERSION,
        "time_basis": "collector receipt milliseconds",
        "train_range": {"start": start, "end": end, "n_days": len(dates)},
        "total_trades": df.height,
        "pretrade_valid_trades": int(df["pretrade_valid"].sum()),
        "valid_30s_trades": int((df["pretrade_valid"] & df["valid_30s"]).sum()),
        "frozen_series": chosen_series,
        "series_inventory_top25": series_rows[:25],
        "series_markout_stats": series_stats,
        "state_dependence": state_stats,
        "exclusion_counts": exclusion_counts,
        "horizon30_reasons": horizon30_reasons,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "phase_c_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase C empirical research analysis.")
    parser.add_argument("--start", default="2026-10-13")
    parser.add_argument("--end", default="2026-11-06")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    report = run_phase_c(args.start, args.end, args.processed_dir, args.results_dir)
    print(f"Total trades: {report['total_trades']:,} | Valid 30s: {report['valid_30s_trades']:,}")
    print("Frozen top series:", report["frozen_series"])


if __name__ == "__main__":
    main()
