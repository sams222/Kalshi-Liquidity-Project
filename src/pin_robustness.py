"""Robustness checks for the cross-series PIN vs markout relationship.

In-sample finding (Oct 13 - Nov 22): series with higher PIN have lower 30-second markouts
(Spearman -0.39, p = 0.02, 37 series). Checks:

1. Controls: partial rank correlation and OLS (HC1 standard errors) controlling for
   activity (log trades per market) and the mean quoted spread; repeat within crypto-only
   and within 15-minute series, so thin weather series cannot drive the result.
2. Horizons: 5 s, 30 s and 300 s.
3. Out of sample, no lookahead:
   a. PIN estimated on Oct 13 - Nov 6, markouts measured on Nov 7 - Nov 22.
   b. Fresh holdout (pre-specified before it was looked at): PIN estimated on Oct 13 - Nov 22,
      markouts measured on Nov 23 - Dec 2, 30 s horizon, one-sided test of the in-sample sign.
4. Multiple testing: every p-value computed here is listed and Holm- and Benjamini-Hochberg-adjusted.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import rankdata, spearmanr, t as t_dist

CRYPTO_ROOTS = ("BTC", "ETH", "SOL", "XRP", "DOGE", "BNB", "HYPE", "NEAR", "ZEC", "CRYPTOLEAD")
COMMODITY_ROOTS = ("GOLD", "SILVER", "WTI", "BRENT", "NATGAS", "COPPER", "PLATINUM", "PALLADIUM")


def category(series: str) -> str:
    root = series.removeprefix("KX")
    if any(root.startswith(c) for c in CRYPTO_ROOTS):
        return "crypto"
    if any(root.startswith(c) for c in COMMODITY_ROOTS):
        return "commodity"
    if root.startswith(("HIGH", "TEMP", "LOW", "RAIN", "SNOW")):
        return "weather"
    return "other"


def series_covariates(processed_dir: Path, dates: list[str]) -> pl.DataFrame:
    paths = [processed_dir / "fills_with_markouts" / f"date={d}" / "data.parquet" for d in dates]
    df = pl.concat(
        [pl.read_parquet(p, columns=["series_ticker", "market_ticker", "pretrade_valid", "pretrade_spread_cents"]) for p in paths if p.exists()]
    )
    return (
        df.group_by("series_ticker")
        .agg(
            (pl.len() / pl.col("market_ticker").n_unique()).log().alias("log_trades_per_market"),
            pl.col("pretrade_spread_cents").filter(pl.col("pretrade_valid")).mean().alias("mean_spread_cents"),
        )
        .rename({"series_ticker": "series"})
    )


def _ols_hc1(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """OLS with intercept; returns (coef, HC1 se, two-sided p) for the non-intercept columns."""
    X = np.column_stack([np.ones(len(y)), x])
    n, k = X.shape
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    resid = y - X @ beta
    meat = (X * resid[:, None] ** 2).T @ X
    cov = xtx_inv @ meat @ xtx_inv * n / (n - k)
    se = np.sqrt(np.diag(cov))
    p = 2 * t_dist.sf(np.abs(beta / se), df=n - k)
    return beta[1:], se[1:], p[1:]


def partial_spearman(x: np.ndarray, y: np.ndarray, controls: np.ndarray) -> tuple[float, float]:
    """Rank-based partial correlation: correlate residuals of ranks after regressing out ranked controls."""
    rx, ry = rankdata(x), rankdata(y)
    rc = np.column_stack([rankdata(c) for c in controls.T])
    C = np.column_stack([np.ones(len(x)), rc])
    ex = rx - C @ np.linalg.lstsq(C, rx, rcond=None)[0]
    ey = ry - C @ np.linalg.lstsq(C, ry, rcond=None)[0]
    r = float(np.corrcoef(ex, ey)[0, 1])
    dof = len(x) - 2 - rc.shape[1]
    tstat = r * np.sqrt(dof / max(1e-12, 1 - r * r))
    return r, float(2 * t_dist.sf(abs(tstat), dof))


def _merge(pin_csv: Path, cost_csv: Path, horizon: int, cov: pl.DataFrame) -> pl.DataFrame:
    pin = pl.read_csv(pin_csv).select("series", "pin")
    ct = pl.read_csv(cost_csv).filter(
        (pl.col("horizon_s") == horizon) & ~pl.col("low_sample") & (pl.col("series") != "ALL_SERIES")
    ).select("series", "as_cw")
    return pin.join(ct, on="series").join(cov, on="series").with_columns(
        pl.col("series").map_elements(category, return_dtype=pl.String).alias("category")
    ).drop_nulls()


def _tests(df: pl.DataFrame, label: str) -> list[dict]:
    out = []
    if df.height < 5:
        return [{"test": label, "n_series": df.height, "skipped": "fewer than 5 series"}]
    x, y = df["pin"].to_numpy(), df["as_cw"].to_numpy()
    rho, p = spearmanr(x, y)
    out.append({"test": f"{label}: Spearman", "n_series": df.height, "estimate": float(rho), "p": float(p)})
    ctrl = df.select("log_trades_per_market", "mean_spread_cents").to_numpy()
    if df.height >= 7:
        r, pp = partial_spearman(x, y, ctrl)
        out.append({"test": f"{label}: partial Spearman | activity, spread", "n_series": df.height, "estimate": r, "p": pp})
        b, se, pv = _ols_hc1(y, np.column_stack([x, ctrl]))
        out.append(
            {
                "test": f"{label}: OLS AS ~ PIN + activity + spread (PIN coef, cents per unit PIN)",
                "n_series": df.height,
                "estimate": float(b[0]),
                "se_hc1": float(se[0]),
                "p": float(pv[0]),
                "activity_coef": float(b[1]),
                "activity_p": float(pv[1]),
                "spread_coef": float(b[2]),
                "spread_p": float(pv[2]),
            }
        )
    return out


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def bh(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)[::-1]
    adj = np.empty(m)
    running = 1.0
    for rank_from_top, i in enumerate(order):
        rank = m - rank_from_top
        running = min(running, pvals[i] * m / rank)
        adj[i] = running
    return adj.tolist()


def run(results_dir: Path, processed_dir: Path) -> dict:
    from batch import _iter_dates

    cov_full = series_covariates(processed_dir, _iter_dates("2026-10-13", "2026-11-22"))
    cov_train = series_covariates(processed_dir, _iter_dates("2026-10-13", "2026-11-06"))
    tests: list[dict] = []

    # 1 + 2: in-sample, all horizons, subsets
    for h in (5, 30, 300):
        df = _merge(results_dir / "pin_full_series.csv", results_dir / "cost_tables_full.csv", h, cov_full)
        tests += _tests(df, f"in-sample {h}s, all series")
        tests += _tests(df.filter(pl.col("category") != "weather"), f"in-sample {h}s, excluding weather")
        tests += _tests(df.filter(pl.col("category") == "crypto"), f"in-sample {h}s, crypto only")
        tests += _tests(df.filter(pl.col("series").str.ends_with("15M")), f"in-sample {h}s, 15-minute only")

    # 3a: PIN Oct 13 - Nov 6 -> markouts Nov 7 - Nov 22
    for h in (5, 30, 300):
        df = _merge(results_dir / "pin_train_series.csv", results_dir / "cost_tables_holdout.csv", h, cov_train)
        tests += _tests(df, f"OOS Nov 7-22 {h}s, all series")

    # 3b: pre-specified fresh holdout, 30 s, one-sided in the in-sample (negative) direction
    fresh = _merge(results_dir / "pin_full_series.csv", results_dir / "cost_tables_fresh.csv", 30, cov_full)
    rho, p2 = spearmanr(fresh["pin"].to_numpy(), fresh["as_cw"].to_numpy())
    p1 = float(p2 / 2 if rho < 0 else 1 - p2 / 2)
    primary = {
        "test": "PRIMARY fresh holdout Nov 23-Dec 2, 30s: Spearman (one-sided, negative)",
        "n_series": fresh.height,
        "estimate": float(rho),
        "p": p1,
    }
    tests.append(primary)
    tests += [t for t in _tests(fresh, "fresh holdout 30s, all series") if "Spearman" not in t["test"] or "partial" in t["test"]]
    tests += _tests(fresh.filter(pl.col("category") != "weather"), "fresh holdout 30s, excluding weather")

    valid = [t for t in tests if "p" in t]
    pv = [t["p"] for t in valid]
    for t, h_adj, b_adj in zip(valid, holm(pv), bh(pv)):
        t["p_holm"] = h_adj
        t["p_bh"] = b_adj
    report = {
        "n_tests": len(valid),
        "primary_fresh_holdout": primary,
        "tests": tests,
        "notes": [
            "Each series is one observation; markouts are contract-weighted 30s/5s/300s AS from the cost tables (low-sample series excluded).",
            "Activity = log trades per market; spread = mean pre-trade quoted spread, both over the PIN estimation window.",
            "Fresh holdout Nov 23 - Dec 2 was processed after the in-sample finding and its test was specified before computing it.",
        ],
    }
    (results_dir / "pin_robustness.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Robustness checks for PIN vs markouts across series.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    rep = run(args.results_dir, args.processed_dir)
    fresh = fresh_outcome_test(args.processed_dir, args.results_dir)
    print("fresh outcome test:", json.dumps({k: v for k, v in fresh.items()}, default=float))
    for t in rep["tests"]:
        if "p" in t:
            print(f"{t['test'][:78]:78s} n={t['n_series']:3d} est={t['estimate']:+.3f} p={t['p']:.3f} holm={t['p_holm']:.3f} bh={t['p_bh']:.3f}")
        else:
            print(f"{t['test'][:78]:78s} n={t['n_series']:3d} SKIPPED")



def fresh_outcome_test(processed_dir: Path, results_dir: Path) -> dict:
    """Settlement test on the fresh holdout with PIN parameters frozen from Oct 13 - Nov 22.

    Pre-specified: coefficient on the news score in the open-price logistic regression is
    positive (one-sided). Parameters are not refitted on holdout data.
    """
    from batch import _iter_dates
    from pin import PINFit, build_market_panel, news_posterior, outcome_test

    params = pl.read_csv(results_dir / "pin_full_series.csv")
    panel = build_market_panel(processed_dir, _iter_dates("2026-11-23", "2026-12-02"))
    frames = []
    for row in params.iter_rows(named=True):
        sub = panel.filter(pl.col("series_ticker") == row["series"])
        if sub.height == 0:
            continue
        fit = PINFit(row["alpha"], row["delta"], row["mu"], row["eps_b"], row["eps_s"], row["loglik"], row["n_periods"], row["converged"])
        post = news_posterior(fit, sub["buys"].to_numpy(), sub["sells"].to_numpy())
        frames.append(sub.with_columns(pl.Series("p_no_news", post[:, 0]), pl.Series("p_bad", post[:, 1]), pl.Series("p_good", post[:, 2])))
    markets = pl.concat(frames).with_columns((pl.col("p_good") - pl.col("p_bad")).alias("news_score"))
    res = outcome_test(markets, n_folds=5)
    res["frozen_params_from"] = ["2026-10-13", "2026-11-22"]
    res["holdout"] = ["2026-11-23", "2026-12-02"]
    (results_dir / "pin_fresh_outcome_test.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    return res


if __name__ == "__main__":
    main()
