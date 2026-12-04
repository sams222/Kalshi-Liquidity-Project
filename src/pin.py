"""Probability of informed trading (PIN) per series, validated against settlement outcomes.

Model (Easley, Kiefer, O'Hara and Paperman 1996): in each period an information event occurs
with probability ``alpha``; it is bad news with probability ``delta``. Uninformed buys and sells
arrive as Poisson(``eb``) and Poisson(``es``); informed traders arrive at rate ``mu`` and trade
only in the direction of the news. PIN = alpha * mu / (alpha * mu + eb + es).

Kalshi mapping (Sophia, Dec 3 2026):
- One "period" is one market's whole trading life (e.g. one 15-minute contract). It has at most
  one piece of news, and its YES/NO settlement is the news direction we validate against.
- A buy is a taker buying YES (``taker_direction = +1``), a sell is a taker selling YES. Kalshi
  reports the taker side, so no trade-classification algorithm is needed.
- Parameters are fitted by maximum likelihood separately for each series, pooling its markets.

Validation:
1. Outcome test: does the model's per-market news call, P(good) - P(bad) given that market's
   buys and sells, predict YES settlement beyond the opening price? Grouped (by date) cross-
   validated logistic regression versus the price-only baseline. A stricter check adds the last
   pre-close mid, because order flow late in a market's life overlaps with what prices reveal.
2. Cost link: rank correlation across series between PIN and the 30-second markout (AS) from
   the cost tables.
"""

from __future__ import annotations

import argparse
import glob
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import polars.selectors  # noqa: F401
from scipy.optimize import minimize
from scipy.special import expit, gammaln, logit, logsumexp
from scipy.stats import spearmanr

MIN_MARKETS = 15
MIN_TRADES_PER_SERIES = 200


@dataclass(frozen=True)
class PINFit:
    alpha: float
    delta: float
    mu: float
    eps_b: float
    eps_s: float
    loglik: float
    n_periods: int
    converged: bool

    @property
    def pin(self) -> float:
        informed = self.alpha * self.mu
        denom = informed + self.eps_b + self.eps_s
        return informed / denom if denom > 0 else float("nan")


def _log_poisson(k: np.ndarray, lam: float) -> np.ndarray:
    lam = max(lam, 1e-300)
    return k * np.log(lam) - lam - gammaln(k + 1.0)


def _component_logs(buys: np.ndarray, sells: np.ndarray, alpha: float, delta: float, mu: float, eb: float, es: float) -> np.ndarray:
    """Per-period log joint of (B, S) and each state: columns = no news, bad news, good news."""
    a = min(max(alpha, 1e-12), 1 - 1e-12)
    d = min(max(delta, 1e-12), 1 - 1e-12)
    lb, ls = _log_poisson(buys, eb), _log_poisson(sells, es)
    no_news = np.log1p(-a) + lb + ls
    bad = np.log(a) + np.log(d) + lb + _log_poisson(sells, es + mu)
    good = np.log(a) + np.log1p(-d) + _log_poisson(buys, eb + mu) + ls
    return np.column_stack([no_news, bad, good])


def pin_loglik(params: tuple[float, float, float, float, float], buys: np.ndarray, sells: np.ndarray) -> float:
    """EKOP log-likelihood, computed with log-sum-exp so large trade counts do not overflow."""
    return float(logsumexp(_component_logs(buys, sells, *params), axis=1).sum())


def _unpack(z: np.ndarray) -> tuple[float, float, float, float, float]:
    return float(expit(z[0])), float(expit(z[1])), float(np.exp(z[2])), float(np.exp(z[3])), float(np.exp(z[4]))


def fit_pin(buys: np.ndarray, sells: np.ndarray) -> PINFit:
    """Maximum likelihood over a grid of starting points (alpha x delta x mu scale)."""
    buys = np.asarray(buys, dtype=float)
    sells = np.asarray(sells, dtype=float)
    mb, ms = max(buys.mean(), 1e-3), max(sells.mean(), 1e-3)

    def nll(z: np.ndarray) -> float:
        return -pin_loglik(_unpack(z), buys, sells)

    best = None
    for a0 in (0.1, 0.3, 0.5, 0.7, 0.9):
        for d0 in (0.1, 0.5, 0.9):
            for m_scale in (0.5, 1.0, 2.0):
                mu0 = m_scale * (mb + ms) / 2.0
                eb0 = max(mb - a0 * (1 - d0) * mu0, 0.05 * mb)
                es0 = max(ms - a0 * d0 * mu0, 0.05 * ms)
                z0 = np.array([logit(a0), logit(d0), np.log(mu0), np.log(eb0), np.log(es0)])
                res = minimize(nll, z0, method="L-BFGS-B")
                if best is None or res.fun < best.fun:
                    best = res
    assert best is not None
    a, d, mu, eb, es = _unpack(best.x)
    return PINFit(a, d, mu, eb, es, -float(best.fun), int(len(buys)), bool(best.success))


def news_posterior(fit: PINFit, buys: np.ndarray, sells: np.ndarray) -> np.ndarray:
    """Posterior P(no news), P(bad), P(good) for each period given its buys and sells."""
    logs = _component_logs(np.asarray(buys, float), np.asarray(sells, float), fit.alpha, fit.delta, fit.mu, fit.eps_b, fit.eps_s)
    return np.exp(logs - logsumexp(logs, axis=1, keepdims=True))


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def build_market_panel(processed_dir: Path, dates: list[str]) -> pl.DataFrame:
    """One row per market: buys, sells, open/last valid mids, and settlement result."""
    fill_paths = [processed_dir / "fills_with_markouts" / f"date={d}" / "data.parquet" for d in dates]
    fills = pl.concat(
        [
            pl.read_parquet(
                p,
                columns=["date_utc", "market_ticker", "series_ticker", "ts_ms", "taker_direction", "exclusion_reason", "pretrade_valid", "pretrade_mid_cents"],
            )
            for p in fill_paths
            if p.exists()
        ]
    ).filter(pl.col("exclusion_reason") != "invalid_trade_bounds")
    mids = fills.filter(pl.col("pretrade_valid")).sort("ts_ms")
    panel = (
        fills.group_by("series_ticker", "market_ticker")
        .agg(
            (pl.col("taker_direction") == 1).sum().alias("buys"),
            (pl.col("taker_direction") == -1).sum().alias("sells"),
            pl.col("date_utc").min().alias("first_date"),
        )
        .join(
            mids.group_by("market_ticker").agg(
                pl.col("pretrade_mid_cents").first().alias("open_mid_cents"),
                pl.col("pretrade_mid_cents").last().alias("last_mid_cents"),
            ),
            on="market_ticker",
            how="left",
        )
    )
    meta_paths = sorted(glob.glob(str(processed_dir / "market_metadata" / "*" / "data.parquet")))
    meta = pl.concat([pl.read_parquet(p, columns=["market_ticker", "result", "metadata_observed_at_ms"]) for p in meta_paths])
    results = (
        meta.filter(pl.col("result").is_in(["yes", "no"]))
        .sort("metadata_observed_at_ms")
        .group_by("market_ticker")
        .agg(pl.col("result").last())
    )
    return panel.join(results, on="market_ticker", how="left").with_columns(
        pl.when(pl.col("result") == "yes").then(1).when(pl.col("result") == "no").then(0).otherwise(None).alias("settled_yes")
    )


def fit_all_series(panel: pl.DataFrame, min_markets: int = MIN_MARKETS, min_trades: int = MIN_TRADES_PER_SERIES) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Fit PIN per eligible series; return (series table, market panel with posteriors)."""
    series_rows = []
    market_frames = []
    for (series,), sub in panel.group_by("series_ticker"):
        n_trades = int(sub["buys"].sum() + sub["sells"].sum())
        if sub.height < min_markets or n_trades < min_trades:
            continue
        b = sub["buys"].to_numpy().astype(float)
        s = sub["sells"].to_numpy().astype(float)
        fit = fit_pin(b, s)
        post = news_posterior(fit, b, s)
        series_rows.append({"series": series, "pin": fit.pin, "n_trades": n_trades, **asdict(fit)})
        market_frames.append(
            sub.with_columns(
                pl.Series("p_no_news", post[:, 0]),
                pl.Series("p_bad", post[:, 1]),
                pl.Series("p_good", post[:, 2]),
            )
        )
    series_df = pl.DataFrame(series_rows).sort("pin", descending=True) if series_rows else pl.DataFrame()
    markets_df = pl.concat(market_frames) if market_frames else pl.DataFrame()
    if markets_df.height:
        markets_df = markets_df.with_columns((pl.col("p_good") - pl.col("p_bad")).alias("news_score"))
    return series_df, markets_df


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _logit_prob(mid_cents: np.ndarray) -> np.ndarray:
    return logit(np.clip(mid_cents / 100.0, 0.01, 0.99))


def _brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def _logloss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def outcome_test(markets: pl.DataFrame, n_folds: int = 5, seed: int = 0) -> dict:
    """Grouped-by-date CV logistic regressions of YES settlement on price and the PIN news score."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    m = markets.filter(pl.col("settled_yes").is_not_null() & pl.col("open_mid_cents").is_not_null() & pl.col("last_mid_cents").is_not_null())
    y = m["settled_yes"].to_numpy().astype(int)
    x_open = _logit_prob(m["open_mid_cents"].to_numpy())
    x_last = _logit_prob(m["last_mid_cents"].to_numpy())
    news = m["news_score"].to_numpy()
    groups = m["first_date"].to_numpy()
    specs = {
        "open_price": np.column_stack([x_open]),
        "open_price+news": np.column_stack([x_open, news]),
        "last_price": np.column_stack([x_last]),
        "last_price+news": np.column_stack([x_last, news]),
    }
    n_groups = len(np.unique(groups))
    folds = list(GroupKFold(n_splits=min(n_folds, n_groups)).split(specs["open_price"], y, groups))
    out: dict = {"n_markets": int(m.height), "n_dates": int(n_groups), "share_yes": float(y.mean()), "models": {}}
    for name, x in specs.items():
        pred = np.zeros(len(y))
        for tr, te in folds:
            clf = LogisticRegression(C=1e6, max_iter=1000).fit(x[tr], y[tr])
            pred[te] = clf.predict_proba(x[te])[:, 1]
        full = LogisticRegression(C=1e6, max_iter=1000).fit(x, y)
        out["models"][name] = {
            "brier": _brier(y, pred),
            "logloss": _logloss(y, pred),
            "auc": _auc(y, pred),
            "coef": [float(c) for c in full.coef_[0]],
        }
    # Direction hit rate where the model is confident there was news
    confident = np.maximum(m["p_good"].to_numpy(), m["p_bad"].to_numpy()) > 0.5
    call_yes = m["p_good"].to_numpy() > m["p_bad"].to_numpy()
    out["confident_news_markets"] = int(confident.sum())
    out["confident_news_hit_rate"] = float(np.mean(call_yes[confident] == (y[confident] == 1))) if confident.any() else float("nan")
    price_call = m["open_mid_cents"].to_numpy() > 50
    out["open_price_hit_rate_same_markets"] = float(np.mean(price_call[confident] == (y[confident] == 1))) if confident.any() else float("nan")
    # Cluster bootstrap (by date) CI on the news coefficient, open-price spec
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by_g = {g: np.where(groups == g)[0] for g in uniq}
    coefs = []
    for _ in range(300):
        pick = np.concatenate([idx_by_g[g] for g in rng.choice(uniq, size=len(uniq), replace=True)])
        if len(np.unique(y[pick])) < 2:
            continue
        clf = LogisticRegression(C=1e6, max_iter=1000).fit(specs["open_price+news"][pick], y[pick])
        coefs.append(clf.coef_[0][1])
    if coefs:
        out["news_coef_open_spec_ci95"] = [float(np.percentile(coefs, 2.5)), float(np.percentile(coefs, 97.5))]
    return out


def cost_link(series_df: pl.DataFrame, cost_table_csv: Path, horizon_s: int = 30) -> dict:
    """Spearman correlation across series between PIN and contract-weighted AS from the cost tables."""
    if not cost_table_csv.exists() or series_df.height == 0:
        return {"available": False}
    ct = (
        pl.read_csv(cost_table_csv)
        .filter((pl.col("horizon_s") == horizon_s) & ~pl.col("low_sample") & (pl.col("series") != "ALL_SERIES"))
        .select("series", "as_cw", "net_rs_cw")
    )
    j = series_df.select("series", "pin").join(ct, on="series", how="inner")
    if j.height < 4:
        return {"available": False, "n_series": j.height}
    rho, p = spearmanr(j["pin"].to_numpy(), j["as_cw"].to_numpy())
    rho2, p2 = spearmanr(j["pin"].to_numpy(), j["net_rs_cw"].to_numpy())
    return {
        "available": True,
        "n_series": j.height,
        "spearman_pin_vs_as": float(rho),
        "p_value_pin_vs_as": float(p),
        "spearman_pin_vs_net_rs": float(rho2),
        "p_value_pin_vs_net_rs": float(p2),
        "rows": j.to_dicts(),
    }


def plot_pin_vs_as(link: dict, date_label: str, out_path: Path, horizon_s: int = 30) -> None:
    if not link.get("available"):
        return
    rows = link["rows"]
    x = np.array([r["pin"] for r in rows])
    y = np.array([r["as_cw"] for r in rows])
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.scatter(x, y, s=48, color="#2a6fdb", edgecolor="white", linewidth=1.5, zorder=3)
    by_pin = sorted(rows, key=lambda r: r["pin"])
    by_as = sorted(rows, key=lambda r: r["as_cw"])
    labeled = {r["series"] for r in by_pin[:3] + by_pin[-3:] + by_as[:2] + by_as[-3:]}
    for r in rows:
        if r["series"] not in labeled:
            continue
        ax.annotate(r["series"], (r["pin"], r["as_cw"]), fontsize=7, xytext=(4, 3), textcoords="offset points", color="#333")
    ax.axhline(0, color="#444", lw=1)
    ax.grid(color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("PIN (share of order flow from informed traders, per series)")
    ax.set_ylabel(f"Adverse selection AS at {horizon_s}s, cents per contract")
    ax.set_title(
        f"Informed trading vs markout cost, {date_label}\nSpearman rho = {link['spearman_pin_vs_as']:+.2f} "
        f"(p = {link['p_value_pin_vs_as']:.2f}, {link['n_series']} series)",
        loc="left",
        fontsize=10,
    )
    fig.text(0.01, 0.01, "Series with >= 500 fills on >= 5 days. Labels: extremes only.", fontsize=7, color="#555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_pin(start: str, end: str, processed_dir: Path, results_dir: Path, label: str) -> dict:
    from batch import _iter_dates

    dates = _iter_dates(start, end)
    panel = build_market_panel(processed_dir, dates)
    series_df, markets_df = fit_all_series(panel)
    outcome = outcome_test(markets_df)
    link = cost_link(series_df, results_dir / f"cost_tables_{label}.csv")
    stem = f"pin_{label}"
    results_dir.mkdir(parents=True, exist_ok=True)
    series_df.write_csv(results_dir / f"{stem}_series.csv")
    markets_df.with_columns(pl.selectors.float().round(5)).write_csv(results_dir / f"{stem}_markets.csv")
    plot_pin_vs_as(link, f"{start} to {end}", results_dir / f"{stem}_vs_markout.png")
    from batch import SCHEMA_VERSION

    report = {
        "schema_version": SCHEMA_VERSION,
        "regenerated_after_integration": True,
        "date_range": [start, end],
        "period_definition": "one market's observed trading window within the requested dates (not necessarily its complete lifetime)",
        "buy_sell": "taker bought YES = buy, taker sold YES = sell (exchange-reported taker side)",
        "eligibility": f">= {MIN_MARKETS} markets and >= {MIN_TRADES_PER_SERIES} trades per series",
        "n_series_fitted": series_df.height,
        "n_markets": markets_df.height,
        "pooled_trade_weighted_pin": float((series_df["pin"] * series_df["n_trades"]).sum() / series_df["n_trades"].sum()) if series_df.height else None,
        "outcome_test": outcome,
        "cost_link": {k: v for k, v in link.items() if k != "rows"},
        "limitations": [
            "EKOP assumes constant uninformed arrival rates within a series; markets with very different activity levels can be read as news.",
            "Order flow over a market's whole life overlaps with information revealed in late prices, so the last-price spec is the stricter test.",
            "Few series in the cost link, so the rank correlation has low power.",
        ],
    }
    (results_dir / f"{stem}.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate PIN per series and validate against settlement.")
    parser.add_argument("--start", default="2026-10-13")
    parser.add_argument("--end", default="2026-11-06")
    parser.add_argument("--label", default="train")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    rep = run_pin(args.start, args.end, args.processed_dir, args.results_dir, args.label)
    print(json.dumps({k: v for k, v in rep.items() if k != "limitations"}, indent=2, default=float))


if __name__ == "__main__":
    main()
