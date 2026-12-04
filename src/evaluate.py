"""Phase D/E frozen evaluation on previously inspected Test split (2026-11-15 to 2026-11-22)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from accounting import FEE_SCHEDULE_EFFECTIVE, OFFICIAL_SCHEDULE, STRESS_MAKER_SCHEDULE, add_fill_accounting
from batch import SCHEMA_VERSION, _iter_dates
from comparison import matched_comparison, plot_matched_differences
from fees import MAKER_FEE_COEF
from research import cluster_bootstrap_mean, load_partitioned_markouts
from train import _df_to_arrays, eval_regression, filter_metrics, load_or_build_split, predicted_edge_cents, realized_fee_cents


def _predict_all(df: pl.DataFrame, bundle: dict) -> dict[str, np.ndarray]:
    top_series = set(bundle["top_series"])
    feature_cols = tuple(bundle["feature_columns"])
    x_num, s_col, _y = _df_to_arrays(df, top_series, feature_cols)
    global_mean = bundle["global_mean"]
    series_means = bundle["series_means"]

    idx_spread = feature_cols.index("spread_cents")
    idx_imb = feature_cols.index("maker_side_imbalance")

    pred_global = np.full(df.height, global_mean, dtype=float)
    pred_series = np.array([series_means.get(s, global_mean) for s in df["series_ticker"].to_list()], dtype=float)
    pred_simple = bundle["simple_pipe"].predict(x_num[:, [idx_spread, idx_imb]])
    pred_ridge = bundle["ridge_pipe"].predict(np.column_stack([x_num, s_col]))
    s_ord = bundle["ord_enc"].transform(s_col.reshape(-1, 1))
    pred_gbdt = bundle["gbdt"].predict(np.column_stack([x_num, s_ord]))
    return {
        "global_mean": pred_global,
        "series_mean": pred_series,
        "simple_spread_imb_ridge": pred_simple,
        "full_ridge": pred_ridge,
        "hist_gbdt": pred_gbdt,
    }


def compute_deciles(df: pl.DataFrame, y_pred: np.ndarray, n_bins: int = 10) -> list[dict]:
    y_true = df["as_30s_cents"].to_numpy()
    rs_true = df["rs_30s_cents"].to_numpy()
    clusters = (df["date_utc"] + "|" + df["market_ticker"]).to_numpy()
    # Rank-based deciles with deterministic tie-breaking
    order = np.argsort(y_pred, kind="mergesort")
    bins = np.array_split(order, n_bins)
    out = []
    for b_idx, idx in enumerate(bins, start=1):
        as_boot = cluster_bootstrap_mean(y_true[idx], clusters[idx], n_boot=500)
        rs_boot = cluster_bootstrap_mean(rs_true[idx], clusters[idx], n_boot=500)
        out.append(
            {
                "decile": b_idx,
                "n": int(len(idx)),
                "pred_as_mean": float(np.mean(y_pred[idx])),
                "actual_as": as_boot,
                "actual_rs": rs_boot,
            }
        )
    return out


def random_filter_placebo(
    test_df: pl.DataFrame,
    mask: np.ndarray,
    fee_coef: float,
    n_draws: int = 1000,
    seed: int = 7,
) -> dict:
    """Compare the frozen filter with random filters keeping the same number of fills.

    Reports where the frozen filter's mean pre-fee and fee-net RS fall in the
    distribution of random same-size selections (one-sided empirical p-value).
    Also compares with a wide-spread rule matched to the same retention.
    """
    rs = test_df["rs_30s_cents"].to_numpy()
    net = rs - realized_fee_cents(test_df, fee_coef)
    n = len(rs)
    k = int(mask.sum())
    if k == 0 or k == n:
        return {"n_kept": k}
    rng = np.random.default_rng(seed)
    rand_rs = np.empty(n_draws)
    rand_net = np.empty(n_draws)
    for i in range(n_draws):
        idx = rng.choice(n, size=k, replace=False)
        rand_rs[i] = rs[idx].mean()
        rand_net[i] = net[idx].mean()
    obs_rs = float(rs[mask].mean())
    obs_net = float(net[mask].mean())

    spread = test_df["spread_cents"].to_numpy()
    order = np.argsort(-spread, kind="mergesort")
    spread_mask = np.zeros(n, dtype=bool)
    spread_mask[order[:k]] = True
    return {
        "n_kept": k,
        "n_draws": n_draws,
        "frozen_rs_tw": obs_rs,
        "frozen_net_rs_tw": obs_net,
        "random_rs_tw_mean": float(rand_rs.mean()),
        "random_rs_tw_p95": float(np.percentile(rand_rs, 95)),
        "random_net_rs_tw_p95": float(np.percentile(rand_net, 95)),
        "p_value_rs": float((1 + np.sum(rand_rs >= obs_rs)) / (n_draws + 1)),
        "p_value_net_rs": float((1 + np.sum(rand_net >= obs_net)) / (n_draws + 1)),
        "matched_wide_spread_rule": filter_metrics(test_df, spread_mask, fee_coef),
        "note": "Random draws are independent fills, so this ignores clustering; treat p-values as optimistic.",
    }


def plot_decile_calibration(deciles: list[dict], model_name: str, date_label: str, out_path: Path) -> None:
    d_nums = [d["decile"] for d in deciles]
    pred_m = [d["pred_as_mean"] for d in deciles]
    act_as = [d["actual_as"]["mean"] for d in deciles]
    as_err = [
        [d["actual_as"]["mean"] - d["actual_as"]["ci_low"] for d in deciles],
        [d["actual_as"]["ci_high"] - d["actual_as"]["mean"] for d in deciles],
    ]
    act_rs = [d["actual_rs"]["mean"] for d in deciles]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=150)
    ax = axes[0]
    ax.axhline(0, color="#666666", linestyle="--", linewidth=0.9)
    ax.plot(d_nums, pred_m, marker="s", linewidth=2, color="#2b6cb0", label="Predicted 30s AS")
    ax.errorbar(d_nums, act_as, yerr=as_err, fmt="o-", linewidth=2, capsize=3, color="#c53030", label="Realized 30s AS (95% cluster CI)")
    ax.set_xticks(d_nums)
    ax.set_xlabel("Predicted Risk Decile (1 = lowest expected AS, 10 = highest)")
    ax.set_ylabel("30s Adverse Selection (cents/contract)")
    ax.set_title("Out-of-Sample Calibration by Risk Decile")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    ax2 = axes[1]
    ax2.axhline(0, color="#666666", linestyle="--", linewidth=0.9)
    colors = ["#2f855a" if v >= 0 else "#c53030" for v in act_rs]
    ax2.bar(d_nums, act_rs, color=colors, alpha=0.88)
    ax2.set_xticks(d_nums)
    ax2.set_xlabel("Predicted Risk Decile")
    ax2.set_ylabel("Realized 30s Spread RS (cents/contract)")
    ax2.set_title("Realized Spread Across Predicted AS Deciles")
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle(
        f"Phase D Out-of-Sample Risk Ranking — {model_name} ({date_label} Previously Inspected Test)\n"
        f"Total test fills: {sum(d['n'] for d in deciles):,}; error bars clustered by (UTC date, market)",
        fontsize=10.5,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_retention_curve(
    test_df: pl.DataFrame,
    pred_edge: np.ndarray,
    frozen_thr: float,
    date_label: str,
    out_path: Path,
    matched: dict,
    fee_coef: float = MAKER_FEE_COEF,
) -> dict:
    """Phase E retention-vs-edge curve comparing ML filter, spread filter, imbalance filter, and random."""
    ml_pts = [point["policies"]["ml"] for point in matched["curve"]]
    spread_pts = [point["policies"]["spread"] for point in matched["curve"]]
    imb_pts = [point["policies"]["imbalance"] for point in matched["curve"]]
    rand_pts = [point["policies"]["random"] for point in matched["curve"]]

    frozen_res = filter_metrics(test_df, pred_edge >= frozen_thr, fee_coef)
    baseline_all = filter_metrics(test_df, np.ones(test_df.height, dtype=bool), fee_coef)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)
    ax = axes[0]
    ax.axhline(0, color="#666666", linestyle="--", linewidth=0.9)
    for pts, label, style in (
        (ml_pts, "ML Filter (0.5*spread - pred AS - fee)", "o-"),
        (imb_pts, "Maker-Side Imbalance Filter", "s--"),
        (spread_pts, "Simple Wide-Spread Filter", "^--"),
        (rand_pts, "Random Retention Benchmark", ":"),
    ):
        ax.plot([x["retention_trades"] * 100 for x in pts], [x["rs_tw"] for x in pts], style, linewidth=2, label=label)
    ax.scatter(
        [frozen_res["retention_trades"] * 100],
        [frozen_res["rs_tw"]],
        s=110,
        color="#1a202c",
        zorder=6,
        label=f"Frozen Thr ({frozen_thr:+.2f}c): {frozen_res['retention_trades']*100:.1f}% kept",
    )
    ax.set_xlabel("Retained Observed Fills (%)")
    ax.set_ylabel("Mean Realized Spread RS (cents/contract, pre-fee)")
    ax.set_title("Per-Fill Mark-to-Mid Edge vs. Fill Retention")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax2 = axes[1]
    ax2.axhline(0, color="#666666", linestyle="--", linewidth=0.9)
    for pts, label, style in (
        (ml_pts, "ML Filter", "o-"),
        (imb_pts, "Imbalance Filter", "s--"),
        (spread_pts, "Spread Filter", "^--"),
        (rand_pts, "Random Benchmark", ":"),
    ):
        ax2.plot(
            [x["retention_trades"] * 100 for x in pts],
            [x["total_rs_contract_cents"] / 100.0 for x in pts],
            style,
            linewidth=2,
            label=label,
        )
    ax2.set_xlabel("Retained Observed Fills (%)")
    ax2.set_ylabel("Cumulative Marked Edge ($ proxy, pre-fee)")
    ax2.set_title("Total Marked Edge ($) vs. Opportunity Retention")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.25)

    fig.suptitle(
        f"Phase E Matched-Count Fill-Filtering Experiment ({date_label} Previously Inspected Test)\n"
        f"LIMITATION: Historical fill-filter proxy only (no queue position, fill probability, or executable P&L claimed)",
        fontsize=10,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)

    return {
        "policy_a_all": baseline_all,
        "policy_b_frozen": frozen_res,
        "ml_curve": ml_pts,
        "imbalance_curve": imb_pts,
        "spread_curve": spread_pts,
        "random_curve": rand_pts,
    }


def accounting_fee_scenarios(
    test_df: pl.DataFrame,
    policy_b_mask: np.ndarray,
    processed_dir: Path,
    dates: list[str],
) -> list[dict]:
    """Net-of-fee Policy A vs B using the accounting library (official and stress maker fees).

    Feature rows do not carry the execution price, so it is joined back from fills_with_markouts
    on (date_utc, trade_id). Rows that fail to match are reported, not dropped silently.
    """
    prices = (
        load_partitioned_markouts(processed_dir, dates)
        .select("date_utc", "trade_id", "yes_price_cents")
        .unique(subset=["date_utc", "trade_id"], keep="first")
    )
    base = test_df.drop("yes_price_cents", strict=False)  # take the price from the fills table, as on main
    df = base.with_columns(pl.Series("_policy_b", policy_b_mask)).join(
        prices, on=["date_utc", "trade_id"], how="left"
    )
    n_unmatched = int(df["yes_price_cents"].is_null().sum())
    df = add_fill_accounting(df, horizons_sec=(30,))
    out = []
    for label, fee_col, net_col in (
        ("official", "maker_fee_cents", "net_rs_30s_cents"),
        ("stress_all_series_0.0175", "maker_fee_stress_cents", "net_rs_30s_stress_cents"),
    ):
        from accounting import FEE_ROUNDING_NOTE
        row: dict = {"fee_rounding_limitation": FEE_ROUNDING_NOTE, "maker_fee_scenario": label, "fee_schedule_effective": FEE_SCHEDULE_EFFECTIVE, "unmatched_price_rows": n_unmatched}
        for pol, sub in (("policy_a", df), ("policy_b", df.filter(pl.col("_policy_b")))):
            sub = sub.filter(pl.col(net_col).is_not_null())
            w = sub["size_contracts"]
            row[f"{pol}_n_trades"] = sub.height
            row[f"{pol}_mean_maker_fee_cw"] = float((sub[fee_col] * w).sum() / w.sum()) if sub.height else float("nan")
            row[f"{pol}_net_rs_tw"] = float(sub[net_col].mean()) if sub.height else float("nan")
            row[f"{pol}_net_rs_cw"] = float((sub[net_col] * w).sum() / w.sum()) if sub.height else float("nan")
            row[f"{pol}_net_total_dollars"] = float((sub[net_col] * w).sum() / 100.0)
        out.append(row)
    return out


def evaluate_test(
    processed_dir: Path,
    results_dir: Path,
    test_start: str = "2026-11-15",
    test_end: str = "2026-11-22",
    overwrite_features: bool = False,
) -> dict:
    models_dir = results_dir / "models"
    frozen_cfg = json.loads((models_dir / "frozen_config.json").read_text(encoding="utf-8"))
    if frozen_cfg.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Model uses an obsolete time basis; rebuild daily data and retrain first.")
    with (models_dir / "model_bundle.pkl").open("rb") as f:
        bundle = pickle.load(f)

    test_dates = _iter_dates(test_start, test_end)
    test_df = load_or_build_split("test", test_dates, processed_dir, overwrite=overwrite_features)
    test_lag_df = load_or_build_split("test", test_dates, processed_dir, decision_lag_ms=100, overwrite=overwrite_features)

    preds = _predict_all(test_df, bundle)
    y_test = test_df["as_30s_cents"].to_numpy()
    base_pred = preds["series_mean"]

    test_metrics = {name: eval_regression(y_test, p, base_pred) for name, p in preds.items()}
    best_name = frozen_cfg["best_model_name"]
    frozen_thr = float(frozen_cfg["frozen_edge_threshold_cents"])
    fee_coef = float(frozen_cfg.get("maker_fee_coef", MAKER_FEE_COEF))
    best_pred = preds[best_name]

    # Latency sensitivity check (features lagged by 100 ms)
    preds_lag = _predict_all(test_lag_df, bundle)
    lag_metric = eval_regression(test_lag_df["as_30s_cents"].to_numpy(), preds_lag[best_name], preds_lag["series_mean"])

    # Per-series performance for top test series
    series_perf = []
    for s_row in test_df.group_by("series_ticker").len().sort("len", descending=True).head(10).iter_rows(named=True):
        s_name = s_row["series_ticker"]
        mask = (test_df["series_ticker"] == s_name).to_numpy()
        series_perf.append(
            {
                "series_ticker": s_name,
                "metrics": eval_regression(y_test[mask], best_pred[mask], base_pred[mask]),
            }
        )

    date_label = f"{test_start} to {test_end}"
    deciles = compute_deciles(test_df, best_pred, n_bins=10)
    plot_decile_calibration(deciles, best_name, date_label, results_dir / "phase_d_decile_calibration.png")

    pred_edge = predicted_edge_cents(test_df, best_pred, fee_coef)
    matched = matched_comparison(test_df, pred_edge, frozen_thr)
    plot_matched_differences(matched, date_label, results_dir / "phase_e_matched_differences.png")
    econ = plot_retention_curve(
        test_df, pred_edge, frozen_thr, date_label, results_dir / "phase_e_retention_edge_curve.png", matched, fee_coef
    )
    econ["matched_retention"] = matched
    placebo = random_filter_placebo(test_df, pred_edge >= frozen_thr, fee_coef)

    # Fee scenarios: no maker fee (multiplier 0) vs Kalshi's maker schedule (multiplier 1).
    # The policy mask stays frozen; only the realized fee charged changes.
    frozen_mask = pred_edge >= frozen_thr
    all_mask = np.ones(test_df.height, dtype=bool)
    fee_scenarios = []
    for label, coef in (("no_maker_fee", 0.0), ("kalshi_maker_schedule", MAKER_FEE_COEF)):
        pa = filter_metrics(test_df, all_mask, coef)
        pb = filter_metrics(test_df, frozen_mask, coef)
        fee_scenarios.append(
            {
                "scenario": label,
                "maker_fee_coef": coef,
                "policy_a_net_rs_tw": pa["net_rs_tw"],
                "policy_b_net_rs_tw": pb["net_rs_tw"],
                "policy_a_net_total_dollars": pa["total_net_rs_contract_cents"] / 100.0,
                "policy_b_net_total_dollars": pb["total_net_rs_contract_cents"] / 100.0,
            }
        )

    accounting_scenarios = accounting_fee_scenarios(test_df, pred_edge >= frozen_thr, processed_dir, test_dates)

    report = {
        "schema_version": SCHEMA_VERSION,
        "time_basis": "collector receipt milliseconds",
        "test_status": "Previously inspected period; regenerated after measurement corrections, not a fresh holdout.",
        "test_range": [test_start, test_end],
        "test_rows": test_df.height,
        "frozen_model": best_name,
        "frozen_edge_threshold_cents": frozen_thr,
        "test_metrics": test_metrics,
        "test_metrics_100ms_lag": lag_metric,
        "top_series_performance": series_perf,
        "deciles": deciles,
        "economic_evaluation": econ,
        "fee_scenarios": fee_scenarios,
        "accounting_fee_scenarios": accounting_scenarios,
        "random_filter_placebo": placebo,
        "features_version": frozen_cfg.get("features_version"),
        "maker_fee_coef": fee_coef,
    }
    (results_dir / "phase_d_e_test_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate frozen Phase D/E model on previously inspected Test split.")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--overwrite-features", action="store_true")
    args = parser.parse_args()

    rep = evaluate_test(args.processed_dir, args.results_dir, overwrite_features=args.overwrite_features)
    print(f"Test rows: {rep['test_rows']:,} | Frozen model: {rep['frozen_model']} | Thr: {rep['frozen_edge_threshold_cents']}c")
    for name, m in rep["test_metrics"].items():
        print(f"  {name:26s} RMSE={m['rmse']:.4f} MAE={m['mae']:.4f} R2_vs_series={m['r2_vs_series_baseline']:+.4f} r={m['pearson_r']:+.4f}")
    pa = rep["economic_evaluation"]["policy_a_all"]
    pb = rep["economic_evaluation"]["policy_b_frozen"]
    print(f"Policy A (all fills): n={pa['n_trades']:,} RS_tw={pa['rs_tw']:+.3f}c Total$={pa['total_rs_contract_cents']/100:.2f}")
    print(f"Policy B (frozen):    n={pb['n_trades']:,} ({pb['retention_trades']*100:.1f}%) RS_tw={pb['rs_tw']:+.3f}c Total$={pb['total_rs_contract_cents']/100:.2f}")
    print(f"Net of maker fee:     A={pa['net_rs_tw']:+.3f}c  B={pb['net_rs_tw']:+.3f}c")
    for sc in rep["accounting_fee_scenarios"]:
        print(
            f"  maker fee {sc['maker_fee_scenario']:26s} A net RS_cw={sc['policy_a_net_rs_cw']:+.3f}c "
            f"B net RS_cw={sc['policy_b_net_rs_cw']:+.3f}c (unmatched prices: {sc['unmatched_price_rows']})"
        )
    pl_ = rep["random_filter_placebo"]
    if "p_value_rs" in pl_:
        print(f"Placebo: frozen RS {pl_['frozen_rs_tw']:+.3f}c vs random p95 {pl_['random_rs_tw_p95']:+.3f}c (p={pl_['p_value_rs']:.4f}); "
              f"matched spread rule RS {pl_['matched_wide_spread_rule']['rs_tw']:+.3f}c")


if __name__ == "__main__":
    main()
