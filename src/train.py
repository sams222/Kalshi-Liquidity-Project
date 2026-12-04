"""Phase D/E training: fit models on Train, select and freeze config on Validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle
from typing import Sequence

import numpy as np
import polars as pl
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from batch import SCHEMA_VERSION, _iter_dates
from features import FEATURES_VERSION, build_features_for_dates
from fees import MAKER_FEE_COEF, maker_fee_cents_array

# Side-symmetric / quote-aligned features (excludes raw directional quote_side,
# raw mid_cents, and 98%-NaN metadata time_to_close_s so models do not overfit
# multi-week drift). min_to_close comes from the ticker's scheduled close time
# (NaN for tickers without a time of day; HistGradientBoosting handles NaN natively).
MODEL_FEATURES: tuple[str, ...] = (
    "spread_cents",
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
    "prior_30s_aligned_signed_count",
    "min_to_close",
    "is_15m_series",
)


def eval_regression(y_true: np.ndarray, y_pred: np.ndarray, y_baseline: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, R2 vs sample mean, and R2 vs baseline predictions."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    mse = float(np.mean((y_true - y_pred) ** 2))
    var_y = float(np.mean((y_true - np.mean(y_true)) ** 2))
    mse_base = float(np.mean((y_true - y_baseline) ** 2))
    r2_mean = 1.0 - (mse / var_y) if var_y > 0 else float("nan")
    r2_vs_base = 1.0 - (mse / mse_base) if mse_base > 0 else float("nan")
    corr = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 1e-12 else 0.0
    return {
        "n": int(len(y_true)),
        "mae": mae,
        "rmse": rmse,
        "r2_vs_mean": r2_mean,
        "r2_vs_series_baseline": r2_vs_base,
        "pearson_r": corr,
        "mean_pred": float(np.mean(y_pred)),
        "mean_actual": float(np.mean(y_true)),
    }


def _prepare_top_series(series_arr: np.ndarray, top_series: set[str]) -> np.ndarray:
    return np.array([s if s in top_series else "__OTHER__" for s in series_arr], dtype=object)


def _df_to_arrays(
    df: pl.DataFrame,
    top_series: set[str],
    feature_cols: Sequence[str] = MODEL_FEATURES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_num = df.select(list(feature_cols)).to_numpy().astype(float)
    s_col = _prepare_top_series(df["series_ticker"].to_numpy(), top_series)
    y = df["as_30s_cents"].to_numpy().astype(float)
    return x_num, s_col, y


def quote_price_cents(df: pl.DataFrame) -> np.ndarray:
    """Price of the hypothetical resting quote at decision time (bid for +1, ask for -1)."""
    return df["mid_cents"].to_numpy() - df["quote_side"].to_numpy() * 0.5 * df["spread_cents"].to_numpy()


def predicted_edge_cents(df: pl.DataFrame, pred_as: np.ndarray, fee_coef: float = MAKER_FEE_COEF) -> np.ndarray:
    """Quote-time expected edge: half spread - predicted AS_30s - maker fee at the quote price."""
    return 0.5 * df["spread_cents"].to_numpy() - pred_as - maker_fee_cents_array(quote_price_cents(df), fee_coef)


def realized_fee_cents(df: pl.DataFrame, fee_coef: float = MAKER_FEE_COEF) -> np.ndarray:
    return maker_fee_cents_array(df["yes_price_cents"].to_numpy(), fee_coef)


def filter_metrics(df: pl.DataFrame, mask: np.ndarray, fee_coef: float = MAKER_FEE_COEF) -> dict[str, float]:
    """Compute economic summary for retained fills under a boolean mask.

    ``rs_*`` fields are pre-fee; ``net_rs_*`` subtract the maker fee schedule
    (``fee_coef``) at each fill's trade price, and are omitted when the frame
    has no ``yes_price_cents`` column.
    """
    n_tot = df.height
    n_ret = int(mask.sum())
    if n_ret == 0:
        return {"retention_trades": 0.0, "retention_contracts": 0.0, "n_trades": 0}
    tot_w = float(df["size_contracts"].sum())
    sub = df.filter(pl.Series(mask))
    ret_w = float(sub["size_contracts"].sum())
    es_vals = sub["es_cents"].to_numpy()
    as_vals = sub["as_30s_cents"].to_numpy()
    rs_vals = sub["rs_30s_cents"].to_numpy()
    w = sub["size_contracts"].to_numpy()
    out = {
        "n_trades": n_ret,
        "retention_trades": n_ret / n_tot,
        "retention_contracts": ret_w / tot_w if tot_w > 0 else 0.0,
        "total_contracts": ret_w,
        "es_tw": float(es_vals.mean()),
        "as_tw": float(as_vals.mean()),
        "rs_tw": float(rs_vals.mean()),
        "rs_cw": float(np.average(rs_vals, weights=w)) if ret_w > 0 else 0.0,
        "total_rs_contract_cents": float(np.sum(rs_vals * w)),
    }
    if "yes_price_cents" in sub.columns:
        net_vals = rs_vals - realized_fee_cents(sub, fee_coef)
        out["net_rs_tw"] = float(net_vals.mean())
        out["net_rs_cw"] = float(np.average(net_vals, weights=w)) if ret_w > 0 else 0.0
        out["total_net_rs_contract_cents"] = float(np.sum(net_vals * w))
    return out


def load_or_build_split(
    split_name: str,
    dates: list[str],
    processed_dir: Path,
    decision_lag_ms: int = 0,
    overwrite: bool = False,
) -> pl.DataFrame:
    suffix = "" if decision_lag_ms == 0 else f"_lag{decision_lag_ms}"
    cache_path = (
        processed_dir / "features" / f"split={split_name}{suffix}_{SCHEMA_VERSION}_{FEATURES_VERSION}" / "data.parquet"
    )
    if cache_path.exists() and not overwrite:
        return pl.read_parquet(cache_path)
    df = build_features_for_dates(dates, processed_dir, decision_lag_ms=decision_lag_ms)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(cache_path)
    return df


def train_and_freeze(
    processed_dir: Path,
    results_dir: Path,
    train_start: str = "2026-10-13",
    train_end: str = "2026-11-06",
    val_start: str = "2026-11-07",
    val_end: str = "2026-11-14",
    overwrite_features: bool = False,
    fee_coef: float = MAKER_FEE_COEF,
) -> dict:
    train_dates = _iter_dates(train_start, train_end)
    val_dates = _iter_dates(val_start, val_end)

    train_df = load_or_build_split("train", train_dates, processed_dir, overwrite=overwrite_features)
    val_df = load_or_build_split("val", val_dates, processed_dir, overwrite=overwrite_features)

    # Top 25 series strictly from training data
    top_series = set(
        train_df.group_by("series_ticker")
        .len()
        .sort("len", descending=True)
        .head(25)["series_ticker"]
        .to_list()
    )

    feature_cols = MODEL_FEATURES
    x_tr_num, s_tr, y_tr = _df_to_arrays(train_df, top_series, feature_cols)
    x_va_num, s_va, y_va = _df_to_arrays(val_df, top_series, feature_cols)

    # 1. Global mean & Series mean baselines (fit on train only)
    global_mean = float(np.mean(y_tr))
    series_means: dict[str, float] = {}
    for row in train_df.group_by("series_ticker").agg(pl.col("as_30s_cents").mean().alias("m")).iter_rows(named=True):
        series_means[row["series_ticker"]] = float(row["m"])

    pred_va_global = np.full_like(y_va, global_mean)
    pred_va_series = np.array([series_means.get(s, global_mean) for s in val_df["series_ticker"].to_list()], dtype=float)

    # 2. Simple 2-feature linear baseline: spread_cents + maker_side_imbalance
    idx_spread = feature_cols.index("spread_cents")
    idx_imb = feature_cols.index("maker_side_imbalance")
    simple_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=5000.0)),
    ])
    simple_pipe.fit(x_tr_num[:, [idx_spread, idx_imb]], y_tr)
    pred_va_simple = simple_pipe.predict(x_va_num[:, [idx_spread, idx_imb]])

    # 3. Full Ridge Regression (numeric features + one-hot top series, heavily regularized)
    n_num = len(feature_cols)
    x_tr_full = np.column_stack([x_tr_num, s_tr])
    x_va_full = np.column_stack([x_va_num, s_va])

    ridge_pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), list(range(n_num))),
            ("ser", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [n_num]),
        ]
    )
    ridge_pipe = Pipeline([("pre", ridge_pre), ("reg", Ridge(alpha=5000.0))])
    ridge_pipe.fit(x_tr_full, y_tr)
    pred_va_ridge = ridge_pipe.predict(x_va_full)

    # 4. Shallow regularized HistGradientBoostingRegressor
    ord_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    s_tr_ord = ord_enc.fit_transform(s_tr.reshape(-1, 1))
    s_va_ord = ord_enc.transform(s_va.reshape(-1, 1))
    x_tr_gbdt = np.column_stack([x_tr_num, s_tr_ord])
    x_va_gbdt = np.column_stack([x_va_num, s_va_ord])

    gbdt = HistGradientBoostingRegressor(
        max_iter=100,
        max_depth=3,
        max_leaf_nodes=8,
        min_samples_leaf=2000,
        l2_regularization=50.0,
        learning_rate=0.03,
        categorical_features=[n_num],
        random_state=42,
    )
    gbdt.fit(x_tr_gbdt, y_tr)
    pred_va_gbdt = gbdt.predict(x_va_gbdt)

    val_evals = {
        "global_mean": eval_regression(y_va, pred_va_global, pred_va_series),
        "series_mean": eval_regression(y_va, pred_va_series, pred_va_series),
        "simple_spread_imb_ridge": eval_regression(y_va, pred_va_simple, pred_va_series),
        "full_ridge": eval_regression(y_va, pred_va_ridge, pred_va_series),
        "hist_gbdt": eval_regression(y_va, pred_va_gbdt, pred_va_series),
    }

    # Pick best model on validation by RMSE (preferring simpler if within 0.005)
    best_name = min(("simple_spread_imb_ridge", "full_ridge", "hist_gbdt"), key=lambda k: val_evals[k]["rmse"])
    preds_map = {
        "simple_spread_imb_ridge": pred_va_simple,
        "full_ridge": pred_va_ridge,
        "hist_gbdt": pred_va_gbdt,
    }
    best_pred_va = preds_map[best_name]

    # Phase E threshold sweep on Validation using quote-time expected edge:
    # quoted half spread - predicted AS_30s - maker fee at the quote price
    pred_edge_va = predicted_edge_cents(val_df, best_pred_va, fee_coef)

    thresholds = [-0.5, -0.25, 0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
    sweep = []
    for thr in thresholds:
        m = filter_metrics(val_df, pred_edge_va >= thr, fee_coef)
        m["threshold_cents"] = thr
        sweep.append(m)

    # Freeze threshold: choose threshold >= 0.0 with highest fee-net total edge
    # among thresholds keeping at least 15% of validation trades, fallback to 0.0.
    candidates = [s for s in sweep if s["threshold_cents"] >= 0.0 and s["retention_trades"] >= 0.15]
    if candidates:
        frozen_thr = max(candidates, key=lambda s: s["total_net_rs_contract_cents"])["threshold_cents"]
    else:
        frozen_thr = 0.0

    # Save frozen model bundle & config
    models_dir = results_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "feature_columns": feature_cols,
        "top_series": sorted(top_series),
        "global_mean": global_mean,
        "series_means": series_means,
        "simple_pipe": simple_pipe,
        "ridge_pipe": ridge_pipe,
        "ord_enc": ord_enc,
        "gbdt": gbdt,
        "fee_coef": fee_coef,
    }
    with (models_dir / "model_bundle.pkl").open("wb") as f:
        pickle.dump(bundle, f)

    frozen_config = {
        "schema_version": SCHEMA_VERSION,
        "features_version": FEATURES_VERSION,
        "maker_fee_coef": fee_coef,
        "train_range": [train_start, train_end],
        "val_range": [val_start, val_end],
        "train_rows": train_df.height,
        "val_rows": val_df.height,
        "feature_columns": list(feature_cols),
        "best_model_name": best_name,
        "frozen_edge_threshold_cents": frozen_thr,
        "val_metrics": val_evals,
        "val_filter_sweep": sweep,
    }
    (models_dir / "frozen_config.json").write_text(json.dumps(frozen_config, indent=2), encoding="utf-8")
    return frozen_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase D models and freeze config on validation.")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--overwrite-features", action="store_true")
    args = parser.parse_args()

    cfg = train_and_freeze(args.processed_dir, args.results_dir, overwrite_features=args.overwrite_features)
    print(f"Train rows: {cfg['train_rows']:,} | Val rows: {cfg['val_rows']:,}")
    print(f"Frozen best model: {cfg['best_model_name']} | Frozen edge threshold: {cfg['frozen_edge_threshold_cents']}c")
    print("Validation metrics:")
    for name, m in cfg["val_metrics"].items():
        print(f"  {name:26s} RMSE={m['rmse']:.4f} MAE={m['mae']:.4f} R2_vs_series={m['r2_vs_series_baseline']:+.4f} r={m['pearson_r']:+.4f}")


if __name__ == "__main__":
    main()
