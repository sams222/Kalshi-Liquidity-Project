"""Fill-probability model for resting quotes (logistic regression) and the A-S intensity curve.

Training data are *probe* quotes from the simulator (``simulator.ProbeRecorder``): virtual orders
placed every 10 s per market at several offsets from the best price, labelled by whether the
simulator's queue rules would have filled them within 30 s. Features are the point-in-time
decision features (``MarketState.features``) plus the offset and the displayed queue at our price.

Decision (Sophia, Dec 3 2026): logistic regression, fit on train-window probes only.
``fit_fill_model`` refuses rows dated after the train end so a later split can never leak in.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FILL_FEATURES: tuple[str, ...] = (
    "off_improve",
    "off_join",
    "off_behind1",
    "off_behind2",
    "log_queue_ahead",
    "spread_cents",
    "mid_dist_from_50",
    "log_maker_depth",
    "log_opp_depth",
    "maker_side_imbalance",
    "log_prior_30s_trades",
    "log_prior_30s_volume",
    "vol_60s",
    "abs_ret_30s_f",
    "has_ret_30s",
    "log_bbo_updates_60s",
    "log_time_to_close",
    "has_time_to_close",
    "is_15m_series",
)


def fill_feature_row(feats: dict, offset_cents: int, queue_contracts: float) -> list[float]:
    """Feature vector for one candidate quote, from decision-time features only."""
    r30 = feats.get("abs_ret_30s", float("nan"))
    ttc = feats.get("time_to_close_s", float("nan"))
    return [
        1.0 if offset_cents >= 1 else 0.0,
        1.0 if offset_cents == 0 else 0.0,
        1.0 if offset_cents == -1 else 0.0,
        1.0 if offset_cents <= -2 else 0.0,
        math.log1p(max(queue_contracts, 0.0)),
        feats["spread_cents"],
        feats["mid_dist_from_50"],
        feats["log_maker_depth"],
        feats["log_opp_depth"],
        feats["maker_side_imbalance"],
        feats["log_prior_30s_trades"],
        feats["log_prior_30s_volume"],
        feats["vol_60s"],
        0.0 if math.isnan(r30) else r30,
        0.0 if math.isnan(r30) else 1.0,
        math.log1p(feats["bbo_updates_60s"]),
        0.0 if math.isnan(ttc) else math.log1p(ttc),
        0.0 if math.isnan(ttc) else 1.0,
        feats["is_15m_series"],
    ]


def probe_design(df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(X, y) from a probe table; drops rows censored before any fill (unknown outcome)."""
    df = df.filter(~pl.col("censored"))
    rows = [
        fill_feature_row(r, int(r["offset_cents"]), float(r["queue_at_decision"]))
        for r in df.iter_rows(named=True)
    ]
    X = np.asarray(rows, dtype=float)
    y = df["filled"].cast(pl.Int8).to_numpy()
    return X, y


@dataclass
class FillModel:
    pipeline: object
    horizon_s: float
    train_end: str

    def predict(self, feats: dict, offset_cents: int, queue_contracts: float) -> float:
        x = np.asarray([fill_feature_row(feats, offset_cents, queue_contracts)])
        return float(self.pipeline.predict_proba(x)[0, 1])

    def predict_matrix(self, X: np.ndarray) -> np.ndarray:
        return self.pipeline.predict_proba(X)[:, 1]


def check_train_only(df: pl.DataFrame, train_end: str) -> None:
    dates = df["date_utc"].unique().to_list()
    late = [d for d in dates if d > train_end]
    if late:
        raise ValueError(f"fill model must be fit on train dates only; got {sorted(late)[:3]}...")


def fit_fill_model(df: pl.DataFrame, train_end: str, horizon_s: float = 30.0, C: float = 1.0) -> FillModel:
    check_train_only(df, train_end)
    X, y = probe_design(df)
    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, class_weight=None))
    pipe.fit(X, y)
    return FillModel(pipe, horizon_s, train_end)


def evaluate_fill_model(model: FillModel, df: pl.DataFrame) -> dict[str, float]:
    X, y = probe_design(df)
    p = model.predict_matrix(X)
    base = float(y.mean())
    return {
        "n": int(len(y)),
        "fill_rate": base,
        "mean_pred": float(p.mean()),
        "auc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan"),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "log_loss_constant": float(log_loss(y, np.full_like(p, base), labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
    }


def coefficients(model: FillModel) -> dict[str, float]:
    lr = model.pipeline[-1]
    return {name: float(c) for name, c in zip(FILL_FEATURES, lr.coef_[0])}


def fit_intensity_k(df: pl.DataFrame, train_end: str, horizon_s: float = 30.0, min_rows: int = 500,
                    by: str = "series") -> dict[str, float]:
    """Fit the Avellaneda-Stoikov decay k in lambda(delta) = A * exp(-k * delta) per series, train only.

    Fill probability within the horizon P maps to intensity lambda = -ln(1 - P) / horizon. k is the
    weighted slope of ln lambda against how far the probe sat from its own side's best price
    (offset +1, 0, -1, -2 -> distance -1, 0, 1, 2 cents). Using distance from the *same market's*
    best rather than from the mid avoids a cross-market confound: wide-spread markets have large
    mid distances and also trade rarely, which flattens a pooled mid-distance fit to k ~ 0.02.
    Series with fewer than ``min_rows`` probes, or a non-positive slope, use the pooled k.
    """
    check_train_only(df, train_end)
    df = df.filter(~pl.col("censored")).with_columns((-pl.col("offset_cents")).cast(pl.Float64).alias("dist"))

    def one(sub: pl.DataFrame) -> float | None:
        g = sub.group_by("dist").agg(pl.col("filled").mean().alias("p"), pl.len().alias("n")).filter(
            (pl.col("p") > 0) & (pl.col("n") >= 50)
        )
        if g.height < 2:
            return None
        lam = -np.log1p(-np.minimum(g["p"].to_numpy(), 0.999)) / horizon_s
        x = g["dist"].to_numpy()
        w = g["n"].to_numpy().astype(float)
        slope, _ = np.polyfit(x, np.log(lam), 1, w=np.sqrt(w))
        k = -float(slope)
        return k if k > 0 else None

    pooled = one(df) or 1.0
    out = {"__pooled__": pooled}
    for (s,), sub in df.group_by([by]):
        k = one(sub) if sub.height >= min_rows else None
        out[s] = k if k is not None else pooled
    return out


def series_k(ks: dict[str, float], series: str) -> float:
    return ks.get(series, ks["__pooled__"])


def summarize_probe_curve(df: pl.DataFrame) -> pl.DataFrame:
    return (
        df.filter(~pl.col("censored"))
        .group_by("offset_cents")
        .agg(pl.len().alias("n"), pl.col("filled").mean().alias("fill_rate_30s"),
             pl.col("through").mean().alias("through_share"))
        .sort("offset_cents", descending=True)
    )


def feature_names() -> Sequence[str]:
    return FILL_FEATURES
