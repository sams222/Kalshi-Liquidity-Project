"""Exact-count retrospective rankings and paired block-bootstrap comparisons.

Selection quotas use score ranks, never realized markouts. They are descriptive
comparisons on a previously inspected period, not executable quote policies.
Bootstrap intervals condition on the fitted model and selected observations;
they do not refit models, reselect quotas, or account for research selection.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from train import filter_metrics


def tie_priorities(df: pl.DataFrame, seed: int = 42) -> np.ndarray:
    """Stable randomized ordering independent of labels and input row order."""
    keys = df.select("date_utc", "market_ticker", "ts_ms", "trade_id", "quote_side")
    priorities = []
    for row in keys.iter_rows():
        key = repr((seed, *row)).encode("utf-8")
        priorities.append(int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big"))
    return np.asarray(priorities, dtype=np.uint64)


def exact_top_k(score: np.ndarray, k: int, priorities: np.ndarray) -> np.ndarray:
    """Keep exactly k rows; hash priority resolves equal scores without labels."""
    score = np.asarray(score, dtype=float)
    if len(score) != len(priorities) or not 0 <= k <= len(score):
        raise ValueError("Invalid score, tie-priority, or retention count")
    if not np.isfinite(score).all():
        raise ValueError("Ranking scores must be finite")
    order = np.lexsort((priorities, -score))
    mask = np.zeros(len(score), dtype=bool)
    mask[order[:k]] = True
    return mask


def _summary(values: np.ndarray, estimate: float) -> dict:
    valid = values[np.isfinite(values)]
    return {
        "estimate": float(estimate),
        "ci_low": float(np.percentile(valid, 2.5)) if len(valid) else None,
        "ci_high": float(np.percentile(valid, 97.5)) if len(valid) else None,
        "se": float(np.std(valid, ddof=1)) if len(valid) > 1 else None,
        "valid_draws": int(len(valid)),
    }


def _metrics(totals: np.ndarray) -> dict[str, np.ndarray]:
    n, quantity, rs_sum, weighted_rs_sum = totals.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "rs_tw_cents": np.where(n > 0, rs_sum / n, np.nan),
            "rs_cw_cents": np.where(quantity > 0, weighted_rs_sum / quantity, np.nan),
            "total_marked_edge_dollars": weighted_rs_sum / 100.0,
        }


class PairedBootstrap:
    """Reuse the same cluster draws for every policy and paired difference."""

    def __init__(self, df: pl.DataFrame, clusters: np.ndarray, n_boot: int, seed: int):
        self.labels, self.inverse = np.unique(clusters, return_inverse=True)
        self.n_clusters = len(self.labels)
        rng = np.random.default_rng(seed)
        # Multinomial counts are equivalent to drawing n_clusters blocks with replacement.
        self.draws = rng.multinomial(self.n_clusters, np.full(self.n_clusters, 1 / self.n_clusters), size=n_boot)
        self.rs = df["rs_30s_cents"].to_numpy()
        self.quantity = df["size_contracts"].to_numpy()

    def policy(self, mask: np.ndarray) -> tuple[dict, dict]:
        aggregate = np.column_stack([
            np.bincount(self.inverse, weights=values, minlength=self.n_clusters)
            for values in (mask, self.quantity * mask, self.rs * mask, self.rs * self.quantity * mask)
        ])
        point = {key: float(value[0]) for key, value in _metrics(aggregate.sum(axis=0, keepdims=True)).items()}
        samples = _metrics(self.draws @ aggregate)
        intervals = {key: _summary(samples[key], value) for key, value in point.items()}
        if self.n_clusters < 2:
            # One block contains no information about across-block uncertainty.
            for interval in intervals.values():
                interval.update(ci_low=None, ci_high=None, se=None)
        return intervals, samples

    def compare(self, masks: dict[str, np.ndarray]) -> dict:
        evaluated = {name: self.policy(mask) for name, mask in masks.items()}
        ml_intervals, ml_samples = evaluated["ml"]
        differences = {}
        for name, (intervals, samples) in evaluated.items():
            if name == "ml":
                continue
            differences[name] = {}
            for key in ml_samples:
                delta = ml_intervals[key]["estimate"] - intervals[key]["estimate"]
                result = _summary(ml_samples[key] - samples[key], delta)
                if self.n_clusters < 2:
                    result.update(ci_low=None, ci_high=None, se=None)
                differences[name][key] = result
        return {
            "n_clusters": self.n_clusters,
            "cluster_labels": self.labels.tolist(),
            "policy_intervals": {name: pair[0] for name, pair in evaluated.items()},
            "ml_minus_baseline": differences,
        }


def matched_comparison(df: pl.DataFrame, pred_edge: np.ndarray, frozen_thr: float,
                       n_boot: int = 1000, seed: int = 42) -> dict:
    pred_edge = np.asarray(pred_edge, dtype=float)
    if df.height == 0 or n_boot < 2:
        raise ValueError("Comparison needs observations and at least two bootstrap draws")
    priorities = tie_priorities(df, seed)
    scores = {
        "ml": pred_edge,
        "spread": df["spread_cents"].to_numpy(),
        "imbalance": df["maker_side_imbalance"].to_numpy(),
        "random": np.zeros(df.height),  # random ordering from the seeded hash priorities
    }
    day = PairedBootstrap(df, df["date_utc"].to_numpy(), n_boot, seed)
    market_day = PairedBootstrap(df, (df["date_utc"] + "|" + df["market_ticker"]).to_numpy(), n_boot, seed)

    def at_count(k: int, sensitivity: bool = False) -> dict:
        masks = {name: exact_top_k(score, k, priorities) for name, score in scores.items()}
        result = {
            "n_retained_each": k,
            "retention_trades": k / df.height,
            "policies": {name: filter_metrics(df, mask) for name, mask in masks.items()},
            "day_bootstrap": day.compare(masks),
        }
        if sensitivity:
            result["market_day_bootstrap"] = market_day.compare(masks)
        return result

    frozen_count = int(np.sum(pred_edge >= frozen_thr))
    if not 0 < frozen_count <= df.height:
        raise ValueError("Frozen policy retained no observations; no matched comparison is defined")
    return {
        "method": "Exact matched observation counts; descending pre-fill scores; seeded hash tie-breaking independent of outcomes.",
        "inference": "Paired percentile 95% block bootstrap. Whole UTC days are primary; market/day blocks are a sensitivity check at the frozen policy retention.",
        "limitations": [
            "Retrospective rank quotas are not executable policies; contract quantities are reported but not matched.",
            "Intervals condition on fitted models and fixed sample selections; no model refitting or quota reselection in bootstrap draws.",
            "Few independent days limit precision; market/day blocks may understate cross-market dependence.",
            "Previously inspected test period; intervals do not adjust for model/research selection or multiple comparisons.",
        ],
        "n_boot": n_boot, "seed": seed, "n_observations": df.height,
        "primary": at_count(frozen_count, sensitivity=True),
        "curve": [at_count(max(1, round(df.height * pct / 100))) for pct in range(10, 101, 10)],
    }


def plot_matched_differences(report: dict, date_label: str, out_path: Path) -> None:
    differences = report["primary"]["day_bootstrap"]["ml_minus_baseline"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), dpi=150)
    names = ["spread", "imbalance", "random"]
    for ax, key, title in zip(axes,
        ["rs_tw_cents", "rs_cw_cents", "total_marked_edge_dollars"],
        ["Average per observation (cents)", "Contract-weighted average (cents)", "Total marked edge ($ proxy)"]):
        for i, name in enumerate(names):
            result = differences[name][key]
            point = result["estimate"]
            ax.scatter(point, i, color="#2b6cb0", zorder=3)
            if result["ci_low"] is not None:
                ax.plot([result["ci_low"], result["ci_high"]], [i, i], color="#2b6cb0", linewidth=2)
        ax.axvline(0, linestyle="--", color="#666666")
        ax.set_yticks(range(3), ["ML minus spread", "ML minus imbalance", "ML minus random"])
        ax.set_xlabel(title)
        ax.grid(axis="x", alpha=0.25)
    primary = report["primary"]
    fig.suptitle(f"Matched-Retention Differences ({date_label}, previously inspected test)\n"
        f"{primary['n_retained_each']:,} observations per filter ({primary['retention_trades']:.1%}); paired 95% CI from {primary['day_bootstrap']['n_clusters']} UTC-day blocks\n"
        "Pre-fee historical marked edge; fixed selections, no queue/fill simulation", fontsize=10)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
