"""Pilot charts for markout curves and pre-trade timing sensitivity."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np

from markouts import MarkoutRow


def _mean_se(values: list[float], weights: list[float] | None = None) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return float("nan"), float("nan")
    if weights is None:
        mean = float(arr.mean())
        se = float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
        return mean, se
    w = np.asarray(weights, dtype=float)
    w_sum = w.sum()
    if w_sum <= 0:
        return float("nan"), float("nan")
    mean = float(np.sum(w * arr) / w_sum)
    # Kish effective sample size for weighted standard error
    n_eff = (w_sum ** 2) / float(np.sum(w ** 2))
    var = float(np.sum(w * (arr - mean) ** 2) / w_sum)
    se = float(np.sqrt(var / max(n_eff - 1.0, 1.0)))
    return mean, se


def plot_pilot_markout_curve(
    rows: Sequence[MarkoutRow],
    market_ticker: str,
    date_utc: str,
    out_path: str | Path,
    horizons_sec: tuple[int, ...] = (5, 30, 300),
) -> Path:
    """Plot trade-weighted and contract-weighted ES, AS, and RS by horizon."""
    pre_valid = [r for r in rows if r.pretrade_valid]
    es_tw, as_tw, rs_tw = [], [], []
    es_tw_se, as_tw_se, rs_tw_se = [], [], []
    es_cw, as_cw, rs_cw = [], [], []
    counts = []

    for h in horizons_sec:
        sub = [r for r in pre_valid if r.horizon_valid.get(h, False)]
        counts.append(len(sub))
        es_vals = [float(r.es_cents) for r in sub]
        as_vals = [float(r.as_cents[h]) for r in sub]
        rs_vals = [float(r.rs_cents[h]) for r in sub]
        wts = [r.size_contracts for r in sub]

        m, s = _mean_se(es_vals)
        es_tw.append(m); es_tw_se.append(s)
        m, s = _mean_se(as_vals)
        as_tw.append(m); as_tw_se.append(s)
        m, s = _mean_se(rs_vals)
        rs_tw.append(m); rs_tw_se.append(s)

        es_cw.append(_mean_se(es_vals, wts)[0])
        as_cw.append(_mean_se(as_vals, wts)[0])
        rs_cw.append(_mean_se(rs_vals, wts)[0])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=150)

    # Panel 1: Spread decomposition across horizons
    ax = axes[0]
    x = np.arange(len(horizons_sec))
    width = 0.25
    ax.axhline(0, color="#666666", linewidth=0.9, linestyle="--")
    ax.bar(x - width, es_tw, width, yerr=es_tw_se, capsize=3, label="Effective Spread (ES)", color="#2b6cb0", alpha=0.9)
    ax.bar(x, as_tw, width, yerr=as_tw_se, capsize=3, label="Adverse Selection (AS)", color="#c53030", alpha=0.9)
    ax.bar(x + width, rs_tw, width, yerr=rs_tw_se, capsize=3, label="Realized Spread (RS = ES - AS)", color="#2f855a", alpha=0.9)

    # Overlay contract-weighted markers
    ax.scatter(x - width, es_cw, color="#1a365d", marker="D", s=28, zorder=5, label="Contract-weighted mean")
    ax.scatter(x, as_cw, color="#742a2a", marker="D", s=28, zorder=5)
    ax.scatter(x + width, rs_cw, color="#22543d", marker="D", s=28, zorder=5)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{h}s\n(n={n:,})" for h, n in zip(horizons_sec, counts)])
    ax.set_ylabel("Cents per contract (one-way, pre-fee)")
    ax.set_title("Maker Spread Decomposition by Horizon")
    ax.legend(fontsize=8, loc="best")
    ax.grid(axis="y", alpha=0.25)

    # Panel 2: Pretrade cutoff sensitivity (ts < t vs t-100ms vs t-1s) at 30s horizon
    ax2 = axes[1]
    cutoffs = [("ts < t", lambda r: r.es_cents), ("ts <= t-100ms", lambda r: r.es_100ms_cents), ("ts <= t-1s", lambda r: r.es_1s_cents)]
    labels, es_c, as_c, rs_c = [], [], [], []
    h_ref = 30 if 30 in horizons_sec else horizons_sec[0]
    for cname, getter in cutoffs:
        sub = [r for r in pre_valid if r.horizon_valid.get(h_ref, False) and getter(r) is not None and r.pretrade_mid_cents is not None]
        if not sub:
            labels.append(f"{cname}\n(n=0)")
            es_c.append(np.nan); as_c.append(np.nan); rs_c.append(np.nan)
            continue
        es_v = [float(getter(r)) for r in sub]
        # Shift AS consistently with alternative pretrade mid: d * (m_{t+h} - m_alt)
        if cname == "ts < t":
            m_alt_fn = lambda r: float(r.pretrade_mid_cents)
        elif cname == "ts <= t-100ms":
            m_alt_fn = lambda r: float(r.pretrade_mid_100ms_cents)
        else:
            m_alt_fn = lambda r: float(r.pretrade_mid_1s_cents)
        as_v = [r.taker_direction * (float(r.future_mid_cents[h_ref]) - m_alt_fn(r)) for r in sub]
        rs_v = [e - a for e, a in zip(es_v, as_v)]
        labels.append(f"{cname}\n(n={len(sub):,})")
        es_c.append(float(np.mean(es_v)))
        as_c.append(float(np.mean(as_v)))
        rs_c.append(float(np.mean(rs_v)))

    x2 = np.arange(len(labels))
    ax2.axhline(0, color="#666666", linewidth=0.9, linestyle="--")
    ax2.plot(x2, es_c, marker="o", linewidth=2, label="ES", color="#2b6cb0")
    ax2.plot(x2, as_c, marker="o", linewidth=2, label=f"AS ({h_ref}s)", color="#c53030")
    ax2.plot(x2, rs_c, marker="o", linewidth=2, label=f"RS ({h_ref}s)", color="#2f855a")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Cents per contract (trade-weighted)")
    ax2.set_title(f"Pre-Trade Cutoff Sensitivity ({h_ref}s Horizon)")
    ax2.legend(fontsize=8, loc="best")
    ax2.grid(alpha=0.25)

    fig.suptitle(
        f"Kalshi Pilot Markout Analysis — {market_ticker} ({date_utc} UTC)\n"
        f"Note: Naive trade-level SE bars shown (trades are serially dependent); pre-fee mark-to-mid proxy",
        fontsize=10.5,
    )
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out
