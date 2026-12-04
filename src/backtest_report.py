"""Charts and a markdown summary for the Role 4 backtest (reads results/backtest/*)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from backtest import OUT, SPLITS, WORK, split_dates  # noqa: E402

COLORS = {"naive": "#257de0", "avellaneda_stoikov": "#f47230", "model_guided": "#00b894"}
LABELS = {"naive": "Naive (join best)", "avellaneda_stoikov": "Avellaneda-Stoikov", "model_guided": "Model-guided"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def chart_cumulative(split: str, path: Path) -> None:
    pnl = pl.read_parquet(WORK / f"pnl_{split}.parquet")
    dates = split_dates(split)
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    ends = []
    for strat in ("naive", "avellaneda_stoikov", "model_guided"):
        g = pnl.filter(pl.col("strategy") == strat)
        if g.height == 0:
            continue
        daily = (pl.DataFrame({"pnl_day": dates}).join(g.group_by("pnl_day").agg(pl.col("pnl_cents").sum()),
                                                        on="pnl_day", how="left").fill_null(0.0).sort("pnl_day"))
        cum = np.cumsum(daily["pnl_cents"].to_numpy()) / 100.0
        x = np.arange(len(dates))
        ax.plot(x, cum, color=COLORS[strat], linewidth=2, marker="o", markersize=4, label=LABELS[strat])
        ends.append([cum[-1], cum[-1], strat, x[-1]])
    # direct end labels, nudged apart so close finishes stay readable
    span = max(1.0, max(abs(e[0]) for e in ends) * 0.07)
    ends.sort(key=lambda e: e[0])
    for i in range(1, len(ends)):
        if ends[i][1] - ends[i - 1][1] < span:
            ends[i][1] = ends[i - 1][1] + span
    for val, ypos, strat, xe in ends:
        ax.annotate(f"{LABELS[strat]}  {'−' if val < 0 else ''}${abs(val):,.0f}", (xe, val), xytext=(xe + 0.15, ypos), textcoords="data",
                    va="center", fontsize=8.5, color=INK)
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_xticks(range(len(dates)), [d[5:] for d in dates], rotation=0)
    ax.set_ylabel("Cumulative net P&L ($), settlement/final-mid marks", color=INK2, fontsize=9)
    ax.set_title(f"Would our quotes have made money? {split} days {dates[0]} to {dates[-1]}", color=INK, fontsize=11,
                 loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    _style(ax)
    ax.set_xlim(-0.3, len(dates) - 1 + 2.4)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_edge(split: str, path: Path) -> None:
    s = pl.read_csv(OUT / f"summary_{split}.csv")
    strats = [x for x in ("naive", "avellaneda_stoikov", "model_guided") if x in s["strategy"].to_list()]
    comps = [("es_cents_cw", "Spread captured"), ("as_30s_cents_cw", "Adverse selection (30s)"),
             ("net_rs_30s_cents_cw", "Net edge after fees")]
    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    w = 0.26
    shades = ["#9cc3f0", "#ec4647", "#191919"]
    for j, (col, lab) in enumerate(comps):
        vals = [float(s.filter(pl.col("strategy") == st)[col][0]) for st in strats]
        vals = [-v if col.startswith("as_") else v for v in vals]
        xs = np.arange(len(strats)) + (j - 1) * (w + 0.02)
        ax.bar(xs, vals, width=w, color=shades[j], label=lab if j != 1 else "Adverse selection (30s, cost)")
        for xv, v in zip(xs, vals):
            ax.annotate(f"{v:+.2f}", (xv, v), xytext=(0, 3 if v >= 0 else -11), textcoords="offset points",
                        ha="center", fontsize=8, color=INK)
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_xticks(range(len(strats)), [LABELS[x] for x in strats])
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.12 * (hi - lo), hi + 0.05 * (hi - lo))
    ax.set_ylabel("Cents per contract (contract-weighted)", color=INK2, fontsize=9)
    ax.set_title(f"Where each strategy's edge goes, per filled contract ({split})", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8.5)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_fill_curve(path: Path) -> None:
    rep = json.loads((OUT / "fill_model_train.json").read_text())
    curve = rep["fill_curve_train"]
    labels = {1: "Improve 1¢", 0: "Join best", -1: "1¢ behind", -2: "2¢ behind"}
    fig, ax = plt.subplots(figsize=(6.5, 3.8), dpi=150)
    xs = [labels[c["offset_cents"]] for c in curve]
    ys = [100 * c["fill_rate_30s"] for c in curve]
    th = [100 * c["fill_rate_30s"] * c["through_share"] for c in curve]
    ax.bar(xs, ys, color="#257de0", width=0.5, label="Filled within 30s")
    ax.bar(xs, th, color="#f47230", width=0.5, label="of which price traded through us")
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:.2f}%", (x, y), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5)
    ax.set_ylabel("Share of probe quotes (%)", color=INK2, fontsize=9)
    ax.set_title("Fill probability by quote placement (train probes)", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8.5)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_sensitivity(split: str, path: Path) -> None:
    base = pl.read_csv(OUT / f"summary_{split}.csv").with_columns(pl.lit("Base: pro-rata, 100 ms").alias("scenario"))
    rows = [base]
    for tag, lab in (("_queue_pessimistic", "Pessimistic queue"), ("_queue_optimistic", "Optimistic queue"),
                     ("_latency_0", "0 ms latency"), ("_latency_500", "500 ms latency")):
        p = OUT / f"summary_{split}{tag}.csv"
        if p.exists():
            rows.append(pl.read_csv(p).with_columns(pl.lit(lab).alias("scenario")))
    d = pl.concat(rows, how="diagonal_relaxed")
    scen = d["scenario"].unique(maintain_order=True).to_list()
    strats = [x for x in ("naive", "avellaneda_stoikov", "model_guided") if x in d["strategy"].to_list()]
    fig, ax = plt.subplots(figsize=(8.5, 4), dpi=150)
    w = 0.8 / len(strats)
    for j, st in enumerate(strats):
        vals = [float(d.filter((pl.col("scenario") == sc) & (pl.col("strategy") == st))["net_pnl_usd"].sum())
                for sc in scen]
        xs = np.arange(len(scen)) + (j - (len(strats) - 1) / 2) * w
        ax.bar(xs, vals, width=w * 0.92, color=COLORS[st], label=LABELS[st])
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_xticks(range(len(scen)), scen, fontsize=8.5)
    ax.set_ylabel("Net P&L ($), settlement/final-mid marks", color=INK2, fontsize=9)
    ax.set_title(f"How much the answer depends on queue and latency assumptions ({split})", color=INK, fontsize=11,
                 loc="left")
    ax.legend(frameon=False, fontsize=8.5)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fill_model_out_of_sample() -> dict:
    """Score the frozen train-only fill model on later probes (no refit)."""
    import pickle

    import fill_model as fmod

    with (WORK / "fill_model.pkl").open("rb") as f:
        model = pickle.load(f)
    out = {}
    for split in ("val", "test"):
        p = WORK / f"probes_{split}.parquet"
        if p.exists():
            df = pl.read_parquet(p)
            out[split] = {**fmod.evaluate_fill_model(model, df),
                          "fill_curve": fmod.summarize_probe_curve(df).to_dicts()}
    (OUT / "fill_model_out_of_sample.json").write_text(json.dumps(out, indent=2))
    return out


def write_summary() -> None:
    """Keep published numbers tied to the regenerated CSVs rather than a hand-edited headline."""
    cfg = json.loads((OUT / "frozen_backtest.json").read_text())
    lines = [
        "# Role 4: Historical quoting simulation",
        "",
        f"Measurement schema: `{cfg['schema_version']}`. Simulator: `{cfg['simulator_version']}`.",
        "",
        "These periods were previously inspected. This integration rerun is not a fresh holdout.",
        "",
        "P&L values use settlement for resolved markets and the last valid midpoint for unresolved inventory. "
        "They are hypothetical historical outcomes under the stated execution assumptions.",
    ]
    for split in ("val", "test"):
        table = pl.read_csv(OUT / f"summary_{split}.csv")
        lines += ["", f"## {split.title()} ({SPLITS[split][0]} to {SPLITS[split][1]})", "",
            "| Strategy | Net P&L ($) | Mean daily P&L 95% CI ($) | Valid 30s fills / all fills | Net 30s edge (cents/contract) | Settled share of traded markets |",
            "|---|---:|---:|---:|---:|---:|"]
        for r in table.iter_rows(named=True):
            lines.append(f"| {LABELS[r['strategy']]} | {r['net_pnl_usd']:+.2f} | "
                f"[{r['daily_mean_ci_low']:+.2f}, {r['daily_mean_ci_high']:+.2f}] | "
                f"{r['n_valid_30s_fills']:,} / {r['n_fills']:,} | {r['net_rs_30s_cents_cw']:+.3f} | "
                f"{r['settled_share_of_markets']:.1%} |")
    sensitivity = pl.read_csv(OUT / "sensitivity_test.csv")
    lines += ["", "## Queue and latency sensitivity", "",
        "| Strategy | Queue model | Latency (ms) | Net P&L ($) | Net 30s edge (cents/contract) |",
        "|---|---|---:|---:|---:|"]
    for r in sensitivity.iter_rows(named=True):
        lines.append(f"| {LABELS[r['strategy']]} | {r['queue_model']} | {r['latency_ms']} | "
                     f"{r['net_pnl_usd']:+.2f} | {r['net_rs_30s_cents_cw']:+.3f} |")
    lines += ["", "## Method and limits", "",
        f"- {len(cfg['series'])} series selected by training sample size; {cfg['quote_size']:g} contracts per quote, "
        f"inventory setting {cfg['max_position']:g} per market, baseline latency {cfg['latency_ms']} ms.",
        f"- FIFO queue with pro-rata cancellation allocation; A-S gamma {cfg['as_gamma']:g} chosen by the unchanged training-only Sharpe rule.",
        "- The logistic fill model is trained on simulated probe outcomes. It validates consistency with the simulator, not actual order-level fills.",
        "- Snapshots and sequence/session resets discard feature history and queued-order state. Temporary invalid quotes restart history. "
        "Future-price labels require a continuous valid book within the same date and segment.",
        "- ES, AS, RS and net 30s edge use the same valid 30s fill sample. Total P&L includes all fills and terminal inventory marks; "
        "missing markout labels do not erase cash trades.",
        "- Fee multipliers follow the July 7, 2026 schedule. Per-print rounding approximates direct-member charges; "
        "signed revenue and per-order rounding/rebate history are not recoverable from public prints. Incentive income is zero.",
        "- Queue allocation, latency, absent market impact, and uncertain executable fill quantities remain modeling assumptions. "
        "The difference from average public-maker markouts is not an identified causal queue-position cost.",
        "- The quote-time inventory setting is not a portfolio-wide capital budget. Pending fills and late cancellations can create additional exposure.",
        "- The freeze records model, source, configuration and training-cost-table hashes. A changed dependency causes the run to fail.",
        "", "## Reproduce", "", "```sh",
        "uv sync",
        "uv run python src/l2_events.py --start 2026-10-13 --end 2026-11-22 --workers 3",
        "uv run python src/regenerate_integrated.py research",
        "uv run python src/regenerate_integrated.py simulation --workers 3",
        "```", "",
        "The research command requires v4 daily partitions through December 2. See the root README for downloads and batch processing. "
        "The simulation command archives an existing freeze before writing a new one. Step logs are under `data/integration_logs/`; "
        "run manifests are `results/integration_research.json` and `results/integration_simulation.json`.",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    fill_model_out_of_sample()
    for split in ("val", "test"):
        if (WORK / f"pnl_{split}.parquet").exists():
            chart_cumulative(split, OUT / f"cumulative_pnl_{split}.png")
            chart_edge(split, OUT / f"edge_decomposition_{split}.png")
        if (OUT / f"summary_{split}_queue_pessimistic.csv").exists():
            chart_sensitivity(split, OUT / f"sensitivity_{split}.png")
    if (OUT / "fill_model_train.json").exists():
        chart_fill_curve(OUT / "fill_curve_train.png")
    write_summary()
    print("charts written to", OUT)


if __name__ == "__main__":
    main()
