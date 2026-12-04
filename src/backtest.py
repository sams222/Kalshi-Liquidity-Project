"""Role 4 backtest: would our own quotes have made money?

Pipeline (each step writes to ``results/backtest/`` and refuses to touch later splits early):

    uv run -p 3.14 python src/l2_events.py --start 2026-10-13 --end 2026-11-22
    uv run -p 3.14 python src/backtest.py probe   --split train      # probe quotes -> fill labels
    uv run -p 3.14 python src/backtest.py fit                        # logistic fill model + A-S k
    uv run -p 3.14 python src/backtest.py tune                       # gamma grid for A-S on train
    uv run -p 3.14 python src/backtest.py freeze                     # write frozen_backtest.json
    uv run -p 3.14 python src/backtest.py run     --split val|test   # all strategies, frozen config
    uv run -p 3.14 python src/backtest.py sensitivity --split test   # queue model and latency checks
    uv run -p 3.14 python src/backtest.py report

Split discipline: train Oct 13 - Nov 6 (all fitting and tuning), validation Nov 7 - 14, test
Nov 15 - 22. ``run`` and ``sensitivity`` on val/test read only ``frozen_backtest.json``, which is
written once from train results and records a hash of itself; nothing estimated on val/test is
ever fed back. The series universe comes from the train cost table (sample size only).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import date, timedelta
import hashlib
import json
import math
from pathlib import Path
import pickle
import time

import numpy as np
import polars as pl

from batch import SCHEMA_VERSION
from accounting import OFFICIAL_SCHEDULE, STRESS_MAKER_SCHEDULE, add_fill_accounting, add_midpoint_markouts, fee_cents_per_contract
from simulator import (
    ASK,
    BID,
    NS_PER_MS,
    TICKS_PER_CENT,
    ProbeRecorder,
    SimConfig,
    Simulator,
    l2_day_paths,
    series_of,
)
from strategies import AvellanedaStoikov, ModelGuided, NaiveJoin

SPLITS = {
    "train": ("2026-10-13", "2026-11-06"),
    "val": ("2026-11-07", "2026-11-14"),
    "test": ("2026-11-15", "2026-11-22"),
}
TRAIN_END = SPLITS["train"][1]
PROCESSED = Path("data/processed")
RESULTS = Path("results")
OUT = RESULTS / "backtest"
WORK = Path("data/backtest")  # large intermediates (not in git)
FROZEN = OUT / "frozen_backtest.json"

# Decisions taken with Sophia (Dec 3 2026)
QUOTE_SIZE = 10.0
MAX_POSITION = 100.0
BASE_LATENCY_MS = 100
GAMMA_GRID = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
FILL_HORIZON_S = 30.0
INV_PENALTY_CENTS = 1.0  # model-guided inventory skew at the position limit (fixed, not tuned)


def iter_dates(start: str, end: str) -> list[str]:
    d0, d1 = date.fromisoformat(start), date.fromisoformat(end)
    return [(d0 + timedelta(days=i)).isoformat() for i in range((d1 - d0).days + 1)]


def split_dates(split: str) -> list[str]:
    return iter_dates(*SPLITS[split])


def series_universe() -> list[str]:
    """Series with enough train data per the Role 3 train cost table (sample size only)."""
    ct = pl.read_csv(RESULTS / "cost_tables_train.csv")
    s = ct.filter((pl.col("horizon_s") == 30) & ~pl.col("low_sample") & (pl.col("series") != "ALL_SERIES"))
    return sorted(s["series"].to_list())


def series_groups(series: list[str], n: int) -> list[list[str]]:
    """Greedy balance of series across workers by train trade count."""
    ct = pl.read_csv(RESULTS / "cost_tables_train.csv").filter(pl.col("horizon_s") == 30)
    w = dict(zip(ct["series"].to_list(), ct["n_trades"].to_list()))
    groups: list[list[str]] = [[] for _ in range(n)]
    load = [0] * n
    for s in sorted(series, key=lambda x: -w.get(x, 0)):
        i = int(np.argmin(load))
        groups[i].append(s)
        load[i] += w.get(s, 0)
    return [g for g in groups if g]


# ---------------------------------------------------------------------------
# Model-guided value function (Role 3 markout model x fill model)
# ---------------------------------------------------------------------------


class FastGBDT:
    """Pure-Python walk of a fitted HistGradientBoostingRegressor, exact to float precision.

    sklearn's ``predict`` costs ~4 ms per single row (input validation and the categorical
    ColumnTransformer); the simulator calls the markout model once per side per decision, so we walk
    the fitted trees directly. ``tests`` compare it to ``gbdt.predict`` on real feature rows.
    """

    def __init__(self, gbdt) -> None:
        self.g = gbdt
        self.base = float(np.ravel(gbdt._baseline_prediction)[0])
        self.trees = []
        for (pred,) in gbdt._predictors:
            n = pred.nodes
            self.trees.append((
                n["is_leaf"].tolist(), n["value"].tolist(), n["feature_idx"].tolist(), n["num_threshold"].tolist(),
                n["missing_go_to_left"].tolist(), n["left"].tolist(), n["right"].tolist(), n["is_categorical"].tolist(),
                n["bitset_idx"].tolist(), pred.raw_left_cat_bitsets.tolist(),
            ))
        n_in = gbdt.n_features_in_
        probe = np.arange(n_in, dtype=float).reshape(1, -1)
        probe[0, -1] = 0.0
        pre = gbdt._preprocess_X(probe, reset=False)[0]
        # numeric input column j -> preprocessed position; the categorical column (last input) is re-encoded
        self.num_pos = [int(np.where(pre == j)[0][-1]) for j in range(n_in - 1)]
        self.cat_pos = [i for i in range(len(pre)) if i not in self.num_pos][0]
        self._cat_cache: dict[float, float] = {}

    def _cat_code(self, raw: float) -> float:
        c = self._cat_cache.get(raw)
        if c is None:
            row = np.zeros((1, self.g.n_features_in_))
            row[0, -1] = raw
            c = self._cat_cache[raw] = float(self.g._preprocess_X(row, reset=False)[0, self.cat_pos])
        return c

    def predict_one(self, x_num: list[float], cat_raw: float) -> float:
        xp = [0.0] * (len(x_num) + 1)
        for j, v in enumerate(x_num):
            xp[self.num_pos[j]] = v
        xp[self.cat_pos] = self._cat_code(cat_raw)
        total = self.base
        for leaf, val, fidx, thr, mleft, left, right, iscat, bidx, bits in self.trees:
            i = 0
            while not leaf[i]:
                v = xp[fidx[i]]
                if v != v:
                    go_left = mleft[i]
                elif iscat[i]:
                    c = int(v)
                    go_left = (bits[bidx[i]][c >> 5] >> (c & 31)) & 1
                else:
                    go_left = v <= thr[i]
                i = left[i] if go_left else right[i]
            total += val[i]
        return total


class ModelValue:
    """Expected net cents per contract of resting at a candidate price.

    value = P(fill within 30 s | features, offset, queue) x (ES_ours - AS_pred - maker_fee)

    ES_ours is our own price's distance from the mid (positive = we sell above / buy below mid).
    AS_pred is the frozen Role 3 hist_gbdt prediction of 30 s adverse selection for a maker on this
    side, evaluated on decision-time features (not trade-time features, which do not exist yet).
    """

    def __init__(self, fill_model_path: Path, markout_bundle_path: Path, markout_cfg_path: Path) -> None:
        with fill_model_path.open("rb") as f:
            fm = pickle.load(f)
        self.scaler = fm.pipeline[0]
        self.lr = fm.pipeline[-1]
        self.mu = self.scaler.mean_
        self.sd = self.scaler.scale_
        self.w = self.lr.coef_[0]
        self.b0 = float(self.lr.intercept_[0])
        with markout_bundle_path.open("rb") as f:
            self.bundle = pickle.load(f)
        cfg = json.loads(markout_cfg_path.read_text())
        if cfg["best_model_name"] != "hist_gbdt":
            raise ValueError("model-guided strategy expects the frozen hist_gbdt markout model")
        if cfg["train_range"][1] > TRAIN_END:
            raise ValueError("markout model was trained past the backtest train window")
        self.cols = list(self.bundle["feature_columns"])
        self.top = set(self.bundle["top_series"])
        self.fast = FastGBDT(self.bundle["gbdt"])
        self._ord: dict[str, float] = {}
        self.n_calls = 0

    def p_fill(self, rows: np.ndarray) -> np.ndarray:
        z = ((rows - self.mu) / self.sd) @ self.w + self.b0
        return 1.0 / (1.0 + np.exp(-z))

    def as_pred(self, feats: dict, series: str) -> float:
        s_ord = self._ord.get(series)
        if s_ord is None:
            s = series if series in self.top else "__OTHER__"
            s_ord = self._ord[series] = float(self.bundle["ord_enc"].transform(np.array([[s]], dtype=object))[0, 0])
        return self.fast.predict_one([float(feats[c]) for c in self.cols], s_ord)

    def __call__(self, ctx, side: int, cands: list, feats: dict) -> list[float]:
        from fill_model import fill_feature_row

        self.n_calls += 1
        st = ctx.market
        as_hat = self.as_pred(feats, st.series)
        mid = feats["mid_cents"]
        rows = []
        for off, px in cands:
            book_side = 0 if side == BID else 1
            level_px = px if side == BID else 10_000 - px
            rows.append(fill_feature_row(feats, off, st.level_units(book_side, level_px) / 100.0))
        p = self.p_fill(np.asarray(rows))
        out = []
        for (off, px), pf in zip(cands, p):
            pc = px / TICKS_PER_CENT
            es = (mid - pc) if side == BID else (pc - mid)
            fee = fee_cents_per_contract(pc, QUOTE_SIZE, "maker", st.series)
            out.append(float(pf) * (es - as_hat - fee))
        return out


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------


def build_strategies(specs: list[dict]) -> list:
    out = []
    for s in specs:
        kind = s["kind"]
        if kind == "naive":
            out.append(NaiveJoin(QUOTE_SIZE, MAX_POSITION, name=s["name"]))
        elif kind == "as":
            out.append(AvellanedaStoikov(gamma=s["gamma"], k=s["k_pooled"], k_by_series=s["k_by_series"],
                                         size_contracts=QUOTE_SIZE, max_position=MAX_POSITION, name=s["name"]))
        elif kind == "model":
            vf = ModelValue(Path(s["fill_model"]), Path(s["markout_bundle"]), Path(s["markout_config"]))
            out.append(ModelGuided(vf, size_contracts=QUOTE_SIZE, max_position=MAX_POSITION,
                                   inv_penalty_cents=INV_PENALTY_CENTS, name=s["name"]))
        else:
            raise ValueError(kind)
    return out


def run_group(job: dict) -> dict:
    """Replay ``dates`` for markets in ``series`` with the given strategies. Runs in a worker."""
    t0 = time.time()
    series = set(job["series"])
    cfg = SimConfig(queue_model=job["queue_model"], latency_ms=job["latency_ms"])
    probe = ProbeRecorder(latency_ms=job["latency_ms"]) if job.get("probe") else None
    sim = Simulator(build_strategies(job["strategies"]), cfg, markets=lambda m: series_of(m) in series, probe=probe)
    probe_rows: list[pl.DataFrame] = []
    settle_day: dict[str, str] = {}
    paths = l2_day_paths(PROCESSED, job["dates"])
    for d, p in zip(job["dates"], paths):
        sim.run_day(p)
        for m, st in sim.mkts.items():
            if st.result is not None and m not in settle_day:
                settle_day[m] = d
        if probe is not None and probe.rows:
            df = pl.DataFrame(probe.rows, infer_schema_length=None).with_columns(pl.from_epoch("t_ns", time_unit="ns").dt.strftime("%Y-%m-%d").alias("date_utc"))
            probe_rows.append(df)
            probe.rows.clear()
    last_day = job["dates"][-1]
    marks = sim.final_marks()
    pnl_rows, fill_frames = [], []
    for acc in sim.accounts:
        for m in set(acc.cash) | set(acc.position):
            mark, kind = marks.get(m, (None, "none"))
            pos = acc.position.get(m, 0.0)
            cash = acc.cash.get(m, 0.0)
            pnl_rows.append({
                "strategy": acc.name, "market": m, "series": series_of(m), "position": pos, "cash_cents": cash,
                "fees_cents": acc.fees.get(m, 0.0), "mark_cents": mark, "mark_kind": kind,
                "pnl_cents": cash + pos * (mark if mark is not None else 0.0),
                "pnl_day": settle_day.get(m, last_day),
            })
        if acc.fills:
            fill_frames.append(pl.DataFrame([asdict(f) for f in acc.fills], infer_schema_length=None))
    stats = [{"strategy": a.name, "quotes_posted": a.quotes_posted, "rejected": a.rejected} for a in sim.accounts]
    return {
        "pnl": pnl_rows,
        "fills": pl.concat(fill_frames, how="diagonal_relaxed") if fill_frames else None,
        "probes": pl.concat(probe_rows, how="diagonal_relaxed") if probe_rows else None,
        "stats": stats,
        "secs": time.time() - t0,
        "series": sorted(series),
    }


def run_parallel(dates: list[str], strategies: list[dict], queue_model: str = "prorata",
                 latency_ms: int = BASE_LATENCY_MS, probe: bool = False, workers: int = 4) -> dict:
    groups = series_groups(series_universe(), workers * 2)
    jobs = [{"dates": dates, "series": g, "strategies": strategies, "queue_model": queue_model,
             "latency_ms": latency_ms, "probe": probe} for g in groups]
    res = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(run_group, jobs):
            print(f"  group {r['series'][:3]}... done in {r['secs']:.0f}s", flush=True)
            res.append(r)
    pnl = pl.DataFrame([row for r in res for row in r["pnl"]], infer_schema_length=None)
    fills = [r["fills"] for r in res if r["fills"] is not None]
    probes = [r["probes"] for r in res if r["probes"] is not None]
    st_rows = [s for r in res for s in r["stats"]]
    stats = (pl.DataFrame(st_rows).group_by("strategy").sum() if st_rows
             else pl.DataFrame(schema={"strategy": pl.String, "quotes_posted": pl.Int64, "rejected": pl.Int64}))
    return {
        "pnl": pnl,
        "fills": pl.concat(fills, how="diagonal_relaxed") if fills else pl.DataFrame(),
        "probes": pl.concat(probes, how="diagonal_relaxed") if probes else pl.DataFrame(),
        "stats": stats,
    }


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------


def add_fill_markouts(fills: pl.DataFrame, dates: list[str]) -> pl.DataFrame:
    """Join future mids (t+5s, 30s, 300s) for evaluation only, then fees/net edge via accounting.py."""
    if fills.height == 0:
        return fills
    # Preserve invalid states and isolate each UTC partition: never forward-fill
    # a label across a reset, close, midnight, or a temporary one-sided book.
    f = fills.with_columns(
        (pl.col("recv_ns") // NS_PER_MS).alias("ts_ms"),
        pl.from_epoch("recv_ns", time_unit="ns").dt.strftime("%Y-%m-%d").alias("date_utc"),
    ).rename({"market": "market_ticker", "series": "series_ticker", "px_cents": "yes_price_cents",
              "contracts": "size_contracts"})
    mids = {h: [None] * f.height for h in (5, 30, 300)}
    for d in dates:
        bbo = pl.read_parquet(PROCESSED / "bbo" / f"date={d}" / "data.parquet").sort(
            ["market_ticker", "ts_ms", "segment_id", "seq"])
        groups = {}
        for key, group in bbo.group_by("market_ticker", maintain_order=True):
            groups[key[0]] = group
        indices = np.flatnonzero((f["date_utc"] == d).to_numpy())
        for i in indices:
            row = f.row(int(i), named=True)
            group = groups.get(row["market_ticker"])
            if group is None:
                continue
            # Cached arrays below avoid repeatedly materializing a market timeline.
            if isinstance(group, pl.DataFrame):
                group = (group["ts_ms"].to_numpy(), group["segment_id"].to_numpy(),
                         group["segment_end_ms"].to_numpy(), group["valid_book"].to_numpy(),
                         group["midpoint_cents"].to_numpy(),
                         np.r_[0, np.cumsum(~group["valid_book"].to_numpy())])
                groups[row["market_ticker"]] = group
            ts, seg, end, valid, mid, invalid = group
            pre = int(np.searchsorted(ts, row["ts_ms"], side="left")) - 1
            if pre < 0 or not valid[pre]:
                continue
            for h in (5, 30, 300):
                target = row["ts_ms"] + h * 1000
                future = int(np.searchsorted(ts, target, side="right")) - 1
                if (target < end[pre] and future >= 0 and seg[future] == seg[pre]
                        and valid[future] and invalid[future + 1] == invalid[pre + 1]):
                    mids[h][i] = float(mid[future])
    f = f.with_columns([pl.Series(f"mid_{h}s", values, dtype=pl.Float64) for h, values in mids.items()])
    return add_fill_accounting(add_midpoint_markouts(f))


def bootstrap_mean_ci(x: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    if len(x) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(pnl: pl.DataFrame, fills: pl.DataFrame, dates: list[str], stats: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for (strat,), g in pnl.group_by(["strategy"], maintain_order=True):
        daily = (
            pl.DataFrame({"pnl_day": dates})
            .join(g.group_by("pnl_day").agg(pl.col("pnl_cents").sum()), on="pnl_day", how="left")
            .fill_null(0.0)
        )
        dvals = daily.sort("pnl_day")["pnl_cents"].to_numpy() / 100.0
        cum = np.cumsum(dvals)
        mdd = float(np.max(np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:] - cum)) if len(cum) else 0.0
        lo, hi = bootstrap_mean_ci(dvals)
        f = fills.filter(pl.col("account") == strat) if fills.height else fills
        n_f = f.height
        marked = f.filter(pl.all_horizontal([pl.col(c).is_not_null() for c in ("es_cents", "as_30s_cents", "rs_30s_cents")])) if n_f else f
        contracts = float(f["size_contracts"].sum()) if n_f else 0.0

        def cw(col: str) -> float:
            if not n_f:
                return float("nan")
            ff = marked.filter(pl.col(col).is_not_null())
            return float((ff[col] * ff["size_contracts"]).sum() / ff["size_contracts"].sum()) if ff.height else float("nan")

        srow = stats.filter(pl.col("strategy") == strat)
        rows.append({
            "strategy": strat,
            "net_pnl_usd": float(g["pnl_cents"].sum()) / 100.0,
            "daily_mean_usd": float(np.mean(dvals)),
            "daily_mean_ci_low": lo / 1.0,
            "daily_mean_ci_high": hi / 1.0,
            "daily_sharpe": float(np.mean(dvals) / np.std(dvals, ddof=1)) if len(dvals) > 1 and np.std(dvals) > 0 else float("nan"),
            "max_drawdown_usd": mdd,
            "fees_usd": float(g["fees_cents"].sum()) / 100.0,
            "n_fills": n_f,
            "n_valid_30s_fills": marked.height,
            "valid_30s_contracts": float(marked["size_contracts"].sum()) if marked.height else 0.0,
            "contracts_filled": contracts,
            "markets_traded": int(g.height),
            "settled_share_of_markets": float((g["mark_kind"] == "settled").mean()) if g.height else float("nan"),
            "es_cents_cw": cw("es_cents"),
            "as_30s_cents_cw": cw("as_30s_cents"),
            "rs_30s_cents_cw": cw("rs_30s_cents"),
            "net_rs_30s_cents_cw": cw("net_rs_30s_cents"),
            "net_rs_30s_stress_cents_cw": cw("net_rs_30s_stress_cents"),
            "through_fill_share": float(f["through"].mean()) if n_f else float("nan"),
            "mean_abs_end_position": float(g["position"].abs().mean()) if g.height else float("nan"),
            "quotes_posted": int(srow["quotes_posted"][0]) if srow.height else 0,
            "fill_rate_per_quote": n_f / max(int(srow["quotes_posted"][0]), 1) if srow.height else float("nan"),
        })
    return pl.DataFrame(rows)


def per_series(pnl: pl.DataFrame, fills: pl.DataFrame) -> pl.DataFrame:
    p = pnl.group_by("strategy", "series").agg(
        (pl.col("pnl_cents").sum() / 100).alias("net_pnl_usd"), pl.len().alias("markets"))
    if fills.height:
        f = fills.group_by(pl.col("account").alias("strategy"), pl.col("series_ticker").alias("series")).agg(
            pl.len().alias("n_fills"), pl.col("size_contracts").sum().alias("contracts"),
            ((pl.col("net_rs_30s_cents") * pl.col("size_contracts")).sum() / pl.col("size_contracts").filter(pl.col("net_rs_30s_cents").is_not_null()).sum()).alias("net_rs_30s_cw"))
        p = p.join(f, on=["strategy", "series"], how="left")
    return p.sort("strategy", "net_pnl_usd")


def save(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".csv":
        df.write_csv(path)
    else:
        df.write_parquet(path)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def cmd_probe(split: str, workers: int) -> None:
    dates = split_dates(split)
    print(f"probe {split}: {dates[0]}..{dates[-1]}")
    r = run_parallel(dates, [], probe=True, workers=workers)
    save(r["probes"], WORK / f"probes_{split}.parquet")
    print(r["probes"].height, "probe rows")


def cmd_fit() -> None:
    import fill_model as fmod

    df = pl.read_parquet(WORK / "probes_train.parquet")
    fmod.check_train_only(df, TRAIN_END)
    # 1-in-3 subsample of decision instants keeps fitting fast; deterministic by row hash
    df = df.filter(pl.col("t_ns").hash(7) % 3 == 0)
    model = fmod.fit_fill_model(df, TRAIN_END, FILL_HORIZON_S)
    ks = fmod.fit_intensity_k(df, TRAIN_END, FILL_HORIZON_S)
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "fill_model.pkl").open("wb") as f:
        pickle.dump(model, f)
    report = {
        "train_range": SPLITS["train"],
        "rows": df.height,
        "train_metrics": fmod.evaluate_fill_model(model, df),
        "coefficients_standardized": fmod.coefficients(model),
        "fill_curve_train": fmod.summarize_probe_curve(df).to_dicts(),
        "as_k_by_series": ks,
    }
    (OUT / "fill_model_train.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["train_metrics"], indent=2))


def as_specs(gammas, ks: dict) -> list[dict]:
    return [{"kind": "as", "name": f"as_gamma_{g}", "gamma": g, "k_pooled": ks["__pooled__"], "k_by_series": ks}
            for g in gammas]


def cmd_tune(workers: int) -> None:
    rep = json.loads((OUT / "fill_model_train.json").read_text())
    ks = rep["as_k_by_series"]
    dates = split_dates("train")
    r = run_parallel(dates, as_specs(GAMMA_GRID, ks) + [{"kind": "naive", "name": "naive"}], workers=workers)
    fills = add_fill_markouts(r["fills"], dates) if r["fills"].height else r["fills"]
    summ = summarize(r["pnl"], fills, dates, r["stats"])
    save(summ, OUT / "train_tuning_summary.csv")
    print(summ.select("strategy", "net_pnl_usd", "daily_sharpe", "n_fills", "net_rs_30s_cents_cw"))


def cmd_freeze() -> None:
    if FROZEN.exists():
        raise SystemExit(f"{FROZEN} already exists; delete it deliberately to re-freeze")
    tune = pl.read_csv(OUT / "train_tuning_summary.csv").filter(pl.col("strategy").str.starts_with("as_gamma_"))
    # Rule fixed in advance: highest train daily Sharpe; ties -> higher net P&L.
    best = tune.sort(["daily_sharpe", "net_pnl_usd"], descending=True, nulls_last=True).row(0, named=True)
    gamma = float(best["strategy"].removeprefix("as_gamma_"))
    rep = json.loads((OUT / "fill_model_train.json").read_text())
    cfg = {
        "schema_version": SCHEMA_VERSION,
        "simulator_version": "continuous_validity_v2",
        "test_status": "Previously inspected splits; integration regeneration is not a fresh holdout.",
        "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path("src") / f"{name}.py" for name in ("accounting", "simulator", "strategies", "fill_model", "backtest")]},
        "markout_config_sha256": hashlib.sha256((RESULTS / "models" / "frozen_config.json").read_bytes()).hexdigest(),
        "train_cost_table_sha256": hashlib.sha256((RESULTS / "cost_tables_train.csv").read_bytes()).hexdigest(),
        "frozen_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "train_range": SPLITS["train"],
        "series": series_universe(),
        "quote_size": QUOTE_SIZE,
        "max_position": MAX_POSITION,
        "latency_ms": BASE_LATENCY_MS,
        "queue_model": "prorata",
        "as_gamma": gamma,
        "as_gamma_rule": "max train daily Sharpe over grid " + str(list(GAMMA_GRID)),
        "as_k_by_series": rep["as_k_by_series"],
        "fill_model": str(WORK / "fill_model.pkl"),
        "fill_model_sha256": hashlib.sha256((WORK / "fill_model.pkl").read_bytes()).hexdigest(),
        "markout_bundle": str(RESULTS / "models" / "model_bundle.pkl"),
        "markout_bundle_sha256": hashlib.sha256((RESULTS / "models" / "model_bundle.pkl").read_bytes()).hexdigest(),
        "markout_config": str(RESULTS / "models" / "frozen_config.json"),
        "inv_penalty_cents": INV_PENALTY_CENTS,
    }
    FROZEN.write_text(json.dumps(cfg, indent=2))
    print(json.dumps({k: v for k, v in cfg.items() if k not in ("as_k_by_series", "series")}, indent=2))


def frozen_specs() -> tuple[dict, list[dict]]:
    cfg = json.loads(FROZEN.read_text())
    if cfg.get("schema_version") != SCHEMA_VERSION or cfg.get("simulator_version") != "continuous_validity_v2":
        raise ValueError("Obsolete backtest freeze; regenerate probes, fit, tune and freeze for the current pipeline")
    for key, path in (("fill_model_sha256", cfg["fill_model"]), ("markout_bundle_sha256", cfg["markout_bundle"])):
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != cfg[key]:
            raise ValueError(f"{path} changed after the backtest was frozen")
    for filename, expected in cfg.get("source_sha256", {}).items():
        if hashlib.sha256(Path(filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"{filename} changed after the backtest freeze")
    for filename, key in ((cfg["markout_config"], "markout_config_sha256"), (str(RESULTS / "cost_tables_train.csv"), "train_cost_table_sha256")):
        if hashlib.sha256(Path(filename).read_bytes()).hexdigest() != cfg[key]:
            raise ValueError(f"{filename} changed after the backtest freeze")
    ks = cfg["as_k_by_series"]
    specs = [
        {"kind": "naive", "name": "naive"},
        {"kind": "as", "name": "avellaneda_stoikov", "gamma": cfg["as_gamma"], "k_pooled": ks["__pooled__"],
         "k_by_series": ks},
        {"kind": "model", "name": "model_guided", "fill_model": cfg["fill_model"],
         "markout_bundle": cfg["markout_bundle"], "markout_config": cfg["markout_config"]},
    ]
    return cfg, specs


def cmd_run(split: str, workers: int, queue_model: str | None = None, latency: int | None = None,
            tag: str = "", probe: bool = False) -> pl.DataFrame:
    cfg, specs = frozen_specs()
    if split == "train":
        # Model-guided is in-sample on train (both models were fit there), so it is not reported.
        specs = [s for s in specs if s["kind"] != "model"]
    dates = split_dates(split)
    qm = queue_model or cfg["queue_model"]
    lat = cfg["latency_ms"] if latency is None else latency
    print(f"run {split} queue={qm} latency={lat}ms")
    r = run_parallel(dates, specs, queue_model=qm, latency_ms=lat, probe=probe, workers=workers)
    fills = add_fill_markouts(r["fills"], dates) if r["fills"].height else r["fills"]
    name = f"{split}{tag}"
    save(fills, WORK / f"fills_{name}.parquet")
    save(r["pnl"], WORK / f"pnl_{name}.parquet")
    if probe:
        save(r["probes"], WORK / f"probes_{split}.parquet")
    summ = summarize(r["pnl"], fills, dates, r["stats"]).with_columns(
        pl.lit(split).alias("split"), pl.lit(qm).alias("queue_model"), pl.lit(lat).alias("latency_ms"))
    save(summ, OUT / f"summary_{name}.csv")
    save(per_series(r["pnl"], fills), OUT / f"per_series_{name}.csv")
    print(summ.select("strategy", "net_pnl_usd", "daily_mean_ci_low", "daily_mean_ci_high", "n_fills",
                      "net_rs_30s_cents_cw"))
    return summ


def cmd_sensitivity(split: str, workers: int) -> None:
    out = []
    for qm in ("pessimistic", "optimistic"):
        out.append(cmd_run(split, workers, queue_model=qm, tag=f"_queue_{qm}"))
    for lat in (0, 500):
        out.append(cmd_run(split, workers, latency=lat, tag=f"_latency_{lat}"))
    save(pl.concat(out, how="diagonal_relaxed"), OUT / f"sensitivity_{split}.csv")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["probe", "fit", "tune", "freeze", "run", "sensitivity", "report"])
    ap.add_argument("--split", default="train", choices=list(SPLITS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--probe", action="store_true", help="also record probes during run (fill-model evaluation)")
    a = ap.parse_args()
    if a.cmd == "probe":
        cmd_probe(a.split, a.workers)
    elif a.cmd == "fit":
        cmd_fit()
    elif a.cmd == "tune":
        cmd_tune(a.workers)
    elif a.cmd == "freeze":
        cmd_freeze()
    elif a.cmd == "run":
        cmd_run(a.split, a.workers, probe=a.probe)
    elif a.cmd == "sensitivity":
        cmd_sensitivity(a.split, a.workers)
    elif a.cmd == "report":
        from backtest_report import main as report_main

        report_main()


if __name__ == "__main__":
    main()
