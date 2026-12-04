"""Quote advisor: replay a historical market and score both sides of the book over time.

For each selected market-day this precomputes, along the valid BBO timeline:
  - predicted 30s adverse selection for a resting bid and a resting ask,
  - expected edge = half spread - predicted AS - maker fee at the quote price,
  - a quote / marginal / pull signal using the frozen validation threshold,
and for every observed public fill the advisor's call on the side that was hit,
alongside what actually happened (realized AS, RS, fee-net RS).

Only the frozen model and features computed strictly before each decision time
are used. Markets are chosen by a fixed rule (the busiest market of each day by
valid 30s fills) rather than by how well the model does on them.

Usage:
  uv run python src/advisor.py --start 2026-11-15 --end 2026-11-22
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import pickle

import numpy as np
import polars as pl

from batch import SCHEMA_VERSION, _iter_dates
from features import build_market_indexes, compute_day_features
from fees import MAKER_FEE_COEF, maker_fee_cents_array

MARGINAL_BAND_CENTS = 0.5
MAX_TIMELINE_POINTS = 3000


def load_frozen(results_dir: Path) -> tuple[dict, dict]:
    models_dir = results_dir / "models"
    cfg = json.loads((models_dir / "frozen_config.json").read_text(encoding="utf-8"))
    if cfg.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Model uses an obsolete time basis; rebuild daily data and retrain first.")
    with (models_dir / "model_bundle.pkl").open("rb") as f:
        bundle = pickle.load(f)
    return cfg, bundle


def predict_as(feat_df: pl.DataFrame, bundle: dict, model_name: str) -> np.ndarray:
    """Predict AS_30s for feature rows with the frozen model (no labels needed)."""
    cols = list(bundle["feature_columns"])
    x_num = feat_df.select(cols).to_numpy().astype(float)
    top = set(bundle["top_series"])
    s_col = np.array([s if s in top else "__OTHER__" for s in feat_df["series_ticker"].to_list()], dtype=object)
    if model_name == "hist_gbdt":
        s_ord = bundle["ord_enc"].transform(s_col.reshape(-1, 1))
        return bundle["gbdt"].predict(np.column_stack([x_num, s_ord]))
    if model_name == "full_ridge":
        return bundle["ridge_pipe"].predict(np.column_stack([x_num, s_col]))
    if model_name == "simple_spread_imb_ridge":
        i_s, i_i = cols.index("spread_cents"), cols.index("maker_side_imbalance")
        return bundle["simple_pipe"].predict(x_num[:, [i_s, i_i]])
    raise ValueError(f"Unknown model {model_name}")


def edge_cents(half_spread: np.ndarray, pred_as: np.ndarray, quote_px: np.ndarray, fee_coef: float) -> np.ndarray:
    return half_spread - pred_as - maker_fee_cents_array(quote_px, fee_coef)


def signal_of(edge: float, thr: float) -> str:
    if edge >= thr:
        return "quote"
    if edge >= thr - MARGINAL_BAND_CENTS:
        return "marginal"
    return "pull"


def _r(x: float, nd: int = 3) -> float | None:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return None
    return round(float(x), nd)


def select_markets(processed_dir: Path, dates: list[str]) -> list[tuple[str, str]]:
    """Fixed rule: busiest market of each UTC day by valid 30s public fills."""
    picks: list[tuple[str, str]] = []
    for d in dates:
        p = processed_dir / "fills_with_markouts" / f"date={d}" / "data.parquet"
        if not p.exists():
            continue
        m = pl.read_parquet(p).filter(pl.col("pretrade_valid") & pl.col("valid_30s"))
        if m.height == 0:
            continue
        top = m.group_by("market_ticker").len().sort(["len", "market_ticker"], descending=[True, False]).head(1)
        picks.append((d, top["market_ticker"][0]))
    return picks


def build_market_replay(
    processed_dir: Path,
    date_utc: str,
    market: str,
    cfg: dict,
    bundle: dict,
) -> dict:
    model_name = cfg["best_model_name"]
    thr = float(cfg["frozen_edge_threshold_cents"])
    fee_coef = float(cfg.get("maker_fee_coef", MAKER_FEE_COEF))

    def part(name: str) -> pl.DataFrame:
        return pl.read_parquet(processed_dir / name / f"date={date_utc}" / "data.parquet").filter(
            pl.col("market_ticker") == market
        )

    bbo = part("bbo")
    trades = part("trades")
    meta = part("market_metadata")
    markouts = part("fills_with_markouts")
    series = markouts["series_ticker"][0] if markouts.height else market.split("-")[0]

    idx = build_market_indexes(bbo, trades, meta, markets=[market], series_by_market={market: series})[market]
    if not idx.b_ts:
        raise ValueError(f"No valid book for {market} on {date_utc}")

    # Decision grid over the valid book span: at least 1s apart, capped in count.
    t0, t1 = idx.b_ts[0], idx.b_ts[-1]
    step = max(1000, int(math.ceil((t1 - t0) / MAX_TIMELINE_POINTS)))
    grid = list(range(t0 + 1, t1 + 2, step))

    rows: list[dict] = []
    for ts in grid:
        state = idx.state_index(ts)
        b_i = state[0]
        if b_i < 0:
            continue
        # Skip decision points whose last valid state belongs to a segment that has ended
        # (a book gap): look up the raw BBO validity at ts.
        for side in (1, -1):
            f = idx.features_at(ts, side, state=state)
            if f is None:
                continue
            f["ts_ms"] = ts
            f["series_ticker"] = series
            f["bbo_i"] = b_i
            rows.append(f)
    if not rows:
        raise ValueError(f"No valid book for {market} on {date_utc}")
    feat = pl.DataFrame(rows)

    # Mask out decision points that fall inside invalid-book stretches.
    raw = bbo.sort(["ts_ms", "segment_id", "seq"])
    r_ts = raw["ts_ms"].to_numpy()
    r_valid = raw["valid_book"].to_numpy() & raw["midpoint_cents"].is_not_null().to_numpy()
    pos = np.searchsorted(r_ts, feat["ts_ms"].to_numpy(), side="left") - 1
    in_valid = np.where(pos >= 0, r_valid[np.clip(pos, 0, None)], False)
    feat = feat.with_columns(pl.Series("book_ok", in_valid)).filter(pl.col("book_ok"))

    pred = predict_as(feat, bundle, model_name)
    q_side = feat["quote_side"].to_numpy()
    spread = feat["spread_cents"].to_numpy()
    mid = feat["mid_cents"].to_numpy()
    quote_px = mid - q_side * 0.5 * spread
    edge = edge_cents(0.5 * spread, pred, quote_px, fee_coef)
    feat = feat.with_columns(pl.Series("pred_as", pred), pl.Series("edge", edge))

    bid = feat.filter(pl.col("quote_side") == 1).sort("ts_ms")
    ask = feat.filter(pl.col("quote_side") == -1).sort("ts_ms")
    joined = bid.join(
        ask.select(["ts_ms", pl.col("pred_as").alias("ask_pred_as"), pl.col("edge").alias("ask_edge"),
                    pl.col("dir_ret_30s").alias("ask_dir_ret_30s")]),
        on="ts_ms",
        how="inner",
    )
    b_bid = np.array(idx.b_bid)
    b_ask = np.array(idx.b_ask)
    b_bd = np.array(idx.b_bd)
    b_ad = np.array(idx.b_ad)
    bi = joined["bbo_i"].to_numpy()

    timeline = {
        "t": joined["ts_ms"].to_list(),
        "bid": [_r(x, 2) for x in b_bid[bi]],
        "ask": [_r(x, 2) for x in b_ask[bi]],
        "bid_depth": [_r(x, 0) for x in b_bd[bi]],
        "ask_depth": [_r(x, 0) for x in b_ad[bi]],
        "imbalance": [_r(x, 3) for x in joined["maker_side_imbalance"].to_list()],  # bid-side view
        "ret_30s": [_r(-x, 2) if x is not None else None for x in joined["dir_ret_30s"].to_list()],
        "vol_60s": [_r(x, 3) for x in joined["vol_60s"].to_list()],
        "min_to_close": [_r(x, 2) for x in joined["min_to_close"].to_list()],
        "bid_pred_as": [_r(x) for x in joined["pred_as"].to_list()],
        "bid_edge": [_r(x) for x in joined["edge"].to_list()],
        "ask_pred_as": [_r(x) for x in joined["ask_pred_as"].to_list()],
        "ask_edge": [_r(x) for x in joined["ask_edge"].to_list()],
    }

    # Observed fills: advisor call on the side that was hit, vs realized outcome.
    fills = compute_day_features(markouts, bbo, trades, meta)
    fill_rows: list[dict] = []
    scoreboard: dict = {}
    if fills.height:
        f_pred = predict_as(fills, bundle, model_name)
        f_qs = fills["quote_side"].to_numpy()
        f_qpx = fills["mid_cents"].to_numpy() - f_qs * 0.5 * fills["spread_cents"].to_numpy()
        f_edge = edge_cents(0.5 * fills["spread_cents"].to_numpy(), f_pred, f_qpx, fee_coef)
        f_fee = maker_fee_cents_array(fills["yes_price_cents"].to_numpy(), fee_coef)
        rs = fills["rs_30s_cents"].to_numpy()
        net = rs - f_fee
        sig = [signal_of(e, thr) for e in f_edge]
        for i, r in enumerate(fills.iter_rows(named=True)):
            fill_rows.append(
                {
                    "t": r["ts_ms"],
                    "price": _r(r["yes_price_cents"], 2),
                    "size": _r(r["size_contracts"], 2),
                    "maker_side": "bid" if r["quote_side"] > 0 else "ask",
                    "pred_as": _r(f_pred[i]),
                    "edge": _r(f_edge[i]),
                    "signal": sig[i],
                    "as_30s": _r(r["as_30s_cents"]),
                    "rs_30s": _r(rs[i]),
                    "net_rs_30s": _r(net[i]),
                }
            )
        take = f_edge >= thr

        def summ(mask: np.ndarray) -> dict:
            n = int(mask.sum())
            if n == 0:
                return {"n": 0}
            return {
                "n": n,
                "share": _r(n / len(mask), 4),
                "rs_tw": _r(float(rs[mask].mean())),
                "net_rs_tw": _r(float(net[mask].mean())),
                "as_tw": _r(float(fills["as_30s_cents"].to_numpy()[mask].mean())),
            }

        scoreboard = {"all": summ(np.ones(len(rs), dtype=bool)), "taken": summ(take), "avoided": summ(~take)}

    return {
        "market_ticker": market,
        "series_ticker": series,
        "date_utc": date_utc,
        "ticker_close_ms": idx.ticker_close_ms,
        "model": model_name,
        "threshold_cents": thr,
        "marginal_band_cents": MARGINAL_BAND_CENTS,
        "maker_fee_coef": fee_coef,
        "timeline_step_ms": step,
        "timeline": timeline,
        "fills": fill_rows,
        "scoreboard": scoreboard,
    }


def test_week_summary(results_dir: Path) -> dict | None:
    """Headline test-week numbers from evaluate.py, shown on the page next to the replays."""
    p = results_dir / "phase_d_e_test_report.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text(encoding="utf-8"))
    econ = r["economic_evaluation"]
    pa, pb = econ["policy_a_all"], econ["policy_b_frozen"]
    plc = r.get("random_filter_placebo", {})
    spread_rule = plc.get("matched_wide_spread_rule", {})
    model = r["frozen_model"]
    return {
        "range": r["test_range"],
        "n_fills": r["test_rows"],
        "r2_vs_series_baseline": _r(r["test_metrics"][model]["r2_vs_series_baseline"], 4),
        "all_rs_tw": _r(pa["rs_tw"]),
        "all_net_rs_tw": _r(pa.get("net_rs_tw")),
        "filter_share": _r(pb["retention_trades"], 4),
        "filter_rs_tw": _r(pb["rs_tw"]),
        "filter_net_rs_tw": _r(pb.get("net_rs_tw")),
        "random_rs_tw_p95": _r(plc.get("random_rs_tw_p95")),
        "spread_rule_rs_tw": _r(spread_rule.get("rs_tw")),
        "spread_rule_net_rs_tw": _r(spread_rule.get("net_rs_tw")),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Precompute quote-advisor replays for selected market-days.")
    ap.add_argument("--start", default="2026-11-15")
    ap.add_argument("--end", default="2026-11-22")
    ap.add_argument("--markets", nargs="*", help="Explicit DATE:MARKET pairs instead of the busiest-market rule")
    ap.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--out-dir", type=Path, default=Path("advisor/data"))
    args = ap.parse_args()

    cfg, bundle = load_frozen(args.results_dir)
    if args.markets:
        picks = [tuple(x.split(":", 1)) for x in args.markets]
    else:
        picks = select_markets(args.processed_dir, _iter_dates(args.start, args.end))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    index = []
    for d, mkt in picks:
        rep = build_market_replay(args.processed_dir, d, mkt, cfg, bundle)
        fname = f"{d}_{mkt}.json"
        (args.out_dir / fname).write_text(json.dumps(rep, separators=(",", ":")), encoding="utf-8")
        sb = rep["scoreboard"]
        index.append(
            {
                "file": fname,
                "date_utc": d,
                "market_ticker": mkt,
                "series_ticker": rep["series_ticker"],
                "n_fills": sb.get("all", {}).get("n", 0),
                "n_points": len(rep["timeline"]["t"]),
                "scoreboard": sb,
            }
        )
        print(f"{d} {mkt}: {len(rep['timeline']['t'])} points, {len(rep['fills'])} fills | {sb}", flush=True)

    (args.out_dir / "index.json").write_text(
        json.dumps(
            {
                "evaluation": test_week_summary(args.results_dir),
                "selection_rule": "Busiest market of each UTC day by valid 30s public fills (fixed in advance).",
                "range": [args.start, args.end],
                "model": cfg["best_model_name"],
                "threshold_cents": cfg["frozen_edge_threshold_cents"],
                "maker_fee_coef": cfg.get("maker_fee_coef", MAKER_FEE_COEF),
                "markets": index,
            },
            indent=1,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
