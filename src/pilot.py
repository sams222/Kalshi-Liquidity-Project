"""End-to-end single-market/single-day Phase B pilot runner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from batch import SCHEMA_VERSION

from charts import plot_pilot_markout_curve
from markouts import DEFAULT_HORIZONS_SEC, MarkoutRow, build_markouts, validate_against_ticker
from reconstruct import reconstruct_zst_file


def _rows_to_polars(rows: list[MarkoutRow], horizons_sec: tuple[int, ...]) -> pl.DataFrame:
    records = []
    for r in rows:
        rec = {
            "trade_id": r.trade_id,
            "market_ticker": r.market_ticker,
            "series_ticker": r.series_ticker,
            "session_id": r.session_id,
            "ts_ms": r.ts_ms,
            "yes_price_cents": r.yes_price_cents,
            "size_contracts": r.size_contracts,
            "taker_direction": r.taker_direction,
            "pretrade_valid": r.pretrade_valid,
            "exclusion_reason": r.exclusion_reason,
            "pretrade_age_ms": r.pretrade_age_ms,
            "pretrade_bid_cents": r.pretrade_bid_cents,
            "pretrade_ask_cents": r.pretrade_ask_cents,
            "pretrade_spread_cents": r.pretrade_spread_cents,
            "pretrade_mid_cents": r.pretrade_mid_cents,
            "pretrade_mid_100ms_cents": r.pretrade_mid_100ms_cents,
            "pretrade_mid_1s_cents": r.pretrade_mid_1s_cents,
            "es_cents": r.es_cents,
            "es_100ms_cents": r.es_100ms_cents,
            "es_1s_cents": r.es_1s_cents,
        }
        for h in horizons_sec:
            rec[f"valid_{h}s"] = r.horizon_valid[h]
            rec[f"reason_{h}s"] = r.horizon_reason[h]
            rec[f"future_mid_{h}s_cents"] = r.future_mid_cents[h]
            rec[f"as_{h}s_cents"] = r.as_cents[h]
            rec[f"rs_{h}s_cents"] = r.rs_cents[h]
        records.append(rec)
    return pl.DataFrame(records)


def run_pilot(
    raw_zst: Path,
    market_ticker: str,
    date_utc: str,
    out_dir: Path,
) -> dict:
    day = reconstruct_zst_file(raw_zst, target_markets={market_ticker})
    rows, exclusions = build_markouts(day, horizons_sec=DEFAULT_HORIZONS_SEC)
    ticker_val = validate_against_ticker(day)

    out_dir.mkdir(parents=True, exist_ok=True)
    slug = f"{date_utc}_{market_ticker}"
    parquet_path = out_dir / f"pilot_{slug}.parquet"
    chart_path = out_dir / f"pilot_{slug}_markouts.png"
    report_path = out_dir / f"pilot_{slug}_summary.json"

    df = _rows_to_polars(rows, DEFAULT_HORIZONS_SEC)
    df.write_parquet(parquet_path)
    plot_pilot_markout_curve(rows, market_ticker, date_utc, chart_path, DEFAULT_HORIZONS_SEC)

    pre_valid = [r for r in rows if r.pretrade_valid]
    horizon_summary = {}
    for h in DEFAULT_HORIZONS_SEC:
        sub = [r for r in pre_valid if r.horizon_valid[h]]
        if sub:
            w = np.array([r.size_contracts for r in sub], dtype=float)
            es_arr = np.array([r.es_cents for r in sub], dtype=float)
            as_arr = np.array([r.as_cents[h] for r in sub], dtype=float)
            rs_arr = np.array([r.rs_cents[h] for r in sub], dtype=float)
            horizon_summary[f"{h}s"] = {
                "n_trades": len(sub),
                "total_contracts": float(w.sum()),
                "es_trade_mean_cents": float(es_arr.mean()),
                "as_trade_mean_cents": float(as_arr.mean()),
                "rs_trade_mean_cents": float(rs_arr.mean()),
                "es_contract_mean_cents": float(np.average(es_arr, weights=w)),
                "as_contract_mean_cents": float(np.average(as_arr, weights=w)),
                "rs_contract_mean_cents": float(np.average(rs_arr, weights=w)),
            }
        else:
            horizon_summary[f"{h}s"] = {"n_trades": 0}

    summary = {
        "schema_version": SCHEMA_VERSION,
        "time_basis": "collector receipt milliseconds",
        "date_utc": date_utc,
        "market_ticker": market_ticker,
        "raw_file": str(raw_zst),
        "reconstruction_stats": {
            "total_lines": day.stats.total_lines,
            "sessions_seen": day.stats.sessions_seen,
            "snapshots_applied": day.stats.snapshots_applied,
            "deltas_applied": day.stats.deltas_applied,
            "deltas_without_snapshot": day.stats.deltas_without_snapshot,
            "seq_gaps": day.stats.seq_gaps,
            "trades_parsed": day.stats.trades_parsed,
            "duplicate_trade_ids": day.stats.duplicate_trade_ids,
        },
        "ticker_validation": {
            "checked": ticker_val.checked,
            "matched": ticker_val.matched,
            "mismatched": ticker_val.mismatched,
            "match_rate": (ticker_val.matched / ticker_val.checked) if ticker_val.checked else None,
            "skipped_no_book": ticker_val.skipped_no_book,
            "skipped_empty_ticker": ticker_val.skipped_empty_ticker,
        },
        "exclusions": dict(exclusions),
        "horizons": horizon_summary,
        "artifacts": {
            "parquet": str(parquet_path),
            "chart": str(chart_path),
        },
    }
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single-market/single-day markout pilot.")
    parser.add_argument("--raw", type=Path, default=Path("data/raw/2026-10-03.jsonl.zst"))
    parser.add_argument("--market", type=str, default="KXETH15M-26OCT030515-15")
    parser.add_argument("--date", type=str, default="2026-10-03")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    summary = run_pilot(args.raw, args.market, args.date, args.out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
