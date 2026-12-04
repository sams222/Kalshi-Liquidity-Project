"""Resumable daily batch pipeline producing partitioned Parquet tables."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
from typing import Sequence

import polars as pl

from markouts import DEFAULT_HORIZONS_SEC, MarkoutRow, build_markouts, validate_against_ticker
from reconstruct import ReconstructedDay, SIZE_SCALE, reconstruct_zst_file, ticks_to_cents

SCHEMA_VERSION = "v4_continuous_valid_book"


def verify_manifest_sha256(zst_path: Path, manifest_path: Path) -> bool:
    """Verify compressed file SHA-256 against its manifest JSON if present."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = manifest.get("sha256")
    if not expected:
        return True
    h = hashlib.sha256()
    with zst_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest() == expected


BBO_SCHEMA = {
    "date_utc": pl.String,
    "market_ticker": pl.String,
    "session_id": pl.Int64,
    "segment_id": pl.Int64,
    "segment_end_ms": pl.Int64,
    "ts_ms": pl.Int64,
    "recv_ts_ns": pl.Int64,
    "event_ts_ms": pl.Int64,
    "record_index": pl.Int64,
    "seq": pl.Int64,
    "best_bid_cents": pl.Float64,
    "best_ask_cents": pl.Float64,
    "bid_depth_contracts": pl.Float64,
    "ask_depth_contracts": pl.Float64,
    "midpoint_cents": pl.Float64,
    "valid_book": pl.Boolean,
    "validity_reason": pl.String,
}

TRADES_SCHEMA = {
    "date_utc": pl.String,
    "trade_id": pl.String,
    "market_ticker": pl.String,
    "series_ticker": pl.String,
    "session_id": pl.Int64,
    "ts_ms": pl.Int64,
    "recv_ts_ns": pl.Int64,
    "event_ts_ms": pl.Int64,
    "record_index": pl.Int64,
    "seq": pl.Int64,
    "yes_price_cents": pl.Float64,
    "size_contracts": pl.Float64,
    "taker_direction": pl.Int64,
    "is_block_trade": pl.Boolean,
}

METADATA_SCHEMA = {
    "date_utc": pl.String,
    "market_ticker": pl.String,
    "series_ticker": pl.String,
    "open_ts_ms": pl.Int64,
    "close_ts_ms": pl.Int64,
    "determined_ts_ms": pl.Int64,
    "settled_ts_ms": pl.Int64,
    "deactivated_ts_ms": pl.Int64,
    "result": pl.String,
    "metadata_observed_at_ms": pl.Int64,
}


def _markouts_schema(horizons_sec: tuple[int, ...]) -> dict[str, pl.DataType]:
    schema: dict[str, pl.DataType] = {
        "date_utc": pl.String,
        "schema_version": pl.String,
        "trade_id": pl.String,
        "market_ticker": pl.String,
        "series_ticker": pl.String,
        "session_id": pl.Int64,
        "ts_ms": pl.Int64,
        "yes_price_cents": pl.Float64,
        "size_contracts": pl.Float64,
        "taker_direction": pl.Int64,
        "is_block_trade": pl.Boolean,
        "pretrade_valid": pl.Boolean,
        "exclusion_reason": pl.String,
        "pretrade_age_ms": pl.Int64,
        "pretrade_bid_cents": pl.Float64,
        "pretrade_ask_cents": pl.Float64,
        "pretrade_spread_cents": pl.Float64,
        "pretrade_mid_cents": pl.Float64,
        "pretrade_bid_depth_contracts": pl.Float64,
        "pretrade_ask_depth_contracts": pl.Float64,
        "pretrade_imbalance": pl.Float64,
        "pretrade_microprice_cents": pl.Float64,
        "pretrade_mid_100ms_cents": pl.Float64,
        "pretrade_mid_1s_cents": pl.Float64,
        "es_cents": pl.Float64,
        "es_100ms_cents": pl.Float64,
        "es_1s_cents": pl.Float64,
    }
    for h in horizons_sec:
        schema[f"valid_{h}s"] = pl.Boolean
        schema[f"reason_{h}s"] = pl.String
        schema[f"future_mid_{h}s_cents"] = pl.Float64
        schema[f"as_{h}s_cents"] = pl.Float64
        schema[f"rs_{h}s_cents"] = pl.Float64
    return schema


def _bbo_df(day: ReconstructedDay, date_utc: str) -> pl.DataFrame:
    rows = []
    for mt, states in day.bbo_by_market.items():
        for st in states:
            rows.append(
                {
                    "date_utc": date_utc,
                    "market_ticker": mt,
                    "session_id": st.session_id,
                    "segment_id": st.segment_id,
                    "segment_end_ms": day.segment_end_ms.get((mt, st.segment_id)),
                    "ts_ms": st.ts_ms,
                    "recv_ts_ns": st.recv_ts_ns,
                    "event_ts_ms": st.event_ts_ms,
                    "record_index": st.record_index,
                    "seq": st.seq,
                    "best_bid_cents": ticks_to_cents(st.best_yes_bid) if st.best_yes_bid is not None else None,
                    "best_ask_cents": ticks_to_cents(st.best_yes_ask) if st.best_yes_ask is not None else None,
                    "bid_depth_contracts": st.yes_bid_depth_units / SIZE_SCALE,
                    "ask_depth_contracts": st.yes_ask_depth_units / SIZE_SCALE,
                    "midpoint_cents": ticks_to_cents(st.midpoint_ticks) if st.midpoint_ticks is not None else None,
                    "valid_book": st.valid_book,
                    "validity_reason": st.validity_reason,
                }
            )
    return pl.DataFrame(rows, schema=BBO_SCHEMA)


def _trades_df(day: ReconstructedDay, date_utc: str) -> pl.DataFrame:
    rows = [
        {
            "date_utc": date_utc,
            "trade_id": t.trade_id,
            "market_ticker": t.market_ticker,
            "series_ticker": t.series_ticker,
            "session_id": t.session_id,
            "ts_ms": t.ts_ms,
            "recv_ts_ns": t.recv_ts_ns,
            "event_ts_ms": t.event_ts_ms,
            "record_index": t.record_index,
            "seq": t.seq,
            "yes_price_cents": ticks_to_cents(t.yes_price_ticks),
            "size_contracts": t.size_units / SIZE_SCALE,
            "taker_direction": t.taker_direction,
            "is_block_trade": t.is_block_trade,
        }
        for t in day.trades
    ]
    return pl.DataFrame(rows, schema=TRADES_SCHEMA)


def _metadata_df(day: ReconstructedDay, date_utc: str) -> pl.DataFrame:
    rows = [
        {
            "date_utc": date_utc,
            "market_ticker": m.market_ticker,
            "series_ticker": m.series_ticker,
            "open_ts_ms": m.open_ts_ms,
            "close_ts_ms": m.close_ts_ms,
            "determined_ts_ms": m.determined_ts_ms,
            "settled_ts_ms": m.settled_ts_ms,
            "deactivated_ts_ms": m.deactivated_ts_ms,
            "result": m.result,
            "metadata_observed_at_ms": m.metadata_observed_at_ms,
        }
        for m in day.metadata_by_market.values()
    ]
    return pl.DataFrame(rows, schema=METADATA_SCHEMA)


def _markouts_df(rows: Sequence[MarkoutRow], date_utc: str, horizons_sec: tuple[int, ...]) -> pl.DataFrame:
    records = []
    for r in rows:
        rec = {
            "date_utc": date_utc,
            "schema_version": SCHEMA_VERSION,
            "trade_id": r.trade_id,
            "market_ticker": r.market_ticker,
            "series_ticker": r.series_ticker,
            "session_id": r.session_id,
            "ts_ms": r.ts_ms,
            "yes_price_cents": r.yes_price_cents,
            "size_contracts": r.size_contracts,
            "taker_direction": r.taker_direction,
            "is_block_trade": r.is_block_trade,
            "pretrade_valid": r.pretrade_valid,
            "exclusion_reason": r.exclusion_reason,
            "pretrade_age_ms": r.pretrade_age_ms,
            "pretrade_bid_cents": r.pretrade_bid_cents,
            "pretrade_ask_cents": r.pretrade_ask_cents,
            "pretrade_spread_cents": r.pretrade_spread_cents,
            "pretrade_mid_cents": r.pretrade_mid_cents,
            "pretrade_bid_depth_contracts": r.pretrade_bid_depth_contracts,
            "pretrade_ask_depth_contracts": r.pretrade_ask_depth_contracts,
            "pretrade_imbalance": r.pretrade_imbalance,
            "pretrade_microprice_cents": r.pretrade_microprice_cents,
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
    return pl.DataFrame(records, schema=_markouts_schema(horizons_sec))


def process_day(
    date_utc: str,
    raw_dir: Path,
    processed_dir: Path,
    results_dir: Path,
    target_markets: set[str] | None = None,
    overwrite: bool = False,
) -> dict:
    """Process one UTC day into partitioned Parquet tables and a day summary JSON."""
    markout_out = processed_dir / "fills_with_markouts" / f"date={date_utc}" / "data.parquet"
    summary_out = results_dir / f"day_summary_{date_utc}.json"
    if markout_out.exists() and summary_out.exists() and not overwrite:
        cached = json.loads(summary_out.read_text(encoding="utf-8"))
        if cached.get("schema_version") == SCHEMA_VERSION:
            return cached

    zst_path = raw_dir / f"{date_utc}.jsonl.zst"
    manifest_path = raw_dir / f"{date_utc}-manifest.json"
    if not zst_path.exists():
        raise FileNotFoundError(f"Missing raw file: {zst_path}")
    if manifest_path.exists() and not verify_manifest_sha256(zst_path, manifest_path):
        raise ValueError(f"SHA-256 verification failed for {zst_path}")

    day = reconstruct_zst_file(zst_path, target_markets=target_markets)
    rows, exclusions = build_markouts(day, horizons_sec=DEFAULT_HORIZONS_SEC)
    ticker_val = validate_against_ticker(day)

    mdf = _markouts_df(rows, date_utc, DEFAULT_HORIZONS_SEC)
    for sub, df in (
        ("bbo", _bbo_df(day, date_utc)),
        ("trades", _trades_df(day, date_utc)),
        ("market_metadata", _metadata_df(day, date_utc)),
        ("fills_with_markouts", mdf),
    ):
        part_dir = processed_dir / sub / f"date={date_utc}"
        part_dir.mkdir(parents=True, exist_ok=True)
        df.write_parquet(part_dir / "data.parquet")

    valid_30 = mdf.filter(pl.col("pretrade_valid") & pl.col("valid_30s"))
    series_summary = (
        mdf.group_by("series_ticker")
        .agg(
            pl.len().alias("total_trades"),
            pl.col("market_ticker").n_unique().alias("unique_markets"),
            pl.col("pretrade_valid").sum().alias("pretrade_valid_trades"),
            (pl.col("pretrade_valid") & pl.col("valid_30s")).sum().alias("valid_30s_trades"),
            pl.col("size_contracts").filter(pl.col("pretrade_valid") & pl.col("valid_30s")).sum().alias("valid_30s_contracts"),
            pl.col("es_cents").filter(pl.col("pretrade_valid") & pl.col("valid_30s")).mean().alias("es_30s_mean"),
            pl.col("as_30s_cents").filter(pl.col("pretrade_valid") & pl.col("valid_30s")).mean().alias("as_30s_mean"),
            pl.col("rs_30s_cents").filter(pl.col("pretrade_valid") & pl.col("valid_30s")).mean().alias("rs_30s_mean"),
        )
        .sort(["valid_30s_trades", "series_ticker"], descending=[True, False])
    )

    summary = {
        "date_utc": date_utc,
        "schema_version": SCHEMA_VERSION,
        "reconstruction_stats": {
            "total_lines": day.stats.total_lines,
            "sessions_seen": day.stats.sessions_seen,
            "snapshots_applied": day.stats.snapshots_applied,
            "deltas_applied": day.stats.deltas_applied,
            "deltas_without_snapshot": day.stats.deltas_without_snapshot,
            "seq_gaps": day.stats.seq_gaps,
            "trades_parsed": day.stats.trades_parsed,
            "duplicate_trade_ids": day.stats.duplicate_trade_ids,
            "bbo_rows_emitted": sum(len(v) for v in day.bbo_by_market.values()),
            "metadata_markets": len(day.metadata_by_market),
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
        "valid_30s_overall": {
            "n_trades": valid_30.height,
            "es_mean": valid_30["es_cents"].mean() if valid_30.height else None,
            "as_mean": valid_30["as_30s_cents"].mean() if valid_30.height else None,
            "rs_mean": valid_30["rs_30s_cents"].mean() if valid_30.height else None,
        },
        "top_series": series_summary.head(25).to_dicts(),
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _process_day_worker(args_tuple: tuple[str, Path, Path, Path, bool]) -> dict:
    d, raw_dir, processed_dir, results_dir, overwrite = args_tuple
    return process_day(
        date_utc=d,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        results_dir=results_dir,
        overwrite=overwrite,
    )


def _iter_dates(start: str, end: str) -> list[str]:
    from datetime import date, timedelta
    d0 = date.fromisoformat(start)
    d1 = date.fromisoformat(end)
    out: list[str] = []
    cur = d0
    while cur <= d1:
        out.append(cur.isoformat())
        cur += timedelta(days=1)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full-day markout batch extraction.")
    parser.add_argument("--dates", nargs="+", help="UTC dates YYYY-MM-DD")
    parser.add_argument("--start", help="Start UTC date YYYY-MM-DD (inclusive)")
    parser.add_argument("--end", help="End UTC date YYYY-MM-DD (inclusive)")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker processes")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.dates:
        dates = args.dates
    elif args.start and args.end:
        dates = _iter_dates(args.start, args.end)
    else:
        parser.error("Provide either --dates or --start and --end")

    summaries: list[dict] = []
    if args.workers <= 1 or len(dates) <= 1:
        for d in dates:
            summaries.append(
                process_day(
                    date_utc=d,
                    raw_dir=args.raw_dir,
                    processed_dir=args.processed_dir,
                    results_dir=args.results_dir,
                    overwrite=args.overwrite,
                )
            )
    else:
        max_w = min(args.workers, len(dates), os.cpu_count() or 4)
        tasks = [
            (d, args.raw_dir, args.processed_dir, args.results_dir, args.overwrite)
            for d in dates
        ]
        with ProcessPoolExecutor(max_workers=max_w) as pool:
            futs = {pool.submit(_process_day_worker, t): t[0] for t in tasks}
            for fut in as_completed(futs):
                s = fut.result()
                summaries.append(s)
                rate = s["ticker_validation"]["match_rate"]
                rate_str = f"{rate:.5f}" if rate is not None else "n/a"
                print(
                    f"Finished {s['date_utc']}: valid30={s['valid_30s_overall']['n_trades']} "
                    f"ticker_match={rate_str}",
                    flush=True,
                )
        summaries.sort(key=lambda x: x["date_utc"])

    for summary in summaries:
        d = summary["date_utc"]
        print(f"=== {d} ===")
        print(json.dumps({k: v for k, v in summary.items() if k != "top_series"}, indent=2))
        print("Top 15 series by valid_30s_trades:")
        for row in summary["top_series"][:15]:
            print(
                f"  {row['series_ticker']:28s} valid30={row['valid_30s_trades']:6d}/{row['total_trades']:6d} "
                f"mkts={row['unique_markets']:3d} ES={row['es_30s_mean'] or 0:6.3f} "
                f"AS={row['as_30s_mean'] or 0:6.3f} RS={row['rs_30s_mean'] or 0:6.3f}"
            )


if __name__ == "__main__":
    main()
