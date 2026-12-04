"""Audit integrated daily data, accounting, model freeze, and simulated label coverage."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
import polars as pl

from batch import SCHEMA_VERSION, _iter_dates


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_labels(frame: pl.DataFrame, bbo: pl.DataFrame, simulated: bool) -> int:
    """Check persisted labels against every intervening BBO state, not only endpoints."""
    groups = {}
    for key, group in bbo.sort(["market_ticker", "ts_ms", "segment_id", "seq"]).group_by("market_ticker"):
        groups[key[0]] = (group["ts_ms"].to_numpy(), group["segment_id"].to_numpy(),
            group["segment_end_ms"].to_numpy(), group["midpoint_cents"].to_numpy(),
            np.r_[0, np.cumsum(~group["valid_book"].to_numpy())])
    checked = 0
    for key, group in frame.group_by("market_ticker"):
        for h in (5, 30, 300):
            future_col = f"mid_{h}s" if simulated else f"future_mid_{h}s_cents"
            valid = group.filter(pl.col(future_col).is_not_null())
            if not valid.height:
                continue
            ts, segments, ends, mids, invalid = groups[key[0]]
            t = valid["ts_ms"].to_numpy()
            target = t + h * 1000
            pre = np.searchsorted(ts, t, side="left") - 1
            future = np.searchsorted(ts, target, side="right") - 1
            assert np.all(pre >= 0) and np.all(future >= 0), key
            assert np.all(segments[pre] == segments[future]) and np.all(target < ends[pre]), key
            assert np.all(invalid[future + 1] == invalid[pre + 1]), key
            assert np.all(np.isfinite(mids[pre])) and np.all(np.isfinite(mids[future])), key
            np.testing.assert_allclose(valid[future_col].to_numpy(), mids[future], atol=1e-10)
            residual = valid.select((pl.col("es_cents") - pl.col(f"as_{h}s_cents") - pl.col(f"rs_{h}s_cents")).abs().max()).item()
            assert residual is None or residual < 1e-9, (key, h, residual)
            checked += valid.height
    return checked


def main() -> None:
    for phase in ("research", "simulation"):
        manifest = json.loads(Path(f"results/integration_{phase}.json").read_text())
        assert manifest["status"] == "complete", phase
        assert all(step["returncode"] == 0 for step in manifest["steps"]), phase
    from backtest import frozen_specs
    frozen, _ = frozen_specs()  # validates source, model and cost-table hashes
    days = ["2026-10-03", *_iter_dates("2026-10-13", "2026-12-02")]
    simulated = {p.name: pl.read_parquet(p) for p in Path("data/backtest").glob("fills_*.parquet")}
    daily_checks, sim_counts, raw = [], {name: 0 for name in simulated}, []
    for d in days:
        summary = json.loads(Path(f"results/day_summary_{d}.json").read_text())
        assert summary["schema_version"] == SCHEMA_VERSION, d
        root = Path("data/processed")
        bbo = pl.read_parquet(root / "bbo" / f"date={d}" / "data.parquet")
        trades = pl.read_parquet(root / "trades" / f"date={d}" / "data.parquet")
        fills = pl.read_parquet(root / "fills_with_markouts" / f"date={d}" / "data.parquet")
        for frame in (bbo, trades):
            assert frame["recv_ts_ns"].null_count() == frame["record_index"].null_count() == 0, d
            assert frame.filter(pl.col("ts_ms") != pl.col("recv_ts_ns") // 1_000_000).height == 0, d
        assert fills.height == trades.height == summary["reconstruction_stats"]["trades_parsed"], d
        assert set(fills["schema_version"].unique().to_list()) == {SCHEMA_VERSION}, d
        checked = check_labels(fills, bbo, False)
        for name, frame in simulated.items():
            part = frame.filter(pl.col("date_utc") == d)
            sim_counts[name] += check_labels(part, bbo, True) if part.height else 0
        manifest = json.loads(Path(f"data/raw/{d}-manifest.json").read_text())
        actual = sha(Path("data/raw") / manifest["filename"])
        assert actual == manifest["sha256"], d
        raw.append({"date": d, "sha256": actual, "bytes": manifest["bytes"]})
        daily_checks.append({"date": d, "trades": fills.height, "valid_30s": summary["valid_30s_overall"]["n_trades"],
            "labels_checked": checked, "invalid_interval_exclusions": {
                str(h): fills.filter(pl.col(f"reason_{h}s") == "invalid_interval").height for h in (5, 30, 300)}})
    for path in Path("results/backtest").glob("summary_*.csv"):
        frame = pl.read_csv(path)
        residual = frame.select((pl.col("es_cents_cw") - pl.col("as_30s_cents_cw") - pl.col("rs_30s_cents_cw")).abs().max()).item()
        assert residual is None or residual < 1e-8, path
    evaluation = json.loads(Path("results/phase_d_e_test_report.json").read_text())
    assert all(row["unmatched_price_rows"] == 0 for row in evaluation["accounting_fee_scenarios"])
    suite = ET.parse("data/integration_logs/final_pytest.xml").getroot().find("testsuite")
    counts = {key: int(suite.attrib[key]) for key in ("tests", "failures", "errors", "skipped")}
    assert counts["failures"] == counts["errors"] == 0
    output = Path("results/regeneration_audit.json")
    audit = {
        "schema_version": SCHEMA_VERSION, "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_base_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "merged_pr_heads": {str(n): subprocess.check_output(["git", "rev-parse", f"origin/pr-{n}"], text=True).strip() for n in (1, 2)},
        "tests": {"passed": counts["tests"] - counts["skipped"], "skipped": counts["skipped"]},
        "daily_checks": daily_checks, "raw_files_sha256_verified": raw,
        "simulated_labels_checked": sim_counts, "backtest_freeze_sha256": sha(Path("results/backtest/frozen_backtest.json")),
        "backtest_model_hashes": {k: v for k, v in frozen.items() if k.endswith("sha256")},
        "source_sha256": {str(p): sha(p) for p in [*sorted(Path("src").glob("*.py")), *sorted(Path("tests").glob("*.py")), Path("README.md"), Path("pyproject.toml"), Path("uv.lock")]},
        "test_status": "All reported evaluation periods were previously inspected; integration regeneration is not a fresh holdout.",
        "limitations": ["Public prints do not identify exact per-order fee rounding/rebates.", "Queue allocation, latency, and absent market impact remain simulator assumptions.", "P&L uses settlement or final valid midpoint marks; valid-horizon coverage is reported separately."],
        "artifact_sha256": {str(p): sha(p) for p in sorted(Path("results").rglob("*")) if p.is_file() and p != output},
    }
    output.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"AUDIT PASS: {len(days)} daily partitions; {sum(sim_counts.values()):,} simulated horizon labels; {counts['tests'] - counts['skipped']} tests passed")


if __name__ == "__main__":
    main()
