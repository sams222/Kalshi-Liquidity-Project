"""Regenerate the merged research or simulation lane with logged, resumable steps.

Raw/processed daily data must already exist. Research needs Oct 13-Dec 2;
simulation needs Oct 13-Nov 22 L2 logs. Run research before simulation so the
training cost table is final before the simulator configuration is frozen.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from batch import SCHEMA_VERSION, _iter_dates

ROOT = Path(__file__).resolve().parent.parent
RESEARCH = [
    ("cost_train", ["cost_tables.py", "--label", "train"]),
    ("cost_full", ["cost_tables.py", "--label", "full", "--end", "2026-11-22"]),
    ("cost_holdout", ["cost_tables.py", "--label", "holdout", "--start", "2026-11-07", "--end", "2026-11-22"]),
    ("cost_fresh", ["cost_tables.py", "--label", "fresh", "--start", "2026-11-23", "--end", "2026-12-02"]),
    ("pin_train", ["pin.py", "--label", "train"]),
    ("pin_full", ["pin.py", "--label", "full", "--end", "2026-11-22"]),
    ("pin_robustness", ["pin_robustness.py"]),
    ("evaluation", ["evaluate.py"]),
]
SIMULATION = [
    ("probe_train", ["backtest.py", "probe", "--split", "train"]),
    ("fit", ["backtest.py", "fit"]),
    ("tune", ["backtest.py", "tune"]),
    ("freeze", ["backtest.py", "freeze"]),
    ("validation", ["backtest.py", "run", "--split", "val", "--probe"]),
    ("test", ["backtest.py", "run", "--split", "test", "--probe"]),
    ("sensitivity", ["backtest.py", "sensitivity", "--split", "test"]),
    ("report", ["backtest.py", "report"]),
]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("research", "simulation"))
    parser.add_argument("--start-at", help="Resume from a named step after its prerequisites finished")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    os.chdir(ROOT)
    end = "2026-12-02" if args.phase == "research" else "2026-11-22"
    for d in _iter_dates("2026-10-13", end):
        summary = json.loads(Path(f"results/day_summary_{d}.json").read_text())
        if summary["schema_version"] != SCHEMA_VERSION:
            raise ValueError(f"Obsolete measurement data for {d}")
    steps = RESEARCH if args.phase == "research" else SIMULATION
    names = [name for name, _ in steps]
    start = names.index(args.start_at) if args.start_at else 0
    env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2",
               OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2", POLARS_MAX_THREADS="2")
    log_dir = Path("data/integration_logs") / args.phase
    log_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(f"results/integration_{args.phase}.json")
    manifest = {
        "schema_version": SCHEMA_VERSION, "phase": args.phase, "status": "running",
        "base_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": {str(p): sha(p) for p in sorted(Path("src").glob("*.py"))},
        "resumed_at": args.start_at, "workers": args.workers,
        "test_status": "Previously inspected periods; this integration rerun is not a new holdout.",
        "steps": [],
    }
    for name, command in steps[start:]:
        if name == "freeze":
            existing = Path("results/backtest/frozen_backtest.json")
            if existing.exists():
                archive = ROOT / "data/backtest/archived_freezes" / f"{sha(existing)}.json"
                assert archive.resolve().is_relative_to(ROOT)
                archive.parent.mkdir(parents=True, exist_ok=True)
                archive.write_bytes(existing.read_bytes())
                existing.unlink()  # archived above; cmd_freeze still refuses accidental overwrite
                manifest["archived_freeze"] = str(archive.relative_to(ROOT))
        cmd = [sys.executable, "-u", str(Path("src") / command[0]), *command[1:]]
        if command[0] == "backtest.py":
            cmd += ["--workers", str(args.workers)]
        log = log_dir / f"{name}.log"
        step = {"name": name, "command": cmd, "log": str(log), "started_at_utc": datetime.now(timezone.utc).isoformat()}
        manifest["steps"].append(step)
        manifest_path.write_text(json.dumps(manifest, indent=2))
        print(f"START {args.phase}/{name}: {log}", flush=True)
        with log.open("w", encoding="utf-8") as output:
            result = subprocess.run(cmd, env=env, stdout=output, stderr=subprocess.STDOUT)
        step.update(returncode=result.returncode, finished_at_utc=datetime.now(timezone.utc).isoformat())
        if result.returncode:
            manifest["status"] = "failed"
            manifest_path.write_text(json.dumps(manifest, indent=2))
            print(log.read_text(encoding="utf-8")[-10000:], flush=True)
            raise SystemExit(result.returncode)
        manifest_path.write_text(json.dumps(manifest, indent=2))
        print(f"DONE {args.phase}/{name}", flush=True)
    manifest["status"] = "complete"
    manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest_path.write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
