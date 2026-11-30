"""Resumable SHA-256-verified downloader for sams222/kalshi-data releases."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path
import subprocess

from batch import verify_manifest_sha256


def iter_dates(start: str, end: str) -> list[str]:
    d0 = date.fromisoformat(start)
    d1 = date.fromisoformat(end)
    out = []
    cur = d0
    while cur <= d1:
        out.append(cur.isoformat())
        cur += timedelta(days=1)
    return out


def download_date(d: str, raw_dir: Path, repo: str = "sams222/kalshi-data") -> str:
    zst = raw_dir / f"{d}.jsonl.zst"
    man = raw_dir / f"{d}-manifest.json"
    val = raw_dir / f"{d}-validation.txt"
    if zst.exists() and man.exists() and val.exists() and verify_manifest_sha256(zst, man):
        return f"{d}: cached (sha256 ok)"

    raw_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "gh",
        "release",
        "download",
        f"data-{d}",
        "--repo",
        repo,
        "--dir",
        str(raw_dir),
        "--clobber",
    ]
    subprocess.run(cmd, check=True)
    if man.exists() and zst.exists() and not verify_manifest_sha256(zst, man):
        raise ValueError(f"SHA-256 mismatch after downloading {d}")
    mb = zst.stat().st_size / 1e6 if zst.exists() else 0.0
    return f"{d}: downloaded ({mb:.2f} MB)"


def main() -> None:
    parser = argparse.ArgumentParser(description="Download kalshi-data releases for a date range.")
    parser.add_argument("--start", required=True, help="Start UTC date YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="End UTC date YYYY-MM-DD")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--repo", default="sams222/kalshi-data")
    args = parser.parse_args()

    for d in iter_dates(args.start, args.end):
        print(download_date(d, args.raw_dir, args.repo), flush=True)


if __name__ == "__main__":
    main()
