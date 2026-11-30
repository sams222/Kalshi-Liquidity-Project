"""Integration test against the real 2026-09-22 sample release."""

from __future__ import annotations

from pathlib import Path
import pytest

from markouts import build_markouts, validate_against_ticker
from reconstruct import reconstruct_zst_file

SAMPLE_ZST = Path("data/raw/2026-09-22.jsonl.zst")


@pytest.mark.skipif(not SAMPLE_ZST.exists(), reason="Sample file 2026-09-22.jsonl.zst not downloaded")
def test_real_sample_reconstruct_and_markout_invariants() -> None:
    day = reconstruct_zst_file(SAMPLE_ZST, target_markets={"KXSILVER15M-26SEP221200-00"})
    assert day.stats.seq_gaps == 0
    assert day.stats.trades_parsed > 0

    rows, exclusions = build_markouts(day, horizons_sec=(5, 30, 300))
    assert len(rows) == day.stats.trades_parsed
    assert exclusions["matched_pretrade"] > 0

    for r in rows:
        if not r.pretrade_valid:
            continue
        assert 0.0 < r.pretrade_bid_cents < r.pretrade_ask_cents < 100.0
        for h in (5, 30, 300):
            if r.horizon_valid[h]:
                assert r.es_cents - r.as_cents[h] == pytest.approx(r.rs_cents[h], abs=1e-9)

    tval = validate_against_ticker(day)
    if tval.checked > 0:
        assert tval.matched / tval.checked >= 0.99
