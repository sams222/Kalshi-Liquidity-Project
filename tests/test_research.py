"""Unit tests for Phase C cluster bootstrap and series inventory."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from research import cluster_bootstrap_mean, select_series_inventory


def test_cluster_bootstrap_mean_exact_and_weighted() -> None:
    # Two clusters with identical means => bootstrap SE = 0
    vals = np.array([2.0, 2.0, 2.0, 2.0])
    clusters = np.array(["c1", "c1", "c2", "c2"])
    res = cluster_bootstrap_mean(vals, clusters, n_boot=200)
    assert res["mean"] == pytest.approx(2.0)
    assert res["se"] == pytest.approx(0.0)
    assert res["n_clusters"] == 2

    # Different cluster means => positive SE
    vals2 = np.array([1.0, 1.0, 5.0, 5.0])
    w2 = np.array([1.0, 1.0, 3.0, 3.0])
    res2 = cluster_bootstrap_mean(vals2, clusters, weights=w2, n_boot=300)
    # Weighted mean: (2*1 + 6*5) / 8 = 4.0
    assert res2["mean"] == pytest.approx(4.0)
    assert res2["se"] > 0.0


def test_select_series_inventory_respects_thresholds() -> None:
    df = pl.DataFrame(
        {
            "series_ticker": ["A"] * 6 + ["B"] * 6,
            "date_utc": [f"2026-10-1{i}" for i in range(6)] * 2,
            "market_ticker": ["A-1"] * 6 + ["B-1"] * 6,
            "pretrade_valid": [True] * 12,
            "valid_5s": [True] * 12,
            "valid_30s": [True] * 12,
            "valid_300s": [True] * 12,
            "size_contracts": [10.0] * 12,
            "es_cents": [1.0] * 12,
            "as_30s_cents": [0.5] * 12,
            "rs_30s_cents": [0.5] * 12,
        }
    )
    rows, chosen = select_series_inventory(df, min_valid_30s=5, top_k=2)
    assert len(rows) == 2
    assert set(chosen) == {"A", "B"}
