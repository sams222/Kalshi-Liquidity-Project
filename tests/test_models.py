"""Unit tests for Phase D/E regression metrics and fill-filtering metrics."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from train import eval_regression, filter_metrics


def test_eval_regression_beats_baseline() -> None:
    y = np.array([1.0, 2.0, 3.0, 4.0])
    base = np.array([2.5, 2.5, 2.5, 2.5])
    pred = np.array([1.2, 2.1, 2.9, 3.8])
    m = eval_regression(y, pred, base)
    assert m["n"] == 4
    assert m["r2_vs_series_baseline"] > 0.95
    assert m["pearson_r"] > 0.99
    assert m["mae"] == pytest.approx(0.15)


def test_filter_metrics_retention_and_totals() -> None:
    df = pl.DataFrame(
        {
            "size_contracts": [10.0, 20.0, 30.0],
            "es_cents": [1.0, 1.0, 1.0],
            "as_30s_cents": [0.0, 2.0, 0.5],
            "rs_30s_cents": [1.0, -1.0, 0.5],
            "yes_price_cents": [50.0, 50.0, 10.0],
        }
    )
    mask = np.array([True, False, True])
    res = filter_metrics(df, mask)
    # Maker fee 0.0175*P*(1-P): 0.4375c at 50c, 0.1575c at 10c
    assert res["net_rs_tw"] == pytest.approx(((1.0 - 0.4375) + (0.5 - 0.1575)) / 2)
    assert res["total_net_rs_contract_cents"] == pytest.approx(10 * (1.0 - 0.4375) + 30 * (0.5 - 0.1575))
    assert filter_metrics(df, mask, fee_coef=0.0)["net_rs_tw"] == pytest.approx(0.75)
    assert res["n_trades"] == 2
    assert res["retention_trades"] == pytest.approx(2.0 / 3.0)
    assert res["retention_contracts"] == pytest.approx(40.0 / 60.0)
    assert res["rs_tw"] == pytest.approx(0.75)
    # Contract-weighted: (10*1.0 + 30*0.5) / 40 = 25/40 = 0.625
    assert res["rs_cw"] == pytest.approx(0.625)
    assert res["total_rs_contract_cents"] == pytest.approx(25.0)
