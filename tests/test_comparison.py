"""Fair counts, label-independent ties, and paired uncertainty are substantive gates."""

import numpy as np
import polars as pl
import pytest

from comparison import PairedBootstrap, exact_top_k, matched_comparison, tie_priorities


def sample():
    return pl.DataFrame({
        "date_utc": ["2026-11-15"] * 4 + ["2026-11-16"] * 4,
        "market_ticker": ["MKT-A", "MKT-A", "MKT-B", "MKT-B"] * 2,
        "ts_ms": list(range(8)), "trade_id": [f"t{i}" for i in range(8)],
        "quote_side": [1.] * 8, "spread_cents": [1.] * 8,
        "maker_side_imbalance": [0.] * 8,
        "size_contracts": [1., 2., 1., 2.] * 2,
        "es_cents": [2.] * 8, "as_30s_cents": [1., 2., -1., 3.] * 2,
        "rs_30s_cents": [1., 0., 3., -1.] * 2,
    })


def test_tied_scores_have_exact_counts_and_ignore_row_order_and_labels():
    df = sample()
    mask = exact_top_k(np.ones(df.height), 3, tie_priorities(df))
    assert mask.sum() == 3
    chosen = set(df.filter(pl.Series(mask))["trade_id"])
    shuffled = df.reverse().with_columns(pl.lit(-999.).alias("rs_30s_cents"))
    mask2 = exact_top_k(np.ones(df.height), 3, tie_priorities(shuffled))
    assert set(shuffled.filter(pl.Series(mask2))["trade_id"]) == chosen
    assert exact_top_k(np.ones(8), 0, tie_priorities(df)).sum() == 0
    assert exact_top_k(np.ones(8), 8, tie_priorities(df)).sum() == 8
    with pytest.raises(ValueError, match="finite"):
        exact_top_k(np.full(8, np.nan), 3, tie_priorities(df))


def test_paired_identical_policies_have_exactly_zero_difference_intervals():
    df = sample()
    mask = np.array([True, False] * 4)
    boot = PairedBootstrap(df, df["date_utc"].to_numpy(), n_boot=300, seed=42)
    result = boot.compare({"ml": mask, "same": mask})
    assert result["n_clusters"] == 2
    for ci in result["ml_minus_baseline"]["same"].values():
        assert ci["estimate"] == ci["ci_low"] == ci["ci_high"] == 0


def test_whole_day_uncertainty_preserves_shared_shocks_and_quantity_weighting():
    df = sample().with_columns(pl.Series("rs_30s_cents", [0., 0., 0., 0., 10., 10., 10., 10.]))
    boot = PairedBootstrap(df, df["date_utc"].to_numpy(), n_boot=300, seed=42)
    ci, samples = boot.policy(np.ones(8, dtype=bool))
    assert ci["rs_tw_cents"]["estimate"] == 5
    assert ci["rs_tw_cents"]["ci_low"] == 0
    assert ci["rs_tw_cents"]["ci_high"] == 10
    # Eight observations are only two independent days; repeated trades do not shrink the interval.
    assert set(samples["rs_tw_cents"]) <= {0., 5., 10.}
    expected = float((df["rs_30s_cents"] * df["size_contracts"]).sum() / 100)
    assert ci["total_marked_edge_dollars"]["estimate"] == pytest.approx(expected)


def test_matched_report_matches_counts_even_with_all_baseline_scores_tied():
    df = sample()
    report = matched_comparison(df, np.arange(8, dtype=float), frozen_thr=4., n_boot=100)
    assert report["primary"]["n_retained_each"] == 4
    for point in [report["primary"], *report["curve"]]:
        counts = {policy["n_trades"] for policy in point["policies"].values()}
        assert counts == {point["n_retained_each"]}
    final = report["curve"][-1]["day_bootstrap"]["ml_minus_baseline"]
    assert all(ci["estimate"] == ci["ci_low"] == ci["ci_high"] == 0
               for policy in final.values() for ci in policy.values())
    assert report["primary"]["market_day_bootstrap"]["n_clusters"] == 4


def test_single_cluster_does_not_claim_zero_uncertainty():
    df = sample().filter(pl.col("date_utc") == "2026-11-15")
    boot = PairedBootstrap(df, df["date_utc"].to_numpy(), n_boot=10, seed=42)
    intervals, _ = boot.policy(np.ones(df.height, dtype=bool))
    assert all(ci["ci_low"] is None and ci["ci_high"] is None for ci in intervals.values())


def test_paired_difference_cancels_shared_day_shocks():
    df = sample().with_columns(pl.Series("rs_30s_cents", [1., 0., 1., 0., 101., 100., 101., 100.]))
    ml = np.array([True, False] * 4)
    boot = PairedBootstrap(df, df["date_utc"].to_numpy(), n_boot=100, seed=42)
    result = boot.compare({"ml": ml, "baseline": ~ml})
    for key in ("rs_tw_cents", "rs_cw_cents"):
        ci = result["ml_minus_baseline"]["baseline"][key]
        assert ci["estimate"] == ci["ci_low"] == ci["ci_high"] == 1
