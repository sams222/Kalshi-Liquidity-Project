"""Tests for the accounting library: fees, fill accounting, and LIP scoring."""

from __future__ import annotations

import polars as pl
import pytest

from accounting import (
    FeeSchedule,
    LIPProgram,
    OFFICIAL_SCHEDULE,
    STRESS_MAKER_SCHEDULE,
    account_fill,
    add_fill_accounting,
    fee_cents_per_contract,
    lip_distance_multiplier,
    lip_order_score,
    lip_period_reward_cents,
    lip_reference_price,
    lip_side_share,
    taker_fee_brief,
    trade_fee_cents,
)


def test_brief_taker_fee_formula() -> None:
    assert taker_fee_brief(50.0) == 2.0  # 0.07*0.25*100 = 1.75 -> 2
    assert taker_fee_brief(1.0) == 1.0  # 0.0693 -> 1
    assert taker_fee_brief(90.0) == 1.0  # 0.63 -> 1


def test_trade_level_rounding_vs_contract_rounding() -> None:
    # 100 contracts at 50c: 175c exactly under trade rounding, 200c under per-contract cent rounding.
    assert trade_fee_cents(50.0, 100, "taker") == pytest.approx(175.0)
    per_contract_cent = FeeSchedule(rounding="contract", round_unit_cents=1.0)
    assert trade_fee_cents(50.0, 100, "taker", schedule=per_contract_cent) == pytest.approx(200.0)
    assert fee_cents_per_contract(50.0, 100, "taker") == pytest.approx(1.75)
    # Default rounds to the centicent (0.01c): one contract pays 1.75c; cent rounding gives the brief's 2c.
    assert fee_cents_per_contract(50.0, 1, "taker") == pytest.approx(1.75)
    assert fee_cents_per_contract(50.0, 1, "taker", schedule=FeeSchedule(round_unit_cents=1.0)) == 2.0
    # Fractional print: 0.1 contract at 50c -> 0.175c, rounds to 0.18c (1.8c per contract), not a full cent.
    assert trade_fee_cents(50.0, 0.1, "taker") == pytest.approx(0.18)
    # 1 contract at 33c: 0.07*0.33*0.67*100 = 1.5477c -> 1.55c.
    assert trade_fee_cents(33.0, 1, "taker") == pytest.approx(1.55)
    # Exact multiple of a cent must not round up from float noise: 0.07*0.5*0.5*100*4 = 7.0
    assert trade_fee_cents(50.0, 4, "taker") == pytest.approx(7.0)


def test_maker_fee_official_vs_stress() -> None:
    # 15-minute crypto series is not in the Non-Standard table: official maker fee is zero.
    assert fee_cents_per_contract(50.0, 10, "maker", "KXBTC15M") == 0.0
    # Stress scenario charges 0.0175*0.25*100*10 = 4.375 -> 4.38c on the print.
    assert fee_cents_per_contract(50.0, 10, "maker", "KXBTC15M", STRESS_MAKER_SCHEDULE) == pytest.approx(0.438)
    # Listed series with maker multiplier 1, and KXMVE with 2.
    assert trade_fee_cents(50.0, 100, "maker", "KXFED") == pytest.approx(43.75)
    assert trade_fee_cents(50.0, 100, "maker", "KXMVE") == pytest.approx(87.5)
    assert trade_fee_cents(50.0, 1, "maker", "KXFED", FeeSchedule(round_unit_cents=1.0)) == 1.0  # 0.4375 -> 1
    # Zero-fee series.
    assert trade_fee_cents(50.0, 100, "taker", "KXBTCY") == 0.0


def test_fee_bounds() -> None:
    with pytest.raises(ValueError):
        trade_fee_cents(0.0, 1, "taker")
    with pytest.raises(ValueError):
        trade_fee_cents(50.0, 0, "taker")
    with pytest.raises(ValueError):
        trade_fee_cents(50.0, 1, "market_maker")


def test_account_fill_edge_identity() -> None:
    acc = account_fill(1, 52.0, 50.0, {5: 51.0, 30: 57.0, 300: None}, contracts=10, series_ticker="KXFED")
    assert acc.es == 2.0
    assert acc.as_by_h[30] == 7.0 and acc.rs_by_h[30] == -5.0
    assert acc.maker_fee == pytest.approx(trade_fee_cents(52.0, 10, "maker", "KXFED") / 10)
    assert acc.net_edge_by_h[30] == pytest.approx(-5.0 - acc.maker_fee)
    assert acc.net_edge_by_h[300] is None
    assert acc.incentive_credit == 0.0


def test_add_fill_accounting_matches_scalar() -> None:
    df = pl.DataFrame(
        {
            "series_ticker": ["KXBTC15M", "KXFED", "KXMVE", "KXFED"],
            "yes_price_cents": [50.0, 52.0, 30.0, 0.0],
            "size_contracts": [10.0, 3.0, 7.5, 1.0],
            "rs_5s_cents": [1.0, 2.0, -1.0, None],
            "rs_30s_cents": [0.5, -1.0, 0.0, None],
        }
    )
    out = add_fill_accounting(df, horizons_sec=(5, 30))
    for row in out.head(3).iter_rows(named=True):
        exp_m = fee_cents_per_contract(row["yes_price_cents"], row["size_contracts"], "maker", row["series_ticker"])
        exp_t = fee_cents_per_contract(row["yes_price_cents"], row["size_contracts"], "taker", row["series_ticker"])
        exp_s = fee_cents_per_contract(
            row["yes_price_cents"], row["size_contracts"], "maker", row["series_ticker"], STRESS_MAKER_SCHEDULE
        )
        assert row["maker_fee_cents"] == pytest.approx(exp_m)
        assert row["taker_fee_cents"] == pytest.approx(exp_t)
        assert row["maker_fee_stress_cents"] == pytest.approx(exp_s)
        assert row["net_rs_30s_cents"] == pytest.approx(row["rs_30s_cents"] - exp_m)
        assert row["net_rs_5s_stress_cents"] == pytest.approx(row["rs_5s_cents"] - exp_s)
    assert out["maker_fee_cents"][3] is None  # invalid price -> null fee


def test_lip_reference_price_and_distance() -> None:
    program = LIPProgram(target_size=500, discount_factor=0.5, reward_cents=10_000)
    # Threshold = 100 contracts. Cumulative from best: 40 @ 48, 100 @ 47 -> reference 47.
    levels = [(48.0, 40.0), (47.0, 60.0), (45.0, 200.0)]
    assert lip_reference_price(levels, program.target_size) == 47.0
    assert lip_reference_price([(48.0, 10.0)], program.target_size) is None
    assert lip_distance_multiplier(48.0, 47.0, program) == 1.0
    assert lip_distance_multiplier(47.0, 47.0, program) == 1.0
    assert lip_distance_multiplier(45.0, 47.0, program) == 0.25


def test_lip_side_share_and_snapshot_score() -> None:
    program = LIPProgram(target_size=500, discount_factor=0.5, reward_cents=10_000)
    yes_levels = [(48.0, 40.0), (47.0, 60.0), (45.0, 200.0)]
    no_levels = [(50.0, 100.0)]
    # Adding our 50 @ 47: cumulative 40, 150 -> reference 47.
    # Scores: 40*1 + 110*1 + 200*0.25 = 200; ours = 50 -> 0.25.
    assert lip_side_share(47.0, 50.0, yes_levels, program) == pytest.approx(0.25)
    # NO side: ours 100 @ 50 alongside 100 @ 50 -> 0.5.
    score = lip_order_score((47.0, 50.0), (50.0, 100.0), yes_levels, no_levels, program)
    assert score == pytest.approx(0.75)
    # One-sided book: snapshot excluded.
    assert lip_order_score((47.0, 50.0), None, yes_levels, [], program) == 0.0


def test_lip_period_reward() -> None:
    program = LIPProgram(target_size=500, discount_factor=0.5, reward_cents=10_000)
    # 10 scored snapshots at 0.5 each, everyone's total 20, 0 excluded -> 25% of $100 = 2500c.
    assert lip_period_reward_cents([0.5] * 10, 20.0, program) == 2500.0
    # Half the snapshots excluded halves the reward.
    assert lip_period_reward_cents([0.5] * 10, 20.0, program, excluded_snapshots=10) == 1250.0
    # Below $1.00 minimum pays zero.
    assert lip_period_reward_cents([0.001], 20.0, program) == 0.0
    with pytest.raises(ValueError):
        LIPProgram(target_size=500, discount_factor=1.5, reward_cents=1)


def test_cost_table_pools_series_and_flags_low_sample() -> None:
    from cost_tables import compute_cost_table

    n = 12
    df = pl.DataFrame(
        {
            "date_utc": [f"2026-10-{13 + i % 6}" for i in range(n)],
            "market_ticker": [f"KXFED-M{i % 3}" for i in range(n)],
            "series_ticker": ["KXFED"] * n,
            "pretrade_valid": [True] * n,
            "valid_30s": [True] * (n - 1) + [False],
            "yes_price_cents": [50.0] * n,
            "size_contracts": [100.0] * n,
            "es_cents": [1.0] * n,
            "as_30s_cents": [0.5] * n,
            "rs_30s_cents": [0.5] * n,
        }
    )
    t = compute_cost_table(df, horizons_sec=(30,), n_boot=50)
    row = t.filter(pl.col("series") == "KXFED").to_dicts()[0]
    assert row["n_trades"] == n - 1
    assert row["n_markets"] == 3
    assert row["low_sample"] is True  # 11 < 500 fills
    assert row["maker_fee_cw"] == pytest.approx(0.4375)  # 43.75c over 100 contracts
    assert row["net_rs_cw"] == pytest.approx(0.5 - 0.4375)
    assert row["net_rs_stress_cw"] == pytest.approx(0.5 - 0.4375)
    assert t.filter(pl.col("series") == "ALL_SERIES").height == 1
