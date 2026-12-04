import numpy as np
import pytest

from fees import maker_fee_cents, maker_fee_cents_array


def test_maker_fee_peaks_at_50_and_vanishes_at_bounds():
    assert maker_fee_cents(50.0) == pytest.approx(0.4375)  # 0.0175 * 0.25 dollars
    assert maker_fee_cents(0.0) == 0.0
    assert maker_fee_cents(100.0) == 0.0
    assert maker_fee_cents(30.0) == pytest.approx(maker_fee_cents(70.0))


def test_maker_fee_order_level_rounding():
    # 1 contract at 50c: 0.4375c raw rounds up to a full cent
    assert maker_fee_cents(50.0, contracts=1) == pytest.approx(1.0)
    # 100 contracts at 50c: 43.75c raw -> 44c per order -> 0.44c per contract
    assert maker_fee_cents(50.0, contracts=100) == pytest.approx(0.44)


def test_maker_fee_zero_multiplier_and_vectorized():
    assert maker_fee_cents(50.0, coef=0.0) == 0.0
    arr = maker_fee_cents_array(np.array([10.0, 50.0, 90.0]))
    assert arr == pytest.approx([0.1575, 0.4375, 0.1575])
