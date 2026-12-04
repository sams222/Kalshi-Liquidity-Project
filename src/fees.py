"""Kalshi maker-fee schedule in YES-contract cents.

Kalshi's published schedule charges, per order of C contracts at price P (dollars):

    maker fee = ceil_to_cent(M * 0.0175 * C * P * (1 - P))

where M is a per-market maker multiplier (0 for markets without maker fees, 1
for markets that charge them). The taker coefficient is 0.07 in the same form.
Which series carry a non-zero maker multiplier changes over time and is not
recorded in our data, so the coefficient is a parameter and results are always
reported both without and with the fee.

Rounding up to the cent happens at the order level. A public trade does not tell
us the maker's order size, so the per-contract fee defaults to the unrounded
expectation ``coef * P * (1 - P)`` (the large-order limit). Pass ``contracts``
to apply order-level rounding for a known order size.

P(1 - P) is symmetric, so a maker bid at P (buying YES) and a maker ask at P
(selling YES = buying NO at 1 - P) pay the same fee.
"""

from __future__ import annotations

import math

import numpy as np

MAKER_FEE_COEF = 0.0175
TAKER_FEE_COEF = 0.07


def maker_fee_cents(price_cents: float, coef: float = MAKER_FEE_COEF, contracts: float | None = None) -> float:
    """Per-contract maker fee in cents for a fill at ``price_cents`` (0-100)."""
    p = min(max(price_cents / 100.0, 0.0), 1.0)
    raw_dollars_per_contract = coef * p * (1.0 - p)
    if contracts is None or contracts <= 0:
        return raw_dollars_per_contract * 100.0
    order_dollars = math.ceil(round(raw_dollars_per_contract * contracts * 100.0, 9)) / 100.0
    return order_dollars * 100.0 / contracts


def maker_fee_cents_array(price_cents: np.ndarray, coef: float = MAKER_FEE_COEF) -> np.ndarray:
    """Vectorized unrounded per-contract maker fee in cents."""
    p = np.clip(np.asarray(price_cents, dtype=float) / 100.0, 0.0, 1.0)
    return coef * p * (1.0 - p) * 100.0
