"""Book validity must hold through labels, decision latency, and trailing windows."""

import json
import math
from dataclasses import replace

import pytest

from batch import _bbo_df, _markouts_df, _metadata_df, _trades_df
from features import compute_day_features
from markouts import build_markouts
from reconstruct import reconstruct_stream


def replay(interruption="one_sided", same_ms=False):
    lines = []

    def emit(t, kind, seq, sid=1, **payload):
        lines.append(json.dumps({"recv_ts": t * 1_000_000, "kind": "msg", "msg": {
            "type": kind, "sid": sid, "seq": seq, "msg": {"market_ticker": "TEST-A", **payload}}}))

    emit(1000, "orderbook_snapshot", 1, yes_dollars_fp=[["0.4800", "10.00"]], no_dollars_fp=[["0.4800", "10.00"]])
    emit(2000, "trade", 1, sid=2, trade_id="t1", yes_price_dollars="0.5200", count_fp="1.00", taker_side="yes")
    side, price, amount = ("no", "0.4800", "-10.00") if interruption == "one_sided" else ("yes", "0.5500", "10.00")
    emit(3000, "orderbook_delta", 2, side=side, price_dollars=price, delta_fp=amount)
    recovered_at = 3000 if same_ms else 4000
    emit(recovered_at, "orderbook_delta", 3, side=side, price_dollars=price, delta_fp=str(-float(amount)))
    emit(5000, "trade", 2, sid=2, trade_id="t2", yes_price_dollars="0.5200", count_fp="1.00", taker_side="yes")
    lines.append(json.dumps({"recv_ts": 20000 * 1_000_000, "kind": "session", "event": "stop"}))
    return reconstruct_stream(lines)


@pytest.mark.parametrize("interruption", ["one_sided", "crossed"])
@pytest.mark.parametrize("same_ms", [False, True])
def test_labels_exclude_intermediate_invalidity_and_allow_recovery(interruption, same_ms):
    day = replay(interruption, same_ms)
    states = day.bbo_by_market["TEST-A"]
    assert any(not s.valid_book for s in states)
    rows, _ = build_markouts(day, horizons_sec=(1, 5))
    assert not rows[0].horizon_valid[5]
    assert rows[0].horizon_reason[5] == "invalid_interval"
    assert rows[1].horizon_valid[5]
    # One-second historical sensitivity crosses the invalid interval only for same-ms recovery at 3000.
    if not same_ms:
        assert rows[1].pretrade_mid_1s_cents is not None


def test_features_do_not_bridge_lagged_invalidity_or_historical_windows():
    day = replay()
    # A trade in the recovery millisecond could precede the recovered quote.
    # Exclude the whole boundary millisecond from the continuous activity window.
    day.trades.append(replace(day.trades[0], trade_id="boundary", ts_ms=4000, recv_ts_ns=4000 * 1_000_000))
    # Extend the observation session so the recovered fill has a 30-second label.
    day.segment_end_ms = {key: 100000 for key in day.segment_end_ms}
    rows, _ = build_markouts(day, horizons_sec=(5, 30))
    date = "2026-10-03"
    args = (_markouts_df(rows, date, (5, 30)), _bbo_df(day, date), _trades_df(day, date), _metadata_df(day, date))
    feats = compute_day_features(*args)
    assert feats.height == 1
    assert feats["trade_id"][0] == "t2"
    assert math.isnan(feats["dir_ret_5s"][0])
    assert feats["log_prior_30s_trades"][0] == 0  # early trade preceded invalidity
    assert feats["vol_60s"][0] == 0
    assert compute_day_features(*args, decision_lag_ms=1500).height == 0  # decision book invalid
    assert compute_day_features(*args, decision_lag_ms=2500).height == 0  # valid book before interruption


def test_label_at_session_end_is_excluded():
    day = replay()
    rows, _ = build_markouts(day, horizons_sec=(15,))
    assert not rows[1].horizon_valid[15]
    assert rows[1].horizon_reason[15] == "beyond_segment_end"


def test_historical_sensitivity_cannot_reach_back_across_same_ms_interruption():
    day = replay(same_ms=True)
    day.trades[1] = replace(day.trades[1], ts_ms=3900, recv_ts_ns=3900 * 1_000_000)
    rows, _ = build_markouts(day, horizons_sec=(5,))
    recovered = rows[1]
    assert recovered.horizon_valid[5]
    assert recovered.pretrade_mid_100ms_cents == 50
    assert recovered.pretrade_mid_1s_cents is None
    assert recovered.es_1s_cents is None
