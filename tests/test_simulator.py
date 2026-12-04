"""Mechanics and no-lookahead tests for the backtesting simulator."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest

from l2_events import EV_DELTA, EV_LEVEL, EV_LIFECYCLE, EV_RESET, EV_SNAP, EV_TRADE, SCHEMA, l2_path
from simulator import ASK, BID, NS_PER_MS, ProbeRecorder, Quote, SimConfig, Simulator
from strategies import AvellanedaStoikov, NaiveJoin

MS = NS_PER_MS
C = 100  # ticks per cent
U = 100  # units per contract
MKT = "KXTEST-26DEC01-T1"


class Rows:
    def __init__(self) -> None:
        self.rows: list[dict] = []
        self.rec = 0

    def add(self, t_ms: int, ev: int, side: int = 0, px: int = 0, qty: int = 0, aux: int = -1, market: str = MKT,
            same_rec: bool = False) -> "Rows":
        if not same_rec:
            self.rec += 1
        self.rows.append(dict(market=market, recv_ns=t_ms * MS, rec=self.rec, ev=ev, side=side, px=px, qty=qty, aux=aux))
        return self

    def snapshot(self, t_ms: int, yes: dict[int, float], no: dict[int, float]) -> "Rows":
        self.add(t_ms, EV_SNAP)
        for p, s in yes.items():
            self.add(t_ms, EV_LEVEL, 0, p * C, int(s * U), same_rec=True)
        for p, s in no.items():
            self.add(t_ms, EV_LEVEL, 1, p * C, int(s * U), same_rec=True)
        return self

    def table(self) -> pa.Table:
        cols = {k: [r[k] for r in self.rows] for k in SCHEMA.names}
        return pa.table(cols, schema=SCHEMA)


class Fixed:
    """Posts one fixed quote and never changes it."""

    def __init__(self, bid: int | None = None, ask: int | None = None, size: float = 10, name: str = "fixed") -> None:
        self.b, self.a, self.size, self.name = bid, ask, size, name

    def quote(self, ctx):
        mk = lambda p: None if p is None else Quote(p * C, int(self.size * U))  # noqa: E731
        return mk(self.b), mk(self.a)


def base_book(r: Rows) -> Rows:
    # YES bids: 40 x 50 contracts; NO bids: 55 x 30 contracts (= YES ask at 45)
    return r.snapshot(1_000, {40: 50}, {55: 30})


def sim_with(strat, cfg: SimConfig = SimConfig(), **kw) -> Simulator:
    return Simulator([strat], cfg, **kw)


# ---------------------------------------------------------------------------
# Queue mechanics
# ---------------------------------------------------------------------------


def test_join_queue_requires_ahead_volume_to_trade_first():
    r = base_book(Rows())
    # Trades selling YES at 40: 30 contracts then 25 contracts. We are behind 50 contracts.
    r.add(2_000, EV_DELTA, 0, 40 * C, -30 * U).add(2_000, EV_TRADE, -1, 40 * C, 30 * U)
    r.add(3_000, EV_DELTA, 0, 40 * C, -25 * U).add(3_000, EV_TRADE, -1, 40 * C, 25 * U)
    sim = sim_with(Fixed(bid=40))
    sim.run_table(r.table())
    fills = sim.accounts[0].fills
    assert len(fills) == 1
    assert fills[0].contracts == pytest.approx(5.0)  # 55 traded - 50 ahead
    assert fills[0].side == BID
    assert sim.accounts[0].position[MKT] == pytest.approx(5.0)


def test_prorata_cancel_moves_us_forward_but_pessimistic_does_not():
    def run(model: str) -> float:
        r = base_book(Rows())  # we join behind 50 at 40
        r.add(1_500, EV_DELTA, 0, 40 * C, 50 * U)  # 50 more join behind us (level 100)
        r.add(2_000, EV_DELTA, 0, 40 * C, -40 * U)  # 40 cancelled, no trade follows
        r.add(2_500, EV_DELTA, 0, 40 * C, 0)  # later record, lets the cancel window elapse
        r.add(3_000, EV_DELTA, 0, 40 * C, -35 * U).add(3_000, EV_TRADE, -1, 40 * C, 35 * U)
        sim = sim_with(Fixed(bid=40), SimConfig(queue_model=model))
        sim.run_table(r.table())
        return sum(f.contracts for f in sim.accounts[0].fills)

    # pro-rata: ahead 50 - 40 * 50/100 = 30; 35 traded -> fill 5.
    # pessimistic: cancels behind us, ahead stays 50 (<= level 60) -> no fill.
    # optimistic: any trade at our price fills min(10, 35) = 10.
    assert run("prorata") == pytest.approx(5.0)
    assert run("pessimistic") == pytest.approx(0.0)
    assert run("optimistic") == pytest.approx(10.0)


def test_cancels_ahead_then_trade_fills_under_prorata():
    def run(model: str) -> float:
        r = base_book(Rows())
        r.add(2_000, EV_DELTA, 0, 40 * C, -45 * U)  # level 50 -> 5
        r.add(2_500, EV_DELTA, 0, 40 * C, 0)
        r.add(3_000, EV_DELTA, 0, 40 * C, -5 * U).add(3_000, EV_TRADE, -1, 40 * C, 12 * U)
        sim = sim_with(Fixed(bid=40), SimConfig(queue_model=model))
        sim.run_table(r.table())
        return sum(f.contracts for f in sim.accounts[0].fills)

    # Both models cap ahead at the displayed level (5) -> 12 traded fills 7 of ours.
    assert run("prorata") == pytest.approx(7.0)
    assert run("pessimistic") == pytest.approx(7.0)


def test_trade_decrement_is_not_double_counted_as_cancel():
    r = base_book(Rows())
    # Execution delta arrives just before its trade print (as in the raw feed).
    r.add(2_000, EV_DELTA, 0, 40 * C, -20 * U).add(2_000, EV_TRADE, -1, 40 * C, 20 * U)
    r.add(2_500, EV_DELTA, 0, 40 * C, 0)
    r.add(3_000, EV_DELTA, 0, 40 * C, -29 * U).add(3_000, EV_TRADE, -1, 40 * C, 29 * U)
    sim = sim_with(Fixed(bid=40))
    sim.run_table(r.table())
    # 49 traded against 50 ahead: no fill. Double counting the first delta would have filled us.
    assert sim.accounts[0].fills == []


def test_through_trade_fills_improving_quote_first():
    r = base_book(Rows())
    # We improve to 42 (inside spread). A seller hits 40 for 7 contracts: we were better, so we fill.
    r.add(2_000, EV_DELTA, 0, 40 * C, -7 * U).add(2_000, EV_TRADE, -1, 40 * C, 7 * U)
    sim = sim_with(Fixed(bid=42))
    sim.run_table(r.table())
    f = sim.accounts[0].fills
    assert len(f) == 1 and f[0].through and f[0].contracts == pytest.approx(7.0)
    assert f[0].px_cents == pytest.approx(42.0)


def test_ask_side_maps_to_no_book_and_fills_on_yes_buy():
    r = base_book(Rows())
    # YES buyer lifts the 45 ask (consumes NO bids at 55) for 35 contracts; 30 ahead of us.
    r.add(2_000, EV_DELTA, 1, 55 * C, -30 * U).add(2_000, EV_TRADE, 1, 45 * C, 35 * U)
    sim = sim_with(Fixed(ask=45))
    sim.run_table(r.table())
    f = sim.accounts[0].fills
    assert len(f) == 1 and f[0].side == ASK and f[0].contracts == pytest.approx(5.0)
    assert sim.accounts[0].position[MKT] == pytest.approx(-5.0)


def test_post_only_rejects_crossing_quote():
    r = base_book(Rows())
    r.add(2_000, EV_DELTA, 0, 40 * C, 0)
    sim = sim_with(Fixed(bid=45))  # would cross the 45 ask
    sim.run_table(r.table())
    assert sim.accounts[0].rejected >= 1 and sim.accounts[0].quotes_posted == 0


# ---------------------------------------------------------------------------
# Latency and point-in-time
# ---------------------------------------------------------------------------


def test_order_not_live_before_latency_elapses():
    def run(latency: int) -> float:
        r = base_book(Rows())
        # A trade 50 ms after the snapshot that would fill an order at 42 (through).
        r.add(1_050, EV_DELTA, 0, 40 * C, -5 * U).add(1_050, EV_TRADE, -1, 40 * C, 5 * U)
        sim = sim_with(Fixed(bid=42), SimConfig(latency_ms=latency))
        sim.run_table(r.table())
        return sum(f.contracts for f in sim.accounts[0].fills)

    assert run(0) == pytest.approx(5.0)
    assert run(100) == pytest.approx(0.0)


def test_pretrade_mid_excludes_same_millisecond_updates():
    r = base_book(Rows())  # mid 42.5
    r.add(2_000, EV_DELTA, 0, 44 * C, 10 * U)  # new best bid 44 in the same ms as the trade -> mid 44.5
    r.add(2_000, EV_TRADE, -1, 44 * C, 1 * U)
    sim = sim_with(Fixed(bid=42), SimConfig(latency_ms=0))
    sim.run_table(r.table())
    # our 42 bid is not hit (trade at 44 is above it); check the state's pre-trade mid directly
    st = sim.mkts[MKT]
    assert st.pretrade_mid(2_000) == pytest.approx(42.5)
    assert st.pretrade_mid(2_001) == pytest.approx(44.5)


def test_no_quoting_after_determination_or_reset():
    r = base_book(Rows())
    r.add(2_000, EV_LIFECYCLE, 1, 1, 0, -1)  # determined YES
    r.add(3_000, EV_DELTA, 0, 40 * C, -60 * U).add(3_000, EV_TRADE, -1, 40 * C, 60 * U)
    sim = sim_with(Fixed(bid=42))
    sim.run_table(r.table())
    assert sim.accounts[0].fills == []
    assert sim.final_marks()[MKT] == (100.0, "settled")
    r2 = base_book(Rows())
    r2.add(1_500, EV_RESET, aux=2)
    r2.add(3_000, EV_TRADE, -1, 40 * C, 60 * U)
    sim2 = sim_with(Fixed(bid=42))
    sim2.run_table(r2.table())
    assert sim2.accounts[0].fills == []


def _real_day() -> Path | None:
    p = l2_path(Path("data/processed"), "2026-10-14")
    return p if p.exists() else None


@pytest.mark.skipif(_real_day() is None, reason="level-2 log for 2026-10-14 not built")
def test_truncation_invariance_on_real_data():
    """Decisions before time T are identical whether or not records after T exist.

    This is the core no-lookahead check: if any decision, feature or volatility estimate used a
    later record, cutting the file at T would change some decision made before T.
    """
    import pyarrow.parquet as pq

    from simulator import series_of

    path = _real_day()
    tbl = pq.read_table(path)
    keep = {"KXSILVER15M", "KXWTI15M", "KXGOLD15M"}
    tbl = tbl.filter(pc.is_in(tbl["market"], value_set=pa.array(
        [m for m in set(tbl["market"].to_pylist()) if series_of(m) in keep or m == "*"])))
    ns = tbl["recv_ns"].to_numpy()
    cut = int(np.quantile(ns, 0.5))

    def decisions(t: pa.Table) -> list:
        strats = [NaiveJoin(name="n"), AvellanedaStoikov(gamma=0.01, k=1.0, name="as")]
        sim = Simulator(strats, SimConfig(), record_decisions=True, probe=ProbeRecorder(interval_ms=30_000))
        sim.run_table(t)
        feats = [(p["t_ns"], p["market"], p["side"], p["offset_cents"], p["spread_cents"], p["vol_60s"],
                  p["log_prior_30s_volume"]) for p in sim.probe.rows if p["t_ns"] < cut]
        return [d for d in sim.decision_log if d[0] < cut], sorted(feats)

    full_d, full_f = decisions(tbl)
    trunc_d, trunc_f = decisions(tbl.filter(pc.less(tbl["recv_ns"], cut)))
    assert len(full_d) > 1000
    assert full_d == trunc_d
    # probe features recorded before the cut are identical too (labels may differ: they need the future)
    trunc_keys = {f[:4] for f in trunc_f}
    assert [f for f in full_f if f[:4] in trunc_keys] == [f for f in trunc_f]


def test_fill_model_refuses_post_train_dates():
    import polars as pl

    from fill_model import check_train_only

    df = pl.DataFrame({"date_utc": ["2026-11-06", "2026-11-07"]})
    with pytest.raises(ValueError):
        check_train_only(df, "2026-11-06")
    check_train_only(df.head(1), "2026-11-06")


@pytest.mark.skipif(not Path("results/models/model_bundle.pkl").exists(), reason="markout model not trained")
def test_fast_gbdt_matches_sklearn():
    import pickle

    from backtest import FastGBDT

    b = pickle.load(open("results/models/model_bundle.pkl", "rb"))
    g = b["gbdt"]
    rng = np.random.default_rng(0)
    n_num = len(b["feature_columns"])
    X = rng.normal(0, 3, size=(400, n_num))
    X[rng.random(X.shape) < 0.1] = np.nan
    cats = rng.integers(0, len(b["ord_enc"].categories_[0]), size=400).astype(float)
    ref = g.predict(np.column_stack([X, cats]))
    fast = FastGBDT(g)
    got = np.array([fast.predict_one(list(X[i]), cats[i]) for i in range(400)])
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-9)
