# Kalshi Liquidity Research

Empirical research and out-of-sample adverse-selection modeling for passive liquidity provision on Kalshi.

## Setup

```sh
uv sync
```

## Phase B Pilot Reproduction (One Market / One Day)

Download the pre-split development day (`2026-10-03`) from `sams222/kalshi-data` into `data/raw/`:

```sh
gh release download data-2026-10-03 --repo sams222/kalshi-data --dir data/raw
```

Run tests and the single-market pilot:

```sh
uv run pytest
uv run python src/pilot.py --raw data/raw/2026-10-03.jsonl.zst --market KXETH15M-26OCT030515-15 --date 2026-10-03
```

Run the full-day partitioned Parquet batch pipeline:

```sh
uv run python src/batch.py --dates 2026-10-03
```

Run Phase C empirical research, Phase D model training/validation freeze, and Phase E evaluation on the previously inspected test period:

```sh
uv run python src/download.py --start 2026-10-13 --end 2026-11-22
uv run python src/batch.py --start 2026-10-13 --end 2026-11-22 --workers 6
uv run python src/research.py --start 2026-10-13 --end 2026-11-06
uv run python src/train.py
uv run python src/evaluate.py
```

Outputs are written to `results/`:
- `pilot_<date>_<market>.parquet`
- `pilot_<date>_<market>_markouts.png`
- `pilot_<date>_<market>_summary.json`

## Definitions & Conventions

All prices are normalized to **YES-contract cents** (`0–100¢`, internal `1e-4` dollar ticks), where `YES best ask = 100¢ - best NO bid`.
- `taker_direction` (`d`): `+1` when `taker_side == "yes"` (taker buys YES / hits YES ask); `-1` when `taker_side == "no"` (taker sells YES / hits YES bid).
- **One-way per-contract markouts** at horizon `h ∈ {5s, 30s, 300s}`:
  - `ES = d * (p - m_t)` (effective half-spread captured relative to pre-trade midpoint `m_t`)
  - `AS_h = d * (m_{t+h} - m_t)` (signed post-trade adverse selection; positive is unfavorable to the passive maker)
  - `RS_h = d * (p - m_{t+h}) = ES - AS_h` (realized mark-to-mid spread, pre-fee)

## Key Data & Engineering Assumptions / Limitations

1. **Receipt-time availability (`ts_ms`):** Snapshots, deltas, trades, and ticker quotes use collector receipt milliseconds (`recv_ts // 1_000_000`). Books replay in original file order; exchange timestamps never reorder or backdate updates. BBO and trade tables retain exact `recv_ts_ns`, nullable exchange `event_ts_ms`, and zero-based source `record_index`. Missing receipt timestamps or a backwards receipt clock fail explicitly. Pre-trade joins use `bbo.ts_ms < trade.ts_ms`, conservatively excluding the entire same receipt millisecond; future labels use the state as of receipt `t+h`, at millisecond resolution. The 100 ms / 1 s sensitivity cutoffs and feature windows use this same clock. These are receipt-anchored public-trade measurements: separate feed latency means they do not establish the book immediately before exchange execution.
2. **Session resets & segment boundaries:** The collector disconnects/refreshes roughly hourly. Every sequence gap invalidates all tracked books on that subscription, including repeated gaps after resnapshotting. Recovery requires a fresh snapshot per market. Session resets and close/settlement also bound segments. One-sided/crossed quotes are marked invalid; rejecting every horizon that spans an intermediate invalid quote remains separate follow-up work.
3. **Research scope:** Public trades do not reveal individual queue position or fill probability; markout `RS_h` is a pre-fee mark-to-mid proxy, not realized strategy P&L.

## Accounting Library and Net-of-Fee Cost Tables

`src/accounting.py` is the single home for fill math. Research, evaluation and the backtesting simulator import it; `markouts.py` re-exports `compute_markout_metrics` from it.

- **Markouts:** `compute_markout_metrics` (ES, AS_h, RS_h as above) and `account_fill`, which returns per-contract `net_edge_h = RS_h - maker_fee + incentive_credit`.
- **Fees** (Kalshi fee schedule effective 2026-07-07): taker `0.07 x M_taker x C x P(1-P)`, maker `0.0175 x M_maker x C x P(1-P)`. Per-series multipliers come from the schedule's Non-Standard Fees table; unlisted series default to maker 0 and taker 1, so the 15-minute crypto and commodity series pay **no maker fee**. A stress scenario (`STRESS_MAKER_SCHEDULE`) charges the 0.0175 maker coefficient to every series.
- **Rounding:** the fee for a whole trade print is rounded up to the centicent ($0.0001), then divided by contracts. Cent rounding per print would overcharge the ~15% of prints smaller than one contract; Kalshi's per-order rounding accumulator rebates sub-cent overcharges. `FeeSchedule(round_unit_cents=1.0)` or `rounding="contract"` reproduce cent and per-contract rounding.
- **Incentives:** Liquidity Incentive Program scoring for hypothetical resting quotes (`lip_reference_price`, `lip_order_score`, `lip_period_reward_cents`): reference price at 1/5 of target size, discount factor per tick below it, YES + NO side shares per snapshot, payout floored to the cent with a $1 minimum. Observed historical fills carry zero incentive credit, because the program pays resting orders on snapshots, not fills. No historical program parameters are available, so no incentive income is assumed in the tables.
- **Vectorized:** `add_fill_accounting(df)` adds `maker_fee_cents`, `taker_fee_cents`, `incentive_credit_cents`, `net_rs_{h}s_cents` and the `_stress` variants to a fills_with_markouts table.

Per-series cost tables pool every expiring market in a series. Every series is listed; `low_sample` flags fewer than 500 valid fills at the horizon or fewer than 5 trading days. Means are contract-weighted (`_cw`, headline) and trade-weighted (`_tw`), with 95% cluster-bootstrap CIs over date x market.

```sh
uv run python src/cost_tables.py --label train                    # 2026-10-13 to 2026-11-06 (headline)
uv run python src/cost_tables.py --label full --end 2026-11-22    # all 41 days (robustness)
```

Outputs: `results/cost_tables_{train,full}.csv` (all series), `.json` (method notes plus non-low-sample rows) and `_net_edge_30s.png`. `src/evaluate.py` now also reports `accounting_fee_scenarios` (Policy A vs B net of official and stress maker fees) in `results/phase_d_e_test_report.json`.

## Informed-Trader Share (PIN) Validated Against Settlement

`src/pin.py` estimates the Easley-Kiefer-O'Hara-Paperman probability of informed trading per series by maximum likelihood (log-sum-exp likelihood, multi-start L-BFGS-B). One period is one market's whole trading life; buys and sells are the exchange-reported taker side. Series need at least 15 markets and 200 trades.

Validation: (1) grouped-by-date cross-validated logistic regressions of YES settlement on the opening price, with and without the model's per-market news score P(good) - P(bad), plus a stricter version using the last pre-close price; (2) Spearman correlation across series between PIN and the 30-second AS from the cost tables.

```sh
uv run python src/pin.py --label train                    # needs results/cost_tables_train.csv
uv run python src/pin.py --label full --end 2026-11-22
```

Outputs: `results/pin_{label}.json` (fit summary, outcome test, cost link, limitations), `_series.csv`, `_markets.csv` and `_vs_markout.png`. Known limitation: EKOP treats unusually active markets as news, which inflates PIN where activity varies a lot between markets.

## Backtesting and Quoting Simulation (Role 4)

`src/backtest.py` replays the full order book (`src/l2_events.py`) through an event-level fill simulator (`src/simulator.py`) and compares naive, Avellaneda-Stoikov and model-guided quoting (`src/strategies.py`), with a logistic fill-probability model (`src/fill_model.py`). All fill math goes through `src/accounting.py`. Every parameter is fit on Oct 13 to Nov 6 and frozen in `results/backtest/frozen_backtest.json` before validation (Nov 7 to 14) and test (Nov 15 to 22) are run.

Test result: no strategy is profitable once queue position is simulated. Net edge per contract is −0.24¢ naive, −0.54¢ Avellaneda-Stoikov, and −0.08¢ model-guided, against +0.21¢ for real fills in the same week. The sign flips under an optimistic queue model. Results, no-lookahead checks, limitations and the reproduce commands are in [`results/backtest/README.md`](results/backtest/README.md).

## Rebuilding after the receipt-time fix

Schema `v3_receipt_time` changes the timing basis of all derived data. The 41-day study window (October 13 through November 22), full October 3 pilot day, pilot chart, empirical charts, frozen models, and test-period evaluation have now been regenerated from checksum-verified raw releases. Do not combine older event-time partitions or models with these outputs. Batch processing automatically rebuilds obsolete daily partitions when raw files are available; research/training reject obsolete markout schemas, feature caches use a new versioned directory, and evaluation rejects an old model configuration.

After downloading the raw releases, regenerate the research and model artifacts:

```sh
uv run python src/batch.py --start 2026-10-13 --end 2026-11-22 --workers 6
uv run python src/research.py --start 2026-10-13 --end 2026-11-06
uv run python src/train.py --overwrite-features
uv run python src/evaluate.py --overwrite-features
```

This changes the measurement specification after the previous test results were inspected. Document that revision when reporting regenerated test results; the previous test period cannot establish a newly untouched holdout.

Regeneration checks and provenance are recorded in `results/regeneration_audit.json`, including raw-file checksums, source hashes, software versions, and comparisons with the earlier checked-in reports. All 42 daily partitions passed receipt-clock, source-index, trade-count, and spread-accounting checks. The largest accounting residual was below `1e-12` cents. Tests: 17 passed, 1 skipped (the separate September 22 integration sample is absent); the October 3 pilot was reproduced from real raw data.

The regenerated model remains `hist_gbdt`, selected on validation, with a frozen `0.5` cent edge threshold. On 211,964 test-period observations its RMSE is 12.1814 cents versus 12.1881 for the series baseline. The filter retains 24.3% of observations and has mean pre-fee 30-second realized spread of 0.833 cents, versus 0.345 cents for all observations. These remain historical fill-filter measurements, with the previously documented execution and invalid-interval limitations.
