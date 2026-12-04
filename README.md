# Kalshi Liquidity Research

Empirical research and out-of-sample adverse-selection modeling for passive liquidity provision on Kalshi.

## Setup

Requires Python 3.14 (the parser uses the standard-library `compression.zstd`); `.python-version` pins it.

```sh
uv sync
```

## One command

```sh
make all     # download -> batch -> research -> train -> evaluate -> advisor
make test
make serve   # open http://localhost:8766 to use the quote advisor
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

## Quote advisor (`src/advisor.py`, `advisor/index.html`)

The advisor replays a historical market and shows, for a resting bid and a resting ask at every moment, the frozen model's predicted 30-second adverse selection and the expected edge:

```
edge = half spread - predicted AS_30s - maker fee at the quote price
```

The signal is **quote** when edge is at least the frozen validation threshold, **marginal** within 0.5¢ below it, and **pull** otherwise. Each observed public fill is shown with the advisor's call on the side that was hit and what happened 30 seconds later, and a scoreboard compares all fills, fills the advisor would take, and fills it would avoid.

- Features come from `MarketFeatureIndex` in `features.py`, the same code used for training, evaluated strictly before each decision time for either side of the book.
- Replay markets are chosen by a fixed rule: the busiest market of each test day by valid 30-second fills. They are not chosen by model performance.
- `src/advisor.py` writes `advisor/data/*.json`; `advisor/index.html` is a static page that reads them (`make serve`).
- It is a decision aid over historical public data, not a fill simulator: no queue position, no fill probability, and "kept" is a mark-to-mid measure.

### Model inputs added for the advisor

- **Time to scheduled close (`min_to_close`).** Parsed from the ticker's `YYMONDDHHMM` block (US Eastern), e.g. `KXETH15M-26OCT030515` closes 05:15 ET. It is part of the public contract terms, so it is point-in-time safe. It matched the exchange's own close timestamp on all 35,757 markets checked. Hour-only tickers are not parsed because several series use other date orders.
- **Kalshi maker fee (`src/fees.py`).** `0.0175 × P × (1 − P)` per contract, from Kalshi's published schedule. It is applied unrounded (order-level rounding depends on order size, which public trades do not reveal). The advisor and the frozen threshold charge it to every market, a conservative choice: under the official per-series multipliers in `accounting.py` (fee schedule effective 2026-07-07) many series pay no maker fee. Evaluation reports "no maker fee", "maker fee on every market", and the official per-series schedule.
- **Random-filter placebo.** `evaluate.py` compares the frozen filter's mean realized spread with 1,000 random selections of the same size and with a wide-spread rule matched to the same retention.

## Definitions & Conventions

All prices are normalized to **YES-contract cents** (`0–100¢`, internal `1e-4` dollar ticks), where `YES best ask = 100¢ - best NO bid`.
- `taker_direction` (`d`): `+1` when `taker_side == "yes"` (taker buys YES / hits YES ask); `-1` when `taker_side == "no"` (taker sells YES / hits YES bid).
- **One-way per-contract markouts** at horizon `h ∈ {5s, 30s, 300s}`:
  - `ES = d * (p - m_t)` (effective half-spread captured relative to pre-trade midpoint `m_t`)
  - `AS_h = d * (m_{t+h} - m_t)` (signed post-trade adverse selection; positive is unfavorable to the passive maker)
  - `RS_h = d * (p - m_{t+h}) = ES - AS_h` (realized mark-to-mid spread, pre-fee)

## Key Data & Engineering Assumptions / Limitations

1. **Receipt-time availability (`ts_ms`):** Snapshots, deltas, trades, and ticker quotes use collector receipt milliseconds (`recv_ts // 1_000_000`). Books replay in original file order; exchange timestamps never reorder or backdate updates. BBO and trade tables retain exact `recv_ts_ns`, nullable exchange `event_ts_ms`, and zero-based source `record_index`. Missing receipt timestamps or a backwards receipt clock fail explicitly. Pre-trade joins use `bbo.ts_ms < trade.ts_ms`, conservatively excluding the entire same receipt millisecond; future labels use the state as of receipt `t+h`, at millisecond resolution. The 100 ms / 1 s sensitivity cutoffs and feature windows use this same clock. These are receipt-anchored public-trade measurements: separate feed latency means they do not establish the book immediately before exchange execution.
2. **Session resets & segment boundaries:** The collector disconnects/refreshes roughly hourly. Every sequence gap invalidates all tracked books on that subscription, including repeated gaps after resnapshotting. Recovery requires a fresh snapshot per market. Session resets and close/settlement also bound segments. One-sided/crossed quotes interrupt valid coverage, including interruptions and recoveries within one receipt millisecond. Labels reject any intervening invalid quote. Session/close endpoints are exclusive. Lagged decision features must remain in a valid segment through the fill; trailing midpoint returns cannot cross invalid states, and volatility/activity windows restart after the latest invalid state or snapshot.
3. **Research scope:** Public trades do not reveal individual queue position or fill probability; markout `RS_h` is a pre-fee mark-to-mid proxy, not realized strategy P&L.

## Accounting Library and Net-of-Fee Cost Tables

`src/accounting.py` is the single home for fill math. Research, evaluation and the backtesting simulator import it; `markouts.py` re-exports `compute_markout_metrics` from it.

- **Markouts:** `compute_markout_metrics` (ES, AS_h, RS_h as above) and `account_fill`, which returns per-contract `net_edge_h = RS_h - maker_fee + incentive_credit`.
- **Fees** (Kalshi fee schedule effective 2026-07-07): taker `0.07 x M_taker x C x P(1-P)`, maker `0.0175 x M_maker x C x P(1-P)`. Per-series multipliers come from the schedule's Non-Standard Fees table; unlisted series default to maker 0 and taker 1, so the 15-minute crypto and commodity series pay **no maker fee**. A stress scenario (`STRESS_MAKER_SCHEDULE`) charges the 0.0175 maker coefficient to every series.
- **Rounding approximation:** the model fee for a whole print is rounded to a centicent ($0.0001), then divided by contracts. Actual direct-member accounting also aligns signed execution revenue and accumulates/rebates rounding across an order. Public prints do not identify that order history, so these are schedule-based estimates, not exact historical account charges. See [Kalshi fee rounding](https://docs.kalshi.com/getting_started/fee_rounding). `FeeSchedule(round_unit_cents=1.0)` or `rounding="contract"` provide sensitivity scenarios.
- **Incentives:** Liquidity Incentive Program scoring for hypothetical resting quotes (`lip_reference_price`, `lip_order_score`, `lip_period_reward_cents`): reference price at 1/5 of target size, discount factor per tick below it, and full target depth required on both sides including hypothetical quotes. Scoring retains levels through the target-depth cutoff, including the whole boundary price level as an explicit approximation because individual order priority is unavailable. Payout is floored to the cent with a $1 minimum. Observed historical fills carry zero incentive credit, because the program pays resting orders on snapshots, not fills. No historical program parameters are available, so no incentive income is assumed in the tables.
- **Vectorized:** `add_fill_accounting(df)` adds `maker_fee_cents`, `taker_fee_cents`, `incentive_credit_cents`, `net_rs_{h}s_cents` and the `_stress` variants to a fills_with_markouts table.

Per-series cost tables pool every expiring market in a series. Every series is listed; `low_sample` flags fewer than 500 valid fills at the horizon or fewer than 5 trading days. Means are contract-weighted (`_cw`, headline) and trade-weighted (`_tw`), with 95% cluster-bootstrap CIs over date x market.

```sh
uv run python src/cost_tables.py --label train                    # 2026-10-13 to 2026-11-06 (headline)
uv run python src/cost_tables.py --label full --end 2026-11-22    # all 41 days (robustness)
```

Outputs: `results/cost_tables_{train,full}.csv` (all series), `.json` (method notes plus non-low-sample rows) and `_net_edge_30s.png`. `src/evaluate.py` now also reports `accounting_fee_scenarios` (Policy A vs B net of official and stress maker fees) in `results/phase_d_e_test_report.json`.

## PIN Diagnostics and Settlement Robustness

`src/pin.py` estimates the Easley-Kiefer-O'Hara-Paperman probability of informed trading per series by maximum likelihood (log-sum-exp likelihood, multi-start L-BFGS-B). One period is a market's observed trading window within the requested dates, which can be shorter than its complete lifetime; buys and sells are the exchange-reported taker side. Series need at least 15 markets and 200 trades.

Validation: (1) grouped-by-date cross-validated logistic regressions of YES settlement on the opening price, with and without the model's per-market news score P(good) - P(bad), plus a stricter version using the last pre-close price; (2) Spearman correlation across series between PIN and the 30-second AS from the cost tables.

```sh
uv run python src/pin.py --label train                    # needs results/cost_tables_train.csv
uv run python src/pin.py --label full --end 2026-11-22
```

Outputs: `results/pin_{label}.json` (fit summary, outcome test, cost link, limitations), `_series.csv`, `_markets.csv` and `_vs_markout.png`. Known limitation: EKOP treats unusually active markets as news, which inflates PIN where activity varies a lot between markets.

Robustness (`uv run python src/pin_robustness.py`, after building `cost_tables_{train,full,holdout,fresh}` and `pin_{train,full}`): controls for activity and spread, crypto-only and 15-minute-only subsets, 5/30/300 s horizons, PIN from Oct 13 to Nov 6 against Nov 7 to 22 markouts, and a fresh holdout (Nov 23 to Dec 2) with the test specified in advance. 51 p-values are Holm- and BH-adjusted in `results/pin_robustness.json`; the settlement test on the fresh holdout is in `results/pin_fresh_outcome_test.json`. Result: neither the cross-series PIN-markout correlation nor the settlement-prediction effect survives out of sample, so both are reported as in-sample only.

## Backtesting and Quoting Simulation (Role 4)

`src/backtest.py` replays the full order book (`src/l2_events.py`) through an event-level fill simulator (`src/simulator.py`) and compares naive, Avellaneda-Stoikov and model-guided quoting (`src/strategies.py`), with a logistic fill-probability model (`src/fill_model.py`). All fill math goes through `src/accounting.py`. Fill-model and strategy parameters are fit on Oct 13 to Nov 6; the Role 3 markout model is selected on its validation window. The backtest configuration is frozen in `results/backtest/frozen_backtest.json` before validation (Nov 7 to 14) and test (Nov 15 to 22) are run.

Under baseline queue and latency assumptions, regenerated test P&L is $-639.34 naive, $-75.11 Avellaneda-Stoikov, and $-117.06 model-guided. Common-valid-sample 30-second net edge is -0.240, -0.963, and -0.143 cents per contract, respectively. P&L settles resolved inventory and marks unresolved inventory to its last valid midpoint. Queue and latency scenarios, label coverage, limitations and reproduction commands are in [`results/backtest/README.md`](results/backtest/README.md). These results apply to the tested policies and assumptions; the public-fill benchmark is not a controlled estimate of queue cost.

## Rebuilding after the receipt-time fix

Schema `v4_continuous_valid_book` adds continuous-validity requirements to the receipt-time basis. It supersedes `v3_receipt_time`. The 41-day study window (October 13 through November 22), full October 3 pilot day, pilot chart, empirical charts, frozen models, and test-period evaluation have now been regenerated from checksum-verified raw releases. Do not combine older event-time partitions or models with these outputs. Batch processing automatically rebuilds obsolete daily partitions when raw files are available; research/training reject obsolete markout schemas, feature caches use a new versioned directory, and evaluation rejects an old model configuration.

After downloading the raw releases, regenerate the research and model artifacts:

```sh
uv run python src/batch.py --start 2026-10-13 --end 2026-11-22 --workers 6
uv run python src/research.py --start 2026-10-13 --end 2026-11-06
uv run python src/train.py --overwrite-features
uv run python src/evaluate.py --overwrite-features
```

This changes the measurement specification after the previous test results were inspected. Document that revision when reporting regenerated test results; the previous test period cannot establish a newly untouched holdout.

Regeneration checks and provenance are recorded in `results/regeneration_audit.json`, including raw-file checksums, source hashes, software versions, and comparisons with the earlier checked-in reports. The 42 original daily partitions passed receipt-clock, source-index, trade-count, and spread-accounting checks. The largest accounting residual was below `1e-12` cents. Tests: 61 passed, 1 skipped (the separate September 22 integration sample is absent); the October 3 pilot was reproduced from real raw data.

## Matched-retention comparison

Evaluation compares ML edge ranking, wide-spread ranking, maker-side imbalance ranking, and seeded random selection. Every filter retains exactly the same number of observations, including when scores are tied. Ties use a seeded hash of observation identifiers, independent of markouts and input row order. Contract quantities are reported separately and are not matched.

The primary comparison uses the frozen ML policy's retained observation count. Additional descriptive curves cover 10% through 100% retention. These rank quotas are retrospective comparisons, not executable quote policies. The model and edge threshold remain selected on validation using the existing rules; test outcomes do not select a new model or retention quota.

Paired 95% percentile bootstrap intervals report ML-minus-baseline differences in per-observation realized spread, contract-weighted realized spread, and total pre-fee marked edge. The same whole UTC-day resamples are used for every filter, preserving cross-market dependence within each day. Market/day resampling is a sensitivity analysis at the primary quota. Eight test days provide limited independent information. Intervals condition on fitted models and fixed selections, without model refitting or quota reselection, and do not adjust for research selection or multiple comparisons.

The updated test report contains `economic_evaluation.matched_retention`. The matched-count curves are in `results/phase_e_retention_edge_curve.png`; the primary paired differences are in `results/phase_e_matched_differences.png`.

At the frozen-policy quota, all four rankings retain 51,900 of 210,647 observations (24.64%). Mean pre-fee 30-second realized spread is 0.780 cents for ML, 0.845 for spread-only, 0.675 for imbalance-only, and 0.311 for seeded random selection. ML minus spread is -0.066 cents (paired day-bootstrap 95% CI: -0.619 to 0.456); ML minus imbalance is 0.105 cents (CI: -0.131 to 0.367). Neither establishes an ML advantage over a simple filter. Total marked-edge differences versus both simple filters also have intervals spanning zero. Contract-weighted results and the market/day sensitivity are included in the report.

The validation-selected model remains `hist_gbdt` with a 0.5-cent threshold. Its test-period RMSE is 12.2081 cents, versus 12.2027 for the series-average baseline and 12.1939 for the simple spread/imbalance regression. The complex model does not improve test-period RMSE over these baselines. This is a previously inspected period, and the new comparisons do not create a fresh holdout.

## Integrated regeneration (PRs #1 and #2)

Both PR histories are retained together with the v4 continuous-validity fixes and exact matched-retention comparisons. The accounting library is shared by research and simulation. Simulator histories restart after invalid quotes/resets; simulated future-price labels obey the same continuous-validity and date/segment limits as research labels. Spread components use a common valid horizon sample, with coverage counts reported separately from total P&L.

The ten November 23-December 2 raw releases and derived partitions are included in the integration regeneration. This is the previously designated PR #1 holdout, already inspected before integration; it is not newly untouched data. On this window, pooled schedule-based 30s net realized spread is +0.142 cents per contract (95% CI -0.450 to +0.533), and the PIN-markout primary test remains insignificant (one-sided p = 0.823).

```sh
uv run python src/download.py --start 2026-11-23 --end 2026-12-02
uv run python src/batch.py --start 2026-11-23 --end 2026-12-02 --workers 2
uv run python src/l2_events.py --start 2026-10-13 --end 2026-11-22 --workers 3
uv run python src/regenerate_integrated.py research
uv run python src/regenerate_integrated.py simulation --workers 3
```

Python 3.14 is required by `compression.zstd` and enforced in `pyproject.toml`. The regeneration wrapper sets UTF-8 output and thread limits, logs each step under `data/integration_logs/`, and stops on failure. `--start-at STEP` resumes a lane after its prerequisites have finished. Existing freezes are archived under `data/backtest/archived_freezes/` before regeneration; the new freeze guards code, models, model configuration and training cost-table hashes. This rerun preserves the previous tuning rules and identifies all inspected evaluation periods explicitly.

## Quote advisor model results

The frozen model in `results/models/` now comes from this branch: features `f2_ticker_expiry` (adds time to scheduled close), edge net of the Kalshi maker fee charged to every market, retrained on the v4 continuous-valid-book data. It supersedes the frozen-model numbers in the matched-retention section above (same method, new model). Validation again selected `hist_gbdt`, now with a frozen `0.75` cent edge threshold. Time to close improved validation (R² vs. series baseline +0.0126) but not the test week: on 210,647 test observations RMSE is 12.2170 cents versus 12.2027 for the series baseline (R² −0.0023) and 12.1939 for the simple spread/imbalance regression. The filter keeps 12.4% of fills (26,058) with mean pre-fee 30-second realized spread of 0.959 cents (0.665 with the maker fee on every market), versus 0.347 (0.126) for all fills. Under the official per-series schedule in `accounting.py`, contract-weighted net realized spread is 0.752 cents for the filter and 0.210 for all fills. The filter beats 1,000 random same-size selections (95th percentile 0.457 cents) but not a wide-spread rule matched to the same retention (1.305 cents pre-fee, 0.982 net). Inside the busiest single market of each test day (the quote-advisor replays), fills the advisor would take did worse than fills it would avoid in 5 of 8 markets. These remain historical fill-filter measurements, with the previously documented execution and invalid-interval limitations.
