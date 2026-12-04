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
- **Kalshi maker fee (`src/fees.py`).** `0.0175 × P × (1 − P)` per contract, from Kalshi's published schedule. It is applied unrounded (order-level rounding depends on order size, which public trades do not reveal). Only some markets charge maker fees and our data does not record which, so evaluation reports both "no maker fee" and "Kalshi maker schedule".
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
2. **Session resets & segment boundaries:** The collector disconnects/refreshes roughly hourly. Every sequence gap invalidates all tracked books on that subscription, including repeated gaps after resnapshotting. Recovery requires a fresh snapshot per market. Session resets and close/settlement also bound segments. One-sided/crossed quotes are marked invalid; rejecting every horizon that spans an intermediate invalid quote remains separate follow-up work.
3. **Research scope:** Public trades do not reveal individual queue position or fill probability; markout `RS_h` is a pre-fee mark-to-mid proxy, not realized strategy P&L.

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

The retrained model (features `f2_ticker_expiry`, adding time to scheduled close; edge net of the Kalshi maker-fee schedule) is again `hist_gbdt`, selected on validation, with a frozen `0.5` cent edge threshold. Time to close improved validation (R² vs. series baseline +0.0103) but not the test week: on 211,964 test observations RMSE is 12.1904 cents versus 12.1881 for the series baseline (R² −0.0004). The filter keeps 17.3% of fills with mean pre-fee 30-second realized spread of 0.914 cents (0.631 net of the maker schedule), versus 0.345 (0.125) for all fills. That beats 1,000 random same-size selections (95th percentile 0.439 cents) but not a wide-spread rule matched to the same retention (0.990 cents). Inside the busiest single market of each test day (the quote-advisor replays), fills the advisor would take did worse than fills it would avoid in 6 of 8 markets. These remain historical fill-filter measurements, with the previously documented execution and invalid-interval limitations.
