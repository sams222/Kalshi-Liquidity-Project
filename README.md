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
2. **Session resets & segment boundaries:** The collector disconnects/refreshes roughly hourly. Every sequence gap invalidates all tracked books on that subscription, including repeated gaps after resnapshotting. Recovery requires a fresh snapshot per market. Session resets and close/settlement also bound segments. One-sided/crossed quotes interrupt valid coverage, including interruptions and recoveries within one receipt millisecond. Labels reject any intervening invalid quote. Session/close endpoints are exclusive. Lagged decision features must remain in a valid segment through the fill; trailing midpoint returns cannot cross invalid states, and volatility/activity windows restart after the latest invalid state or snapshot.
3. **Research scope:** Public trades do not reveal individual queue position or fill probability; markout `RS_h` is a pre-fee mark-to-mid proxy, not realized strategy P&L.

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

Regeneration checks and provenance are recorded in `results/regeneration_audit.json`, including raw-file checksums, source hashes, software versions, and comparisons with the earlier checked-in reports. All 42 daily partitions passed receipt-clock, source-index, trade-count, and spread-accounting checks. The largest accounting residual was below `1e-12` cents. Tests: 30 passed, 1 skipped (the separate September 22 integration sample is absent); the October 3 pilot was reproduced from real raw data.

## Matched-retention comparison

Evaluation compares ML edge ranking, wide-spread ranking, maker-side imbalance ranking, and seeded random selection. Every filter retains exactly the same number of observations, including when scores are tied. Ties use a seeded hash of observation identifiers, independent of markouts and input row order. Contract quantities are reported separately and are not matched.

The primary comparison uses the frozen ML policy's retained observation count. Additional descriptive curves cover 10% through 100% retention. These rank quotas are retrospective comparisons, not executable quote policies. The model and edge threshold remain selected on validation using the existing rules; test outcomes do not select a new model or retention quota.

Paired 95% percentile bootstrap intervals report ML-minus-baseline differences in per-observation realized spread, contract-weighted realized spread, and total pre-fee marked edge. The same whole UTC-day resamples are used for every filter, preserving cross-market dependence within each day. Market/day resampling is a sensitivity analysis at the primary quota. Eight test days provide limited independent information. Intervals condition on fitted models and fixed selections, without model refitting or quota reselection, and do not adjust for research selection or multiple comparisons.

The updated test report contains `economic_evaluation.matched_retention`. The matched-count curves are in `results/phase_e_retention_edge_curve.png`; the primary paired differences are in `results/phase_e_matched_differences.png`.

At the frozen-policy quota, all four rankings retain 51,900 of 210,647 observations (24.64%). Mean pre-fee 30-second realized spread is 0.780 cents for ML, 0.845 for spread-only, 0.675 for imbalance-only, and 0.311 for seeded random selection. ML minus spread is -0.066 cents (paired day-bootstrap 95% CI: -0.619 to 0.456); ML minus imbalance is 0.105 cents (CI: -0.131 to 0.367). Neither establishes an ML advantage over a simple filter. Total marked-edge differences versus both simple filters also have intervals spanning zero. Contract-weighted results and the market/day sensitivity are included in the report.

The validation-selected model remains `hist_gbdt` with a 0.5-cent threshold. Its test-period RMSE is 12.2081 cents, versus 12.2027 for the series-average baseline and 12.1939 for the simple spread/imbalance regression. The complex model does not improve test-period RMSE over these baselines. This is a previously inspected period, and the new comparisons do not create a fresh holdout.
