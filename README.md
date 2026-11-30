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

Run Phase C empirical research, Phase D model training/validation freeze, and Phase E untouched test evaluation:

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

1. **Event-time ordering (`ts_ms`):** Book updates and trades arrive on separate WebSocket channels (`sid=1` vs `sid=2`) and frequently share the exact same millisecond. Pre-trade BBO `m_t` uses the last valid BBO strictly before `trade.ts_ms` (`bbo.ts_ms < trade.ts_ms`), with `100 ms` and `1 s` earlier cutoffs computed as sensitivity checks.
2. **Session resets & segment boundaries:** The collector disconnects/refreshes roughly hourly. Books are invalidated on session resets, sequence gaps, one-sided/crossed quotes, or market close/settlement, and future horizons never forward-fill across invalid segments.
3. **Research scope:** Public trades do not reveal individual queue position or fill probability; markout `RS_h` is a pre-fee mark-to-mid proxy, not realized strategy P&L.
