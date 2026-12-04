# Role 4: Historical quoting simulation

Measurement schema: `v4_continuous_valid_book`. Simulator: `continuous_validity_v2`.

These periods were previously inspected. This integration rerun is not a fresh holdout.

P&L values use settlement for resolved markets and the last valid midpoint for unresolved inventory. They are hypothetical historical outcomes under the stated execution assumptions.

## Val (2026-11-07 to 2026-11-14)

| Strategy | Net P&L ($) | Mean daily P&L 95% CI ($) | Valid 30s fills / all fills | Net 30s edge (cents/contract) | Settled share of traded markets |
|---|---:|---:|---:|---:|---:|
| Naive (join best) | -468.42 | [-135.20, +22.07] | 30,231 / 34,379 | -0.355 | 69.0% |
| Avellaneda-Stoikov | -39.59 | [-7.95, -2.41] | 989 / 1,267 | -0.986 | 71.9% |
| Model-guided | -81.93 | [-66.84, +48.22] | 8,117 / 9,269 | -0.190 | 78.6% |

## Test (2026-11-15 to 2026-11-22)

| Strategy | Net P&L ($) | Mean daily P&L 95% CI ($) | Valid 30s fills / all fills | Net 30s edge (cents/contract) | Settled share of traded markets |
|---|---:|---:|---:|---:|---:|
| Naive (join best) | -639.34 | [-163.13, +7.19] | 34,899 / 38,732 | -0.240 | 72.1% |
| Avellaneda-Stoikov | -75.11 | [-13.04, -5.86] | 1,150 / 1,566 | -0.963 | 77.5% |
| Model-guided | -117.06 | [-58.59, +27.95] | 10,114 / 11,260 | -0.143 | 84.5% |

## Queue and latency sensitivity

| Strategy | Queue model | Latency (ms) | Net P&L ($) | Net 30s edge (cents/contract) |
|---|---|---:|---:|---:|
| Naive (join best) | pessimistic | 100 | -804.67 | -0.362 |
| Avellaneda-Stoikov | pessimistic | 100 | -70.74 | -1.353 |
| Model-guided | pessimistic | 100 | -256.53 | -0.277 |
| Naive (join best) | optimistic | 100 | +32.18 | +0.136 |
| Avellaneda-Stoikov | optimistic | 100 | -54.76 | -0.261 |
| Model-guided | optimistic | 100 | -15.10 | +0.277 |
| Naive (join best) | prorata | 0 | -509.14 | -0.271 |
| Avellaneda-Stoikov | prorata | 0 | -65.86 | -1.100 |
| Model-guided | prorata | 0 | -209.98 | -0.302 |
| Naive (join best) | prorata | 500 | -440.80 | -0.318 |
| Avellaneda-Stoikov | prorata | 500 | -115.26 | -0.969 |
| Model-guided | prorata | 500 | -203.32 | -0.256 |

## Method and limits

- 36 series selected by training sample size; 10 contracts per quote, inventory setting 100 per market, baseline latency 100 ms.
- FIFO queue with pro-rata cancellation allocation; A-S gamma 1 chosen by the unchanged training-only Sharpe rule.
- The logistic fill model is trained on simulated probe outcomes. It validates consistency with the simulator, not actual order-level fills.
- Snapshots and sequence/session resets discard feature history and queued-order state. Temporary invalid quotes restart history. Future-price labels require a continuous valid book within the same date and segment.
- ES, AS, RS and net 30s edge use the same valid 30s fill sample. Total P&L includes all fills and terminal inventory marks; missing markout labels do not erase cash trades.
- Fee multipliers follow the July 7, 2026 schedule. Per-print rounding approximates direct-member charges; signed revenue and per-order rounding/rebate history are not recoverable from public prints. Incentive income is zero.
- Queue allocation, latency, absent market impact, and uncertain executable fill quantities remain modeling assumptions. The difference from average public-maker markouts is not an identified causal queue-position cost.
- The quote-time inventory setting is not a portfolio-wide capital budget. Pending fills and late cancellations can create additional exposure.
- The freeze records model, source, configuration and training-cost-table hashes. A changed dependency causes the run to fail.

## Reproduce

```sh
uv sync
uv run python src/l2_events.py --start 2026-10-13 --end 2026-11-22 --workers 3
uv run python src/regenerate_integrated.py research
uv run python src/regenerate_integrated.py simulation --workers 3
```

The research command requires v4 daily partitions through December 2. See the root README for downloads and batch processing. The simulation command archives an existing freeze before writing a new one. Step logs are under `data/integration_logs/`; run manifests are `results/integration_research.json` and `results/integration_simulation.json`.
