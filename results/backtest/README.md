# Role 4: Would our own quotes have made money?

Event-level backtest of three quoting strategies on the 36 series with enough training data,
replaying every order book change and trade in the order our collector received them.

## Headline (test, Nov 15 to 22, base assumptions)

| Strategy | Net P&L, settled | Daily mean, 95% CI | Fills | Spread captured | Adverse selection 30s | Net edge per contract | Same, stress maker fee |
|---|---|---|---|---|---|---|---|
| Naive (join best bid and ask) | −$637 | −$163 to +$7 | 38,745 | +0.38¢ | 0.61¢ | −0.24¢ | −0.47¢ |
| Avellaneda-Stoikov (γ = 1.0) | −$75 | −$13 to −$6 | 1,569 | +0.09¢ | 0.63¢ | −0.54¢ | −0.72¢ |
| Model-guided (Role 3 markout model × fill model) | −$81 | −$58 to +$31 | 11,367 | +0.91¢ | 1.00¢ | −0.08¢ | −0.37¢ |

Validation (Nov 7 to 14) tells the same story: naive −$469 (−0.34¢ per contract), Avellaneda-Stoikov
−$40 (−0.50¢), model-guided −$83 (−0.17¢).

**Finding.** None of the three strategies makes money once we account for where we would sit in the
queue. Real Kalshi fills in the same test week earned +0.21¢ net per contract (Role 3 cost tables),
but a quote that joins the back of the queue earns −0.24¢: about 0.45¢ per contract is lost to queue
position. We get filled disproportionately when the whole level is swept (49% of naive fills are
trade-throughs), which is exactly when the price is about to move against us. The model-guided
strategy keeps most of the spread it captures (+0.91¢ captured, −0.08¢ net) and cuts the naive
loss by 87%, but does not turn it positive.

**The answer hinges on the queue assumption** (`sensitivity_test.png`): with the optimistic queue
(any trade at our price fills us), naive makes +$34 and model-guided +$63; with the pessimistic queue
model-guided loses $211. Latency of 0 or 500 ms moves per-contract edge by a few hundredths to a
quarter of a cent. Dollar P&L is dominated by inventory held into settlement on 15-minute markets, so
per-contract edge is the more stable comparison.

## Charts

- `cumulative_pnl_test.png`, `cumulative_pnl_val.png`: cumulative settled P&L by day
- `edge_decomposition_test.png`, `edge_decomposition_val.png`: spread captured, adverse selection, net edge per contract
- `sensitivity_test.png`: queue model and latency checks
- `fill_curve_train.png`: probability of a fill within 30 s by quote placement

## How it works

- **Event log** (`src/l2_events.py`): every snapshot level, delta, trade and lifecycle message, integer-coded, in raw record order.
- **Simulator** (`src/simulator.py`): hypothetical resting orders against the historical book.
  - Queue: FIFO behind the displayed size at our price; trades at our price consume the queue ahead first; cancels shrink it pro-rata. Execution deltas arrive just before their trade print, so decreases are held for 50 ms and matched to trades before counting as cancels.
  - Trade-throughs fill us first. Orders are post-only. No market impact.
  - 100 ms latency on every new order and cancel. Quoting stops 60 s before close, at determination, and whenever the book is invalid (sequence gap or session reset).
- **Accounting**: every fill goes through `accounting.py` (maker fee with official per-series multipliers, stress fee column, markouts at 5 s, 30 s and 300 s). P&L settles inventory at $1 or $0, or marks to the last mid when a market has not settled inside the window.
- **Strategies** (`src/strategies.py`), all at 10 contracts per quote with a ±100 contract limit per market:
  - Naive joins the best bid and ask.
  - Avellaneda-Stoikov uses a rolling σ from past mid changes, τ = time to close capped at 15 min, k per series from the train fill curve (`fill_model_train.json`), and one global γ chosen on train.
  - Model-guided chooses, per side, between improving by 1¢, joining, or sitting 1¢ behind, by P(fill in 30 s) × (our spread − Role 3's predicted 30 s adverse selection − fee). It stands aside when every option is negative, and skews against inventory.
- **Fill model** (`src/fill_model.py`): logistic regression on 658k train probe quotes (virtual orders placed every 10 s per market at four offsets and labelled by the simulator). AUC 0.95 on train, 0.96 on validation, 0.95 on test, and calibrated: mean prediction 0.122 against 0.119 observed on validation, 0.140 against 0.144 on test.

## No-lookahead checks

| Risk | How it is prevented | How it is checked |
|---|---|---|
| A decision uses a later record | Strategies see state only after applying records up to the current one, and orders go live 100 ms later | `test_truncation_invariance_on_real_data`: decisions and probe features before time T are identical whether the day is cut at T or not (real Oct 14 data) |
| Fill before the order could be live | Orders and cancels take effect at decision + latency | `test_order_not_live_before_latency_elapses` |
| Same-millisecond leakage in the pre-trade mid | Pre-trade mid is the last mid from an earlier receipt millisecond (matches `markouts.py`) | `test_pretrade_mid_excludes_same_millisecond_updates` |
| Fill model or A-S k fit on later data | `fit_fill_model` and `fit_intensity_k` refuse any row dated after Nov 6 | `test_fill_model_refuses_post_train_dates` |
| Tuning on val or test | γ grid, k and the fill model all come from train. `freeze` writes `frozen_backtest.json` once, with SHA-256 hashes of both models. `run` reads only that file and refuses if a model changed | `frozen_backtest.json` (frozen 18:38 UTC Dec 3, before any val or test run) |
| Series picked by results | Universe = series not flagged thin in the train cost table (sample size only) | `series_universe()` |
| Markout model in-sample | Role 3's hist_gbdt was fit on Oct 13 to Nov 6 and frozen on Nov 7 to 14. Model-guided is not reported on train | `ModelValue` refuses a markout model trained past Nov 6 |
| Close time not yet known | Time to close is used only once a lifecycle message announcing it has been received | `MarketState.close_ms` is set from received lifecycle rows only |

Future mids at 5 s, 30 s and 300 s are joined to fills after the simulation, for evaluation only.

## Limitations

- No market impact: our 10-lot fills do not remove liquidity from later prints.
- Pro-rata cancels are an assumption; the optimistic and pessimistic runs bound it.
- Resnapshots (about hourly) cancel our quotes, and we rejoin at the back of the queue.
- The markout model was trained on trade-time features of real fills. We apply it at decision time to our own quotes, whose fills are worse on average (option 2 on the decision card, not built).
- Liquidity Incentive Program credit is not included: we do not have each market's reward pool.
- The test period was inspected earlier for Role 3 (see the main README), so it is not a pristine holdout for the markout model. The backtest configuration itself was frozen before val and test were run.
- γ = 1.0 is the largest value in the grid. Train Sharpe was negative for every γ, so the choice mainly selects "quote rarely."

## Reproduce

```sh
uv run -p 3.14 python src/download.py --start 2026-10-13 --end 2026-11-22   # or curl the release assets
uv run -p 3.14 python src/batch.py --start 2026-10-13 --end 2026-11-22 --workers 4
uv run -p 3.14 python src/train.py
uv run -p 3.14 python src/l2_events.py --start 2026-10-13 --end 2026-11-22
uv run -p 3.14 python src/backtest.py probe --split train
uv run -p 3.14 python src/backtest.py fit
uv run -p 3.14 python src/backtest.py tune
uv run -p 3.14 python src/backtest.py freeze          # refuses to overwrite an existing freeze
uv run -p 3.14 python src/backtest.py run --split val --probe
uv run -p 3.14 python src/backtest.py run --split test --probe
uv run -p 3.14 python src/backtest.py sensitivity --split test
uv run -p 3.14 python src/backtest.py report
```

On 4 cores, about 6 minutes per 8-day run and 7 minutes for the train probes.
