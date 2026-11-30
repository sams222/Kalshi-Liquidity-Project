# Kalshi Liquidity Research — Local Agent Handoff

**Planning date:** November 27, 2026  
**Presentation:** LinkedIn NYC, December 14, 2026  
**Target research freeze:** December 8  
**Operating constraint:** One reliable builder; teammate contributions must be optional and non-blocking.

## 1. Instructions to the coding agent

Act as a senior quantitative research engineer helping build a reproducible MVP. Inspect the local repository, existing scripts, dependencies, raw message formats, and available data before changing code. Reuse working components; do not rebuild the collector or introduce distributed infrastructure unnecessarily. Do not assume any proposed paths, schemas, API fields, or commands below already exist. Report what is implemented, what needs repair, and what is missing. Then implement the smallest end-to-end vertical slice on one market/day, test it, and scale only after validation. Work in small reviewable changes. Explain financial and engineering assumptions in plain language so the owner can defend them on stage.

Do not place real orders, deploy trading infrastructure, access or expose credentials, or modify production collection without explicit authorization. Preserve raw files. Do not fabricate research numbers or claim trading profitability from a markout study. Record decisions and limitations in a research README. Do not block on teammates.

## 2. Research thesis and deliverable

**Question:** Where on Kalshi does providing liquidity pay, and why?

Passive liquidity providers earn spread but may be selectively filled when their quotes are unfavorable. Prediction markets are especially interesting because contracts settle to binary payoffs and information often arrives in discrete shocks. The hypothesis is that unfavorable post-fill repricing is concentrated in certain market states, series, and information windows. This is a hypothesis to test, not a result.

The MVP should measure historical maker-side spread economics, test whether observable pre-fill book conditions predict subsequent adverse markouts, and show the economic implications of a risk filter. An optional extension evaluates liquidity incentives, especially high-reward/low-competition markets with low trading volume. The final demo should replay a real historical book with precomputed risk scores and quote-side conditional edge. No live trading is necessary.

Distinguish three claims: (1) signed post-trade repricing varies across conditions; (2) it is predictable out of sample; (3) a feasible quoting strategy can improve actual profits. The MVP targets (1) and (2), and an explicitly limited historical fill-filtering experiment toward (3). Markout is a proxy for adverse-selection cost, not proof of private information: public news, stale quotes, mechanical impact and noisy midpoint measurement can all contribute.

## 3. Known infrastructure and data

### Verified from GitHub release metadata on November 27

- Data distribution repository: https://github.com/sams222/kalshi-data
- README: https://github.com/sams222/kalshi-data/blob/main/README.md
- Releases: https://github.com/sams222/kalshi-data/releases
- Main branch contains only README.md; this is **not the logger source repository**.
- 48 published UTC dates, September 22 through November 22, 2026; approximately 2,745,164,652 compressed bytes (2.75 GB).
- 41 consecutive published days October 13–November 22 inclusive.
- Earlier dates: Sep 22, Sep 27–30, Oct 1, Oct 3. Missing releases do not imply no trading; they may reflect collection gaps or failed validation.
- Each `data-YYYY-MM-DD` release has `YYYY-MM-DD.jsonl.zst`, `YYYY-MM-DD-manifest.json` (checksum, bytes, validation summary), and `YYYY-MM-DD-validation.txt`.
- Nov 20, 21, 22 dumps are respectively 42,887,152; 52,165,795; 59,081,764 bytes compressed. Release notes report replay passed, zero sequence gaps and zero unparseable deltas. These reports have **not** been independently reproduced in this conversation.
- Public messages are not individual order histories, nor complete coverage of the exchange. Do not describe the released data as exclusive/private.
- Newer local/server data may exist. Verify rather than assume.

### Reported in September 25 project plan (not independently verified today)

- `kalshi_logger.py` running 24/7 on Oracle Cloud, automatic restarts, snapshots/deltas/trades/quote feed.
- Approximately 250 markets across 14 categories, selected by recurring series; about 2.2 GB/day raw on one measured day.
- `validate_book.py`: earlier 4,389/4,484 quote checks matched (97.9%), remaining misses concentrated in one silver market, 11 sequence gaps in 297,677 messages. Later published release checks above may be stricter/different; inspect actual validator semantics.
- `status.py`: health checks; `show.py`: playable HTML order-book replay.
- Raw envelope example from prior discussion: `v`, `recv_ts` (nanoseconds on collector clock), `mono` (monotonic counter), `kind` (`msg`, `session`, `universe`), `msg` (exchange frame). Inspect actual versions, field types and semantics before writing parsers.
- Original team split: data engineering; external signals; internal measurement/modeling; simulation; optional live/demo or research. For solo MVP, external signals and full simulation are optional.

## 4. Scope and architecture

```text
compressed immutable JSONL -> streaming parser + book replay
    -> trades + valid BBO states + metadata
    -> point-in-time trade features + future midpoint labels
    -> descriptive research -> baseline/ML model -> held-out fill filtering
    -> reproducible charts + historical replay demo
```

Keep: existing reconstruction, signed markouts, internal features, chronological evaluation, simple economic experiment, offline demo. Defer: live orders, full queue simulator, Avellaneda–Stoikov implementation, neural nets, external real-time feed integration, individual model per contract, elaborate frontend. Optional: historical incentive scoring if dated parameters exist; otherwise separate current snapshot.

Suggested stack (adapt to repo): Python/uv, Polars or DuckDB, Parquet partitioned by UTC date, scikit-learn, optional LightGBM, Plotly/matplotlib, existing HTML replay or Streamlit. Stream compressed input instead of materializing enormous JSONL files. Cache derived tables and make steps resumable, deterministic and idempotent.

## 5. Phase A — Audit and pilot (Nov 27–28)

Inspect `git status`, tracked files, dependency configuration, reconstruction and validator scripts, actual data paths, disk capacity, and current logs. Identify existing analysis from teammates. Do not upload secrets or change production services. Verify manifests/checksums and read validation reports. Inspect representative message types, schema versions, timestamps, units, trade IDs and taker-side semantics, reconnect/session boundaries and subscription coverage. Inventory per-date/per-market trade counts and valid two-sided book coverage using training/development data only.

Example commands (adapt to environment):

```sh
git status --short
git ls-files
mkdir -p data/raw
gh release download data-2026-09-22 --repo sams222/kalshi-data --dir data/raw
zstd -dc data/raw/2026-09-22.jsonl.zst | head -n 20
```

Verify SHA-256 against manifest before processing. September 22 is a possible development day; if its schema differs from later releases, use another pre-test development day. Choose three sufficiently active recurring series initially, then expand to 5–8 if useful. Candidate categories include crypto, metals, weather, macro and sports, but actual coverage must determine selection. Freeze selection before inspecting test outcomes. Use all available valid series for descriptive research if computationally cheap, with clearly reported inclusion criteria.

**Gate:** one representative day can be read, market coverage and schema documented, existing book reconstruction identified or minimal replacement specified.

## 6. Phase B — Measurement pipeline (Nov 28–Dec 1)

### Market conventions

Normalize to YES-price terms. YES best bid = highest YES bid; YES best ask = 1 minus highest NO bid (for standard complementary binary contracts). Use fixed-point integers/decimals where appropriate, document conversion to dollars or cents, and verify current exchange message fields rather than assuming old integer-cent formats. Taker direction `d=+1` means buy YES (sell NO economically); `d=-1` means sell YES (buy NO). Validate against raw semantics. A trade is a public observed execution, not necessarily a fill our hypothetical order would receive.

### Proposed derived schemas

| Table | Required fields (adapt to actual schema) |
|---|---|
| trades | market_ticker, series_ticker, recv_ts, event_ts if present, session/order index, trade_id if present, yes_price, size, taker_direction |
| bbo | market_ticker, recv_ts, session/order index, best_bid, best_ask, bid_depth, ask_depth, midpoint, valid_book, validity reason |
| market_metadata | market_ticker, series_ticker, category, open_time, close_time, metadata_observed_at where applicable |
| fills_with_markouts | trade keys, pretrade BBO/age, future midpoints at 5/30/300 seconds, ES, AS and RS per horizon, validity flags, features |

Keep contract close distinct from settlement/resolution. Include provenance (source date, code version, schema version) and units. Partition large outputs by date; allow cross-midnight horizons and book continuity only when verified.

### Replay and joins

Apply snapshots and deltas in the correct subscription/session sequence; preserve receipt order including ties with a stable record index/monotonic time where applicable. Do not assume sequence numbers are market-local. After a sequence gap/reconnect invalidate affected states until a valid snapshot reestablishes them. Never use a forward fill through invalid segments, missing sessions, close, or absent coverage. Do not confuse an unchanged valid resting book with a stale/disconnected feed; define and test freshness/coverage rules explicitly. Reject invalid one-sided/crossed books as appropriate to the venue and document exclusions.

Pretrade midpoint `m_t` must be the last trustworthy state preceding execution. Trade and book updates may arrive on different feeds in different order; a last-received BBO can already include the trade's own impact. Investigate ordering with actual traces and exchange timestamps where available; run a sensitivity test with a strictly earlier cutoff (e.g., 100 ms/1 s) rather than claiming perfect pretrade reconstruction. If not resolvable, disclose. Features must precede hypothetical decision, with explicit latency buffer sensitivity. Use grouped backward as-of joins, never across tickers. For future midpoint, evaluate the valid state as of `t+h`; exclude missing or invalid intervals rather than using arbitrary later observations. Track label end time and validity separately for each horizon.

### Accounting (one-way, per contract)

```
ES = d * (p - m_t)
AS_h = d * (m_{t+h} - m_t)
RS_h = d * (p - m_{t+h}) = ES - AS_h
```

Positive AS is unfavorable to passive maker. Positive RS is favorable mark-to-mid edge, not realized cash P&L. Some literature doubles these spread measures; ours does not. Distinguish midpoint-to-midpoint AS from execution-to-future-mid markout (terminology varies). Fees are separate, with historical maker fee rules and rounding at the applicable order/trade aggregation level; do not apply taker fees to maker fills. If fee data is missing, show pre-fee results and labeled scenarios.

Example unit tests (all in cents): buy YES at 52, prior mid 50, future mid 57 -> ES 2, AS 7, RS -5. Sell YES at 48, prior mid 50, future mid 43 -> ES 2, AS 7, RS -5. Buy at 52, future mid 49 -> ES 2, AS -1, RS 3. Test NO normalization, duplicate trades, time ties, midnight, missing horizon, one-sided book, sequence gap and resnapshot, nonnegative depth, price bounds, and identity ES-AS=RS. Compare small real replay manually against existing validation/replay.

**Gate:** one market/day reproducibly generates valid markouts and a real chart. Report total trades, matched/excluded counts and reasons, horizon coverage, timing anomalies and validation quality. Then scale to chosen dates/series, not before.

## 7. Phase C — Empirical research (Dec 1–3)

Generate real charts and tables before training. Use training/development data for exploration and preserve holdout for final confirmation.

1. Spread decomposition by series: average ES, AS, RS for 5s, 30s, 300s. Report both trade-weighted and contract-weighted averages, sample sizes and uncertainty.
2. Markout curves by series and volatility/activity regime. Compare horizons on common valid samples as a sensitivity check.
3. State dependence: spread, depth, imbalance, recent volatility, trade activity, time to close and midpoint buckets. Evaluate whether bad markouts concentrate in certain regimes.
4. Optional event study with trustworthy external event timestamps, explicitly separate scheduled time from actual publication/receipt time. Do not infer information shocks solely from price changes and call that causal.
5. Missingness and quality: check if exclusions are concentrated in high volatility/message rate or particular series; distinguish low-volume markets from absent data.

Use uncertainty estimates that respect dependence (e.g., block bootstrap by day/market or event, with enough independent clusters); trades are not IID. Report economic magnitude in cents per contract, not just p-values. Do not cherry-pick only favorable results. A null result is valid.

**Gate:** at least three verified charts and one supportable finding; this alone is a viable presentation.

## 8. Phase D — Predictive model (Dec 3–6)

Target: expected 30-second signed AS conditional on a fill on a specified quote side. Train on observed executions, but treat this as conditional risk, not fill probability. At quote time the hypothetical side is known; actual future taker direction, execution size and price are not known. Never use actual future trade properties as prequote inputs. For historical fill-time features, use only prior book/trade state; demonstrate that this is an approximation to decision-time risk, not a proven executable predictor.

Start with spread, midpoint, bid/ask depth, imbalance `(B-A)/(B+A)`, past 5s/30s midpoint changes, trailing 60s volatility, prior 30s trade count and signed volume, time to close, series, and hypothetical quote side. Optional microprice `(ask*bidDepth + bid*askDepth)/(bidDepth+askDepth)`. All trailing windows must be strictly historical; fit encoders/imputation/scaling on training only. No future market metadata or revised external data without point-in-time availability. Handle sparse data and zero denominators explicitly.

Models: training series mean (global fallback), simple linear/ridge regression, optional gradient-boosted trees. Avoid hyperparameter rabbit holes. Compare with simple spread/volatility filters and category-only baselines. Use regression first so expected cents can be plugged into economic calculations.

Provisional contiguous split (UTC): train Oct 13–Nov 6 (25 days), validation Nov 7–14 (8 days), untouched test Nov 15–22 (8 days). Confirm coverage without using holdout labels for model selection. Purge examples whose label horizons cross boundaries; use historical warmup data only for trailing features. Optional holdout by market/event to test transfer across contracts. Earlier released days are development data. Never randomly split trades. Freeze model/features/thresholds before final test. If test data has already influenced decisions, designate a fresh holdout and disclose.

Metrics: MAE, RMSE, out-of-sample R² against appropriate baseline, mean prediction vs actual, predicted-risk deciles vs realized AS with counts/uncertainty, and performance by series/day. Report negative/weak results honestly. Ranking quality and calibration both matter. Save model, feature spec, split dates and exact configuration.

**Gate:** held-out evaluation compared with baseline; a reproducible decile chart. A complex model is optional if the baseline is as good.

## 9. Phase E — Economic evaluation (Dec 6–8)

Use a historical fill-filtering experiment, not a full execution backtest. Policy A accepts observed fills; Policy B retains observations with predicted conditional net edge above a threshold (or excludes high-risk scores). Set threshold on validation, then freeze. Compare against simple spread/volatility filters at comparable retention rates, ideally with random-retention benchmark. Report retained trade and contract fraction, total and average ES, AS, RS, pre-fee marked edge and fee scenarios. Include turnover/coverage trade-offs and uncertainty. Avoid just maximizing average retained edge while ignoring total retained opportunities.

For a quote with known side and price, conditional edge ≈ quoted half-spread relative to current mid − expected AS − applicable maker fee. A full quote decision additionally needs fill probability, expected filled quantity, inventory/capital constraints, latency and expected resting-order incentives. The MVP does not estimate all these. No claims of executable profits, actual losses avoided, or achievable returns from filtering observed fills. Public aggregate book data does not reveal individual queue position; touching a quote does not imply a fill. Real fills are selectively conditioned on aggressive flow.

**Gate:** held-out comparison table and retention/edge curve, limitations stated on chart and slide.

## 10. Optional incentives extension

User observed high advertised rewards on some low-volume markets at https://kalshi.com/incentives. Hypothesis: subsidies can alter the ranking of markets by net liquidity economics. Low volume is not the same as low competition, low risk, or qualifying depth. Reward is for qualifying resting liquidity, distinct from volume rewards on executed trades. Program rules, scoring, competition and payout dates can change; verify authoritative rules/API docs applicable to the historical or current observation. Earlier project discussion mentioned two-sided depth qualification, randomized snapshots, proportional score shares and an anticipated Jan 1, 2027 end date; these are historical discussion claims, not independently reverified for this handoff. Do not hard-code them without verification.

If historical program records exist, join by market and observation time. Proposed `incentive_programs` fields: market ticker, program ID/type, start/end, reward pool, target size, discount/scoring parameters, observed_at, source/version. Score hypothetical quotes using official rules, including changed book reference prices, eligibility, competition and payout aggregation. Resting incentive income must be modeled separately from per-fill edge. Estimate reward share, qualifying fraction, capital committed, fill exposure and downside; stress-test competitor responses. Never apply current reward rules retroactively. If history is unavailable, present a dated snapshot with clearly separated historical markout proxies and uncertainty, not a profit forecast. Cut this extension before core research if behind schedule.

## 11. Phase F — Demo and presentation (Dec 8–14)

Extend existing `show.py` if feasible; use precomputed held-out predictions on a real historical interval. Show bid/ask, depth, midpoint, quote-side predicted markout, spread, estimated conditional edge, and a risk-filter decision. Clearly label historical playback and estimated values. No network or live orders required. Record backup demo. Preserve a representative example and avoid implying handpicked replay demonstrates overall performance.

Suggested deck: (1) When Does Liquidity Pay? (2) maker/taker and information asymmetry (3) why binary markets (4) dataset coverage and validation (5) signed markout methodology (6) empirical heterogeneity (7) out-of-sample model vs baselines (8) historical fill-filter results and limitations (9) replay demo (10) optional incentives and future execution research. Every chart must come from actual data, with horizon, units, dates and sample sizes. Regenerate charts and metrics from one command/config; freeze research Dec 8, finish demo Dec 10, deck Dec 11, rehearse Dec 12–13, present Dec 14. If behind, drop dashboard and model complexity first; preserve empirical results and methodological defense.

## 12. Suggested implementation layout (not a requirement)

```
src/          # reuse existing code, add only missing modules
  reconstruct.py
  extract_trades.py
  markouts.py
  features.py
  train.py
  evaluate.py
  charts.py
 tests/        # synthetic accounting + real sample integration tests
 data/raw/     # immutable, gitignored
 data/processed/  # partitioned Parquet, gitignored
 results/      # chart files, metrics, coverage/exclusion reports
 demo/         # offline replay
 README.md     # setup, commands, research definitions and limitations
```

Keep binary data and secrets out of source control; the separate public release repository already distributes validated data. Use actual local repo structure and naming instead of gratuitous reorganization.

## 13. First agent response and immediate task

Before coding, return a concise repository audit with concrete file paths, current functionality, available samples, known data-quality issues, and the shortest implementation path. Then implement or reuse the one-day markout pipeline with tests. Produce a real pilot chart, summary metrics, sample size, exclusion report and exact reproduction command. If blocked by missing files or semantics, state the blocker and continue on independent tasks; do not invent fields or silently assume correctness. Do not start model training until the measurement gate passes.

**Priority:** one validated markout curve from raw data is the first milestone. The dataset is the foundation; the research finding is the product.
