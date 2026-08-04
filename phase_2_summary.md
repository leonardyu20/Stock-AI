# Project: Phase 2a — Quant-Only (Price-Based) Model

**Status as of this document:** Phase 1 (`phase_1_summary.md`) found no
news-sentiment edge over "always predict up" for AAPL, individually or
pooled across the Big Seven. This phase (2a) builds and validates a
quant-only, no-news model first, before combining it with news (2b) or
paper trading it via Alpaca (2c). A preliminary signal check — four
price-only rule families plus a small 3-feature ML combo, all on AAPL,
2023-2024 — is complete and found the same negative result as phase 1
(Section 7). The main quant-model deliverable — a broader feature library,
pooled across all seven tickers, over ~13.5 years of history, tested
against six prediction-target variants — is now **built and run**
(Section 7's main-model subsection): 11 of 12 (target, model) trials found
no edge, consistent with every prior result in this project, but one
(`overnight_return` predicted by XGBoost) cleared the pre-registered bar in
every walk-forward fold — the first result across this entire project to
do so, though with real caveats (trial #10 of 12; mean IC just above the
stated realistic range; strongest in the most recent regime) that keep it
short of anything actionable yet. Section 8 also includes two additional,
parallel tracks, not yet built: a **long-horizon** track testing signals
(momentum, mean-reversion, others) at horizons matched to their own
documented economic mechanism, and a **swing** track (5-20 trading days)
testing whether a longer window reduces noise in both the price signals
and (if ever revisited) phase 1's news-sentiment aggregation.

**Phase naming.** The project's overall phase 2 has three parts: **2a** —
build and validate a quant-only (price-based) model (this document); **2b**
— integrate that quant model with phase 1's news/sentiment model; **2c** —
paper trading via Alpaca. 2b and 2c are separate, later phases, out of
scope for this document.

This document is the phase-2a companion to `phase_1_summary.md` — same
project, same non-negotiable guardrails (Section 9 here mirrors phase 1's
Section 9 unchanged). Phase 1's own sealed test block (2024-09-01 –
2024-12-31) was not touched by phase 1's own sentiment work, but that
block's original reservation — held open in case a later phase wanted a
pristine check against it (`phase_1_summary.md` Section 8, step 12) — is
now explicitly released, not preserved: 2a's validation range
(2022-01-01 – 2024-12-31, Section 4) fully contains it by construction, a
known and accepted consequence of 2a's own much longer date-block split,
not an oversight. That block is no longer available as a pristine check
for any future phase, including 2b. 2a defines its own, separate sealed
block sized for its much longer date range (Section 4).

---

## 1. Goal

Test whether standard price-only signals predict the Big Seven's
direction, using the same walk-forward discipline and baseline bar as phase
1, before attempting to combine with news (2b) or paper trade (2c). A first
pass (Section 7) tested four simple rule families on AAPL alone, at
next-day only, as a preliminary check; the main deliverable (Section 8) is
a broader model pooled across all seven tickers with a much larger
historical dataset.

A signal's horizon should match the economic mechanism it's testing, not
be fixed at next-day by default — momentum's own documented effect
(Jegadeesh & Titman) plays out over 3-12 months, not overnight, and
mean-reversion has its own, similarly longer-horizon literature. Section
8's plan therefore includes a long-horizon track testing signals at
literature-grounded horizons, alongside (not instead of) the next-day
pooled model.

Separately, a **swing** horizon (5-20 trading days) is worth testing on its
own, distinct rationale from the long-horizon track: single-day news
aggregation and single-day price moves are both noisy (a handful of
articles, one idiosyncratic price move), and a longer window may denoise
both the signal and the label, independent of any slow-diffusion mechanism.
This was partly motivated by an early, informal 7-day/7-day result from
this project's *original ad hoc, non-walk-forward* lookback/horizon sweep
(`phase_1_summary.md` Section 3) — not strong evidence on its own (that
sweep is exactly the kind of ungoverned, multiple-comparisons-prone search
this project later moved away from), but a reasonable prompt to test the
noise-reduction hypothesis properly.

The next-day track itself also has a refinement worth trying before
concluding this granularity has nothing left to offer: decomposing next-day
return into its overnight (prior close → today's open) and intraday
(today's open → today's close) components, rather than only the combined
close-to-close return tested so far. True intraday day-trading (multiple
trades within a session) isn't executable with this pipeline's data at all
— only daily bars are cached — but this decomposition is, using the `Open`
column already available.

---

## 2. Architecture

Two layers, both reusing phase 1's leakage-safe price-data foundation
(`prices/labels.py`'s settled-session logic):

```
price_bars (yfinance, cached in pipeline.db)
        │
        ▼
Signal functions (prices/labels.py) → continuous value, NOT a label
        │  get_price_momentum_signal / get_price_sma_ratio_signal /
        │  get_price_rsi_signal -- each leakage-safe (only settled
        │  sessions as of T), mirroring phase 1's get_price_label
        ▼
Rule baselines (pipeline/baselines.py) → predict(ticker, date) -> up/down
        │  MomentumBaseline / SmaRatioBaseline / RsiContrarianBaseline /
        │  RsiMomentumBaseline -- fixed thresholds, no fitted model
        ▼
Walk-forward search (pipeline/signal_search.py's SignalSearch)
        │  sweeps one hyperparameter per rule across sequential folds,
        │  ranked by delta over always-up -- same discipline as phase 1's
        │  GridSearchRunner
        ▼
Compare to baselines (pipeline/baselines.py's BaselineEvaluator)
```

A second, parallel path combines the same three signals' *continuous*
values into a fitted classifier (`pipeline/technical_features.py`'s
`TechnicalFeatureBuilder` → `pipeline/technical_dataset.py`'s
`TechnicalDatasetBuilder` → logistic regression / XGBoost,
`scripts/train_technical_classifiers.py`) — the same "rule vs. learned
combination" comparison phase 1 ran for sentiment features.

Key decisions carried over or newly made:
- Rule-based signals use natural thresholds (zero-crossing, or literature-
  standard 70/30 for RSI) — not thresholds fit to this data.
- RSI's ambiguous direction (contrarian vs. momentum) is tested as one
  explicit, planned comparison, not chosen after seeing which wins.
- Classifier stays simple (logistic regression / gradient boosting), same
  as phase 1 — no deep learning.

---

## 3. Locked definitions

| Decision | Value | Notes |
|---|---|---|
| Horizon (pooled next-day model) | **Locked: 1 trading session** (same as phase 1) | Reuses `config.PREDICTION_HORIZON_DAYS`; no new decision needed. Applies to Sections 7's preliminary check and Section 8's steps 1-8 (the pooled model). |
| Horizon (long-horizon track, planned) | **Momentum**: lookback and forward horizon both ∈ {63, 126, 252} trading days (≈3/6/12 months, per Jegadeesh & Titman). **Mean-reversion**: horizon set to match its own longer-horizon literature (e.g., De Bondt & Thaler-style multi-month/multi-year reversal), not yet finalized to a specific grid. | New, parallel track (Section 8) — decided from the literature before running anything, not fit to this data; not a replacement for the next-day horizon above. |
| Horizon (swing track, planned) | Lookback and forward horizon both ∈ {5, 10, 20} trading days | New, parallel track (Section 8) — motivated by noise reduction (both news aggregation and price labels), not a documented long-horizon mechanism; distinct rationale from the long-horizon track above. |
| Deadband | **Locked: 0.5%** (`config.DEADBAND`, phase 1) | Reused as-is for raw-direction labels throughout; the long-horizon and swing tracks will each need their own deadband, recalibrated for that horizon's natural return scale (same reasoning as `RELATIVE_RETURN_DEADBAND`'s recalibration in phase 1). |
| Momentum lookback grid (tested) | {1, 3, 5, 10, 20} trading days | Walk-forward tested (Section 7); best worst-case fold at lookback=10. |
| SMA-ratio window grid (tested) | {5, 10, 20, 50} trading days | Walk-forward tested (Section 7); best worst-case fold at window=50. |
| RSI window grid + bands (tested) | window ∈ {7, 14, 21}; 70/30 overbought/oversold | Literature-standard bands, not fit to data; both contrarian and momentum interpretations tested. |
| Ticker scope (tested) | AAPL only | Section 7's preliminary check. |
| Ticker scope (planned) | Big Seven, pooled (AAPL, MSFT, NVDA, GOOGL, AMZN, META, TSLA) | Section 8. |
| Historical range (tested) | 2023-01-01 – 2024-08-31 (phase 1's train+validation blocks) | Section 7. |
| Historical range (planned) | 2012-05-18 – most recent session | Section 8; common start date across all 7 tickers is bounded by META's 2012-05-18 IPO (verified via a read-only yfinance check). |
| Feature set (planned, next-day track only) | 16 features: momentum {1,3,5,10,20}d and SMA-ratio {5,10,20,50}d and RSI {7,14,21}d at their **full Section-7-tested grids** (not a trimmed subset); realized volatility (10d/20d) and volume-ratio (20d) flagged explicitly as unvalidated/exploratory; cross-sectional relative momentum (10d) | Section 8, step 3; needs a `volume` column added to `price_bars` (additive migration, not yet done). Scoped to next-day only — swing/long-horizon need their own windows, re-derived against their own horizon (Section 8, step 3b). |
| Prediction targets (planned) | raw direction, raw continuous return, peer-relative direction/return | Section 8, step 4. |
| Return decomposition (next-day track refinement, planned) | Overnight (prior close → today's open) and intraday (today's open → today's close) return components, in addition to the combined close-to-close return above | Section 8's refinement note; computable now from cached `Open`/`Close`, no new data needed. |

---

## 4. Date-block split

Phase 1's locked blocks (train 2023-01-01–2023-09-30 / validation
2023-10-01–2024-08-31 / test 2024-09-01–2024-12-31) were reused as-is for
Section 7's preliminary check — no new split was needed there.

The main model (Section 8) needs its own split, sized for the much longer
pooled range, and does **not** reuse phase 1's blocks:

1. **2012-05-18 – 2021-12-31 : training.** Model fitting only.
2. **2022-01-01 – 2024-12-31 : validation.** Walk-forward feature/model/
   target selection happens here only.
3. **2025-01-01 – most recent session : sealed test.** Not yet touched; to
   be run exactly once, after every other decision is locked from
   validation-only results.

Planned as a new constant (e.g. `PHASE2_DATE_BLOCKS`), not by overwriting
`config.DATE_BLOCKS` — phase 1 still needs its own blocks for
reproducibility.

**Long-horizon track wrinkle**: a forward return measured over 60+ trading
days, sampled once per trading day, overlaps heavily with its neighbors
(consecutive rows share almost their entire window) — this breaks the
walk-forward folds' implicit independence assumption in a way the next-day
track doesn't have. Planned handling: sample non-overlapping (or
explicitly spaced) decision dates within each fold for this track, rather
than reusing every trading day as its own row. **Distinct from, and in
addition to**, the cross-fold embargo correction in Section 9's guardrail
1: this paragraph is about samples *within* one fold overlapping each
other; guardrail 1 is about a training sample's label spilling *across*
a fold boundary. Both apply here, and guardrail 1 specifically notes this
track's embargo can exceed a fold's own size, meaning fold count/sizing
for this track needs to be designed jointly with both constraints, not
decided independently and patched afterward.

**Swing track wrinkle**: the same within-fold overlap issue applies at a
smaller scale (5-20 trading days instead of 60+) — still worth spacing
decision dates within each fold rather than assuming every trading day is
an independent sample, just a milder version of the long-horizon track's
adjustment. The cross-fold embargo correction (Section 9, guardrail 1)
applies here too, at a scale manageable within existing fold sizes.

---

## 5. Success bar

Same standard as phase 1's Section 5, applied twice — once already
(Section 7), once still pending (Section 8):

1. **50/50 random** predictor.
2. **"Always predict up"** — a strong baseline given the Big Seven's
   historical drift; must be beaten, not just 50/50.
3. **Price-only momentum baseline** — same role as phase 1's, now one of
   several rule families actually tested (Section 7) rather than a single
   reference point.

**Classification targets**: must clear the pooled baselines above with a
positive min-delta across *every* walk-forward fold, not just a positive
average — "prefer stable-but-mediocre over spectacular-but-fragile" (phase
1 Section 9). Realistic expectation ~52-56% directional accuracy; anything
dramatically higher is a signal to check for a leakage bug, not a cause for
celebration.

**Regression targets** (new for 2a): a numeric bar, decided now rather than
left qualitative — mirroring the classification bar's ~52-56% realistic
ceiling with an information-coefficient (IC) analog. Minimum fold IC must
be **positive in every fold** (same worst-case-fold-first discipline as
classification), with a realistic expectation of **IC ≈ 0.02-0.05** per
fold — consistent with typical usable-signal ranges in systematic equity
research (Grinold & Kahn). An IC above **~0.10** is a leakage red flag, not
a stronger result, exactly like the classification target's "dramatically
higher accuracy" caveat above.

Section 7's preliminary check did not clear this bar for any of the four
rule families or their ML combination. That result is reported as-is, not
chased by further tuning against the same validation data.

**Long-horizon and swing tracks**: each needs its own baselines, recomputed
at its own horizon — "always predict up" over 6-12 months (or even over
1-4 weeks) is a different bar than over 1 day, so results across all three
tracks are not directly comparable without each having its own matched
baseline.

---

## 6. Verification requirements

Leakage-safety is inherited directly from phase 1's Section 6: every price
signal function added in Section 7 (`get_price_sma_ratio_signal`,
`get_price_rsi_signal`) mirrors `get_price_label`/`get_price_momentum_signal`'s
already-verified settled-session logic exactly (only sessions whose close
has actually passed as of T), so no new leakage audit was needed for those.

- [x] Hyperparameter grids and RSI's contrarian/momentum interpretations
  were decided *before* running the walk-forward search (Section 7) —
  grids are named constants, not adjusted after seeing intermediate
  results.
- The planned main model's walk-forward harness (Section 8) needs the same
  "baselines score as expected through the identical evaluation code"
  sanity check phase 1's Phase 3 verification ran — not yet done, since the
  harness isn't built.

---

## 7. What's implemented so far

### Architecture

- **`prices/labels.py`** — `get_price_sma_ratio_signal`,
  `get_price_rsi_signal` (returns a `regime`, not a label — RSI's direction
  is ambiguous by design, interpretation left to the caller).
- **`pipeline/price_service.py`** — thin wrappers for both.
- **`pipeline/baselines.py`** — `SmaRatioBaseline`, `RsiContrarianBaseline`
  (overbought→down, oversold→up), `RsiMomentumBaseline` (the opposite
  reading).
- **`pipeline/signal_search.py`** — `SignalSearch`: generic walk-forward-
  fold sweep over one hyperparameter of any price-only rule, ranked by
  delta over always-up.
- **`pipeline/technical_features.py` / `technical_dataset.py`** —
  `TechnicalFeatureBuilder`/`TechnicalDatasetBuilder`: the 3-feature ML
  combo (momentum_return/sma_ratio/rsi at fixed 10/20/14-day windows).
- **Scripts** (`python -m scripts.NAME`): `test_momentum_signal.py`,
  `test_sma_ratio_signal.py`, `test_rsi_signal.py`,
  `test_signals_vs_benchmark.py`, `train_technical_classifiers.py`.
- **Tests** — grew from 79 to 98, all passing.
- **`data/results/`** — walk-forward search JSON output for all four
  signal families, raw-direction and QQQ-relative.

### Implemented in the signal-testing session

Four price-only signal families were tested as hand-coded rules (no fitted
model) via walk-forward folds, then combined via ML, then re-tested
against the QQQ-relative label, all on AAPL/2023-2024:

- **Momentum, SMA-ratio, RSI (both directions)** — none beat "always
  predict up" in its worst-case fold. Best per family: momentum lookback=10
  (min_delta -6.02%), SMA-ratio window=50 (-5.95%), RSI-contrarian
  window=14 (-6.53%), RSI-momentum window=21 (-11.59%). RSI fires far less
  often than the trend rules (101-209 of 418 days vs. 418/418), since it's
  an extremes-only signal.
- **Same rules, QQQ-relative label** — still no positive min-delta
  anywhere. Several mean-deltas flipped positive (momentum lookback=3:
  +0.94%; SMA-ratio window=20: +1.44%), but worst-case folds got worse, not
  better — a stable-vs-fragile tradeoff, not a real improvement.
- **Combined via ML** — three continuous features (momentum_return-10d,
  sma_ratio-20d, rsi-14d) fit with logistic regression/XGBoost on a single
  train/validation split (not walk-forward folds). Raw direction: logistic
  regression **exactly ties** always-up (89/164) — the same pattern phase 1
  found combining sentiment features. QQQ-relative: XGBoost edges always-up
  by ~3 points but **exactly ties momentum alone** (87/166);
  `rsi_momentum_14d`'s 61.54% (32/52) is flagged as a small-sample,
  single-split result, not evidence of a real edge.

**Honest interpretation:** across two label framings, four rule families,
and a learned combination, nothing cleared "always predict up" by a result
that survives worst-case-fold scrutiny — the same conclusion phase 1
reached with sentiment.

**Not yet implemented (as of the end of this session):**
- Realized volatility as a regime filter — discussed, not built.
- The ML combination step used a single split, not walk-forward folds — a
  real gap if those numbers are trusted further.
- Whether this AAPL-specific finding generalizes to other tickers.
- The main quant-model deliverable itself (Section 8) — this whole session
  was a preliminary check, not that deliverable.

### Implemented in the main quant model session

Section 8's steps 1-7 (all but 3b and 8) are now done — the first serious
attempt at "the" quant model, not another preliminary check.

**Architecture:**
- **`database.py`** — additive migration for a `volume` column on
  `price_bars`, mirroring the existing tickers-column migration pattern.
- **`prices/labels.py`** — `get_price_volatility_signal`,
  `get_price_volume_ratio_signal`: two new leakage-safe primitives (same
  settled-session logic as the existing three), explicitly documented as
  exploratory/unvalidated.
- **`prices/cache.py`** — fetches/persists `Volume` alongside `Open`/`Close`.
- **`config.py`** — `PHASE2_DATE_BLOCKS` (train 2012-05-18–2021-12-31 /
  validation 2022-01-01–2024-12-31 / test 2025-01-01–2026-08-03) and
  `PEER_RELATIVE_DEADBAND = 0.00373`, percentile-matched across 22,225
  pooled (ticker, date) rows to reproduce `DEADBAND`'s ~27.17% flat-fraction
  — landed close to phase 1's own `RELATIVE_RETURN_DEADBAND` (0.343%), a
  reassuring cross-check.
- **`pipeline/quant_features.py`** — `QuantFeatureBuilder`: the corrected
  16-feature library (full Section-7-tested grids for momentum/SMA-ratio/RSI,
  exploratory volatility/volume-ratio, cross-sectional `relative_momentum_10d`
  pooled fresh per date per guardrail 14).
- **`pipeline/quant_dataset.py`** — `QuantDatasetBuilder`: one row per
  (ticker, decision_date) carrying all six label variants (`label_direction`/
  `return`, `label_peer_relative`/`peer_relative_return`, `overnight_return`/
  `intraday_return`), self-inclusive pool mean for peer-relative, decision
  time fixed at T for the overnight/intraday split. No persistence (~5
  minutes to build the full pooled dataset, acceptable as a one-time
  per-run cost).
- **`pipeline/quant_model_search.py`** — `QuantModelSearch`: expanding-window
  walk-forward folds, horizon-driven embargo (guardrail 1), operates on
  pre-built rows rather than dynamic per-date fetching, row-based baselines
  (`RandomRowBaseline`/`AlwaysUpRowBaseline`/`MomentumRowBaseline`).
- **`scripts/train_quant_model.py`** — CLI entrypoint: L1 logistic
  regression / Lasso (each wrapped in a `StandardScaler` pipeline, refit
  per fold — the 16 features span wildly different natural scales, e.g.
  RSI 0-100 vs. momentum ~±0.1, which would otherwise bias L1's feature
  selection by scale rather than signal) and XGBoost, at
  `train_classifiers.py`'s existing conservative settings, unchanged.
- **Tests** — grew from 98 to 133, all passing.

**Two real bugs, found only by end-to-end runs against real data, not by
mocked unit tests** (both now covered by tests using the actual failing
input, not a simplified stand-in):
1. `statistics.correlation` returns `nan` instead of raising
   `StatisticsError` for a constant `numpy.float64` sequence — an
   uncaught `nan` would have silently poisoned the averaged information
   coefficient with no error at all.
2. `XGBRegressor.predict()` returns `numpy.float32`, not `float64` —
   `float64` happens to subclass Python's own `float` and serializes to
   JSON fine; `float32` doesn't, and crashed the results write at the very
   end of a real ~5-minute, 12-trial run.

**Results — 12 trials (6 targets x 2 model families), pooled across all
seven tickers, 22,176 rows:**

| trial | target | model | metric |
|---|---|---|---|
| 1 | label_direction | logistic | mean Δ -0.04%, min Δ -0.62% |
| 2 | label_direction | xgboost | mean Δ -0.62%, min Δ -1.89% |
| 3 | return | lasso | degenerate (regularized to near-constant) |
| 4 | return | xgboost | mean IC +0.021, min -0.023 |
| 5 | label_peer_relative | logistic | mean Δ +1.97%, **min Δ -0.61%** |
| 6 | label_peer_relative | xgboost | mean Δ +2.16%, **min Δ -0.73%** |
| 7 | peer_relative_return | lasso | degenerate |
| 8 | peer_relative_return | xgboost | mean IC -0.003, min -0.073 |
| 9 | overnight_return | lasso | ~0.000 (no signal) |
| **10** | **overnight_return** | **xgboost** | **mean IC +0.060, min IC +0.022 — positive in every fold** |
| 11 | intraday_return | lasso | ~0.000 |
| 12 | intraday_return | xgboost | mean IC +0.034, min -0.059 |

**Honest interpretation:** 11 of 12 trials land exactly where every prior
test in this project has — trials 5-6 show the same "positive on average,
negative in the worst fold" pattern already flagged repeatedly as
spectacular-but-fragile, not a real edge by the locked standard.

**Trial 10 is the one exception — the first result across phase 1, the
preliminary signal check, and this main model to show a positive metric in
every single walk-forward fold.** Checked its fold-level detail before
treating it as anything (per guardrail 9): ICs of +0.025, +0.022, +0.086,
+0.096, +0.070 across the 5 folds (~1,050+ samples each) — every fold
positive, so it isn't resting on one lucky fold, but three honest caveats
keep it short of a clean win:
- **Trial #10 of 12** (guardrail 3) — a modest but real multiple-comparisons
  burden.
- **Mean IC (0.060) sits just above the stated realistic ceiling (0.02-0.05)**
  from Section 5, though well below the 0.10 leakage-flag line — an
  ambiguous zone, not squarely "typical."
- **The IC trends upward across folds, and the strongest folds are 2023-2024**
  — exactly the mega-cap-rally period guardrail 9 flags as a possible
  confound. Every fold is positive, so the effect isn't confined to that
  regime, but it is stronger there, not uniform across the validation span.

Also notable: only XGBoost sees this — Lasso found nothing on the same
target (`overnight_return`), so it's a nonlinear relationship, not a simple
linear story. This directly validates the overnight/intraday decomposition
hypothesis from Section 1's refinement note: decomposing next-day return
into components found something the combined return — tested three
separate times across this project (sentiment, quant rules, quant+sentiment
combo) — never showed.

**Not acted on, deliberately:** the sealed test block remains untouched
(step 8). Trial 10 is worth a closer look — e.g., inspecting XGBoost's
feature importances to see what it's actually using — before any decision
about whether it's real enough to eventually check against that block.

**Not yet implemented:**
- Step 3b — swing/long-horizon tracks' own walk-forward validation passes
  for their remaining candidate signals.
- Feature-importance investigation of trial 10.
- The long-horizon and swing tracks themselves, and 2b/2c.

---

## 8. Immediate next steps, in order

The main quant-model deliverable — approved, and **steps 1-7 are now done**
(step 3b and step 8 deliberately remain open; see below). Every decision
was locked in advance, before results came in.

1. ~~Add a `volume` column to `price_bars`~~ **Done.**
2. ~~Warm the price cache for all seven Big-Seven tickers~~ **Done.**
3. ~~Build `pipeline/quant_features.py`'s `QuantFeatureBuilder`~~ **Done,**
   as specified below —
   scoped specifically to the **next-day track** (lookback windows below
   are only valid because they were walk-forward tested against the 1-day
   horizon in Section 7 — not a generic builder to be reused as-is for the
   swing/long-horizon tracks, which each need their own windows re-derived
   against their own horizon; see the new step 3b below and each track's
   section). A 16-feature library:
   - Momentum at the **full tested grid** {1, 3, 5, 10, 20} trading days
     (previously trimmed to 1/5/10/20 with no stated reason — corrected to
     use every value Section 7 actually validated, not an arbitrary subset).
   - SMA-ratio at the **full tested grid** {5, 10, 20, 50} trading days
     (previously trimmed to 10/20/50 — same correction).
   - RSI at the **full tested grid** {7, 14, 21} trading days (previously
     only 14d, inconsistent with momentum/SMA-ratio getting multiple
     windows for no stated reason — corrected to match).
   - Realized volatility (10d/20d) and volume-ratio (20d) — **explicitly
     exploratory/unvalidated**: neither was ever walk-forward tested in
     this project; their windows are round-number conventions, not
     evidence. Flagged as such in the code's docstring, not presented as
     if they were as well-grounded as the three above.
   - A cross-sectional `relative_momentum_10d`, reusing momentum's own
     10-day computation, in a second pooling pass across all seven tickers
     on the same date. Per-date pooling, never global (guardrail 14).
   - Kept separate from Section 7's `TechnicalFeatureBuilder` rather than
     mutating it.
   Per guardrail 4 (Section 9), this full candidate bank is fed to
   regularized models (L1 logistic regression / XGBoost) for selection —
   not manually tested feature-by-feature against baseline.
3b. **Still open, not done.** Before the swing and long-horizon tracks get
   their own feature builders, each needs its own Section-7-equivalent
   walk-forward validation pass — running `SignalSearch` (or its
   purge/embargo-capable successor, guardrail 1) against that track's own
   horizon, for whichever of that track's candidate signals don't already
   have a validated window. The long-horizon track's momentum/mean-reversion
   hypothesis already has this; nothing else in either track does — 52-week
   high/low, the 200-day trend filter, low-vol, and long-horizon rotation,
   and all eight of the swing track's candidates, are still proposed
   windows, not validated ones.
4. ~~Build `pipeline/quant_dataset.py`~~ **Done** — produces all six
   labeled target variants (raw direction/return, peer-relative
   direction/return, overnight/intraday return) per (ticker, date), pooled
   across all seven tickers, tagged by `PHASE2_DATE_BLOCKS`.
5. ~~Build `pipeline/quant_model_search.py`'s `QuantModelSearch`~~ **Done** —
   expanding-window walk-forward folds, horizon-driven embargo (guardrail 1),
   classification and regression metrics, baselines read directly from the
   same rows as the model (not re-fetched). **Two real bugs found and fixed
   by end-to-end runs against real data, neither caught by mocked unit
   tests**: (1) `statistics.correlation` returns `nan` instead of raising
   for a constant `numpy.float64` sequence, silently poisoning the averaged
   information coefficient; (2) `XGBRegressor.predict()` returns
   `numpy.float32`, which isn't JSON-serializable and crashed the results
   write at the very end of a 12-trial run, after ~5 minutes of real
   computation. Both are now covered by tests using the actual numpy types
   that triggered them, not the plain-Python-type versions that never
   exercised the bug.
6. ~~Build `scripts/train_quant_model.py`~~ **Done** — CLI entrypoint:
   warms cache, builds the pooled dataset (22,176 rows, 7 tickers x 3,175
   trading days), runs all 6 targets x 2 model families (12 trials), writes
   `data/results/quant_model_search_results.json`.
7. ~~Report results honestly~~ **Done — see the new subsection in Section 7
   below.**
8. **Sealed test block (2025-01-01 onward) stays untouched**, correctly
   still not done — no candidate has been locked in as final, so there is
   nothing yet that should be checked against it.

Out of scope for these steps: 2b's combination-model internals, rebuilding
sentiment for all 7 tickers, and any 2c/Alpaca work. Noted only for forward
compatibility: 2b should eventually consume a signal + confidence score
that a separate trading rule acts on, which is why step 4's targets
include continuous-return variants, not just direction.

### Refinement to the next-day track: overnight/intraday return decomposition

"Day-to-day" trading in the strict sense (intraday, multiple trades within
a session) isn't executable with this pipeline's data at all — only daily
Open/Close/Volume bars are cached, no intraday/tick data. What *is*
executable at this granularity, and hasn't been tried in three rounds of
next-day testing (sentiment, quant rules, quant+sentiment combo), is
splitting the next-day return into its two components using the `Open`
column already in `price_bars`:

- **Overnight return** (prior session's close → today's open).
- **Intraday return** (today's open → today's close).

Motivated by market-microstructure literature documenting that overnight
and intraday returns have different statistical properties, and by a
specific, testable hypothesis: retail/news-driven sentiment is thought to
concentrate in the overnight reaction (investors reading news and placing
orders before the open) rather than during the session, when institutional/
informed trading dominates. That makes the overnight component — not the
combined close-to-close return already tested — the better-targeted label
for re-testing sentiment against, if phase 1's sentiment work is ever
revisited (same "if revisited" caveat as the long-horizon and swing
tracks' sentiment notes).

No new data needed; both components are already computable from cached
`Open`/`Close`. One caveat carried over from the other tracks: overnight
and intraday returns likely each need their own "always predict up"
baseline, since overnight returns are documented to account for a
disproportionate share of long-run market gains — the overnight baseline
could be a different (possibly stronger) bar than the combined next-day
one, not assumed to match it.

**Decision-time must stay fixed at T (prior session's close) for *both*
sub-labels — this needs to be explicit, not assumed.** Both the overnight
and intraday components are predicted from the same information available
at T; neither uses anything from the target day itself. In particular,
the intraday-return target must never use that day's own realized open as
an input feature — doing so would silently shift decision time forward to
that day's open, which is a different (not wrong, but not what's
described here) prediction task with a different execution point, easy to
blur into by accident if this isn't stated up front.

### New, parallel track: long-horizon signal hypotheses

Steps 1-8 above test whether these signals predict *next-day* direction.
But momentum's actual documented effect (Jegadeesh & Titman) plays out over
3-12 months, and mean-reversion has its own, separate longer-horizon
literature (e.g., De Bondt & Thaler's multi-year reversal) — testing both
only at next-day risks testing the wrong timescale for the mechanism, not
testing whether the mechanism is real. This track re-tests signals at a
horizon matched to each one's own documented mechanism, decided from the
literature before running anything, not fit to this data. It proceeds
independently of, not instead of, steps 1-8.

**Before any signal below except momentum/mean-reversion gets a feature
builder, it needs its own Section-7-equivalent walk-forward validation
pass against this track's own horizon** (Section 8, step 3b) — none of
the windows below except momentum/mean-reversion's are validated yet, only
proposed.

**Candidate signals for this track**, grounded in data already on hand
unless noted:

*Buildable now, no new data needed:*
- **Momentum, long-horizon**: lookback and forward-return horizon both set
  to a small, literature-grounded grid (e.g., 63/126/252 trading days ≈
  3/6/12 months), replacing the 1-20-day-lookback/1-day-horizon framing
  already tested (Section 7) for this specific hypothesis.
- **Mean-reversion, long-horizon**: a stock/pool that has significantly
  under- or out-performed over a long lookback is hypothesized to partially
  reverse over a similarly long subsequent horizon — a distinct mechanism
  from RSI's already-tested short-horizon contrarian reading, not a
  re-statement of it.
- **52-week high/low proximity** — a distinct, well-documented anomaly
  (George & Hwang, 2004): stocks trading near their 52-week high tend to
  keep outperforming, driven by anchoring bias rather than the
  slow-diffusion mechanism behind classic momentum. Buildable from a
  trailing 252-day max/min on existing closes.
- **200-day moving-average trend filter** — a well-known long-term
  systematic rule (hold above the 200-day average, step aside below); a
  long-horizon extension of the already-built `SmaRatioBaseline` at a
  window that actually matches "long-term."
- **Low-volatility anomaly** — lower-realized-volatility stocks have
  historically shown better risk-adjusted (sometimes raw) returns (Ang et
  al. 2006; Frazzini & Pedersen). Uses the already-planned volatility
  features, applied as a long-window cross-sectional filter/rank rather
  than a short-term regime signal.
- **Long-horizon relative-strength rotation** — ranks the Big Seven by
  6-12 month momentum, rotating into the top-ranked name(s); the same
  cross-sectional idea as the swing track's rotation signal, at this
  track's horizon instead. Per-date pooling, never global (guardrail 14).
- **Risk-parity / periodic rebalancing** — not predictive; rebalancing
  toward equal risk contribution (rather than equal dollar), typically
  monthly/quarterly. Worth keeping as a complementary layer regardless of
  whether any directional signal above shows an edge.

*Needs a new data source:*
- **Value/quality/fundamental investing** (P/E, P/B, ROE, dividend yield)
  — the classic long-term-investor style strategies; needs fundamental
  data not in this pipeline at all (yfinance exposes some of this cheaply,
  but it's a separate data source from anything used so far).
- **Dividend-based strategies** — this pipeline's `auto_adjust=True`
  already folds dividends into adjusted close, but doesn't track raw
  dividend amounts separately, which dividend-capture-style strategies
  would need.

**Signals to watch first**: long-horizon momentum, 52-week high/low
proximity, and the 200-day moving-average trend filter — prioritized as
well-documented, fully buildable now, and (for the latter two) not
dependent on the small-universe cross-sectional weakness that affects the
low-volatility and relative-strength rotation candidates (only 7,
correlated, mega-cap tickers — those two really want a broad universe of
hundreds of names for statistical power, per the original strategy survey's
same caveat on factor investing).

**Buy-and-hold, as an explicit return-based baseline.** Distinct from the
hit-rate baselines above (random/always-up/momentum) in kind, not just
value: buy-and-hold makes no prediction at all, so it needs no
walk-forward validation or parameters — it's the passive benchmark every
signal above has to justify beating. Worth measuring separately by **total/
compounded return over the period**, not classification accuracy, since the
two can diverge at long horizons: a strategy can have a higher directional
hit-rate than "always predict up" yet still underperform buy-and-hold's
actual return once trading costs and the risk of being out of the market
on a handful of the period's largest up-days are accounted for. This is
also a more honest bridge to eventual paper trading (2c), where P&L, not
directional accuracy, is what actually matters.

Methodological differences from steps 1-8, per Sections 4 and 5: folds need
non-overlapping/spaced sampling rather than one row per trading day, and
each horizon needs its own baseline and deadband, not the next-day ones
reused.

**News sentiment does not apply to this track.** Two independent reasons,
not just one: (1) Polygon's tier used in phase 1 only reaches ~5 years of
history, which is both too short to cover this track's full price range and
too short to produce a meaningful number of independent non-overlapping
3-12-month samples even on its own. (2) More fundamentally, news-driven
sentiment is a short-lived signal by mechanism — its information content
decays within days to a few weeks at most, well inside even the swing
track's horizon, let alone this one. Pairing it with a 3-12 month horizon
isn't just data-constrained, it's a mechanism mismatch in the same sense
Section 1 already flags for testing momentum at next-day — the opposite
direction of mismatch. If phase 1's sentiment work is ever revisited, this
track is not where it belongs.

### New, parallel track: swing-horizon signals

A third, distinct track — lookback and forward horizon both ∈ {5, 10, 20}
trading days, decided in advance, not fit to results. Different rationale
from the long-horizon track above: this isn't testing a specific
documented long-horizon mechanism, it's testing whether next-day framing
was simply too noisy to extract a real signal from — a handful of articles
on a single day, or one idiosyncratic single-day price move, may swamp
whatever real signal exists, in a way that washes out at a several-day
window.

Partial motivation: an early, informal 7-day-lookback/7-day-horizon result
from this project's *original ad hoc, non-walk-forward* sweep
(`phase_1_summary.md` Section 3's lookback note) looked best at the time.
That result is **not** being treated as evidence here — it came from
exactly the kind of ungoverned, multiple-comparisons-prone search this
project moved away from (Section 7 there replaced it with a walk-forward,
delta-ranked grid, though that re-run only tested horizon up to 3 days,
never properly re-validating 7). It's a reasonable prompt to test the
noise-reduction hypothesis properly, not a result to lean on.

Applies to the quant signals in this document, and — if phase 1's
sentiment work is ever revisited — potentially to news-sentiment
aggregation too, since the noise argument applies there at least as much
as to price. Same methodological wrinkle as the long-horizon track
(Sections 4-5), just milder: spaced/non-overlapping fold sampling and a
horizon-matched baseline/deadband.

**None of this track's candidate signals have a validated window yet** —
every one below needs its own Section-7-equivalent walk-forward pass
against the swing horizon before it gets a feature builder (Section 8,
step 3b). Unlike the long-horizon track, nothing here has this done
already.

**Candidate signals for this track**, grounded in data already on hand
unless noted:

*Buildable now, no new data needed:*
- **Swing momentum** — same mechanism as the next-day track, re-parameterized
  at 5-20 day lookback/horizon; direct reuse of `MomentumBaseline`/
  `get_price_momentum_signal`.
- **Short-term reversal** — a distinct, separately-documented academic
  anomaly (Jegadeesh 1990, Lehmann 1990) from both RSI's day-scale
  contrarian reading and the long-horizon track's multi-year reversal;
  bets against a stock's own recent swing-window return rather than with it.
- **Moving-average crossover** (e.g. 10d vs. 20d, or 20d vs. 50d) — the
  classic swing-trading system; a two-line extension of the already-built
  `SmaRatioBaseline`.
- **MACD** — standard 12/26/9-day EMA parameterization is inherently
  swing-scale, not next-day or long-horizon.
- **Volatility squeeze/breakout** — a contraction in realized volatility or
  Bollinger-band width often precedes an expansion move over the following
  days-to-weeks.
- **Volume-confirmed breakout** — price clearing a recent N-day high/low,
  confirmed by above-average volume (now buildable since `volume` was
  added to `price_bars`).
- **Cross-sectional relative-strength rotation** — ranks the Big Seven by
  trailing swing-window momentum, rotating into the top-ranked name(s);
  turns the already-planned `relative_momentum_10d` feature into an actual
  tradeable rule. Per-date pooling, never global (guardrail 14).
- **Swing-window sentiment** — re-aggregates FinBERT sentiment over 5-20
  days instead of phase 1's locked 2-day window, predicting the matching
  swing-horizon return; a direct re-parameterization of phase 1's
  `SentimentAggregator`/`FinBertScorer`, and the most direct test of this
  track's own noise-reduction hypothesis. **Requires one code change before
  it can produce a meaningful result**: `SentimentAggregator`'s
  `recency_weighted_sentiment` uses a fixed `RECENCY_HALF_LIFE_HOURS = 24.0`
  constant, calibrated for phase 1's 2-day window. At a 20-day window that
  half-life crushes anything older than a day or two to near-zero weight,
  so the feature would functionally collapse to "just today's articles"
  regardless of window length, silently defeating the point of aggregating
  a longer window. `aggregate()` needs to accept a half-life parameter
  (scaled to the lookback, e.g. half-life ≈ lookback/2) instead of reading
  the fixed constant. Not a leakage bug — the feature would just be
  quietly uninformative — but it would invalidate this signal's results if
  built without the fix.

**Rejected: post-earnings-announcement drift (PEAD).** Considered and
deliberately dropped, not silently omitted. Its documented weeks-long
drift would have been a good horizon match for this track, but two
problems together weren't worth it: (1) earnings estimates/surprises are
a classic point-in-time data trap — providers frequently revise or
backfill consensus estimates after the fact, and confirming yfinance's
earnings data is genuinely as-reported (not restated) would need real
due-diligence work before it could be trusted, analogous to phase 1's
Step 0 timestamp-immutability check for Polygon; (2) even setting that
aside, PEAD's expected edge on large, heavily-covered mega-cap names
(the same market-efficiency argument raised earlier for why pairs trading
was dropped) is modest. The leakage-risk cost and the expected-return
benefit didn't clear together — revisit only if a verified point-in-time
earnings data source becomes available for another reason.

**Signals to watch first**: swing momentum, short-term reversal,
moving-average crossover, and swing-window sentiment — prioritized because
three are direct re-parameterizations of infrastructure already built and
tested, and swing-window sentiment most directly answers the question this
track exists to answer.

---

## 9. Non-negotiable guardrails (apply at every step above)

**Carried over from phase 1's Section 9, unchanged:**
- **No look-ahead leakage**, ever: a signal must only use sessions settled
  as of T; a price label must come from strictly after T.
- **Never tune anything using the sealed test block.** It gets touched
  exactly once, at the end.
- **Don't grid-search windows/features/targets/hyperparameters jointly
  against a single backtest number** — that's overfitting to noise. Use
  walk-forward within the validation block, and prefer stable-but-mediocre
  over spectacular-but-fragile.
- **An unexpectedly great result is a signal to hunt for a bug (usually
  leakage), not a discovery to report.**
- **This project produces research findings, not investment advice or a
  trading signal**, regardless of what any evaluation number shows.

**Additional guardrails for the multi-track expansion (2a's three tracks).**
Three timeframe tracks × roughly eight signal families each × multiple
targets × pooled/per-ticker evaluation is a far larger search space than
anything tested so far — these are binding on every track's implementation
from here forward, not optional per-track judgment calls:

1. **Embargoed folds, sized by horizon — not by lookback — a confirmed
   gap, not yet built.** Corrected reasoning, worth recording precisely
   since an earlier pass at this got the mechanism wrong: because folds
   here are strictly sequential/expanding (train on everything strictly
   before the fold, never after), a training sample's *feature* lookback
   can never reach into the test fold — it only reaches further into the
   past, however long the lookback is. No purging is needed on the feature
   side, at any lookback. What actually leaks is a training sample's
   *label*: the last training sample before a boundary has a label looking
   `horizon_days` forward, and if that spills past the boundary, that
   sample's outcome is entangled with the test period. This means embargo
   size is driven by `horizon_days`, not `lookback_days`:
   - **Next-day (horizon=1)**: embargo of 1 day — genuinely negligible, no
     fold redesign needed. (This means the 16-feature set's corrected,
     longer lookback grids — up to 50 days for SMA-ratio — do **not** by
     themselves create a leakage risk for the next-day track; lookback
     length was never the operative variable.)
   - **Swing (horizon 5-20 days)**: a real but modest embargo, manageable
     within existing fold sizes.
   - **Long-horizon (horizon 63-252 days)**: embargo can exceed an entire
     fold's own size (folds are ~80-90 days; embargo up to 252 days) — not
     a bolt-on parameter. This track needs fewer, larger folds designed
     around its embargo requirement, not the same fold scheme as the other
     two tracks with an embargo parameter added.
   `SignalSearch._make_folds` currently does plain contiguous chunking with
   no embargo logic at all — needs to be built (as a horizon-aware embargo,
   not a lookback-aware purge) before swing/long-horizon results are
   trusted. Distinct from, and in addition to, the within-fold
   "spaced/non-overlapping sampling" already noted in Sections 4/7/8, which
   addresses a different problem (overlapping *labels* inflating a single
   fold's apparent sample count, not cross-fold entanglement).
2. **Each track gets its own sealed test block**, touched exactly once, at
   the end, independently of the other tracks'. Once a decision is locked
   from validation, it is never revisited using test performance — not even
   "just a quick check."
3. **Count the trials, across all tracks combined.** With this many
   signal/target/scope combinations, track how many independent evaluations
   have been run and weigh any "win" accordingly (the same logic behind the
   Deflated Sharpe Ratio / Probability of Backtest Overfitting) — a result
   from trial #40 needs a higher bar than one from trial #2.
4. **Regularization, not manual per-signal backtesting**, for every ML
   combination step in every track — the discipline already planned for the
   next-day pooled model applies identically to the swing and long-horizon
   tracks' combination steps.
5. **No target-shopping**: testing a signal against raw direction, then
   peer-relative, then whatever else, and reporting whichever looked best,
   is itself an uncounted trial (see guardrail 3).
6. **Each track needs its own numeric, pre-registered success bar**, written
   down before that track is run — not "same standard as before" by
   reference. Swing and long-horizon don't have this made explicit yet.
7. **Realistic-expectation calibration extends to return-based metrics,
   not just hit-rate.** ~52-56% directional accuracy remains the ceiling for
   classification targets; for long-horizon's buy-and-hold comparison, a
   Sharpe/CAGR dramatically above realistic long-run equity returns is
   equally a leakage flag, not a win.
8. **Minimum sample-size floors for non-overlapping windows.** A 252-day
   horizon over ~13.5 years yields few truly independent samples per
   ticker — a fold below some minimum independent-sample count should not
   be reported as a result at all, regardless of what the number shows.
9. **Check that a "win" isn't regime-concentrated.** Phase 1 already found
   the always-up baseline swinging 33%-47% across folds within one span.
   Worst-case-fold ranking partially guards against this, but any eventual
   win should still be eyeballed for whether it holds up across genuinely
   different market regimes, not just one dominant period (e.g. the
   2023-2024 mega-cap rally).
10. **Hypothesis-first, enforced retroactively.** A rationale written down
    *before* running a signal and later confirmed is evidence. A plausible
    mechanism invented only after seeing a positive result is p-hacking with
    extra steps, and must be flagged as such, not written up as a finding.
11. **Transaction costs eventually matter.** Any return-based comparison
    (buy-and-hold vs. an active strategy) needs to account for realistic
    trading costs/slippage before being trusted — raw hit-rate or gross
    Sharpe can look fine and evaporate once costs are applied, especially
    for the higher-turnover next-day/swing tracks vs. buy-and-hold's
    near-zero turnover.
12. **Record every trial, win or lose**, across all three tracks — the
    discipline both summary documents have followed so far, now more
    important, not less, given how much larger the search space is.
13. **Live/paper trading (2c) remains the final, strongest check.** Nothing
    above replaces it — everything above is what makes reaching it mean
    something.
14. **Cross-sectional features must recompute their pool average per date,
    never globally.** `relative_momentum_10d` (Section 8, step 3) and the
    swing/long-horizon rotation signals all mix multiple tickers' data for
    the same date — not temporal leakage on its own (no ticker's data
    reaches into the future), but a new-to-this-project risk distinct from
    every single-ticker signal so far: if the pool average is computed once
    over the whole dataset instead of freshly per date using only that
    date's already-computed per-ticker values, an early date would be
    scored using pool information from dates that hadn't happened yet —
    genuine look-ahead leakage, introduced by the pooling step itself, not
    by any individual ticker's signal.
