# Project: Phase 2 — Quant-Only (Price-Based) Signals

**Status as of this document:** Phase 1 (`project_summary.md`) concluded that
news sentiment alone does not carry a reliable directional edge for AAPL (or
pooled across the Big Seven) at the locked 2-day/1-session window, under
either raw direction or the QQQ-relative label. The README flagged a planned
second phase: combining sentiment with price/quantitative features. Before
attempting that combination, this phase deliberately builds and validates a
**quant-only, no-news, no-sentiment** model first — both to get familiar with
standard technical/quant signals, and to establish an honest price-only
baseline to compare a future sentiment+price model against.

This document is the phase-2 companion to `project_summary.md` — same
project, same locked guardrails (Sections 3-6 there still apply unchanged:
the 2-day lookback / 1-session horizon / 0.5% deadband are conventions
carried over where relevant, the train/validation/test date-block split is
identical, and the sealed test block was **not** touched in any work
described below).

---

## 1. Goal

Test whether simple, standard price-only signals — the kind a newcomer to
quant trading would reach for first — can predict AAPL's next-session
direction, evaluated with the same walk-forward discipline and the same
three-baseline bar (random, always-up, momentum) used throughout phase 1.
Four signal families were tested, first as hand-coded rules (no fitted
model), then combined via ML, then re-tested against a benchmark-relative
label to check whether AAPL's own drift was propping up the results.

## 2. Signals tested, and how each is thought to relate to direction

- **Momentum** (sign of the trailing N-session return): trend continuation —
  prices that have been rising tend to keep rising briefly (information
  diffuses into price gradually rather than instantly).
- **SMA-ratio** (price above/below its own trailing N-session average): a
  smoothed version of momentum — filters out single-day noise, answers "is
  this stock in an uptrend relative to its own recent history."
- **RSI** (Relative Strength Index over a trailing window, literature-
  standard 70/30 overbought/oversold bands): genuinely ambiguous direction —
  the classic reading is *contrarian* (overbought → pullback), but in a
  trending stock extreme RSI could just mean "still trending" (momentum).
  Both interpretations were tested explicitly, as one planned comparison
  decided in advance, rather than picking whichever looked better after the
  fact.
- **Realized volatility** — discussed as a candidate (regime filter, not a
  standalone directional call) but not yet implemented/tested this session.

## 3. Methodology (same discipline as phase 1's `GridSearchRunner`)

- Every rule was evaluated with genuine sequential walk-forward folds (5
  folds across train+validation; sealed test never touched), ranked by
  `(min_delta, mean_delta)` over the always-up baseline — worst-case fold
  first, exactly phase 1's "prefer stable-but-mediocre over
  spectacular-but-fragile" standard.
- Hyperparameter grids (lookback/window values) were small and decided
  before running: momentum lookback ∈ {1,3,5,10,20}, SMA window ∈
  {5,10,20,50}, RSI window ∈ {7,14,21}. RSI's 70/30 bands are literature
  defaults, not fit to this data.
- RSI's contrarian-vs-momentum ambiguity was resolved by testing both
  interpretations as one planned comparison, not by tuning after seeing
  results.

## 4. Results

### 4a. Individual rules, raw direction (train+validation, 418 trading days)

No rule beat always-up in its worst-case fold. Best candidate per family:

| signal | best param | min_delta | mean_delta |
|---|---|---|---|
| momentum | lookback=10 | -6.02% | -1.44% |
| SMA-ratio | window=50 | -5.95% | -2.63% |
| RSI (contrarian) | window=14 | -6.53% | -0.98% |
| RSI (momentum) | window=21 | -11.59% | -0.54% |

RSI fires far less often than the trend rules (101-209 of 418 days, vs.
418/418), since it's an extremes-only signal by design — its fold deltas are
noisier as a result. Momentum and SMA-ratio's best candidates lose to
always-up by almost identical magnitude, and RSI's two directional readings
don't clearly favor one interpretation over the other — both lose.

### 4b. Same rules, QQQ-relative label (`sign(AAPL_return - QQQ_return)`)

Still no candidate has a positive `min_delta`. Several candidates' *mean*
delta flipped positive (momentum lookback=3: +0.94%; SMA-ratio window=20:
+1.44%), but their worst-case folds got worse, not better (e.g. RSI-
contrarian window=14: -23.30% here vs. -6.53% on raw direction) — a
stable-vs-fragile tradeoff, not a real improvement by this project's own
ranking rule. `always_up`'s own rate swings 26.5%-47% across the same folds
here, comparable regime instability to raw direction, just centered lower.

### 4c. Combined via ML (logistic regression + XGBoost)

Three continuous features — `momentum_return` (10-day), `sma_ratio`
(20-day), `rsi` (14-day, raw value, not binned into a direction) — combined
on the standard train/validation split (not walk-forward folds; same
single-split convention `train_classifiers.py` used for sentiment features):

**Raw direction** (164 validation rows):

| model | accuracy |
|---|---|
| logistic_regression | 54.27% (89/164) |
| xgboost | 51.22% (84/164) |
| *always_up* | *54.27% (89/164)* |

Logistic regression **exactly ties** always-up (same 89/164) — the identical
pattern phase 1 found combining sentiment features (Section 7: "XGBoost now
exactly ties the always-up baseline").

**QQQ-relative label** (166 validation rows):

| model | accuracy |
|---|---|
| logistic_regression | 47.59% |
| xgboost | 52.41% (87/166) |
| *always_up* | *49.40% (82/166)* |
| momentum_10d alone | 52.41% (87/166) |
| rsi_momentum_14d alone | 61.54% (32/52) |

XGBoost edges always-up by ~3 points but **exactly ties momentum alone**
(87/166) — the combination isn't adding information momentum wasn't already
giving. `rsi_momentum_14d`'s 61.54% is flagged, not celebrated: a single
train/validation split (no walk-forward folds) on only 52 samples is
precisely the small-sample, single-split result phase 1's own guardrails
warn against trusting without further scrutiny.

## 5. Honest interpretation

Across two label framings, four individual rule families, and a learned
combination of three of them, nothing has cleared "always predict up" by a
result that survives walk-forward, worst-case-fold scrutiny. This mirrors
phase 1's sentiment conclusion closely enough to be a real pattern, not a
one-off: on this AAPL span, upward drift is a genuinely hard baseline to
beat with either news sentiment or these standard quant-101 price signals,
individually or combined.

**Not yet done / open threads:**
- Realized volatility as a regime filter (gate momentum/SMA-ratio's calls by
  volatility regime, rather than treat it as a standalone directional
  signal) — discussed, not implemented.
- The ML combination step used a single train/validation split, not the
  walk-forward folds the individual rule searches used — a real
  methodological gap if these numbers (especially the QQQ-relative XGBoost
  result) are to be trusted further.
- Whether this AAPL-specific finding generalizes to another ticker.
- The sealed test block remains deliberately untouched throughout.

## 6. New code this session

**`prices/labels.py`** — added `get_price_sma_ratio_signal` (price vs.
trailing N-session SMA) and `get_price_rsi_signal` (RSI over a trailing
window; returns a `regime` — "overbought"/"oversold"/"neutral" — rather than
a label, since RSI's direction is ambiguous by design; interpretation is
left to the caller). Both leakage-safe, mirroring `get_price_momentum_signal`
(only settled sessions as of T). Re-exported via `prices/__init__.py`.

**`pipeline/price_service.py`** — added `get_sma_ratio_signal` /
`get_rsi_signal` wrappers.

**`pipeline/baselines.py`** — added `SmaRatioBaseline`, `RsiContrarianBaseline`
(overbought→down, oversold→up), `RsiMomentumBaseline` (the opposite reading).

**`pipeline/signal_search.py`** — generic `SignalSearch`: walk-forward-fold
sweep over one hyperparameter of any price-only rule, ranked by delta over
always-up. Generalized out of a first momentum-specific version
(`pipeline/momentum_search.py`, since deleted) once the SMA-ratio test needed
identical fold/ranking machinery and differed only in which `Baseline` class
was swept.

**`pipeline/technical_features.py`** — `TechnicalFeatureBuilder`: continuous
`momentum_return`/`sma_ratio`/`rsi` features at locked windows (10/20/14),
the ML counterpart to the three hand-coded rules.

**`pipeline/technical_dataset.py`** — `TechnicalDatasetBuilder`: pairs
`TechnicalFeatureBuilder`'s features with the realized price label (raw or
benchmark-relative). Deliberately skips persistence into `training_examples`
— unlike news+FinBERT scoring, these features are cheap to recompute from
already-cached `price_bars`, so there's no caching benefit to justify the
extra schema/`model_id` bookkeeping `DatasetBuilder` needs for sentiment.

**Scripts** (`python -m scripts.NAME`): `test_momentum_signal.py`,
`test_sma_ratio_signal.py`, `test_rsi_signal.py` (runs both RSI
interpretations), `test_signals_vs_benchmark.py` (re-runs all four signal
families against a benchmark-relative label), `train_technical_classifiers.py`
(fits/evaluates logistic regression + XGBoost on the combined features,
reports every individual rule alongside for comparison).

**Tests** — grew from 79 to 98, all passing: new `tests/test_signal_search.py`
and `tests/test_technical_dataset.py`; extended `tests/test_baselines.py`
(SMA-ratio, both RSI baselines) and `tests/test_prices.py` (SMA-ratio and RSI
signal computation, including hand-checked overbought/oversold/neutral/
no-movement cases).

**`data/results/`** — walk-forward search output:
`momentum_search_results.json`, `sma_ratio_search_results.json`,
`rsi_contrarian_search_results.json`, `rsi_momentum_search_results.json`,
and their `*_vs_qqq_search_results.json` counterparts.
