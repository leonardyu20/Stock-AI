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
against multiple prediction targets — has an approved plan (Section 8) but
is **not yet implemented**. Section 8 also now includes two additional,
parallel tracks: a **long-horizon** track testing signals (momentum,
mean-reversion, others) at horizons matched to their own documented
economic mechanism, and a **swing** track (5-20 trading days) testing
whether a longer window reduces noise in both the price signals and
(if ever revisited) phase 1's news-sentiment aggregation — since the
next-day-only results above may reflect a horizon mismatch or noise floor
rather than an absence of any real effect.

**Phase naming.** The project's overall phase 2 has three parts: **2a** —
build and validate a quant-only (price-based) model (this document); **2b**
— integrate that quant model with phase 1's news/sentiment model; **2c** —
paper trading via Alpaca. 2b and 2c are separate, later phases, out of
scope for this document.

This document is the phase-2a companion to `phase_1_summary.md` — same
project, same non-negotiable guardrails (Section 9 here mirrors phase 1's
Section 9 unchanged). Phase 1's own sealed test block (2024-09-01 –
2024-12-31) was **not** touched by any work described below; 2a defines its
own, separate sealed block sized for its much longer date range (Section 4).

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
| Feature set (planned) | 12 features: multi-window momentum/SMA-ratio, RSI, realized volatility, volume ratio, cross-sectional relative momentum | Section 8, step 3; needs a `volume` column added to `price_bars` (additive migration, not yet done). |
| Prediction targets (planned) | raw direction, raw continuous return, peer-relative direction/return | Section 8, step 4. |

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
than reusing every trading day as its own row.

**Swing track wrinkle**: the same overlap issue applies at a smaller
scale (5-20 trading days instead of 60+) — still worth spacing decision
dates within each fold rather than assuming every trading day is an
independent sample, just a milder version of the long-horizon track's
adjustment.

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

**Regression targets** (new for 2a): a stable positive information
coefficient (correlation between predicted and realized return) across
folds, not just on average.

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

## 7. What's implemented so far (preliminary signal check)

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

---

## 8. Immediate next steps, in order

The main quant-model deliverable — approved, not yet built. None of the
following has been started; every decision below was locked in advance so
results can't be second-guessed once they start coming in.

1. **Add a `volume` column to `price_bars`** (`database.py`) via an
   additive migration (mirrors `_migrate_articles_add_tickers_column`'s
   pattern — plain `ALTER TABLE ... ADD COLUMN`, existing rows `NULL` and
   self-heal). `prices/cache.py`'s `_download_daily_frame`/
   `_store_price_window` need to also pull/persist `Volume`.
2. **Warm the price cache for all seven Big-Seven tickers**, 2012-05-18
   through the most recent session (verified common start date — META's
   IPO is the binding constraint).
3. **Build `pipeline/quant_features.py`'s `QuantFeatureBuilder`** — a
   12-feature library (multi-window momentum: 1d/5d/10d/20d; multi-window
   SMA-ratio: 10d/20d/50d; RSI-14d; realized volatility: 10d/20d;
   volume-ratio-20d; plus a cross-sectional `relative_momentum_10d`,
   computed in a second pooling pass across all seven tickers on the same
   date) — kept separate from Section 7's `TechnicalFeatureBuilder` rather
   than mutating it.
4. **Build `pipeline/quant_dataset.py`** — produces all three prediction
   targets (raw direction, raw continuous return, peer-relative
   direction/return) per (ticker, date), pooled across all seven tickers,
   tagged by the new `PHASE2_DATE_BLOCKS` (Section 4).
5. **Build `pipeline/quant_model_search.py`'s `QuantModelSearch`** —
   expanding-window walk-forward folds within the validation block (train
   on everything up to the fold, evaluate, roll forward — not one fixed
   split), classification metrics via the existing
   `BaselineEvaluator`/`PredictionEvaluator`, plus new regression metrics
   (RMSE, information coefficient) for the continuous targets. Same
   worst-case-fold-first ranking as `GridSearchRunner`/`SignalSearch`.
6. **Build `scripts/train_quant_model.py`** — CLI entrypoint: warms cache,
   builds the pooled dataset, runs the walk-forward harness for all 3
   targets, writes results to `data/results/`.
7. **Report results honestly** (update this document's Section 7) against
   the Section 5 success bar — whichever way they land, following the same
   discipline as every prior phase.
8. **Sealed test block (2025-01-01 onward) stays untouched** until every
   decision above is locked from validation-only results — then run once,
   report as-is.

Out of scope for these steps: 2b's combination-model internals, rebuilding
sentiment for all 7 tickers, and any 2c/Alpaca work. Noted only for forward
compatibility: 2b should eventually consume a signal + confidence score
that a separate trading rule acts on, which is why step 4's targets
include continuous-return variants, not just direction.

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

- **Momentum, long-horizon**: lookback and forward-return horizon both set
  to a small, literature-grounded grid (e.g., 63/126/252 trading days ≈
  3/6/12 months), replacing the 1-20-day-lookback/1-day-horizon framing
  already tested (Section 7) for this specific hypothesis.
- **Mean-reversion, long-horizon**: a stock/pool that has significantly
  under- or out-performed over a long lookback is hypothesized to partially
  reverse over a similarly long subsequent horizon — a distinct mechanism
  from RSI's already-tested short-horizon contrarian reading, not a
  re-statement of it.
- **Other long-horizon signals**: this list isn't closed. Other
  horizon-matched hypotheses (e.g., longer-term relative-strength effects,
  low-volatility anomaly) should be considered as they come up, using the
  same hypothesis-first discipline (Section 1) rather than being
  data-mined in afterward.

Methodological differences from steps 1-8, per Sections 4 and 5: folds need
non-overlapping/spaced sampling rather than one row per trading day, and
each horizon needs its own baseline and deadband, not the next-day ones
reused.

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
  tradeable rule.
- **Swing-window sentiment** — re-aggregates FinBERT sentiment over 5-20
  days instead of phase 1's locked 2-day window, predicting the matching
  swing-horizon return; a direct re-parameterization of phase 1's
  `SentimentAggregator`/`FinBertScorer`, and the most direct test of this
  track's own noise-reduction hypothesis.

*Needs one modest new data source:*
- **Post-earnings-announcement drift (PEAD)** — its documented drift plays
  out over weeks, a better match for this track than for next-day or the
  long-horizon track; needs earnings date/surprise data (yfinance exposes
  this cheaply, not yet wired into this pipeline).

**Signals to watch first**: swing momentum, short-term reversal,
moving-average crossover, and swing-window sentiment — prioritized because
three are direct re-parameterizations of infrastructure already built and
tested, and swing-window sentiment most directly answers the question this
track exists to answer.

---

## 9. Non-negotiable guardrails (apply at every step above)

Same as phase 1's Section 9, unchanged:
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
