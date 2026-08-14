# Project: Phase 2a — Quant-Only (Price-Based) Model

**Phase 2a is closed.** See Section 10 for the final verdict across all
three tracks (93 trials, no quant-only edge found) before reading the
session-by-session detail below.

**Project status update (written after phase 2b closed).** Phase 2b
(`phase_2b_summary.md`) ran and closed: 26 combined quant+sentiment trials,
none cleared. A follow-up event study there (its Section 7b) found the result
that explains all three phases at once — **news sentiment is real but fully
priced by the opening bell**: it correlates with the overnight move
*containing* an article (+0.0385 clustered, p=0.016; 24.5 bp between positive
and negative sentiment) and not at all with the move after the first tradeable
moment (+0.006 event-level, quintile spread +0.00000). **Phase 2c (paper
trading via Alpaca) is cancelled** — no candidate was ever locked from
validation in any phase, and the one measurable signal is spent before a daily
strategy could act on it. See `phase_2b_summary.md` Section 11.

**Guardrail 13 below (live/paper trading as the final check) will not be
exercised.** The principle stands; there is simply nothing to put through it.
It is annotated, not removed.

---

### AUDIT (run after phase 2b): most of this phase's model-search trials produced no measurement

Phase 2b found its own Lasso arms degenerate and flagged that this phase used
the same settings. The audit was run against the recorded results in
`data/results/`, and it confirmed that — and found something larger.

**Of the 60 model-search trials recorded across the three tracks, 20 (33%)
produced a usable number.** The other 40 failed in two distinct ways:

| Track | Trials | Informative | Degenerate (constant prediction) | Zero folds evaluated |
|---|---|---|---|---|
| Next-day | 12 | 8 | 4 | 0 |
| Swing | 24 | 12 | 4 | 8 |
| Long-horizon | 24 | **0** | 0 | **24** |

**Failure 1 — Lasso degeneracy (8 trials), mechanism confirmed directly.**
Refitting `Pipeline([StandardScaler, Lasso()])` on this phase's own cached
rows (22,176 of them): **0 of 16 coefficients non-zero**, prediction variance
1.9e-37, every prediction exactly equal to the training mean. At `alpha=1.0`
against a target whose mean |return| is 0.0147, the L1 penalty dominates
completely. The recorded ICs of `None` and ~1e-18 were floating-point noise
around a constant, not weak signal. Scale-appropriate alphas confirm the
diagnosis: `alpha=0.001` recovers 1 of 16 coefficients, `alpha=0.0001`
recovers 8.

**Failure 2 — no folds evaluated (32 trials), and this is the bigger one.**
Every fold fell below the 20-distinct-date sample floor and was excluded, so
the trial evaluated nothing at all. **All 24 long-horizon model-search trials
failed this way** — that track's model search contributed literally zero
measurements. The 8 swing cases are its h=20 horizon, where a 3-year
validation block yields ~37 non-overlapping decision dates, ~12 per fold.

**What this does and does not change.** It does *not* reverse the conclusion:
no quant-only edge was found, and nothing here hides a positive result — an
excluded fold and a constant prediction are both non-measurements, not
suppressed wins. The harness behaved correctly throughout, excluding and
recording rather than silently averaging. What it changes is the **strength of
the evidence**: "93 trials, no edge" reads as 93 tests that came back
negative, when a large share of the model-search half never produced a test.
The honest statement is that the quant-only conclusion rests on the rule-based
signal searches plus roughly 20 informative model-search trials — still a
negative result, but a materially weaker one than the headline count implies.

This is the same correction phase 2b applied to its own "0/26" (really 0/13),
found by the same question: *how many of these trials could have produced a
signal at all?* Worth asking of any trial count in this project.

**Follow-on work, not done:** re-running the 8 degenerate Lasso arms with a
scale-appropriate alpha would be 8 NEW trials under guardrail 3 and needs its
own pre-registration. The 32 zero-fold trials cannot be rescued by tuning —
they need more independent observations than the data affords, which is the
same wall phase 2b hit (its Section 7a).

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

**Phase naming.** The project's overall phase 2 was planned in three parts:
**2a** — build and validate a quant-only (price-based) model (this document);
**2b** — integrate that quant model with phase 1's news/sentiment model
(closed, no edge); **2c** — paper trading via Alpaca (**cancelled**, see the
status update above). 2b and 2c were separate, later phases, out of scope for
this document as written.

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
| Horizon (long-horizon track) | **Momentum** and **mean-reversion** (sign-flipped): lookback and forward horizon both ∈ {63, 126, 252} trading days (≈3/6/12 months, per Jegadeesh & Titman). Mean-reversion's classic De Bondt & Thaler 3-5yr/3-5yr window isn't supportable by this ~13.5-year dataset (would leave ~1-2 independent samples per ticker total) — resolved to reuse momentum's own grid instead (Section 7, step 3b). Both validated: all trials underperformed always-up. | New, parallel track (Section 8) — decided from the literature before running anything, not fit to this data; not a replacement for the next-day horizon above. |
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

**Each track's own numeric bar, closing guardrail 6's gap** — decided now,
before either track's feature builder or regularized model gets built,
same discipline as the next-day bar above (decided before Section 8's main
quant model, not after). Both tracks' baselines are already matched per
horizon: their own `SpacedSignalSearch` runs compute a fold-specific
always-up rate directly (long-horizon's swung 39-71%; swing's ~38-46%
across the 33 rule-based trials already run), so "beat always-up" already
means "beat *that fold's own* rate," not a fixed number.

**Long-horizon track:**
1. **Classification targets**: positive min-delta-over-always-up across
   *every* fold that clears the 20-sample floor (guardrail 8) — the same
   primary criterion already used to grade all 12 rule-based trials. No
   fixed realistic-accuracy ceiling is pre-registered here (unlike
   next-day's 52-56%): always-up's own rate swings too widely by regime at
   this horizon (39-71% observed) for a fixed accuracy number to mean the
   same thing across folds, and there isn't a clean literature-sourced
   hit-rate magnitude to translate the way Grinold & Kahn's IC framework
   provides below — deliberately left qualitative rather than inventing a
   number that would look precise without being grounded. Guardrail 10's
   general rule ("an unexpectedly great result is a signal to hunt for a
   bug") is the operative check instead.
2. **Regression targets**: identical numeric bar to next-day's — minimum
   fold IC positive in every viable fold, realistic range **IC ≈
   0.02-0.05**, **IC > 0.10** is a leakage red flag. Reused as-is, not
   rescaled: IC is a dimensionless correlation between forecast and
   realized return, so unlike a hit-rate or return magnitude it doesn't
   need horizon-specific recalibration — the same Grinold & Kahn framework
   applies at a 252-day horizon exactly as it does at 1-day.
3. **Return-based (buy-and-hold comparison — done, see Section 7's newest
   subsection)**: per guardrail 7, a strategy's CAGR or Sharpe ratio
   *dramatically* above realistic long-run U.S. equity figures (commonly
   cited: ~7-10% nominal long-run CAGR, ~0.4-0.5 long-run Sharpe) is a
   leakage flag, not a discovery — same "spectacular is suspicious" logic
   as the hit-rate/IC bars above, just in return-space. (This bar is about
   a *strategy's* return, not buy-and-hold's own — buy-and-hold makes no
   prediction, so a high number there just describes how strong the
   passive alternative was, not a result to flag.)
4. All three folded into guardrail 9's regime-concentration check (already
   applied when interpreting the rule-based results above) and guardrail
   3's trial count (to be fixed when the feature builder/model search
   itself is scoped — a separate decision from this bar).

**Swing track:**
1. **Classification targets**: same primary criterion as long-horizon —
   positive min-delta-over-always-up across every fold clearing the
   20-sample floor. Swing's always-up rate is somewhat less regime-swingy
   than long-horizon's in what's been observed so far (~38-46% vs.
   39-71%), but still not close enough to next-day's near-50% baseline to
   justify reusing a fixed 52-56%-style accuracy ceiling — same
   qualitative "hunt for a bug if spectacular" fallback as long-horizon,
   for the same reason.
2. **Regression targets**: identical bar to next-day and long-horizon —
   positive min-fold IC, realistic **0.02-0.05**, **>0.10** flagged. Same
   reasoning: IC doesn't need horizon rescaling.
3. No return-based/buy-and-hold bar drafted yet for swing — that
   comparison was never proposed for this track the way it was for
   long-horizon (Section 8's swing section doesn't include a buy-and-hold
   candidate), so there's nothing to pre-register here; if a return-based
   swing comparison is ever added, guardrail 7's general principle
   (unrealistic returns/Sharpe = leakage flag, not a win) still applies by
   default.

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

**Feature-importance investigation of trial 10 (done):** re-fit XGBRegressor
fold-by-fold with the exact trial-10 settings
(`scripts/inspect_trial10_feature_importance.py`, one-off diagnostic, not a
new locked artifact) and pulled gain-based `feature_importances_` per fold.
Two real bugs surfaced and were fixed before trusting the result — worth
recording since they're the same class of mistake this project has caught
before:
- The first version of the script omitted the walk-forward harness's
  roll-forward step (`cumulative_pool += ...`), silently freezing every
  fold's training set at the original 2012-2021 train split instead of
  expanding it with prior validation folds. Caught by comparing fold sample
  counts against a direct debug run of `QuantModelSearch`'s own
  bookkeeping — the buggy script showed folds 2-5 stuck at an identical
  16,905 training rows and *bit-identical* feature importances despite
  different test folds (a dead giveaway: same training data in, same
  deterministic XGBoost model out, only the test-fold predictions differed).
  Confirmed this was a bug in the diagnostic script itself, not in
  `pipeline/quant_model_search.py` — the production harness already has
  the roll-forward line and was not affected, so trial 10's originally
  reported numbers above stand as-is.
- Rebuilding the pooled 22,176-row dataset takes ~45 minutes (no
  in-process caching across per-row feature/peer-relative SQL lookups) —
  not a bug, but slow enough that it's now cached to a local pickle
  (`data/results/_quant_rows_cache.pkl`, gitignored) purely for this
  diagnostic script's iteration speed.

With the fix in place, the fold sample counts (16,898 / 17,955 / 19,012 /
20,062 / 21,119) and fold ICs (+0.024 / +0.022 / +0.086 / +0.095 / +0.070)
closely reproduce the original trial-10 run, confirming this reproduction
is faithful. The gain-based importances, averaged across the 5 folds:

| feature | avg. importance |
|---|---|
| `rsi_7d` | 0.113 |
| `relative_momentum_10d` | 0.082 |
| `momentum_3d` | 0.073 |
| `sma_ratio_5d` | 0.069 |
| `momentum_1d` | 0.069 |
| `sma_ratio_10d` | 0.063 |
| (remaining 10 features) | 0.047-0.059 each |

No single feature dominates — the top feature (`rsi_7d`) accounts for ~11%
of total gain, against a uniform baseline of 6.25% across 16 features, and
the rest tails off gradually rather than dropping off a cliff. That's a
mild point in trial 10's favor: a leaked feature typically shows up as one
feature overwhelming the rest (well above 50%), which isn't what happened
here. `rsi_7d`, `momentum_3d`, and `sma_ratio_5d` are the only three
features that land in the top 6 in **every** one of the 5 folds —
`relative_momentum_10d` in 4 of 5. That consistency is more evidence for
"real, if modest, signal spread across correlated short-horizon features"
than for a single fragile artifact, but it does not clear the mean-IC or
regime-concentration caveats already listed above — this investigation
narrows down *what* the model leans on, it doesn't resolve *whether* trial
10 is a real edge.

**Not acted on, deliberately:** the sealed test block remains untouched
(step 8) — this investigation is still descriptive, not a decision to treat
trial 10 as real.

**Not yet implemented:**
- Step 3b — swing/long-horizon tracks' own walk-forward validation passes
  for their remaining candidate signals.
- The long-horizon and swing tracks themselves, and 2b/2c.

### Implemented in the long-horizon validation session (step 3b, partial)

The long-horizon track's three "watch first" candidates — long-horizon
momentum, the 200-day trend filter, and 52-week high/low proximity — plus
mean-reversion, added in a second batch after seeing the first three's
results (see below) — now have their own Section-7-equivalent walk-forward
validation pass, per step 3b. Low-vol and rotation (small-universe caveat)
and all eight swing-track candidates remain unvalidated — **step 3b is
done for these four signals only, not the whole step.**

**Mean-reversion's grid, resolved:** the summary had left this "not yet
finalized" — De Bondt & Thaler's classic reversal effect uses 3-5yr
formation *and* 3-5yr test periods, which this ~13.5-year dataset cannot
support (that pairing would yield only ~1-2 independent samples per ticker
in the *entire* dataset, nowhere near a usable fold). Decided instead:
reuse momentum's exact {63,126,252}-day grid, sign-flipped — still squarely
in "intermediate-to-long-horizon reversal" literature territory, clearly
distinct from RSI's already-tested short-horizon contrarian read, and
immediately data-feasible since the sample adequacy was already established
by momentum's own run at the same grid.

**Architecture:**
- `prices/labels.py`'s `get_price_52wk_extremes_signal` (new) — trailing
  252-session high/low proximity, bounded [0, 1] by construction, window
  includes the reference session itself (matches George & Hwang's own
  measure). `pipeline/baselines.py`'s `Week52ProximityBaseline` (new) —
  ternary rule reading that score directly (top third → up, bottom third →
  down, middle → no call), the fixed [0,1] range used as the tercile split
  rather than an empirically-fit cutoff. The 200-day trend filter reuses
  the already-built `SmaRatioBaseline(window_days=200)` as-is — no new
  signal code needed.
- `MomentumBaseline` extended with a `deadband` override (previously
  hardcoded to `config.DEADBAND` internally via
  `get_price_momentum_signal`'s default) — a next-day-scaled 0.5% flat-zone
  threshold would never fire at a 252-day lookback, silently always
  resolving to a direction. `BaselineEvaluator.evaluate` similarly extended
  with a `deadband` override for the label side.
- `config.LONG_HORIZON_DEADBAND` (new) — one percentile-matched threshold
  per horizon (63/126/252 trading days: 6.78% / 10.89% / 21.11%), via
  `scripts/calibrate_long_horizon_deadband.py`, same methodology as
  `RELATIVE_RETURN_DEADBAND`/`PEER_RELATIVE_DEADBAND`: the threshold on
  pooled |return| (22,225 (ticker, date) rows per horizon, train+validation
  only) that reproduces `DEADBAND`'s ~31.24% flat fraction at that horizon's
  own return scale.
- `pipeline/spaced_signal_search.py`'s `SpacedSignalSearch` (new; later
  renamed from `pipeline/long_horizon_search.py`'s `LongHorizonSignalSearch`
  once the swing track's session reused the identical mechanism at a
  different horizon scale — pure rename, no behavior change) —
  distinct from `SignalSearch`/`QuantModelSearch` in three ways, all driven
  by this track's 63-252-day horizon (guardrail 1): pools across the Big
  Seven for sample size (a 252-day non-overlapping window over ~13.5 years
  gives only ~12 independent samples per ticker); uses non-overlapping,
  horizon-spaced decision dates, not one row per trading day (Sections
  4/7/8's methodological note); and uses **no embargo between folds** —
  these are parameter-free rule baselines with no fitting step, identical
  in kind to Section 7's original `SignalSearch` (which also had none), so
  there is no training pool for a fold's label to spill into. Embargo will
  matter once/if this track gets a fitted combination model later, not for
  this rule-testing pass. Uses 3 folds (not 5, guardrail 1) and an explicit
  20-sample-per-fold floor (guardrail 8) — a fold below it is excluded and
  flagged, not silently averaged in; none were excluded in the actual run.
- `pipeline/baselines.py`'s `MeanReversionBaseline` (new, second batch) —
  reuses `get_momentum_signal` (same underlying trailing return as
  `MomentumBaseline`) and flips the resulting up/down call ("flat" stays
  "flat"); same `deadband` override, same `LONG_HORIZON_DEADBAND` values,
  no new calibration needed.
- `scripts/validate_long_horizon_signals.py` — CLI entrypoint: first batch
  3 signals x {63,126,252} = **9 trials, locked in advance** (guardrail 3);
  second batch (mean-reversion) x {63,126,252} = **3 more trials, decided
  after seeing the first 9's results** — disclosed as a separate,
  later-decided batch rather than silently folded into "trials locked in
  advance," per guardrail 3's point that a trial decided after seeing prior
  results carries a higher multiple-comparisons burden. 12 trials total,
  scored against raw-direction always-up (the return-based buy-and-hold
  comparison is deliberately deferred to a second pass, a separate
  evaluation type).

**Results** (mean / min delta over always-up, across 3 folds each):

| Trial | Signal | Horizon | mean Δ | min Δ |
|---|---|---|---|---|
| 1 | long-horizon momentum | 63d | -11.68% | -22.45% |
| 2 | long-horizon momentum | 126d | -10.63% | -15.87% |
| 3 | long-horizon momentum | 252d | -17.68% | -24.45% |
| 4 | 200d trend filter | 63d | -5.44% | -12.13% |
| 5 | 200d trend filter | 126d | -10.46% | -15.87% |
| 6 | 200d trend filter | 252d | -17.68% | -24.45% |
| 7 | 52wk high/low proximity | 63d | -6.42% | -11.97% |
| 8 | 52wk high/low proximity | 126d | -10.06% | -11.11% |
| 9 | 52wk high/low proximity | 252d | -15.60% | -22.74% |
| 10 | mean-reversion (2nd batch) | 63d | -25.68% | -41.18% |
| 11 | mean-reversion (2nd batch) | 126d | -33.48% | -52.38% |
| 12 | mean-reversion (2nd batch) | 252d | -39.80% | -57.14% |

**Honest interpretation:** all 12 trials underperform always-up, in every
fold, at every horizon — not just "no edge," but consistently worse than
the naive baseline, and severely so for mean-reversion (worst fold:
-57.14%). Per guardrail 10, an unexpectedly *bad* result gets the same
bug-hunting scrutiny as an unexpectedly great one, not a pass because it's
a "loss." Checked before trusting it:
- **Fold 1 of trials 3 and 6 (momentum@252d, trend-filter@252d) reported
  bit-identical numbers** (34 samples, same success/always-up rates) — the
  first flag worth chasing, since an earlier session's identical-output
  pattern turned out to be a real bug. Here it resolved differently: both
  signals reduce to "is this stock in a sustained uptrend," which are
  highly correlated by construction, and with only 34 pooled samples in
  that fold, 100% agreement between them is plausible on its own. Trial 9
  (52-week proximity — a genuinely different rule) gives different numbers
  in that same fold, which is what a real coincidence between two similar
  signals should look like, not a duplication bug affecting all three.
- No fold fell below the 20-sample floor; none were excluded, across all 12
  trials.
- `always_up_rate` swings from ~39% to ~71% across folds (guardrail 9's
  regime-concentration check) — expected variability given the sample
  spans both the 2022 drawdown and the 2023-2024 rally, not a new anomaly.
- **Mean-reversion's result is exactly what momentum's own trials 1-3
  predict, not an independent surprise**: reversal directly inverts
  momentum's up/down calls on the same underlying signal, so if momentum
  underperformed by betting *with* the dominant trend (trials 1-3), betting
  *against* it via reversal should underperform even more — which is
  precisely what trials 10-12 show (consistently worse than trials 1-3 at
  every matching horizon). A result mechanically implied by an already-
  checked prior result is a weaker red flag than an unrelated coincidence
  would be.

Best-supported reading: this is a real, if unflattering, empirical result
for this specific sample. The Big Seven's 2012-2024 span is an unusually
strong secular bull run for mega-cap tech; in that regime, "always predict
up" is an exceptionally hard baseline precisely *because* any rule that
ever calls "down" (on a real pullback, of which trend-following,
52-week-proximity, and especially reversal rules will correctly flag some)
gets punished when the trend reasserts itself afterward. That is a
mechanism, not just a null result, and one consistent with this project's
repeated finding (phases 1 and 2a alike) that beating always-up on the Big
Seven is a high bar.

**Not acted on, deliberately:** the sealed test block remains untouched;
no candidate here cleared the bar, so there's nothing to check against it.

**Not yet implemented:** low-vol, long-horizon
rotation, all eight swing-track candidates, and the swing track's own feature
builder (blocked on its own signals validating first, per step 3b — done,
see the swing validation session below). The long-horizon feature builder
was attempted next (see below) and closed as not viable with this data,
not left blocked.

### Attempted: the long-horizon feature builder + regularized model

Following the next-day track's own precedent (`QuantFeatureBuilder` was
built and fed to a regularized model despite zero individual rule beating
always-up standalone), a long-horizon feature builder and model-search
pass was attempted next — using the four validated signals as an 8-feature
vector (momentum x3, the 200d trend filter, 52-week proximity,
+3 exploratory volatility features), 4 target variants (raw/peer-relative
direction and return) x 2 models x 3 horizons = 24 trials. **Conclusion:
not viable with this data — every one of the 24 trials was excluded by
the sample floor, at every horizon.** Reported honestly as a real finding
about this approach's limits, not a failure to find something.

**Architecture:**
- `pipeline/long_horizon_features.py`'s `LongHorizonFeatureBuilder` (new)
  — the 8-feature vector described above, fixed across all three target
  horizons (lets a regularized model test cross-horizon hypotheses the
  rule-based pass never tried, e.g. does `momentum_63d` predict the
  252-day return — matching guardrail 4). No cross-sectional/rotation
  feature (still unvalidated, deferred).
- `pipeline/long_horizon_dataset.py`'s `LongHorizonDatasetBuilder` (new)
  — pairs features with raw/peer-relative direction and return labels per
  horizon. Needed its own recalibrated peer-relative deadband
  (`config.LONG_HORIZON_PEER_RELATIVE_DEADBAND`, via
  `scripts/calibrate_long_horizon_peer_relative_deadband.py`) — reusing
  either `PEER_RELATIVE_DEADBAND` (next-day-scaled) or
  `LONG_HORIZON_DEADBAND` (calibrated on raw return, not peer-relative)
  would have repeated the exact scale mismatch `LONG_HORIZON_DEADBAND`
  itself was built to fix.
- `pipeline/quant_model_search.py`'s `QuantModelSearch` reused as-is for
  the walk-forward/embargo mechanics (already horizon-agnostic by design),
  extended with a `min_samples_per_fold` floor it didn't have before
  (guardrail 8) — see the two real bugs below, both found on real
  end-to-end runs, not in advance.
- `scripts/train_long_horizon_model.py` — CLI entrypoint, 2 folds (not the
  rule-based pass's 3 or next-day's 5, since embargo=252 over a ~750-day
  validation span needs bigger folds than 3 would give).

**Two real bugs found and fixed, in sequence, each via an end-to-end run
— not caught in advance, and each essential to trust the next:**
1. **Non-overlapping spacing, missing on the first run.**
   `LongHorizonDatasetBuilder` originally built one row per (ticker,
   trading day). At a 252-day horizon, adjacent daily rows for the same
   ticker have labels overlapping ~98% (251 of 252 days shared) — not
   leakage in the temporal sense, but adjacent rows are near-duplicates,
   not independent observations, which massively inflates an ML model's
   apparent skill. Caught via an implausibly strong, horizon-scaling first
   result (classification delta climbing from +10-14% at 63d to **+38-46%**
   at 252d; IC climbing from ~0.15 to **~0.4-0.5** — both far past the
   >0.10 IC / qualitative "hunt for a bug" flags in Section 5's own bar).
   Fixed by giving `LongHorizonDatasetBuilder.build_many` the same non-
   overlapping, horizon-spaced dates `SpacedSignalSearch`'s rule-based pass
   already used (Sections 4/7/8's methodological note) — this dataset
   builder just hadn't carried that fix over the first time. Also required
   correcting `embargo_days` from `horizon_days` to `1`, since embargo now
   counts *spaced windows*, not trading days.
2. **The sample floor counted rows, not independent dates.** After fixing
   (1), most trials' numbers dropped to a more plausible range (e.g. 63d
   IC ~0.09), but three multi-fold combinations still cleared the 20-*row*
   floor while covering as few as 1-3 *distinct dates* per fold (a fold
   with 21 rows can be just 3 dates x 7 tickers — and same-date rows
   aren't independent: they share market-wide movement, and peer-relative
   deviations across the pool are constrained to sum to zero each date).
   Fixed by changing `QuantModelSearch`'s floor to check
   `decision_date_count` (added to every fold's metrics) instead of
   `sample_count` — a fix that also protects the swing track's own future
   model-search step from the same mistake, not just long-horizon's.

**Final result, after both fixes:** at horizon 63/126/252, the two folds
cover only 6/6, 3/3, and 2/1 distinct dates respectively — all excluded by
the 20-distinct-date floor. Every one of the 24 trials reports "no usable
folds." This is not a tooling failure; it is what guardrail 8 already
anticipated ("a 252-day horizon over ~13.5 years yields few truly
independent samples per ticker") turning out to bind at *every* horizon in
this grid, not just the longest — pooling across 7 correlated tickers
doesn't rescue an ML-fitting step the way it did for the rule-based pass,
because the pooled units themselves aren't independent of each other on a
shared date.

**Not acted on, deliberately:** the sealed test block remains untouched —
there is no candidate here to check against it.

**Not yet implemented / left open:** a broader ticker universe would very
likely resolve this (hundreds of names, not 7, is what cross-sectional
long-horizon research typically requires — the same small-universe caveat
already flagged for low-vol and rotation), but sourcing and validating one
is out of scope for this session. The long-horizon feature-builder
approach, as scoped here, is considered closed, not paused.

*Note, added in the swing feature-builder session below: the "broader
universe would resolve this" framing above is imprecise — the sample floor
counts distinct dates per fold, not rows, so more tickers alone wouldn't
have increased the date count that actually binds here. What would
resolve it is either more calendar time or a genuinely different,
cross-sectional (ranking/rotation) evaluation design, not a bigger version
of this same per-ticker design. Left as-is for now per direction — worth
fixing whenever the universe-expansion question is revisited, not before.*

### Implemented: the swing feature builder + regularized model

Applying both of the long-horizon session's fixes from the start this
time, not retrofitted: non-overlapping horizon-spaced dates built into
`SwingDatasetBuilder.build_many` from its first version, and reusing
`QuantModelSearch`'s already-corrected distinct-date sample floor. Same
structure as the long-horizon attempt — 4 target variants x 2 models x 3
horizons = 24 trials — using the swing track's six validated signals as a
15-feature vector.

**Architecture:**
- `pipeline/swing_features.py`'s `SwingFeatureBuilder` (new) — 15
  continuous features: `momentum_{5,10,20}d`; `ma_ratio_10_20`/
  `ma_ratio_20_50` (fixed pairs, matching how the crossover rule was
  actually validated); `macd_histogram_ratio` (fixed 12/26/9); the volume-
  confirmed-breakout signal split into its two continuous ingredients,
  `extremes_proximity_{5,10,20}d` and `volume_ratio_{5,10,20}d`, rather
  than the rule's hard gate — a regularized model can learn its own
  threshold/interaction; `volatility_{5,10,20}d`, exploratory (the
  validated squeeze signal only tested volatility as a *gate*, not as a
  standalone directional feature, same status as long-horizon's own
  volatility features). No separate reversal or cross-sectional feature,
  same reasoning as the long-horizon builder.
- `pipeline/swing_dataset.py`'s `SwingDatasetBuilder` (new) — needed its
  own recalibrated peer-relative deadband, `config.SWING_PEER_RELATIVE_DEADBAND`
  (via `scripts/calibrate_swing_peer_relative_deadband.py`) — the third
  time this exact recalibration has been necessary (next-day, long-
  horizon, now swing), each at its own scale.
- `scripts/train_swing_model.py` — 3 folds (between long-horizon's 2 and
  next-day's 5, decided before running since swing's date counts are
  healthier than long-horizon's but not as healthy as next-day's daily-row
  design) — 24 trials, locked in advance.

**Result — no bugs found this time, and no edge either:**

| Horizon | Validation dates/fold | Status |
|---|---|---|
| 5d | 50 | All 8 trials ran |
| 10d | 25 | All 8 trials ran |
| 20d | 12-13 | **All 8 trials excluded** (below the 20-date floor, anticipated in advance) |

Of the 16 trials that ran (5d, 10d), **not one clears the success bar** —
every single trial's worst-case fold is negative (min delta from -2.3% to
-6.1%; min IC from -0.04 to essentially 0.0). Mean-case numbers are mostly
modest and unremarkable (IC 0.01-0.09), with ordinary fold-to-fold noise
(e.g. one trial's three folds: +0.08, +0.19, -0.01) rather than the
long-horizon session's suspicious monotonic climb — checked specifically
for that shape, since it's what caught the previous bug, and it isn't
present here. This is a clean, legitimate null result, not a tooling
failure to chase further.

**Not acted on, deliberately:** the sealed test block remains untouched —
no candidate here cleared the bar.

**Not yet implemented / left open:** cross-sectional rotation (deferred,
both tracks), swing-window sentiment (needs the `SentimentAggregator`
half-life fix), and whether a broader ticker universe or finer horizon
grid would change 20d's outcome — not pursued here, consistent with this
session's own scope.

### Implemented: the long-horizon buy-and-hold benchmark

The long-horizon track's deferred return-based baseline (Section 8's
"Buy-and-hold, as an explicit return-based baseline") is now computed.
Distinct in kind from every other result in this project so far: it makes
no prediction and needs no walk-forward folds — it's the passive
benchmark every signal in this track has to justify beating in actual
compounded return, not classification accuracy (Section 8's own
motivation: a strategy can have a higher hit-rate than always-up yet still
underperform buy-and-hold's real return).

**Architecture:** `scripts/compute_long_horizon_buy_and_hold.py` — pure,
independently-tested `compute_cagr`/`compute_sharpe`/`compute_daily_returns`
functions (hand-checkable cases: exact doubling → 100% CAGR, flat price →
0%, zero-variance returns → `None` for Sharpe, not a divide-by-zero crash),
computed per ticker and pooled (equal-weight, daily-rebalanced average of
the seven tickers' own daily returns — the simplest standard convention).
Scope is `PHASE2_DATE_BLOCKS`' validation span only (2022-01-01 to
2024-12-31) — the same out-of-sample window every walk-forward result in
this track was actually graded against, not the full train+validation
history buy-and-hold could technically span. Risk-free rate simplified to
0% (flagged explicitly: 2022-2024's actual risk-free rate was meaningfully
positive, so this somewhat overstates the Sharpe numbers below — a
fairness-of-comparison caveat, not a leakage concern).

**Results** (2022-01-01 to 2024-12-31):

| Ticker | CAGR | Sharpe |
|---|---|---|
| AAPL | +11.89% | 0.550 |
| MSFT | +8.96% | 0.449 |
| NVDA | +65.11% | 1.181 |
| GOOGL | +9.48% | 0.441 |
| AMZN | +8.84% | 0.413 |
| META | +20.31% | 0.628 |
| TSLA | +0.33% | 0.310 |
| **Pooled (equal-weight)** | **+21.49%** | **0.768** |

**Honest interpretation:** both the pooled CAGR and Sharpe sit well above
the "realistic long-run U.S. equity" reference figures (~7-10% CAGR,
~0.4-0.5 Sharpe) that guardrail 7's bar flags as suspicious — but
correctly so, and not a red flag here: buy-and-hold makes no prediction,
so there's no model or signal to distrust, just a literal description of
how strong the passive alternative actually was. This is the same
mega-cap-rally explanation already used to interpret every other
long-horizon result in this session, now made concrete: NVDA's AI-driven
run (+65% CAGR, Sharpe 1.18) anchors the pooled number, while TSLA's near-
zero net CAGR (+0.33%, reflecting its 2022 crash and 2023-2024 round trip)
shows the dispersion wasn't uniform across the pool. Combined with every
prior result in this track, the fuller picture is: not only did no tested
signal beat "always predict up," the passive alternative anyone could have
taken instead (simply holding the pool) comfortably outperformed all of
them too — the honest bottom line for this track's edge-finding work,
now backed by an actual return figure, not just a hit-rate comparison.

**Not acted on, deliberately:** the sealed test block remains untouched —
this is a benchmark computation, not a signal evaluation with anything to
check against it.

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
3b. **Partially done.** Before the swing and long-horizon tracks get
   their own feature builders, each needs its own Section-7-equivalent
   walk-forward validation pass — running `SignalSearch` (or its
   purge/embargo-capable successor, guardrail 1) against that track's own
   horizon, for whichever of that track's candidate signals don't already
   have a validated window. **Done for four long-horizon candidates** —
   momentum, 52-week high/low, the 200-day trend filter, and mean-reversion
   (whose grid, previously unfinalized, was resolved to reuse momentum's
   own {63,126,252} grid sign-flipped — De Bondt & Thaler's classic 3-5yr
   window isn't supportable by this ~13.5-year dataset) — via
   `SpacedSignalSearch` (see Section 7's new subsection); all 12 trials
   underperformed always-up, consistently, at every horizon tested. **Done
   for six swing candidates** — swing momentum, short-term reversal,
   moving-average crossover (both 10d/20d and 20d/50d pairs), MACD,
   volume-confirmed breakout, and volatility squeeze (the last two needed
   new code; volatility squeeze also needed a direction rule invented,
   since the pure literature claim doesn't specify one) — same
   `SpacedSignalSearch`, 5 folds instead of 3; all 21 trials also
   underperformed always-up. **Still open**: the long-horizon track's
   low-vol candidate; cross-sectional rotation in *both* tracks (needs a
   genuinely different rank/select/portfolio-return evaluation, deferred
   to its own session rather than forced into the per-ticker harness); and
   swing-window sentiment (needs a code fix first) — still proposed
   windows, not validated ones.

   The long-horizon feature builder + regularized model (the next step
   after this one, mirroring next-day's own progression) was **attempted
   and closed as not viable**: after fixing two real bugs (missing non-
   overlapping spacing, then a sample floor that counted rows instead of
   independent dates), every one of 24 trials at every horizon covers only
   1-6 distinct validation dates per fold — nowhere near enough to trust,
   even pooled across all seven tickers (see Section 7's new subsection).
   The swing track's own feature builder **is now also done** — applying
   both fixes from the start rather than retrofitting them, 24 more
   trials, 20d excluded by the sample floor as anticipated, and none of
   the remaining 16 (5d/10d) trials clear the success bar (see Section 7's
   newest subsection). No bugs found this time; a clean null result.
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

**Before any signal below except momentum/mean-reversion/52-week high-low/
the 200-day trend filter gets a feature builder, it needs its own
Section-7-equivalent walk-forward validation pass against this track's own
horizon** (Section 8, step 3b) — those four now have this (Section 7's new
subsection; all underperformed always-up); low-vol and rotation below are
still proposed, not validated.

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
  re-statement of it. **Grid resolved and validated** (Section 7's new
  subsection): reuses momentum's own {63,126,252}-day grid, sign-flipped —
  the classic De Bondt & Thaler 3-5yr/3-5yr window isn't supportable by
  this ~13.5-year dataset (would leave ~1-2 independent samples per ticker
  in the entire dataset). Underperformed always-up more severely than
  momentum itself, consistent with directly inverting momentum's calls
  against an already-established dominant uptrend.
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

**Validated so far**: swing momentum, short-term reversal,
moving-average crossover, MACD, volume-confirmed breakout, and volatility
squeeze (Section 7's new subsection; all 21 trials underperformed
always-up). **Still proposed, not validated**: cross-sectional rotation
(needs its own portfolio-evaluation session, not a fit into this per-
ticker harness) and swing-window sentiment (needs a code fix first, see
below) — each still needs its own Section-7-equivalent walk-forward pass,
or in rotation's case a different evaluation entirely, before it gets a
feature builder (Section 8, step 3b).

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
  swing-scale, not next-day or long-horizon. **Validated** (Section 7's
  new subsection): needed genuinely new EMA-computation code
  (`get_price_macd_signal`/`_ema_series`, no EMA existed anywhere in this
  project before), the only signal in this track that did.
  Underperformed always-up, same as everything else tested.
- **Volatility squeeze/breakout** — a contraction in realized volatility or
  Bollinger-band width often precedes an expansion move over the following
  days-to-weeks. **Validated** (Section 7's new subsection): the pure
  literature claim doesn't specify a direction on its own — resolved by
  gating on volatility contraction (current window below its own 3x-longer
  trailing baseline) and reading direction from the same window's
  momentum, an explicit design decision, not an assumption. Underperformed
  always-up.
- **Volume-confirmed breakout** — price clearing a recent N-day high/low,
  confirmed by above-average volume (now buildable since `volume` was
  added to `price_bars`). **Validated** (Section 7's new subsection):
  reuses `get_52wk_extremes_signal` (generalized to any window) for a
  literal new-extreme reading plus `get_volume_ratio_signal` for
  confirmation — no new `prices/labels.py` code needed. Underperformed
  always-up, thinnest samples of the six signals tested (still cleared the
  floor).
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

### Implemented in the swing validation session (step 3b, partial)

All six price-based swing candidates now have their own walk-forward
validation pass, across two batches: the three "watch first" candidates —
swing momentum, short-term reversal, and moving-average crossover (both
classic pairs, 10d/20d and 20d/50d) — plus MACD, volume-confirmed
breakout, and volatility squeeze, added in a second batch after seeing the
first batch's results. **Cross-sectional rotation and swing-window
sentiment are deliberately excluded from both batches**: rotation ranks
all seven tickers and picks the top performer(s), a portfolio-selection
task that needs a genuinely different evaluation type (rank + select +
measure portfolio return vs. pool average), not a baseline that fits the
existing per-ticker up/down harness — deferred to its own session, same
reasoning as the long-horizon track's rotation candidate (both also carry
the same small-universe caveat). Sentiment needs `SentimentAggregator`'s
recency half-life fixed first (hardcoded for phase 1's 2-day window) —
**correction to an earlier note in this document**: phase 1 already
fetched, scored, and aggregated sentiment for all seven Big-Seven tickers,
not just AAPL (`phase_1_summary.md`'s multi-stock-expansion session), so
the swing-window gap is purely the aggregation window itself (needs
re-aggregating at 5-20 days, not a re-fetch for 6 more tickers) — a
different kind of change from this pass's pure price-rule sweep, left for
its own session regardless.

**Two candidates needed a design decision the summary hadn't resolved**:
- **Volatility squeeze/breakout**: the literature's claim (a volatility
  contraction precedes an expansion move) doesn't specify a *direction* on
  its own — squeezes resolve either way. Resolved: the squeeze condition
  (current short-window realized volatility below its own longer trailing
  baseline) gates *whether* to call at all; direction comes from the same
  window's own momentum sign — mirrors how real systems like the TTM
  Squeeze pair a volatility gate with a momentum oscillator for direction,
  made explicit in `VolatilitySqueezeBaseline`'s docstring rather than
  silently assumed.
- **Cross-sectional rotation**: resolved by deferral, not implementation
  (see above) — the right call given it's also a small-universe-caveated
  candidate, not worth building a new evaluation harness for in this pass.

**Architecture:**
- `pipeline/baselines.py`'s `MovingAverageCrossoverBaseline` (new) — the
  only genuinely new signal this pass needed: fast-SMA-vs-slow-SMA
  crossover, distinct from `SmaRatioBaseline`'s single-line price-vs-SMA
  reading. Reads both SMAs via the already-built `get_sma_ratio_signal`
  (deadband=0.0, only its `sma` value is used) rather than new
  `prices/labels.py` code. Its own internal flat-call deadband is left at
  `config.DEADBAND`'s default, unrecalibrated — same reasoning as the
  long-horizon track's 200-day trend filter: the up/down crossover call is
  the actual hypothesis, "flat" is a rare secondary edge case.
- Swing momentum and short-term reversal reuse `MomentumBaseline`/
  `MeanReversionBaseline` as-is, just at this track's grid — short-term
  reversal is mechanically the *same* signal as the long-horizon track's
  mean-reversion, only the horizon differs, so no new baseline code was
  needed for it either.
- `config.SWING_DEADBAND` (new) — one percentile-matched threshold per
  horizon (5/10/20 trading days: 1.52% / 2.22% / 3.34%), via
  `scripts/calibrate_swing_deadband.py`, same methodology as
  `LONG_HORIZON_DEADBAND`.
- `pipeline/spaced_signal_search.py`'s `SpacedSignalSearch` (renamed from
  `LongHorizonSignalSearch`, pure rename, no behavior change) reused
  directly for this track — pooled across the Big Seven, non-overlapping
  horizon-spaced dates, no embargo (same reasoning as the long-horizon
  track: no fitting step, no training pool for a label to spill into).
  Uses **5 folds, not the long-horizon track's 3** — swing's much
  healthier sample counts (~635 pooled windows/ticker at horizon=5) don't
  need the same reduction guardrail 1 required for long-horizon's ~12.
- `prices/labels.py`'s `get_price_macd_signal` + `_ema_series` (new) — the
  only genuinely new *price-history* code either batch needed: standard
  12/26/9-day EMA parameterization, with a much longer lookback buffer
  than every other signal in this module (4x the slow period, plus the
  signal period) since EMAs are seeded by a simple average and converge
  recursively, so a short buffer leaves real burn-in error. Returns a
  scale-free `histogram_ratio` (normalized by the slow EMA), not the raw
  price-unit histogram, for the same reason `MovingAverageCrossoverBaseline`
  normalized its own ratio.
- `pipeline/baselines.py`'s `MacdBaseline`, `VolumeConfirmedBreakoutBaseline`,
  `VolatilitySqueezeBaseline` (new, batch 2). The latter two need no new
  `prices/labels.py` code: `VolumeConfirmedBreakoutBaseline` reuses
  `get_52wk_extremes_signal` (already parameterized by `window_days`
  despite the "52wk" name) for a literal new-high/low reading
  (`proximity == 1.0`/`0.0`, not just "near" the extreme) plus
  `get_volume_ratio_signal` for confirmation (`ratio > 0`, the simplest
  reading of "above average," no arbitrary multiplier); `VolatilitySqueezeBaseline`
  reuses `get_volatility_signal` (current window vs. a baseline window
  3x as long) as a gate and `get_momentum_signal` for direction.
  `MovingAverageCrossoverBaseline` (batch 1) — fast-SMA-vs-slow-SMA
  crossover, distinct from `SmaRatioBaseline`'s single-line price-vs-SMA
  reading, reading both SMAs via the already-built `get_sma_ratio_signal`
  (deadband=0.0, only its `sma` value used).
- Swing momentum and short-term reversal (batch 1) reuse `MomentumBaseline`/
  `MeanReversionBaseline` as-is, just at this track's grid — short-term
  reversal is mechanically the *same* signal as the long-horizon track's
  mean-reversion, only the horizon differs, so no new baseline code was
  needed for it either.
- `config.SWING_DEADBAND` (new) — one percentile-matched threshold per
  horizon (5/10/20 trading days: 1.52% / 2.22% / 3.34%), via
  `scripts/calibrate_swing_deadband.py`, same methodology as
  `LONG_HORIZON_DEADBAND`. Reused as-is for both batches — no new
  calibration needed for MACD/breakout/squeeze.
- `pipeline/spaced_signal_search.py`'s `SpacedSignalSearch` (renamed from
  `LongHorizonSignalSearch`, pure rename, no behavior change) reused
  directly for this track — pooled across the Big Seven, non-overlapping
  horizon-spaced dates, no embargo (same reasoning as the long-horizon
  track: no fitting step, no training pool for a label to spill into).
  Uses **5 folds, not the long-horizon track's 3** — swing's much
  healthier sample counts (~635 pooled windows/ticker at horizon=5) don't
  need the same reduction guardrail 1 required for long-horizon's ~12.
- `scripts/validate_swing_signals.py` — CLI entrypoint: batch 1 (4 signal
  variants x {5,10,20}) = **12 trials, locked in advance** (guardrail 3);
  batch 2 (3 more signals x {5,10,20}) = **9 more trials, decided after
  seeing batch 1's results** — disclosed as a separate, later-decided
  batch, per guardrail 3's point that a trial decided after seeing prior
  results carries a higher multiple-comparisons burden. 21 trials total,
  scored against raw-direction always-up.

**Results** (mean / min delta over always-up, across 5 folds each):

| Trial | Signal | Horizon | mean Δ | min Δ |
|---|---|---|---|---|
| 1 | swing momentum | 5d | -5.91% | -8.66% |
| 2 | swing momentum | 10d | -8.90% | -14.06% |
| 3 | swing momentum | 20d | -11.74% | -19.20% |
| 4 | short-term reversal | 5d | -5.93% | -11.92% |
| 5 | short-term reversal | 10d | -7.54% | -12.02% |
| 6 | short-term reversal | 20d | -13.38% | -17.05% |
| 7 | MA crossover 10d/20d | 5d | -5.39% | -8.66% |
| 8 | MA crossover 10d/20d | 10d | -7.53% | -10.66% |
| 9 | MA crossover 10d/20d | 20d | -11.37% | -17.41% |
| 10 | MA crossover 20d/50d | 5d | -4.67% | -6.52% |
| 11 | MA crossover 20d/50d | 10d | -6.53% | -8.93% |
| 12 | MA crossover 20d/50d | 20d | -7.97% | -12.50% |
| 13 | MACD (2nd batch) | 5d | -6.01% | -10.12% |
| 14 | MACD (2nd batch) | 10d | -8.50% | -14.06% |
| 15 | MACD (2nd batch) | 20d | -12.65% | -22.77% |
| 16 | volume-confirmed breakout (2nd batch) | 5d | -9.65% | -14.75% |
| 17 | volume-confirmed breakout (2nd batch) | 10d | -6.63% | -16.37% |
| 18 | volume-confirmed breakout (2nd batch) | 20d | -10.83% | -28.25% |
| 19 | volatility squeeze (2nd batch) | 5d | -6.51% | -7.72% |
| 20 | volatility squeeze (2nd batch) | 10d | -8.50% | -10.65% |
| 21 | volatility squeeze (2nd batch) | 20d | -8.75% | -15.09% |

**Honest interpretation:** all 21 trials underperform always-up, in every
fold, at every horizon — the same pattern as the long-horizon track's 12
trials and every other trial in this project, just milder in magnitude
than long-horizon (worst fold here: -28.25%, vs. long-horizon's -57.14%).
No fold fell below the 20-sample floor; none were excluded, across all 21
trials (volume-confirmed breakout at horizon=20 got thinnest, 24-44 pooled
samples/fold, due to its two abstain conditions — a literal new extreme
*and* volume confirmation — but still cleared the floor). Values are
smoothly varying across the grid with no suspicious exact-duplicate pairs
in either batch, so there's no specific bug-hunting finding to report
beyond the long-horizon session's — but the *shape* of the result is now
identical across every quant track and every signal family tested in this
project: beating always-up on the Big Seven's 2012-2024 span is a
consistently high bar, holding at the swing horizon for six different
signal mechanisms just as it did at next-day and long-horizon.

**Not acted on, deliberately:** the sealed test block remains untouched;
no candidate here cleared the bar, so there's nothing to check against it.

**Not yet implemented:** cross-sectional rotation (swing and long-horizon
both — needs its own portfolio-evaluation session), long-horizon low-vol,
and swing-window sentiment (needs the half-life fix + scope decision
above).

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
   "just a quick check." **Clarified at the end of this phase**: in
   practice, all three tracks share the same calendar range
   (`PHASE2_DATE_BLOCKS["test"]`, 2025-01-01 onward), not three distinct
   date ranges. That's fine — "independently" means each track's *decision*
   to check its own test-block performance is made on its own terms (its
   own locked, validation-only-selected candidate, its own timing), not
   that the calendar dates themselves must differ. What this guardrail
   actually forbids is using one track's test-block result to inform
   another's still-open decision, or touching any track's test block before
   that track has a real candidate locked from validation alone — neither
   has happened; no track has touched its test block at all. Recorded here
   explicitly rather than left implicit, since it never came up in practice
   (no candidate ever reached this point) but should be settled before one
   does, not decided in the moment.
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
   reference. **Done for both** (Section 5): long-horizon and swing each
   have their own classification/regression bars, decided before either
   track's feature builder or regularized model gets built, not after.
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
    something. *(Annotated after phase 2b: 2c is cancelled, because no phase
    ever produced a candidate to put through this check. The guardrail is not
    retracted — it stays in force for any future phase that does. What
    changed is that this project never reached it, not that reaching it
    stopped mattering.)*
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

---

## 10. Phase 2a conclusion

**93 trials, three tracks, one consistent verdict: no quant-only,
price-based signal found a real edge over "always predict up" on the Big
Seven, at any horizon tested.**

| Track | Rule-based validation | Feature builder + regularized model | Return-based benchmark |
|---|---|---|---|
| Next-day | 4 rule families, preliminary (Section 7) — no edge | 12 trials — 11/12 no edge; 1 (`overnight_return`×XGBoost) cleared the bar in every fold, but never acted on (trial #10/12; mean IC above the realistic range; strongest in 2023-2024) | — |
| Long-horizon | 12 trials (momentum, mean-reversion, 52-week high/low, 200d trend filter) — no edge, any horizon | 24 trials — closed as not viable (2 real bugs found and fixed; every horizon left with 1-6 independent validation dates per fold, too thin to trust regardless) | Done — pooled buy-and-hold: **+21.49% CAGR, 0.768 Sharpe** (2022-2024), beating every signal tested in this track |
| Swing | 21 trials (momentum, reversal, MA crossover ×2, MACD, breakout, squeeze) — no edge, any horizon | 24 trials — 20d excluded by the sample floor as anticipated; none of the remaining 16 (5d/10d) clear the bar | — |

**What this means, plainly:** the Big Seven's 2012-2024 span — and
especially the 2022-2024 validation window — was an unusually strong,
persistent bull run for exactly the most heavily-traded, most-analyzed
mega-cap names in the market. That combination (a strong dominant trend +
a small, correlated, efficiently-priced universe) is the leading,
best-evidenced explanation for why every rule-based signal, every
regularized model, and even the deferred candidates' own reasoning (small-
universe caveat on low-vol/rotation) point the same direction — not a
failure of the testing discipline. The long-horizon buy-and-hold figure
makes this concrete: the passive alternative beat every active signal
tested against it.

**The one exception is explicitly not a finding.** Trial #10 of the
next-day track's 12 cleared the pre-registered bar in every walk-forward
fold — the only result across 93 trials to do so — but three caveats
(multiple-comparisons burden at trial #10/12; mean IC (0.060) above the
stated realistic ceiling (0.02-0.05); an upward trend concentrated in the
2023-2024 regime) keep it short of a locked candidate. It was investigated
(feature importances: no single dominant feature, consistent top features
across folds) but never acted on. No sealed test block, in any track, has
been touched.

**Deliberately deferred, not abandoned:** cross-sectional rotation (both
tracks) and long-horizon low-vol both hinge on the same small-universe
caveat (7 correlated mega-caps vs. the hundreds of names this style of
research typically needs) — revisiting the ticker universe would need to
happen before either is worth another pass. Swing-window sentiment is out
of scope for this phase entirely (needs a code fix in
`SentimentAggregator` and belongs to a quant+sentiment discussion, not a
quant-only one).

**Where phase 2b starts from:** exploratory across the board, not scoped
to trial 10 specifically — neither phase 1's sentiment-alone work nor
2a's quant-alone work found an edge, so 2b's own hypothesis needs to be
built from that position, not from treating trial 10 as a settled
foundation to layer sentiment onto. Documented separately in
`phase_2b_summary.md`, following this document's own relationship to
`phase_1_summary.md` — a companion, not a merge, with guardrails carried
over unchanged and conclusions referenced rather than re-derived.
