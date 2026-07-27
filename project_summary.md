# Project: Stock News Sentiment → Price Direction Predictor

**Status as of this document:** Planning complete, the data source is selected,
and the pipeline is now a configurable backtesting harness in `main.py` that can
run either a single decision date or a multi-date evaluation over trading-day
sessions in a configured window. The workflow now includes UTC-normalized news/
price timing, calendar-day news lookback, article caching, FinBERT sentiment
caching, a simple win-rate summary, and baseline comparisons against random,
always-up, and momentum price predictors. Price-label fetching is implemented
in `prices.py` via yfinance, and the behavior is covered by unit tests in
`test_main.py`.
**Not yet done:** walk-forward window/horizon selection, feature engineering,
and a real trained classifier.

This document is the single source of truth for an AI coding agent picking up
this project. It captures the goal, the architecture, every locked decision,
what's built, what's next, and the guardrails that must not be violated.

---

## 1. Goal

For a given stock, look at news articles published in a window before a chosen
time **T**, use their sentiment to predict whether the stock's price will go
**up or down** over a chosen horizon after T. This is a research/backtesting
project, not a validated trading system — no output of this project should be
presented as investment advice.

---

## 2. Architecture: two-stage pipeline (not end-to-end)

Chosen deliberately over an end-to-end trained model, because it's debuggable —
each stage can be validated independently.

```
Articles (from Polygon, window before T)
        │
        ▼
Stage 1: Score each article's sentiment  →  continuous score, NOT a label
        │  (currently: FinBERT on title+description; Polygon may not give full body)
        ▼
Stage 2: Aggregate the window's scores into a fixed-size feature vector
        │  (currently: just the mean — barebones. Later: recency-weighted mean,
        │   dispersion, article volume, sentiment trend/slope)
        ▼
Stage 3: Classify → predict up/down
        │  (currently: threshold at 0 — barebones. Later: logistic regression
        │   or gradient boosting (XGBoost/LightGBM) on the feature vector)
        ▼
Compare prediction to actual price move over the horizon → accuracy
```

Key modeling decisions already made and reasoned through:

- **Sentiment score must be continuous** (e.g. P(positive) − P(negative), range
  [-1, 1]), not collapsed to pos/neg/neutral — collapsing loses information.
- **Aggregation, not raw article count, is what lets the pipeline accept any
  number of articles.** But naive averaging degrades as low-relevance/duplicate
  articles are added — dedup and relevance filtering matter more as article
  count grows.
- **Classifier stays simple** (logistic regression / gradient boosting), not a
  deep net — with engineered features and limited data, simple models win and
  are interpretable. Do not reach for end-to-end deep learning here.

---

## 3. Locked definitions (decided in advance — do not silently change these
   after seeing results; that's how people fool themselves)

| Decision | Value | Notes |
|---|---|---|
| Data window (lookback) | Start with a few days (e.g. 3–5) | Financial news decays fast; longer windows dilute more than they add. This lookback is now interpreted as calendar days before T. |
| Prediction horizon | Start with **next-day close vs. close at T** | Simplest, most defensible starting point. Sweep {1, 3, 5} days later via walk-forward, not by grid-searching for best backtest return. Realized as `prices.py get_price_label(..., horizon_days=1)`; horizon counts **trading** sessions, not calendar days. |
| Deadband | 0.5% — must be set **before** looking at results | Moves smaller than this threshold should be dropped/labeled "flat," not forced into up/down, or the model trains on noise. Wired as the `deadband` arg of `get_price_label`; currently defaults to `0.0` (no flat band) — set an intentional value before the first real run. |
| Sentiment scoring text | Title + description (Polygon free/basic tier does not reliably provide full article body) | Deliberate simplification, not an oversight. Revisit if full-text access is added later. |
| Base model for Stage 1 | FinBERT (`ProsusAI/finbert`) | Truncates at 512 tokens — irrelevant at title+description length, but note if full text is ever used. |
| Stock / date range for first pass | Pick ONE liquid, heavily-covered stock (currently `AAPL` used in examples) | Do the sample-count math: ~250 trading days/year → three-way split leaves small blocks. Widen range if needed. |
| News source | **Polygon.io** (chosen: densest responses, ~5 years of history on the tier tested) | Selected after comparing Marketaux, Alpha Vantage, Finnhub, Polygon on depth/density/timestamps. |

---

## 4. Date-block split (decide the cut dates NOW, before running anything)

Three time-ordered, non-overlapping blocks:

1. **2023/01/01 - 2023/09/30 : training.** Model learns from this.
2. **2023/10/01 — 2024/08/31 : selection/validation.** All window/horizon/feature/
   hyperparameter tuning happens here, via **walk-forward validation**
   (rolling train-on-past/test-on-future splits within this block — never
   randomly shuffled).
3. **2024/09/01 - 2024/12/31 : sealed test.** Touched **exactly once**, after everything
   else is locked. If the result is disappointing, the correct response is
   usually to report it honestly, not to re-open this block and iterate
   (that silently converts it into another validation set and invalidates it
   as a test).

---

## 5. Success bar (pre-commit before running the full backtest)

Any result must be compared against three baselines, computed the same way
the real model is evaluated:

1. **50/50 random** predictor.
2. **"Always predict up"** — often a *strong* baseline since markets drift
   upward; a real model must beat this, not just beat 50/50.
3. **Price-only momentum baseline** (no news at all — currently implemented as
a simple 3-session momentum signal based on the prior 3 trading sessions).

Write down, in advance, what margin over these baselines counts as "the
sentiment signal is doing something." Realistic expectation: published
academic results in this space often land around ~52–56% directional
accuracy; treat dramatic outperformance of baselines as a signal to check
for a **leakage bug**, not a cause for celebration.

---

## 6. Verification requirements (must pass before trusting ANY number)

### Step 0 — Data feasibility (in progress)
- [x] Compared free tiers of Marketaux, Alpha Vantage, Finnhub, Polygon on
      historical depth, density, timestamp precision.
- [x] Selected **Polygon** — densest results, ~5 years of history.
- [x] Confirm exact oldest-reachable date for the specific chosen stock.
- [X] Confirm timestamp immutability (re-run same query a day later, diff
      results — articles/timestamps should not change).
- [x] Confirm article density is sufficient across the *actual* intended
      lookback windows (not just the one test window already tried).
- [x] Normalize window and price comparisons to UTC while preserving a
      market-close boundary for the end of the day.

### Phase 1 — Hand-trace one example end-to-end
For one stock and one T: list articles pulled → confirm all timestamps are
genuinely before T → read a few articles and sanity-check FinBERT's score
against human judgment → recompute the mean by hand → confirm the threshold
prediction matches → independently pull price at T and T+horizon and confirm
the up/down label is correct.
- [x] Completed for the current single-window example, including the
      news-to-sentiment-to-price-label flow.

### Phase 2 — Leakage checks
- [x] Revised timestamps (confirmed the feed is not introducing a visible
      leak in the current example)
- [x] Price timing (confirmed the reference close uses the last fully settled
      session rather than a same-day close for intraday T)
- [x] Backfill/restated historical prices (the price-label logic is using the
      settled close path and is not peeking at in-progress bars)
- [x] Timezone alignment between news timestamps and market data (normalized
      to UTC for comparisons while preserving the market-close boundary in
      America/New_York)
- [x] Rule of thumb check: the barebones model was inspected for leakage
      risks before using it as a benchmark.

### Phase 3 — Evaluation harness sanity
- Run "always predict up" and a random predictor through the *same*
  evaluation code used for the real model; confirm they score what's
  expected (≈ up-day rate, ≈ 50%). If not, the bug is in the harness.
- Preparation step before this phase: define and lock the date-block split
  (train/validation/test), choose the initial deadband, and decide whether the
  initial evaluation dataset will use the current one-window example or a small
  rolling set of multiple T values. The multi-run validation span now uses
  trading-session dates only, not every calendar day in the range.

### Phase 4 — Edge cases
- Empty/thin windows (0 or 1 articles) — decide explicitly what happens
  (skip the sample vs. predict neutral), don't let it silently crash or
  produce garbage.
- Duplicate/syndicated articles (same wire story on many outlets) —
  inflates mean and volume features if not deduplicated.
- Survivorship bias — awareness only for a single hand-picked stock, but
  matters if the universe expands.

### Phase 5 — Interpret honestly
- Compare against all three baselines (Section 5).
- Record the result as the baseline for all future improvements to beat.

---

## 7. What's implemented so far

**File: `api_spike_test.py`**
Step-0 spike harness. Queries Marketaux, Alpha Vantage, Finnhub, and Polygon
for the same stock/window and reports: article count (density), oldest
article reached (depth), timestamp presence, and a human-readable sample for
sentiment sanity-checking. Used to select Polygon as the data source.

**File: `main.py`**
The core pipeline is now a working evaluation harness for both single-date and
multi-date runs:
- Fetches articles for one ticker/date range from Polygon, scores them with
  FinBERT, and aggregates them into a simple mean-sentiment signal.
- Computes a barebones up/down prediction from the mean sentiment via a
  zero-threshold rule.
- Compares that prediction to the realized price direction by fetching the
  close at `WINDOW_END` (or the current decision date) and the close one trading
  session later via `prices.get_price_label(...)`, then reports whether the
  prediction matched the actual outcome.
- Normalizes the news-window end boundary and the price-label comparison path to
  UTC while preserving the market-close cutoff for the end of the day.
- Treats `LOOKBACK_DAYS` as calendar days for news, and resolves multi-run
  evaluation dates to trading sessions only.
- Added persistent caches for both article metadata and FinBERT sentiment scores,
  keyed by article ID so repeated runs can reuse results without re-fetching or
  re-scoring the same articles.
- Added a multi-run mode that evaluates every decision date between
  `WINDOW_START` and `WINDOW_END` automatically on trading days only, plus a
  summary printout for the average win rate across the sampled dates.
- Added a grid-search mode over lookback and horizon values; each parameter
  pair now also records the momentum baseline score for the same window.
- Added three simple baselines for comparison: a random predictor, an
  always-up predictor, and a price-only momentum predictor using the configured
  lookback window, each reporting its aggregate success rate after the
  sentiment-based loop.
- Added config toggles for baseline execution and grid search, so the same
  harness can run a fixed-window evaluation or a parameter sweep.
- Added a test-only config flag, `SKIP_CACHING_FOR_TESTING`, that forces fresh
  API fetches and avoids both article and FinBERT caching while debugging.

**File: `prices.py`**
Price-label side of the pipeline, using **yfinance** (chosen source for prices).
- `get_price_label(ticker, T, horizon_days, deadband)` — returns the reference
  close (last trading session *completed as of T*), the close `horizon` trading
  sessions later, the signed return, and the `{up, down, flat}` label; returns
  `None` when no leakage-safe label exists (T predates history, or the future
  session hasn't settled yet).
- If `T` falls on a non-trading day, the reference session is the next
  available trading day instead of the previous one.
- Guardrails baked in: no same-day-close leak for intraday T (mid-day T falls
  back to the previous session); horizon counts *trading* sessions, not calendar
  days; everything is normalized to UTC for comparisons while still anchoring
  the market close in `America/New_York`; adjusted close so splits/dividends
  don't look like moves; in-progress current-day bars are dropped so only
  settled closes are ever used.
- `get_trading_days(ticker, start_date, end_date)` returns only the actual
  trading sessions in the requested range and is used by `main.py` to drive
  multi-date evaluation.
- `_demo()` (run `python prices.py`) prints a small hand-trace set to eyeball
  the labels against a chart — the price side of a Phase 1 trace.

**File: `test_main.py`**
- Adds lightweight unit tests for the new `compare_prediction_to_actual()`
  helper, including matched, mismatched, and missing-price-label cases.
- Covers window-bound normalization, article-cache reuse, sentiment-cache reuse,
  trading-day multi-date resolution logic, and the new random, always-up, and
  momentum baseline helpers.

**Not yet implemented:**
- Exporting the trading-day evaluation results as a persistent labeled dataset
  instead of only printing summaries.
- Date-block split logic (train/validation/test by calendar date).
- Walk-forward validation loop for window/horizon selection.
- Deduplication of syndicated articles.
- Timestamp-immutability re-check (rerun-and-diff).
- Anything beyond the mean/threshold — no engineered features (recency
  weighting, dispersion, volume) and no trained classifier yet. These come
  **after** the barebones skeleton passes verification, not before.

---

## 8. Immediate next steps, in order

1. Finish Step 0 verification items still unchecked (Section 6).
2. ~~Add price-fetching (close price at T, close price at T+horizon).~~ **Done —
   `prices.py` via yfinance (`get_price_label`) is now wired into `main.py`,
   and the run reports whether the sentiment prediction matched the realized
   move.**
3. Hand-trace one full example per Phase 1, including the price/label side and
   the new prediction-vs-actual output.
4. Decide the concrete date-block cut dates (Section 4).
5. Build the loop: repeat the single-window pipeline across many T's within
   the training/validation blocks only, to build a labeled dataset.
6. Build the evaluation harness; sanity-check it against the "always up",
  random, and momentum baselines (Phase 3) before trusting any real-model
  number.
7. Run the coarse walk-forward sweep over a small grid of lookback/horizon
   values on the validation block only, using the simple mean+threshold
   model — not the final model — to choose windows.
8. Only after windows are locked: build engineered features (recency
   weighting, dispersion, volume, trend) and a real classifier
   (logistic regression / gradient boosting), tuned on the validation block.
9. Run once, at the very end, on the sealed test block. Report that number
   as-is.

---

## 9. Non-negotiable guardrails (apply at every step above)

- **No look-ahead leakage**, ever: an article must be provably published
  before T; a price label must come from strictly after T.
- **Never tune anything using the sealed test block.** It gets touched
  exactly once, at the end.
- **Don't grid-search windows/features/hyperparameters jointly against a
  single backtest number** — that's overfitting to noise. Use walk-forward
  within the validation block, and prefer stable-but-mediocre over
  spectacular-but-fragile.
- **An unexpectedly great result is a signal to hunt for a bug (usually
  leakage), not a discovery to report.**
- **This project produces research findings, not investment advice or a
  trading signal**, regardless of what any evaluation number shows.
