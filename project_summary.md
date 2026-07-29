# Project: Stock News Sentiment → Price Direction Predictor

**Status as of this document:** The pipeline is a class-based architecture
split across `config.py`, `database.py`, `prices.py`, `main.py`, and a
`pipeline/` package (see Section 7), with all caches and the labeled training
dataset in one SQLite database (`pipeline.db`). The lookback/horizon window is
**locked at 2 calendar days / 1 trading session**, and the deadband is
**locked at 0.5%** (Section 3). Article fetching is manual and rate-limit-aware
(`fetch_articles.py`); all 502 trading days across the full locked date-block
span now have real article coverage (0 skipped when building
`training_examples`, down from 161 skipped before the back half of 2024 was
fetched). `SentimentAggregator` has grown two engineered features beyond the
barebones mean (`sentiment_dispersion`, `recency_weighted_sentiment` --
`mean_sentiment` itself was dropped from the trained feature set after
confirming it's ~94% correlated with the recency-weighted version, i.e.
redundant given the short lookback). `LogisticRegression` and `XGBoost` have
been fit and evaluated on this feature set (`train_classifiers.py`,
`TrainedClassifier`).
**The honest current result: neither model beats the "always predict up"
baseline** on the full validation split (54.27% always-up vs. 53.66%
logistic regression vs. 51.22% XGBoost) -- an earlier apparent win was an
artifact of an incomplete validation set missing its second half. A
confidence-bucket diagnostic (`train_classifiers.py`) also shows neither
model's confidence tracks its actual correctness yet. This is reported as a
real research result, not a bug -- see Section 5.
**Not yet done:** a `GridSearchRunner` sweep properly scoped to the validation
block with genuine walk-forward folds; deduplication of syndicated articles;
Stage 1 (sentiment model) training, blocked on sourcing real sentiment labels
rather than price-direction proxies (Section 7); and wiring a trained
classifier into the live `SentimentPipeline`, which would be premature while
it doesn't beat the baselines.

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
        │  (mean sentiment, article count, sentiment dispersion, and
        │   recency-weighted mean. Article volume/trend-slope not added yet)
        ▼
Stage 3: Classify → predict up/down
        │  (LIVE pipeline: still a threshold-at-0 barebones rule.
        │   Trained-but-not-yet-wired-in: logistic regression / XGBoost,
        │   neither of which beats baselines yet -- see Section 7)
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
| Data window (lookback) | **Locked: 2 calendar days** | Financial news decays fast; longer windows dilute more than they add. Chosen via a grid search over lookback/horizon values evaluated with the barebones mean+threshold model (not the final model). Interpreted as calendar days before T; wired as `config.LOOKBACK_DAYS`. |
| Prediction horizon | **Locked: 1 trading session** (next-day close vs. close at T) | Confirmed via the same grid search as the lookback window. Realized as `prices.py get_price_label(..., horizon_days=1)`; wired as `config.PREDICTION_HORIZON_DAYS`; horizon counts **trading** sessions, not calendar days. |
| Deadband | **Locked: 0.5%** | Moves smaller than this threshold are dropped/labeled "flat," not forced into up/down, or the model trains on noise. Wired as `config.DEADBAND`, the default for the `deadband` arg of `get_price_label`/`get_price_momentum_signal`. About 30% of rows land in "flat" at this threshold and are excluded from the binary up/down training task. |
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
- [x] Confirm timestamp immutability (re-run same query a day later, diff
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
- [x] Run "always predict up" and a random predictor through the *same*
  evaluation code used for the real model; confirm they score what's
  expected (≈ up-day rate, ≈ 50%). Confirmed -- `BaselineEvaluator` runs
  baselines through the identical harness used for `train_classifiers.py`'s
  models, on the same validation dates, and they score in the expected range.
- [x] Preparation step before this phase: define and lock the date-block split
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

### Architecture

The pipeline is a class-based architecture (one responsibility per module)
instead of a single monolithic script, and all persistent state lives in one
shared SQLite database instead of separate JSON files.

**Cross-cutting modules (repo root):**
- **`config.py`** — run-level settings (`STOCK`, `WINDOW_START`/`WINDOW_END`,
  `LOOKBACK_DAYS`, `PREDICTION_HORIZON_DAYS`, `DATE_BLOCKS`, cache paths) plus
  the `RunConfig` dataclass `main()` builds from. Mutable settings that get
  swept mid-run (`LOOKBACK_DAYS`, `PREDICTION_HORIZON_DAYS`) are read as
  `config.NAME` everywhere, never `from config import NAME`, so a grid
  search's live mutation is visible across every module.
- **`database.py`** — shared SQLite connection (cached per path) and schema
  for `articles`, `sentiment_scores`, `price_bars`, `training_examples`, and
  `fetched_article_windows`.
- **`prices.py`** — price-label side of the pipeline via yfinance;
  `get_price_label`, `get_price_momentum_signal`, `get_trading_days`,
  `warm_price_cache`. Stores individual `price_bars` rows instead of JSON
  "windows," with coverage inferred from the MIN/MAX cached date per ticker
  (safe here because price data is dense/contiguous, unlike articles — see
  `fetched_article_windows` below).
- **`main.py`** — resolves decision dates and wires the pipeline together;
  `main()` builds a `RunConfig` and dispatches to single-date, multi-date, or
  grid-search evaluation.

**`pipeline/` package:**
- **`time_windows.py`** — `build_polygon_window_bounds`, `resolve_news_window`.
- **`caches.py`** — `ArticleCache` (articles plus the `fetched_article_windows`
  coverage ledger) and `SentimentCache` (scores keyed by `(article_id,
  model_id)`, so scoring with a different/fine-tuned model never silently
  collides with an old model's cached score).
- **`news_client.py`** — `PolygonNewsClient` (Stage A); live fetches follow
  Polygon's `next_url` pagination cursor instead of reading only the first
  page of results.
- **`sentiment_scorer.py`** — `FinBertScorer` (Stage B), carries its own
  `model_id` and passes it through to `SentimentCache`.
- **`pipeline_stages.py`** — `SentimentAggregator` (Stage 2: `mean_sentiment`,
  `article_count`, `sentiment_dispersion`, `recency_weighted_sentiment`),
  `DirectionClassifier` (Stage 3, still the barebones zero-threshold rule --
  this remains the *live* pipeline's classifier), and `TrainedClassifier`
  (wraps a fitted scikit-learn-style model behind the same `predict(features)`
  interface; used standalone by `train_classifiers.py`, not yet wired into
  `SentimentPipeline`).
- **`price_service.py`** — `PriceLabelService`, a thin injectable wrapper
  around `prices.py`.
- **`evaluation.py`** — `PredictionEvaluator` (compare/summarize hit-miss
  stats).
- **`baselines.py`** — `RandomBaseline`, `AlwaysUpBaseline`,
  `MomentumBaseline`, `BaselineEvaluator` (Section 5's three baselines).
- **`orchestration.py`** — `SentimentPipeline` (Stage A→B→2→3 for one
  decision date), `BacktestRunner` (many dates), `GridSearchRunner` (sweeps
  lookback/horizon values with the barebones model).
- **`dataset.py`** — `DatasetBuilder` (Stage A→B→2 for one decision date,
  deliberately skipping Stage 3, paired with the *realized* price label
  instead of a prediction) and `TrainingExampleStore` (persists/loads
  `training_examples` rows, tagged by split via `resolve_split(decision_date)`
  against `config.DATE_BLOCKS`).

**Standalone scripts:**
- **`migrate_json_to_db.py`** — one-off, idempotent backfill of the legacy
  `article_cache.json` / `finbert_score_cache.json` / `price_cache.json` into
  `pipeline.db`.
- **`build_training_dataset.py`** — builds and saves one labeled
  `training_examples` row per trading day across the full locked date-block
  span; safe to run incrementally (dates without cached article coverage are
  silently skipped, not errored).
- **`fetch_articles.py`** — manually fetch-and-cache one `(ticker, start,
  end)` window of articles, always live (`run_mode="single"`) — the only way
  article data enters the cache now (see below).
- **`train_classifiers.py`** — fits and evaluates `LogisticRegression` and
  `XGBoost` on `training_examples`, drops "flat"-labeled rows (binary up/down
  task), compares against the baselines on identical validation dates via
  `BaselineEvaluator`, reports a confidence-bucketed accuracy breakdown
  (a descriptive calibration check, not a threshold-picking tool), and
  persists fitted models via `joblib`.

**`test_main.py`** — unit tests for the above, including SQLite-backed cache
fixtures, a pagination/cursor test, and a regression test for the
fetch-coverage bug described below.

### Implemented in the SQLite/dataset-export session

- **SQLite migration.** Replaced the three JSON caches with `pipeline.db`, so
  `articles`, `sentiment_scores`, and `price_bars` can eventually be joined
  directly instead of needing hand-written export code.
- **Sentiment scores keyed by model.** `sentiment_scores` is keyed by
  `(article_id, model_id)` rather than article ID alone, so a future
  fine-tuned/alternate sentiment model can't silently reuse a stale score
  from a different model.
- **Training dataset export.** `pipeline/dataset.py` + `build_training_dataset.py`
  + the `training_examples` table — the first concrete step toward training
  Stage 3, producing `(features, realized label)` rows split by the locked
  train/validation/test date blocks (`config.DATE_BLOCKS`, also added this
  session).
- **Fixed a real cache-coverage bug.** The article cache used to ask "has
  this ticker ever had *anything* cached?" to decide whether to skip a live
  fetch in "multi" mode — so once any article existed for a ticker, a query
  for a completely different, never-fetched date range was silently treated
  as "verified empty" instead of triggering a fetch. Fixed with an explicit
  `fetched_article_windows` ledger (`ArticleCache.record_fetch`) that merges
  overlapping/adjacent fetched ranges on write. This needed a different fix
  than `price_bars`' MIN/MAX approach: news is sparse, so the MIN/MAX of
  article timestamps doesn't tell you what range was actually queried (a
  15-day fetch with news on only 2 of those days would look like a 2-day
  covered span if coverage were inferred from the data itself).
- **Pagination.** `PolygonNewsClient._fetch_live` now follows Polygon's
  `next_url` cursor (capped, with a small inter-page delay) instead of
  silently truncating to the first page/1000 results.
- **Manual, rate-limit-aware article fetching.** Because Polygon enforces a
  per-minute call limit, "multi" mode evaluation runs (backtests, grid
  search, dataset building) never trigger live fetches on a cache miss — they
  only read `pipeline.db`. `fetch_articles.py` is the explicit, manually-paced
  way to prime the cache. Chunking by month needs **shared boundary dates**
  (e.g. `2023-01-01`→`2023-02-01`, then `2023-02-01`→`2023-03-01`) to
  actually merge in the ledger — `build_polygon_window_bounds` anchors a
  window's start at midnight and its end at market close, so disjoint
  calendar-day chunks (`...-01-31` then `...-02-01`) leave an 8-hour gap.
- **Locked the lookback/horizon window** (Section 3): 2 calendar days
  lookback, 1 trading session horizon, chosen via a `GridSearchRunner` sweep
  using the barebones mean+threshold model. Caveat: `GridSearchRunner` does
  not yet scope itself to `config.DATE_BLOCKS["validation"]` or implement
  rolling walk-forward folds — this sweep ran against a manually configured
  window, not something the tool enforces itself. Worth tightening if the
  window is ever revisited.

### Implemented in the feature-engineering/model-training session

- **Locked the deadband** (Section 3): 0.5%, wired as `config.DEADBAND` and
  threaded through `prices.py`/`PriceLabelService`'s defaults. Rebuilding
  `training_examples` under this deadband shows ~30% of rows are "flat,"
  now excluded from the binary up/down classification task.
- **Two new engineered features** in `SentimentAggregator`:
  `sentiment_dispersion` (population std of sentiment across the window's
  articles) and `recency_weighted_sentiment` (exponential decay by hours
  before T, half-life 24h). A direct correlation check confirmed
  `mean_sentiment` and `recency_weighted_sentiment` are ~94% correlated given
  the 2-day lookback (not enough time span for recency weighting to diverge
  from a plain average) -- `mean_sentiment` was dropped from the trained
  feature set as redundant, which measurably helped XGBoost (its accuracy was
  completely unresponsive to the new features until the redundant one was
  removed) while leaving logistic regression unchanged.
- **Full article coverage achieved.** Manually fetched the previously-missing
  back half of 2024 -- the tail of the validation block and the entire sealed
  test block, which had *zero* article coverage before this. All 502 trading
  days across the locked date-block span now produce a usable
  `training_examples` row (0 skipped, down from 161).
- **Trained and evaluated real classifiers** for the first time:
  `LogisticRegression` and `XGBoost` (`train_classifiers.py`,
  `TrainedClassifier`), fit on the training split and evaluated on the
  validation split, with fitted models persisted via `joblib`.
- **Added a confidence-bucketed accuracy diagnostic** to `train_classifiers.py`
  -- buckets validation predictions by the model's predicted-class
  probability and reports accuracy per bucket, to check whether higher
  confidence tracks higher accuracy. Documented explicitly as a descriptive
  check, not a tool for picking a "best" confidence threshold (that would
  need to be locked in advance and validated separately, same as any other
  locked decision here).
- **Completed the timestamp-immutability re-check** (Section 6, Step 0) and
  **the Phase 3 evaluation-harness sanity check** (baselines score as
  expected through the real evaluation code).
- **Honest result, not yet a success:** on the now-fully-covered validation
  split, neither model beats the "always predict up" baseline (54.27%
  always-up vs. 53.66% logistic regression vs. 51.22% XGBoost), and neither
  model's confidence-bucket accuracy shows a credible trend. An earlier
  apparent win (both models beating all three baselines) did not survive
  adding the missing validation data -- it was an artifact of an incomplete,
  unrepresentative validation set, not a real signal. Per Section 5, this is
  reported as-is, not chased by further tuning against the same validation
  number.

**Not yet implemented:**
- `GridSearchRunner` properly scoped to the validation block with genuine
  rolling walk-forward folds (see above) -- the current lookback/horizon lock
  came from a manually-configured sweep, not something the tool enforces.
- Deduplication of syndicated articles.
- A classifier that actually beats the baselines -- the trained models exist
  but don't yet clear "always predict up" (see above). `DirectionClassifier`
  (the *live* pipeline's Stage 3) is still the original barebones
  zero-threshold rule; the trained models aren't wired into
  `SentimentPipeline` and shouldn't be until one earns that.
- Stage 1 (sentiment model) training -- fine-tuning FinBERT itself, as
  opposed to training Stage 3 on top of its output. Blocked on sourcing real
  sentiment labels (a hand-labeled sample or a public dataset like Financial
  PhraseBank) -- not yet decided. Must not use price direction as a proxy
  label; that would collapse the two-stage architecture's independence and
  reintroduce leakage one layer removed from where it's easy to notice.

---

## 8. Immediate next steps, in order

1. ~~Finish Step 0 verification items still unchecked (Section 6).~~ **Done —
   timestamp-immutability re-check completed.**
2. ~~Add price-fetching (close price at T, close price at T+horizon).~~ **Done —
   `prices.py` via yfinance (`get_price_label`) is now wired into `main.py`,
   and the run reports whether the sentiment prediction matched the realized
   move.**
3. Hand-trace one full example per Phase 1, including the price/label side and
   the new prediction-vs-actual output.
4. ~~Decide the concrete date-block cut dates (Section 4).~~ **Done —
   `config.DATE_BLOCKS`, resolved per-row by `pipeline/dataset.py`'s
   `resolve_split`.**
5. ~~Build the loop: repeat the single-window pipeline across many T's within
   the training/validation blocks only, to build a labeled dataset.~~ **Done —
   `pipeline/dataset.py` (`DatasetBuilder`, `TrainingExampleStore`) and
   `build_training_dataset.py`.**
6. ~~Build the evaluation harness; sanity-check it against the "always up",
  random, and momentum baselines (Phase 3) before trusting any real-model
  number.~~ **Done — harness built (`pipeline/baselines.py`) and the
  sanity-check completed: baselines score as expected through the real
  evaluation code.**
7. ~~Run the coarse walk-forward sweep over a small grid of lookback/horizon
   values on the validation block only, using the simple mean+threshold
   model — not the final model — to choose windows.~~ **Done — locked at
   2 calendar days lookback / 1 trading session horizon (Section 3). Caveat:
   `GridSearchRunner` isn't yet scoped to the validation block or genuinely
   walk-forward (Section 7); revisit if the window is ever reopened.**
8. ~~Build engineered features (recency weighting, dispersion, volume, trend)
   in `SentimentAggregator`, then a real classifier (logistic regression /
   gradient boosting) trained on `training_examples`, tuned on the validation
   block.~~ **Attempted, not yet successful.** Two engineered features added
   (`sentiment_dispersion`, `recency_weighted_sentiment`);
   `LogisticRegression`/`XGBoost` trained. Neither beats "always predict up"
   on the full validation split (Section 7). Per Section 9, the correct
   response is to report this honestly, not to keep tuning against the same
   validation number until something finally wins.
9. Run once, at the very end, on the sealed test block. Report that number
   as-is. **Not started — correctly so, since no candidate model yet beats
   the baselines it would need to clear first.**

**Open, undecided next direction** (no single "right" next step chosen yet):
fetch even more article history to get past the current small-sample noise
floor, cautiously expand the feature set further (validation-block only, to
avoid overfitting it), or begin Stage 1 (sentiment model) training once a
label-sourcing approach is chosen.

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
