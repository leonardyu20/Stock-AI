# Project: Stock News Sentiment → Price Direction Predictor

**Status as of this document:** The pipeline is a class-based architecture
split across `config.py`, `database.py`, `main.py`, and the `prices/`,
`pipeline/`, `scripts/`, and `tests/` packages (see Section 7, and its note
on the repo-wide SRP/folder-organization pass), with all caches and the
labeled training dataset in one SQLite database (`pipeline.db`). The
lookback/horizon window is
**locked at 2 calendar days / 1 trading session**, and the deadband is
**locked at 0.5%** (Section 3). Article fetching is manual and rate-limit-aware
(`fetch_articles.py`); all 502 trading days across the full locked date-block
span have real article coverage (0 skipped when building
`training_examples`). Articles are deduplicated (`pipeline/dedup.py`, exact
match on normalized title + publish date) before scoring/aggregation.
`SentimentAggregator` has grown two engineered features beyond the barebones
mean (`sentiment_dispersion`, `recency_weighted_sentiment` -- `mean_sentiment`
itself was dropped from the trained feature set as ~94% correlated with the
recency-weighted version given the short lookback). `LogisticRegression` and
`XGBoost` have been fit and evaluated on this feature set
(`train_classifiers.py`, `TrainedClassifier`).

**Stage 1 (sentiment model) training has now been attempted, end to end.**
FinBERT was domain-adapted via continued MLM pretraining on Big-Seven tech
news text from FNSPID (labels never used -- text only), then fine-tuned into
a real 3-way sentiment classifier on a combined, human-labeled dataset
(Financial PhraseBank + SEntFiN, single-entity headlines only, deduped,
locked 70/15/15 split). The fine-tuned classifier is a substantially better
*general* sentiment model (90.05% test accuracy vs. 77.85% for the original
`ProsusAI/finbert`, same held-out test set). **But wiring it into Stage
3 did not help the thing this project actually cares about**: rebuilt
`training_examples` under the new model_id and re-ran `train_classifiers.py`
side by side with the original -- the fine-tuned model's downstream
logistic-regression/XGBoost results (51.83%/46.34%) are, if anything, slightly
*worse* than the original's (53.66%/50.61%), and both remain below the
54.27% "always predict up" baseline. See Section 7 for the full writeup and
why this is informative rather than just a dead end.

**Also decided and worth remembering:** FinMarBa (a candidate Stage 1 labeled
dataset) was deliberately **rejected** after research showed its sentiment
labels are derived from post-headline price movement, not human judgment --
using it would have collapsed Stage 1 and Stage 3's independence, the same
proxy-label trap already ruled out earlier in this project. FNSPID was used
instead, but only as unlabeled text for MLM pretraining, never for its own
(LLM-derived) sentiment labels.

**Stage 2 (aggregation) was investigated directly** to explain the Stage 1
result above, and it's cleared as a suspect: the fine-tuned model's raw
per-article scores genuinely differ from the original's (0.75 correlation,
13.5% sign disagreement), and that difference survives aggregation into
`training_examples`' feature vectors just fine (0.74-0.83 correlation, not
collapsed toward 1.0). What the data instead shows is that the fine-tuned
model has a **systematic positive bias** (aggregated `mean_sentiment` 0.22 vs.
0.115 for the original -- a shift comparable in size to the entire cross-day
variation), most likely inherited from the fine-tuning corpus's class balance
(positive outnumbers negative in the combined training data). The likely real
explanation: matching *human tone judgment* better (which is what both
fine-tuning datasets measure) isn't the same as extracting more
*price-relevant* signal -- neither FinBERT variant was ever trained to
predict price relevance. See Section 7 for the full data.

**`GridSearchRunner` has now been rewritten to use genuine sequential
walk-forward folds** (5 folds across train+validation, test still untouched)
with a locked, deliberately small grid (lookback ∈ {1,2,3,5,7}, horizon ∈
{1,2,3}), ranked by delta over the always-up baseline rather than raw pooled
accuracy (`search_lookback_horizon.py`). **Result: no combination in this
grid robustly beats the baseline** -- every one underperforms in at least one
fold. The closest candidate, lookback=1/horizon=1, was tried for real
(rebuilt `training_examples`, retrained both classifiers): 52.44%/50.61%,
essentially unchanged from the locked 2-day window's 53.66%/50.61%, both
still below the 54.27% baseline. **Window choice is not the bottleneck
either** -- the locked 2-day/1-session window was kept as-is, since the
1-day candidate showed no real improvement to justify overturning it. See
Section 7 for the full writeup.

**Two more levers were tried, and for the first time one produced a real
result: `XGBoost now exactly ties the always-up baseline (54.27%, 89/164)`.**
(1) FinBERT's collapsed `P(positive)-P(negative)` scalar was replaced with
the full 3-way probability distribution as an additional feature,
`mean_confidence` (mean per-article `max(positive, negative, neutral)`) --
confirmed non-redundant with the existing features first (correlation
~0-0.33, well below the ~0.94 redundancy threshold that got `mean_sentiment`
dropped earlier). This alone moved XGBoost from 50.61% to 53.05%. (2) An
article-relevance filter (`pipeline/relevance.py`) was added, keeping only
articles whose *title* names the company -- a cheap proxy for "is this
article about AAPL" that avoids re-fetching the whole historical corpus
(Polygon's own per-article `tickers` tag would be more precise but was never
captured on any already-cached article). Combined with `mean_confidence`,
this brought XGBoost to an exact tie with baseline. Logistic regression was
unmoved by either change (53.66% throughout), suggesting whatever's being
captured isn't linearly accessible. Important caveat: the relevance filter
cut average articles-per-window from ~36 to ~10 (~72% removed) -- a big,
blunt effect, and a tie is not a beat, so this is real incremental progress,
not a solved problem. See Section 7 for the full writeup, including a real
bug this surfaced and fixed (`TrainingExampleStore.reconcile`).

**Not yet done:** wiring any trained classifier into the live
`SentimentPipeline` -- still premature. **All three of the decided next
steps are now complete, with honest (negative) results, closing out this
project's validation phase.** (1) Ticker-count relevance filtering was
finished: the historical corpus was backfilled with Polygon's `tickers` tag,
and a looser combined title+ticker-count rule was tried and found to
measurably *hurt* accuracy, so the strict rule was kept instead. (2)
Multi-stock expansion and pooling: all seven of the Big Seven (AAPL, MSFT,
NVDA, GOOGL, AMZN, META, TSLA) were fetched, built, and evaluated both
standalone and pooled -- nothing robustly beat "always predict up" anywhere,
and the small nominal edges that appeared didn't survive adding more
tickers. (3) **The label itself was reconsidered** -- predicting return
*relative to* a benchmark (QQQ) instead of raw direction, since several of
these stocks' strong 2023-2024 drift made "always predict up" an unusually
strong baseline to begin with. This required a real recalibration (a
separate, percentile-matched deadband, since relative return has a smaller
natural scale than raw return) and surfaced a genuine bug along the way (a
shared multi-company article could get silently reassigned away from an
earlier ticker by a later one's fetch, now fixed). **Pooled across all seven
tickers, both classifiers landed almost exactly on chance (50.58% logistic
regression, 50.00% XGBoost) against a ~51% "always predict up" baseline that
had itself dropped from ~54-58% once drift was properly netted out.** This
is the cleanest negative result in the project so far, since it rules out
shared market drift as a possible confound behind every earlier near-tie.
Polygon's own per-ticker `insights` sentiment was also tried as a feature
and reverted -- not for a signal-quality reason, but because Polygon only
started generating it in mid-2024, leaving zero coverage in the locked
training block. See Section 7 for the full writeup of all three sessions.
**The sealed test block (Section 4) remains deliberately untouched** -- not
just because nothing beat baseline (Section 9), but because a planned,
differently-directed second phase of this project may still want to check
against it later, and that only works if it's never been looked at. See
Section 8 for the closing status of this phase.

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
        │  (LIVE pipeline: ProsusAI/finbert on title+description; Polygon may
        │   not give full body. A domain-adapted + fine-tuned alternative
        │   exists (models/finbert-finetuned-sentiment) -- a better general
        │   sentiment classifier, but not yet shown to improve Stage 3, so
        │   not swapped in as the default -- see Section 7)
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
| Data window (lookback) | **Locked: 2 calendar days** | Financial news decays fast; longer windows dilute more than they add. Originally chosen via an ad hoc (non-walk-forward) sweep; **re-examined with a proper walk-forward `GridSearchRunner`** (Section 7) over a locked grid (lookback ∈ {1,2,3,5,7}, horizon ∈ {1,2,3}) -- no combination robustly beat the always-up baseline across folds, and the closest candidate (1-day lookback) showed no real improvement when actually trained/evaluated. Kept at 2 days: not because it's proven best, but because the 1-day alternative wasn't proven better either. Interpreted as calendar days before T; wired as `config.LOOKBACK_DAYS`. |
| Prediction horizon | **Locked: 1 trading session** (next-day close vs. close at T) | Re-examined alongside the lookback window (see above); every tested horizon in {1,2,3} performed worse than horizon=1 on the stability criterion. Realized as `prices.labels.get_price_label(..., horizon_days=1)`; wired as `config.PREDICTION_HORIZON_DAYS`; horizon counts **trading** sessions, not calendar days. |
| Deadband | **Locked: 0.5%** | Moves smaller than this threshold are dropped/labeled "flat," not forced into up/down, or the model trains on noise. Wired as `config.DEADBAND`, the default for the `deadband` arg of `get_price_label`/`get_price_momentum_signal`. About 30% of rows land in "flat" at this threshold and are excluded from the binary up/down training task. |
| Relative-return deadband | **Locked: 0.343%** | A *separate* deadband for the relative-return label variant (Section 7/8's label-reconsideration session) -- deliberately not the same 0.5% as raw direction, since relative return (stock return minus benchmark return) has a smaller natural scale (much of a day's variance is shared market-wide movement that cancels out in the difference; median \|relative_return\| 0.58% vs. median \|raw_return\| 0.77% on AAPL). Reusing 0.5% would silently push 43% of rows to "flat" instead of the intended ~30%, for reasons unrelated to task difficulty. Chosen by **percentile-matching**: the threshold on AAPL's already-built \|relative_return\| distribution that reproduces the exact same ~31.24% flat fraction `DEADBAND` produces on \|raw_return\| -- decided before training/evaluating any classifier on this label variant, not tuned against a result. Wired as `config.RELATIVE_RETURN_DEADBAND`, used by `DatasetBuilder.build_example` only when a `benchmark` is given. |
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
- [x] Duplicate/syndicated articles (same wire story on many outlets) —
  would inflate mean and dispersion/count features if not deduplicated.
  Fixed: `pipeline/dedup.py`'s `dedupe_articles` collapses same (publish
  date, normalized title) duplicates before scoring, wired into both
  `SentimentPipeline.run` and `DatasetBuilder.build_example`.
- Survivorship bias — awareness only for a single hand-picked stock, but
  matters if the universe expands.

### Phase 5 — Interpret honestly
- Compare against all three baselines (Section 5).
- Record the result as the baseline for all future improvements to beat.

---

## 7. What's implemented so far

### Architecture

The pipeline is a class-based architecture (one responsibility per module)
instead of a single monolithic script, and all persistent state lives in one
shared SQLite database instead of separate JSON files. Following a repo-wide
SRP pass, every module was audited for having more than one reason to
change; the ones that did were split, and everything was reorganized into
folders by purpose (`prices/`, `pipeline/`, `scripts/`, `tests/`, `data/`).

**Repo root (cross-cutting only):**
- **`config.py`** — run-level settings (`STOCK`, `WINDOW_START`/`WINDOW_END`,
  `LOOKBACK_DAYS`, `PREDICTION_HORIZON_DAYS`, `DATE_BLOCKS`, cache paths) plus
  the `RunConfig` dataclass `main()` builds from. Mutable settings that get
  swept mid-run (`LOOKBACK_DAYS`, `PREDICTION_HORIZON_DAYS`) are read as
  `config.NAME` everywhere, never `from config import NAME`, so a grid
  search's live mutation is visible across every module.
- **`database.py`** — shared SQLite connection (cached per path) and schema
  for `articles`, `sentiment_scores`, `price_bars`, `training_examples`, and
  `fetched_article_windows`. `training_examples`' primary key includes
  `model_id` (migrated in-place via `_migrate_training_examples_model_id`,
  backfilling pre-existing rows as `ProsusAI/finbert`) so a second sentiment
  model's assembled feature rows can coexist with the first's instead of
  silently overwriting them on rebuild. `sentiment_scores` also carries
  nullable `positive_prob`/`negative_prob`/`neutral_prob` columns (migrated
  in-place via `_migrate_sentiment_scores_add_probability_columns`, added
  as plain `ADD COLUMN`s since the primary key doesn't change) -- legacy
  rows with `NULL` probabilities are treated as incomplete and re-scored
  naturally on next use (see `SentimentCache` below). `articles` similarly
  carries a nullable `tickers` column (migrated in-place via
  `_migrate_articles_add_tickers_column`), JSON-encoding Polygon's per-article
  `tickers` tag -- `NULL` means this row predates that field being captured,
  not "tagged with nothing" (see `relevance.py` below).
- **`main.py`** — the live-pipeline CLI entrypoint: wires the scorer/news
  client/pipeline together for a single run, dispatches to single-date,
  multi-date, or grid-search evaluation, and reports baseline comparisons.
  Slimmed down after extracting date-resolution logic (below) -- its one
  remaining job is wiring + reporting for a CLI invocation.
- **`pipeline.db`** (+ a point-in-time backup in `data/backups/`) — the
  shared database file itself; kept at the root alongside the other
  cross-cutting modules since it's the actively-read/written central store,
  not a byproduct.

**`prices/` package** — price data, split by responsibility (previously one
`prices.py` file bundling three: date/timezone helpers, caching, and a
demo script):
- **`cache.py`** — fetching/caching daily bars via yfinance into
  `price_bars` (`warm_price_cache`, `get_trading_days`, `_download_daily`).
  Coverage is inferred from the MIN/MAX cached date per ticker (safe here
  because price data is dense/contiguous, unlike articles -- see
  `fetched_article_windows` below). No label/direction logic.
- **`labels.py`** — turns cached bars into a leakage-safe up/down/flat label
  or momentum signal (`get_price_label`, `get_price_momentum_signal`);
  depends on `cache.py`'s `_download_daily`, not the other way around.
- **`__init__.py`** — re-exports the public API so `from prices import X`
  call sites don't need to know about the internal split.

**`pipeline/` package:**
- **`time_windows.py`** — `build_polygon_window_bounds`, `resolve_news_window`.
- **`article_cache.py`** — `ArticleCache` (articles plus the
  `fetched_article_windows` coverage ledger). Round-trips the `tickers`
  column as a JSON-encoded list (`None` for rows fetched before this field
  was captured, not an empty list).
- **`sentiment_cache.py`** — `SentimentCache` (scores keyed by
  `(article_id, model_id)`, so scoring with a different/fine-tuned model
  never silently collides with an old model's cached score). Split from
  `article_cache.py` (formerly one `caches.py`) since the two caches have
  independent reasons to change -- one tracks fetch coverage, the other
  tracks scoring models. Stores the full 3-way probability distribution
  alongside the collapsed scalar; `get()` treats a row with `NULL`
  `positive_prob` (a legacy pre-probability row) as a cache miss so it gets
  naturally re-scored rather than silently missing the new fields forever.
- **`dedup.py`** — `dedupe_articles`: collapses syndicated copies of the same
  story (same publish date + normalized title, first-seen wins) before
  scoring/aggregation. Deliberately simple exact-match keying, not fuzzy
  matching.
- **`relevance.py`** — `filter_relevant_articles(articles, ticker,
  max_other_tickers=1)`: prefers Polygon's own per-article `tickers` tag when
  present -- keeps an article if it's tagged with the target ticker plus no
  more than `max_other_tickers` other tickers, screening out vague
  multi-company roundups a title match alone can't distinguish from genuine
  single/dual-company news. Falls back to the older title-text proxy
  (word-boundary match against a small `TICKER_ALIASES` map, falling back
  further to the bare ticker symbol for unmapped tickers) for any article
  whose `tickers` is `None` -- fetched before Polygon's tag was captured (see
  the ticker-filtering session below for why this matters: it's every
  article cached before this session).
- **`news_client.py`** — `PolygonNewsClient` (Stage A); live fetches follow
  Polygon's `next_url` pagination cursor instead of reading only the first
  page of results, and `_parse_articles` now captures each article's
  `tickers` tag (previously discarded).
- **`sentiment_scorer.py`** — `FinBertScorer` (Stage B). Takes a `model_name`
  (defaults to `ProsusAI/finbert`) so any checkpoint -- including the
  fine-tuned one below -- can share this code path; reads the model's own
  `config.id2label` rather than assuming a fixed label order, since a
  hardcoded `["positive", "negative", "neutral"]` list only happened to work
  for the original checkpoint. Carries its own `model_id` and passes it
  through to `SentimentCache`. `_score_text` returns the full class
  probability distribution now, not just the collapsed scalar; each scored
  article carries both `sentiment` (the scalar, for existing consumers) and
  `sentiment_probs` (the full dict, or `None`).
- **`aggregation.py`** — `SentimentAggregator` (Stage 2: `mean_sentiment`,
  `article_count`, `sentiment_dispersion`, `recency_weighted_sentiment`, plus
  `mean_positive_prob`/`mean_negative_prob`/`mean_neutral_prob` and
  `mean_confidence` -- see the confidence/relevance session below for why
  the first three are redundant with `mean_sentiment` but `mean_confidence`
  isn't). Split from `classifiers.py` (formerly one `pipeline_stages.py`)
  since aggregation and classification are different pipeline stages with
  independent reasons to change.
- **`classifiers.py`** — `DirectionClassifier` (Stage 3, still the barebones
  zero-threshold rule -- this remains the *live* pipeline's classifier) and
  `TrainedClassifier` (wraps a fitted scikit-learn-style model behind the
  same `predict(features)` interface; used standalone by
  `scripts/train_classifiers.py`, not yet wired into `SentimentPipeline`).
- **`price_service.py`** — `PriceLabelService`, a thin injectable wrapper
  around the `prices` package.
- **`evaluation.py`** — `PredictionEvaluator` (compare/summarize hit-miss
  stats).
- **`baselines.py`** — `RandomBaseline`, `AlwaysUpBaseline`,
  `MomentumBaseline`, `BaselineEvaluator` (Section 5's three baselines).
- **`pipeline_runner.py`** — `SentimentPipeline` (Stage A→B→2→3 for one
  decision date) and `BacktestRunner` (many dates). Split from
  `grid_search.py` (formerly one `orchestration.py`) since single/multi-date
  running and hyperparameter search are different scales of orchestration
  with different concerns (grid search grew substantially this session:
  fold construction, baseline-relative ranking, result serialization).
- **`grid_search.py`** — `GridSearchRunner`: sweeps lookback/horizon values
  with the barebones model, using sequential walk-forward folds and ranking
  by delta over the always-up baseline rather than one pooled accuracy
  number (see the Stage 2 investigation writeup below for why).
- **`decision_dates.py`** — `resolve_decision_dates`,
  `resolve_price_cache_window`: pure date-resolution logic, extracted from
  `main.py` since it's independently reusable/testable and unrelated to
  wiring up the scorer/news client/pipeline.
- **`dataset.py`** — `DatasetBuilder` (Stage A→B→2 for one decision date,
  deliberately skipping Stage 3, paired with the *realized* price label
  instead of a prediction; examples carry `model_id` from `scorer.model_id`;
  fetch → dedup → relevance-filter → score → aggregate, in that order) and
  `TrainingExampleStore` (persists/loads `training_examples` rows, tagged
  by split via `resolve_split(decision_date)` against `config.DATE_BLOCKS`,
  filterable by `model_id`; `reconcile()` deletes rows for dates that were
  attempted in a rebuild but stopped producing a valid example -- see the
  confidence/relevance session below for the bug this fixes).

**`scripts/` package** (standalone entrypoints -- run as `python -m
scripts.NAME` from the repo root, not `python scripts/NAME.py`, since the
latter wouldn't put the repo root on `sys.path` and `import config` etc.
would fail):
- **`api_spike_test.py`** — Step-0 spike harness. Queries Marketaux, Alpha
  Vantage, Finnhub, and Polygon for the same stock/window and reports:
  article count (density), oldest article reached (depth), timestamp
  presence, and a human-readable sample for sentiment sanity-checking. Used
  to select Polygon as the data source. (Renamed from `apitest.py` to match
  its own docstring and this document's existing references.)
- **`migrate_json_to_db.py`** — one-off, idempotent backfill of the legacy
  `data/caches/article_cache.json` / `finbert_score_cache.json` /
  `price_cache.json` into `pipeline.db`.
- **`build_training_dataset.py`** — builds and saves one labeled
  `training_examples` row per trading day across the full locked date-block
  span; safe to run incrementally (dates without cached article coverage are
  silently skipped, not errored). Takes optional `model_name`, `lookback_days`,
  `horizon_days`, `ticker` (CLI args or `main()` params) so the same script
  builds a second, independently-keyed set of rows for a different sentiment
  model, candidate window, or ticker without touching any other
  combination's rows -- `ticker` was a `main()` param from the start but only
  gained a CLI arg in the multi-stock session (Section 7), closing a real gap
  where every invocation had silently defaulted to `config.STOCK`.
- **`fetch_articles.py`** — manually fetch-and-cache one `(ticker, start,
  end)` window of articles, always live (`run_mode="single"`) — the only way
  article data enters the cache now (see below).
- **`backfill_article_tickers.py`** — one-off backfill: re-fetches every
  cached article for a ticker, month by month (also doubles as that ticker's
  *initial* historical fetch when adding a new ticker -- see the multi-stock
  session, Section 7), live from Polygon, so `ArticleCache.store`'s `INSERT
  OR REPLACE` overwrites each row with whatever fields `_parse_articles`
  currently captures. Chunked with shared month boundaries (`fetch_articles.py`
  pattern) and a 15s delay between chunks.
- **`train_classifiers.py`** — fits and evaluates `LogisticRegression` and
  `XGBoost` on `training_examples`, drops "flat"-labeled rows (binary up/down
  task), compares against the baselines on identical validation dates via
  `BaselineEvaluator`, reports a confidence-bucketed accuracy breakdown
  (a descriptive calibration check, not a threshold-picking tool), and
  persists fitted models via `joblib` to `models/classifiers/` (filename
  namespaced by `model_id` + tickers + lookback/horizon -- the tickers slug
  was added in the multi-stock session after discovering it had been missing
  entirely, so training on a second ticker had been silently overwriting the
  first's saved model file). Takes optional `model_id`, `lookback_days`,
  `horizon_days`, `tickers` (CLI args) to select which rows to train/evaluate
  on; `tickers` accepts a comma-separated list to **pool** multiple tickers'
  rows into one shared model (plain concatenation within the existing
  date-based split -- see Section 7's multi-stock/pooling session for why
  that's leakage-safe). `ticker` is deliberately not one of `FEATURE_KEYS`.
  Prints a per-ticker accuracy breakdown and the distinct-date count
  alongside the pooled numbers whenever more than one ticker is given.
- **`search_lookback_horizon.py`** — redoes the lookback/horizon search
  properly: strictly scoped to train+validation (test excluded), locked grid
  (lookback ∈ {1,2,3,5,7}, horizon ∈ {1,2,3}), via `GridSearchRunner`'s
  walk-forward folds. Writes `data/results/lookback_horizon_search_results.json`,
  ranked best-worst-case-fold first.
- **`extract_fnspid_corpus.py`** — streams FNSPID's news CSV (`data/raw/`,
  not checked into this repo -- multi-GB, downloaded separately), filters to
  Big Seven tech tickers (including `FB` alongside `META`, since this
  dataset's ticker-tagged coverage predates Facebook's 2022 rebrand), and
  writes a plain-text corpus (`data/raw/fnspid_corpus.txt`) for MLM
  pretraining. Text only -- FNSPID's own (ChatGPT-derived) sentiment labels
  are never read.
- **`pretrain_finbert_mlm.py`** — continues masked-language-model pretraining
  of `ProsusAI/finbert`'s backbone on that corpus, producing a domain-adapted
  checkpoint (`models/finbert-domain-adapted`) with no usable classification
  head yet (re-initialized from scratch, since the published checkpoint only
  ships classifier-head weights).
- **`build_finetune_dataset.py`** — builds the combined, human-labeled Stage
  1 fine-tuning dataset: Financial PhraseBank (all-agreement subset) +
  SEntFiN (single-entity headlines only), deduped, split 70/15/15 stratified
  by (source, label) with a locked random seed. Writes
  `data/finetune_datasets/sentiment_finetune_{train,validation,test}.jsonl`.
- **`finetune_finbert_sentiment.py`** — fine-tunes a fresh 3-way
  classification head on `models/finbert-domain-adapted` using that dataset;
  validation drives checkpoint selection, test is evaluated exactly once at
  the end. Saves to `models/finbert-finetuned-sentiment`.
- **`evaluate_pretrained_finbert.py`** — evaluates the original, untouched
  `ProsusAI/finbert` on the same `sentiment_finetune_test.jsonl` split, for an
  apples-to-apples comparison against the fine-tuned model.
- **`price_label_demo.py`** — small manual sanity-check for
  `prices.labels.get_price_label` (Phase 1 hand-trace helper); split out of
  the old `prices.py` since it's a demo entrypoint, not library code.

**`tests/` package** — split from one `test_main.py` (which had accumulated
many independent reasons to change) into one file per tested module, mirroring
the source layout: `test_time_windows.py`, `test_evaluation.py`,
`test_dedup.py`, `test_sentiment_scorer.py`, `test_article_cache.py`,
`test_news_client.py`, `test_decision_dates.py`, `test_baselines.py`,
`test_grid_search.py`, `test_prices.py`, `test_dataset.py`, `test_database.py`,
plus `test_aggregation.py` and `test_relevance.py` added in the
confidence/relevance-filtering session below. 63 tests total, all passing
(grew from 51 in the ticker-filtering session: new coverage for the
`articles.tickers` migration, `ArticleCache`'s round-trip of that column,
`news_client.py` capturing it live, and `relevance.py`'s ticker-count filter
plus its fallback to the title proxy; briefly grew further in the
insights-investigation session for the now-reverted `insights` field, then
settled back to 63 once that was rolled back -- see Section 7's
ticker-backfill/insights-investigation session).

**`data/` folder** (miscellaneous/generated artifacts, organized by kind):
- **`caches/`** — legacy JSON caches (`article_cache.json`,
  `finbert_score_cache.json`, `price_cache.json`), kept for
  `migrate_json_to_db.py`'s reference.
- **`logs/`** — captured stdout logs from long-running script invocations.
- **`results/`** — grid-search JSON output.
- **`finetune_datasets/`** — the locked, stratified Stage 1 fine-tuning
  splits (`sentiment_finetune_{train,validation,test}.jsonl`).
- **`raw/`** (gitignored — multi-GB) — downloaded external datasets
  (FNSPID's CSV, the extracted plain-text corpus).
- **`backups/`** — point-in-time database snapshots taken before risky
  schema migrations.

**`models/` folder** (gitignored — large binary checkpoints): fine-tuned
FinBERT checkpoints (`finbert-domain-adapted/`, `finbert-finetuned-sentiment/`)
and fitted Stage 3 classifiers (`classifiers/*.joblib`).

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
  using the barebones mean+threshold model. Caveat (since resolved -- see the
  Stage 2 investigation / walk-forward re-search below): `GridSearchRunner`
  did not yet scope itself to `config.DATE_BLOCKS["validation"]` or implement
  rolling walk-forward folds — this sweep ran against a manually configured
  window, not something the tool enforces itself. Worth tightening if the
  window is ever revisited.

### Implemented in the feature-engineering/model-training session

- **Locked the deadband** (Section 3): 0.5%, wired as `config.DEADBAND` and
  threaded through the `prices` package/`PriceLabelService`'s defaults. Rebuilding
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

### Implemented in the Stage 1 fine-tuning session

- **Article deduplication** (`pipeline/dedup.py`, see Phase 4 above) --
  collapses same (publish date, normalized title) syndicated copies before
  scoring, wired into both `SentimentPipeline.run` and
  `DatasetBuilder.build_example`. Verified with dedicated unit tests;
  rebuilding `training_examples` afterward showed the effect was small (this
  particular AAPL corpus apparently had little duplicate pollution), and
  baseline numbers (which don't depend on features) were unchanged, confirming
  the dataset wasn't corrupted by the change.
- **FinMarBa investigated and rejected as a Stage 1 label source.** Its
  sentiment labels are derived from the stock's price move following the
  headline (up→positive, down→negative), not human judgment -- confirmed by
  reading the paper directly. Using it would have made Stage 1 into another
  market-reaction model, collapsing the independence from Stage 3 that this
  project's two-stage design exists to preserve. Not leakage in the strict
  row-overlap sense (different tickers/dates), but a validity problem: it
  would have reframed the whole project's research question.
- **FNSPID chosen instead, but only as unlabeled text.** Extracted a
  Big-Seven-tech-ticker subset (`extract_fnspid_corpus.py`) from FNSPID's
  15.5M-row news CSV -- 57,701 matching rows after adding `FB` as an alias for
  `META` (its ticker-tagged coverage predates the 2022 rebrand; verified `FB`
  had 433 rows where `META` had 0). FNSPID's own labels (ChatGPT-derived) were
  never read, for the same reason FinMarBa's were rejected.
- **Domain-adaptive MLM pretraining** (`pretrain_finbert_mlm.py`): continued
  masked-language-model training of `ProsusAI/finbert`'s backbone on that
  corpus, 2 epochs, ~66 minutes on Apple Silicon (MPS). Output
  (`models/finbert-domain-adapted`) is a backbone only -- no usable
  classification head.
- **Combined, human-labeled fine-tuning dataset** (`build_finetune_dataset.py`):
  Financial PhraseBank (all-agreement subset, 2,264 sentences) + SEntFiN
  (single-entity headlines only -- 7,906 of 10,753, excluding the ~2,847 that
  tag multiple entities with potentially conflicting sentiment, since there's
  no single well-defined whole-text label for those). Pooled, deduped
  (57 exact-duplicate rows dropped), then split 70/15/15 stratified by
  (source, label) with a locked seed (42) -- 10,113 examples total.
- **Supervised fine-tune** (`finetune_finbert_sentiment.py`): fresh
  classification head on the domain-adapted backbone, 4 epochs, validation
  drove checkpoint selection, test evaluated once at the end. Result:
  **90.57%/90.61%** (accuracy/macro-F1) on validation, **90.05%/90.06%** on
  test -- test tracking validation closely is itself a good sign (no
  overfitting via checkpoint selection). Saved to
  `models/finbert-finetuned-sentiment`.
- **Baseline comparison** (`evaluate_pretrained_finbert.py`): the original,
  untouched `ProsusAI/finbert` scores **77.85%/77.80%** on the identical test
  set -- confirmed apples-to-apples via each model's own `config.id2label`
  rather than an assumed label order. Caveat noted at the time: part of this
  ~12-point gap is expected almost by construction, since the original model
  never saw SEntFiN-style headlines during its own training, so this
  shouldn't be read as "12 points better at sentiment in general."
- **Wired the fine-tuned model into the pipeline for a real Stage 3 test.**
  This required two correctness fixes, not just a config change:
  - `FinBertScorer` took a hardcoded `model_name` and a hardcoded label
    order that only happened to match `ProsusAI/finbert`. Both are now
    parameterized/read dynamically (see `sentiment_scorer.py` above) --
    a latent bug that would have silently mis-mapped scores for any
    differently-ordered checkpoint.
  - `training_examples` had no `model_id` in its primary key (unlike
    `sentiment_scores`, which already had this from earlier design work) --
    rebuilding with a second model would have silently overwritten the
    first model's assembled feature rows. Fixed with an in-place schema
    migration (`database.py`), tested against a simulated legacy database,
    and run against the real `pipeline.db` after taking a manual backup
    (`pipeline.db.bak-pre-model-id-migration`).
- **Result: rebuilt `training_examples` under the fine-tuned model's
  `model_id` (502/502, same coverage as the original) and re-ran
  `train_classifiers.py` for both models side by side on identical
  validation dates:**

  | Classifier | Original FinBERT | Fine-tuned FinBERT |
  |---|---|---|
  | logistic_regression | 53.66% | 51.83% |
  | xgboost | 50.61% | 46.34% |
  | always_up baseline | 54.27% | 54.27% (same dates) |

  **Honest interpretation:** the fine-tuned model does not improve Stage 3 --
  if anything both classifiers do slightly worse with it, though a ~2-point
  swing on 164 validation rows is within noise and shouldn't be read as
  proof the fine-tuned model is *worse*. The more informative takeaway is
  what *didn't* move: a substantially more accurate general-purpose sentiment
  classifier (+12 points on its own test set) produced no corresponding
  improvement on AAPL price-direction prediction. That points toward the
  bottleneck not being FinBERT's sentiment-scoring accuracy at all, and
  toward the more fundamental open question of whether 2-day news sentiment
  (however precisely scored) is strongly predictive of AAPL's next-session
  direction in the first place.

**Not yet implemented (as of the end of the Stage 1 fine-tuning session):**
- `GridSearchRunner` properly scoped to the validation block with genuine
  rolling walk-forward folds (see above) -- the current lookback/horizon lock
  came from a manually-configured sweep, not something the tool enforces.
- A classifier that actually beats the baselines -- neither the original nor
  the fine-tuned-model feature sets clear "always predict up" yet (see
  above). `DirectionClassifier` (the *live* pipeline's Stage 3) is still the
  original barebones zero-threshold rule; nothing trained is wired into
  `SentimentPipeline` and shouldn't be until one earns that.
- Understanding *why* a materially better sentiment classifier didn't help
  Stage 3 -- the leading open question after this session's result (see
  above), not yet investigated.

### Implemented in the Stage 2 investigation / walk-forward re-search session

- **Investigated Stage 2 directly**, to explain why the fine-tuned model's
  test-set improvement didn't reach Stage 3. Pulled both models' raw
  per-article scores for the same cached AAPL articles from `sentiment_scores`
  (8,255 paired articles) and compared:
  - **Raw scores**: Pearson correlation 0.75, mean absolute difference 0.30,
    sign disagreement on 13.5% of articles -- the two models genuinely
    disagree at the individual-article level, not just noise.
  - **Aggregated features** (pulled both models' `training_examples` rows for
    the same 502 decision dates): correlation 0.74-0.83 across
    `mean_sentiment`/`sentiment_dispersion`/`recency_weighted_sentiment` --
    *higher* than the raw-score correlation, not lower. **Conclusion: Stage 2
    aggregation is not the bottleneck** -- averaging multiple noisy
    per-article scores denoises rather than destroys the model-to-model
    difference.
  - What's actually different: the fine-tuned model has a **systematic
    positive bias**. Aggregated `mean_sentiment` averages 0.22 vs. 0.115 for
    the original -- a shift comparable in size to the entire cross-day
    standard deviation (~0.15). Likely cause: the combined fine-tuning
    dataset's class balance (positive 33.6% vs. negative 26.4% in the
    training split, driven mostly by SEntFiN).
  - **Working explanation, not yet proven further**: matching human tone
    judgment more accurately (what both PhraseBank and SEntFiN measure) isn't
    the same as extracting more price-relevant signal. A headline can read as
    tonally positive to a human annotator while being market-irrelevant, and
    vice versa -- neither FinBERT variant was ever trained to predict price
    relevance, only tone.
- **Rewrote `GridSearchRunner`** (in `pipeline/orchestration.py` at the time;
  later split into `pipeline/grid_search.py` in the SRP/reorg pass, Section 7)
  to use genuine sequential walk-forward folds instead of one pooled backtest
  number, and to rank candidates by delta over the always-up baseline (both
  `mean_delta` and `min_delta` across folds) instead of raw accuracy --
  directly implementing the caveat flagged in the previous session. Default
  grid narrowed from a dense 7x7 sweep to a locked, deliberately small set
  (lookback ∈ {1,2,3,5,7}, horizon ∈ {1,2,3}) to reduce the
  multiple-comparisons risk of testing many combinations against a small
  (~231-row) validation set. `main.py`'s ad hoc grid-search path was updated
  to match (no longer hardcodes the old dense grid); `MomentumBaseline`'s
  import was dropped since the new ranking no longer uses it there.
- **New script `search_lookback_horizon.py`** scopes the search strictly to
  train+validation (`config.DATE_BLOCKS`, test excluded) and runs the locked
  grid. **Result: no combination has a positive `min_delta`** -- every one of
  the 15 tested combinations underperforms the always-up baseline in at least
  one of 5 sequential folds. Closest candidate: lookback=1/horizon=1
  (min_delta -3.61%, mean_delta +0.94% -- notably better on average than the
  currently-locked lookback=2/horizon=1, which scored mean_delta **-1.20%**
  under this stricter evaluation). Side finding: the always-up rate itself
  ranged from 33% to 45% across folds within just this one span -- real
  regime variation that a single pooled number would have hidden.
- **Tried the 1-day/1-day candidate for real**, not just via the barebones
  rule: added `lookback_days`/`horizon_days` CLI overrides to
  `build_training_dataset.py` and `train_classifiers.py` (so a candidate
  window can be built/evaluated without touching the locked `config.py`
  defaults -- rows are independently keyed by lookback/horizon, so nothing
  collides). Rebuilt `training_examples` under lookback=1/horizon=1
  (502/502, same coverage) and retrained both classifiers:

  | Classifier | lookback=2/horizon=1 (locked) | lookback=1/horizon=1 (candidate) |
  |---|---|---|
  | logistic_regression | 53.66% | 52.44% |
  | xgboost | 50.61% | 50.61% (identical) |
  | always_up baseline | 54.27% | 54.27% (same dates) |

  **Decision: kept the lock at 2 days/1 session.** The 1-day candidate showed
  no real improvement -- logistic regression was marginally worse, XGBoost
  produced the exact same result -- so there was no basis to overturn a
  locked decision for a candidate that isn't demonstrably better.
  **Conclusion: window choice is not the bottleneck either.** Combined with
  the Stage 1/Stage 2 findings above, three independent levers (sentiment
  model quality, aggregation, and lookback/horizon window) have now all been
  ruled out as *the* explanation for why nothing beats "always predict up."

**Not yet implemented (as of the end of the walk-forward re-search session):**
- A classifier that beats the baselines, under any tested combination of
  sentiment model or window.
- Whether expanding beyond a single stock (AAPL) would help -- an open
  question being considered next (Section 8), not yet attempted.
- Whether the label itself (raw price direction vs. some benchmark-relative
  return) is part of what's making this hard, given AAPL's strong 2023-2024
  upward drift -- raised as a candidate direction, not yet tried.

### Implemented in the confidence/relevance-filtering session

- **Repo-wide SRP audit and reorganization** (asked for directly this
  session): every file was checked for having more than one reason to
  change; the ones that did were split (`prices.py` → `prices/cache.py` +
  `prices/labels.py`; `pipeline/caches.py` → `article_cache.py` +
  `sentiment_cache.py`; `pipeline/pipeline_stages.py` → `aggregation.py` +
  `classifiers.py`; `pipeline/orchestration.py` → `pipeline_runner.py` +
  `grid_search.py`; `main.py` → extracted `pipeline/decision_dates.py`;
  `test_main.py` → 12 files under `tests/`). Everything was also
  reorganized into folders by purpose: `scripts/` (standalone entrypoints,
  run via `python -m scripts.NAME`), `tests/`, and `data/{caches,logs,
  results,finetune_datasets,raw,backups}/` for every JSON/log/jsonl/CSV
  artifact. See Section 7's Architecture subsection above for the full,
  current file-by-file breakdown -- this bullet just marks when/why it
  happened. Verified via the full test suite passing at every intermediate
  step, and by smoke-testing several moved scripts end to end.
- **FinBERT's full probability distribution, not just the collapsed
  scalar.** `_score_text` now returns all three class probabilities;
  `SentimentCache`/`sentiment_scores` persist them (nullable columns,
  legacy rows self-heal by re-scoring on next use -- see Section 7).
  **Key finding, worth remembering**: `mean_sentiment` (the existing
  feature) equals `mean_positive_prob - mean_negative_prob` **exactly**, by
  linearity of the mean -- not a correlation to check, an algebraic
  identity. So the genuinely new signal isn't the raw positive/negative
  probabilities (those are redundant with what's already there) -- it's
  **`mean_confidence`**, the mean of each article's `max(positive, negative,
  neutral)`, which captures how *peaked* FinBERT's classification was,
  independent of which class won. A 0.9/0.05/0.05 split and a barely-decided
  0.5/0.45/0.05 split contribute the same `mean_sentiment` but very
  different confidence. Confirmed empirically non-redundant before adding it
  to training: correlation with `article_count`/`recency_weighted_sentiment`
  ~0, with `sentiment_dispersion` 0.33 (well below the ~0.94 threshold that
  got `mean_sentiment` dropped as redundant earlier). Added to
  `train_classifiers.py`'s `FEATURE_KEYS`. **Result: XGBoost moved from
  50.61% to 53.05%**; logistic regression unchanged at 53.66%.
- **Article relevance filtering** (`pipeline/relevance.py`), to address the
  concern that not every article Polygon returns for a ticker is
  substantively about it (a "top gainers" roundup vs. real company news).
  Discovered directly from a live Polygon API response that Polygon already
  tags every article with a `tickers` list (all companies mentioned) and an
  `insights` array (Polygon's own **per-ticker** sentiment + reasoning) --
  either would be the precise relevance signal, but neither was ever
  captured by `news_client.py`'s `_parse_articles`, so every article cached
  so far (the whole train/validation/test history) lacks them. Backfilling
  properly means re-fetching the entire historical corpus live
  (rate-limited, the same manual effort as the original historical
  backfill) -- judged not worth it yet. Implemented a cheaper proxy instead,
  usable on data already cached: keep only articles whose **title**
  specifically names the company (`TICKER_ALIASES` map + word-boundary
  matching), dropping articles that only mention it in the description.
  **Effect was large, not subtle**: average articles-per-window dropped from
  ~36 to ~10 (~72% filtered out). **Result, combined with `mean_confidence`:
  XGBoost reaches 54.27% (89/164) -- an exact tie with the always-up
  baseline**, the closest this project has come. Logistic regression
  unchanged (53.66%) by either this or the confidence feature, suggesting
  whatever signal these two add isn't linearly accessible to it.
  **Caveat, not to be glossed over**: a tie is not a beat, and a title-only
  heuristic is blunt -- it trades recall for precision, and this result
  alone can't distinguish "removed genuine noise" from "coincidentally
  removed the wrong things." Polygon's own `tickers`/`insights` fields
  remain the more precise (but expensive to backfill) path if this
  direction is pursued further.
- **Fixed a real, previously-latent bug this surfaced**:
  `build_training_dataset.py` only ever upserted successful dates -- if a
  date that used to produce a valid example stopped doing so (exactly what
  the relevance filter caused for 2 dates, `2024-12-09`/`2024-12-10`), its
  stale pre-change row silently stayed in `training_examples` forever,
  undetected because every prior change to this pipeline had always
  produced *more* successful dates, never fewer. Added
  `TrainingExampleStore.reconcile(ticker, lookback_days, horizon_days,
  model_id, attempted_dates, successful_dates)`, which deletes rows for any
  date attempted-but-no-longer-successful within the exact span just
  rebuilt (dates outside that span are untouched). Verified the 2 stale
  rows were present before the fix and gone after; covered by two new
  dedicated tests.

**Not yet implemented (current):**
- A classifier that *beats* (not just ties) the baselines.
- Whether expanding beyond a single stock (AAPL) would help.
- Whether the label itself (benchmark-relative return, or volatility instead
  of direction) is part of what's making this hard.
- Properly capturing Polygon's `tickers`/`insights` fields for future
  fetches (and, if judged worth the rate-limited effort, backfilling them
  historically) -- would allow a precise relevance filter and a second,
  very different sentiment source (Polygon's own per-ticker sentiment) to
  compare against FinBERT.

### Implemented in the ticker-filtering session

- **Polygon's per-article `tickers` tag is now captured**, closing the gap
  flagged in the previous session. `news_client.py`'s `_parse_articles` reads
  `item["tickers"]` (previously discarded); `database.py` adds a nullable
  `tickers` column to `articles` (`_migrate_articles_add_tickers_column`,
  a plain `ADD COLUMN` migration, same shape as the earlier
  `sentiment_scores` probability-column migration); `article_cache.py`
  JSON-encodes/decodes it on `store()`/`get_window()`.
- **`relevance.py`'s `filter_relevant_articles` now takes a
  `max_other_tickers` parameter (default 1)** and prefers the precise
  signal when available: an article is kept if Polygon tagged it with the
  target ticker plus no more than `max_other_tickers` other tickers --
  screening out vague multi-company roundups (e.g. tagged with five-plus
  tickers) that the old title-text proxy couldn't distinguish from genuine
  single/dual-company news. For any article whose `tickers` is `None` (not
  an empty list -- see below), it falls back to the exact same title-text
  proxy as before, so behavior for those articles is unchanged.
- **Important, honestly-reported caveat: this has no effect on the current
  training dataset yet.** Every article already cached across the full
  train/validation/test history (all 502 trading days) was fetched *before*
  this session, so its `tickers` column is `NULL` for all of it --
  `filter_relevant_articles` falls back to the identical title-text proxy
  for every one of those rows. Rebuilding `training_examples` right now
  would reproduce the exact same 54.27% XGBoost tie already recorded in the
  previous session, not a new number. This session is pure infrastructure:
  the ticker-count filter only takes effect for articles fetched going
  forward (or if the historical corpus is later backfilled -- still the
  same rate-limited full re-fetch judged not worth it yet, unchanged from
  the previous session's assessment).
- Test suite grew from 51 to 62 (new migration test in `test_database.py`,
  round-trip tests in `test_article_cache.py`, a live-capture test in
  `test_news_client.py`, and ticker-count filter tests -- including the
  `None`-fallback path -- in `test_relevance.py`). All passing.

**Not yet implemented (current):**
- A classifier that *beats* (not just ties) the baselines.
- Backfilling `tickers` on the historical corpus, so the new precise filter
  actually changes any existing training row (currently affects only
  newly-fetched articles).
- Polygon's `insights` field (its own per-ticker sentiment) -- still
  uncaptured; a separate lever from ticker-count filtering.
- Expanding the pipeline beyond a single stock (AAPL) -- Section 8's other
  decided next step, not yet started.
- Whether the label itself (benchmark-relative return, or volatility instead
  of direction) is part of what's making this hard.

### Implemented in the ticker-backfill / insights-investigation session

- **Historical corpus backfilled with Polygon's `tickers` tag**
  (`scripts/backfill_article_tickers.py`, ~15 min live re-fetch chunked by
  month, 15s delay between chunks to stay under the rate limit). Rebuilt
  `training_examples`: 493/502 for AAPL, 9 dates skipped where the
  ticker-count filter left zero surviving articles. **Manually inspected all
  9 of those days directly** rather than assuming the cause: every article
  on every one of them was a multi-company listicle/roundup, and several
  literally named "Apple" in the title while being tagged with 2+ other
  tickers (e.g. *"Why Apple, Warner Bros. Discovery, and AMD Are No-Brainer
  Buys Right Now"*) -- exactly the failure mode the ticker-count filter
  exists to catch, that the old title-only proxy would have wrongly kept.
- **A looser combined rule was tried and rejected.** Instead of the strict
  `max_other_tickers=1` cutoff, articles tagged with up to 3 other tickers
  were rescued *if the title also named the company*. This recovered all 9
  zero-article days (mean articles/day 8.7 -> 10.8) but measurably hurt
  accuracy: XGBoost fell to 49.39% (below the 54.27% baseline it had been
  tying) instead of the strict rule's near-tie. **Reverted to the strict
  single-threshold rule**, accepting the 9 zero-article days as a genuine
  "no idiosyncratic company news that day" gap (several cluster around
  Thanksgiving week, day-after-Christmas, late-August) rather than
  force-including noisy multi-company content -- the same "skip a thin
  window" precedent already established for empty article windows (Section
  6, Phase 4).
- **Investigated why logistic regression's accuracy dropped** (53.66% ->
  45.68%) once the strict filter took effect, rather than just accepting the
  number. Found: all 4 `FEATURE_KEYS` have near-zero correlation with the
  label on the training set (|r| <= 0.12); 5-fold cross-validation *on the
  training rows alone* swung from 46.2% to 69.2% depending on the held-out
  fold (identical data, identical model) -- direct evidence the fitted
  coefficients are capturing sampling noise, not a stable relationship. A
  confusion-matrix breakdown showed the model's deviations from "always up"
  were net wrong (21 right / 35 wrong on the days it disagreed with the
  baseline), which mechanically explains the accuracy drop. XGBoost's
  heavier regularization (`max_depth=2`, `reg_lambda=5.0`, subsampling) was
  judged the reason it didn't show the same instability -- not because it
  found real signal, but because it stays close to majority-class behavior
  by construction on a small, weak-signal dataset.
- **Polygon's `insights` field (its own per-ticker sentiment) was
  implemented, then fully reverted.** Captured via `news_client.py` /
  `database.py` / `article_cache.py` (mirroring the `tickers` field's
  pattern), extracted via a new `pipeline/polygon_sentiment.py`, and
  aggregated into a candidate `mean_polygon_sentiment` feature -- with tests
  for all of it. **Before adding it to `FEATURE_KEYS`, checked its actual
  coverage and found a disqualifying, structural fact**: Polygon only started
  generating `insights` around July 2024 -- every article before that has an
  empty list. Checked month-by-month: 0% coverage for all of 2023 through
  June 2024, then a hard jump to near-100% from July 2024 on. Since the
  locked training block is all of 2023, a classifier would have zero
  examples to learn this feature from, and meaningful coverage only exists
  in the tail of validation and inside the sealed test block -- not viable
  under the current split, and evaluating it properly would mean touching
  the sealed test block early. **Fully reverted** (schema, capture,
  extraction module, aggregation feature, and tests all removed; confirmed
  via the full test suite, back down to 63 tests). Documented here rather
  than silently dropped, for the same reason FinMarBa was documented as
  rejected earlier: a structural data-availability constraint, not a
  tunable modeling choice -- worth revisiting once enough time passes for
  Polygon's `insights` history to cover a full training block.

### Implemented in the multi-stock expansion / pooling session

- **`ticker` CLI arg added to `build_training_dataset.py` and
  `train_classifiers.py`.** Both scripts' `main()` already accepted a
  `ticker` parameter, but neither exposed it on the command line -- a real
  gap, since every invocation had silently defaulted to `config.STOCK`
  (AAPL) regardless of intent. Added as a trailing positional arg to both,
  backward compatible with existing invocations.
- **Historical corpora fetched for the remaining six of the Big Seven**
  (`scripts/backfill_article_tickers.py TICKER`, ~15 min live re-fetch each):
  NVDA, MSFT, GOOGL, AMZN, META, TSLA. `training_examples` built for each
  under the locked window (built/502): NVDA 501, MSFT 488, GOOGL 446, AMZN
  502, META 467, TSLA 496. Coverage varies a lot by ticker (GOOGL and META
  notably thinner than the others) -- consistent with genuinely different
  news volume per company, not a pipeline bug.
- **NVDA evaluated standalone first**, before any pooling, to directly test
  whether AAPL's near-tie was AAPL-specific or general: logistic_regression
  57.29%, xgboost 52.76%, vs. a much stronger 58.29% always-up baseline
  (NVDA's 2023-2024 AI rally makes "always up" an especially tough bar
  there). Same qualitative story as AAPL: no beat.
- **Cross-sectional pooling was investigated empirically before writing any
  pooling code**, using AAPL+NVDA's already-built rows. Same-date feature
  correlation across tickers was ~0 for every feature (article_count,
  dispersion, recency-weighted sentiment, confidence, mean_sentiment all
  |r| < 0.1) -- the strict per-company relevance filter already keeps each
  ticker's features idiosyncratic to that company. But same-date label
  agreement was 72% (both up or both down) -- expected, since large-cap tech
  stocks share substantial market beta that these deliberately
  company-specific features can't see. **Conclusion: pooling by simple
  concatenation introduces no classic leakage** -- the train/validation/test
  split boundary is date-based and already ticker-agnostic (`resolve_split`
  doesn't look at ticker), so a given date lands in the same block for every
  ticker, always. The real, remaining consideration is that same-date rows
  across tickers aren't independent observations -- the effective sample
  size of a pooled validation set is closer to the distinct-date count than
  the raw row count.
- **Pooled loading/training built into `train_classifiers.py`**: `tickers`
  (plural) replaces `ticker`, accepting a comma-separated CLI list; rows are
  loaded per ticker and concatenated within the existing date-based split
  (no new leakage-handling machinery needed, per the finding above); `ticker`
  is deliberately **not** a model feature, keeping the test honest -- a
  model can't just memorize "this ticker skews up more" instead of using
  sentiment; per-ticker accuracy breakdown printed alongside the pooled
  number, for both the classifiers and the baselines; distinct-date count
  printed alongside the pooled row count as the more honest effective-N.
  Fixed a real latent bug found in the process: the saved `.joblib`
  filename never included `ticker`, so training on NVDA had silently
  overwritten AAPL's saved model file from an earlier run -- now namespaced
  by a tickers slug.
- **Results, tested incrementally rather than jumping straight to all
  seven** (same `lookback_days=2`/`horizon_days=1`, `ProsusAI/finbert`):

  | Pool | logistic_regression | xgboost | always_up baseline |
  |---|---|---|---|
  | AAPL + NVDA (2 tickers) | 57.06% (206/361) | 53.19% (192/361) | 56.51% (204/361) |
  | + MSFT (3 tickers) | 55.40% (282/509) | 55.01% (280/509) | 57.37% (292/509) |
  | + GOOGL, AMZN, META, TSLA (full 7) | 56.03% (660/1178) | 56.71% (668/1178) | 56.28% (663/1178) |

  The 2-ticker pool showed logistic regression nominally beating baseline by
  +0.55pp (206 vs. 204 correct) -- flagged at the time as likely noise, given
  the effective-N caveat above and logistic regression's already-demonstrated
  CV instability (previous subsection). **Adding a third ticker made the
  apparent beat vanish** (55.40% vs. 57.37%), confirming that read directly
  rather than just in theory. The full 7-ticker pool shows XGBoost nominally
  ahead by +0.43pp (668 vs. 663) -- an even smaller margin than the
  already-debunked 2-ticker case. Per-ticker breakdown against each ticker's
  *own* baseline shows why this isn't a real signal either: XGBoost beats its
  own ticker's baseline on 4/7 (MSFT, GOOGL, META, TSLA) and loses on 3/7
  (AAPL, NVDA, AMZN) -- a scattered, inconsistent pattern, not a relationship
  that shows up broadly. TSLA's largest single-ticker edge (+5.9pp) is well
  within one standard error of sampling noise at n=186 (~3.7% SE on a
  proportion).
- **Verdict: a well-replicated negative result.** Across 2 standalone
  single-ticker evaluations (AAPL, NVDA), a 2-ticker pool, a 3-ticker pool,
  and the full 7-ticker Big Seven pool, nothing robustly beats "always
  predict up." This is a materially stronger negative finding than the
  original AAPL-only result, precisely because the same qualitative outcome
  held up under deliberate stress-testing across genuinely different stocks
  (including NVDA's and TSLA's very different volatility/drift regimes)
  rather than resting on one ticker's idiosyncrasies.

**Not yet implemented (current):**
- A classifier that *beats* (not just ties, or nominally edges within noise)
  the baselines, on any ticker or pool tested so far.
- Polygon's `insights` field as a feature -- not "not yet implemented" so
  much as **ruled out** for structural reasons (see above); would need
  revisiting only once its historical coverage extends back far enough.
- Whether the label itself (benchmark-relative return, or volatility instead
  of direction) is part of what's making this hard -- the one candidate
  explanation from Section 8 not yet tried.
- Per Section 9, the sealed test block remains untouched -- correctly so,
  since nothing has yet beaten the baseline it would need to clear first.

### Implemented in the relative-return label session

- **Benchmark price data cached.** `scripts/warm_benchmark_price_cache.py`
  (new) primes QQQ's daily bars across the locked date-block span via
  yfinance -- cheap and not rate-limited the way Polygon is, unlike every
  other data-acquisition step in this project. 502 trading days cached,
  matching every stock's trading calendar exactly.
- **`prices/labels.py`'s new `get_relative_price_label(ticker, benchmark, T,
  ...)`** computes `sign(stock_return - benchmark_return)` instead of raw
  direction, reusing `get_price_label` for each leg and refusing to label
  (returns `None`) if the two legs resolve to different reference/future
  trading sessions -- a defensive check against ever comparing mismatched
  windows, even though in practice AAPL and QQQ share an identical US
  trading calendar.
- **`training_examples` gained a `benchmark` column**, added to its primary
  key (`_migrate_training_examples_add_benchmark`, same rename/recreate/copy
  pattern as the earlier `model_id` migration) so a relative-return-labeled
  row can coexist with the raw-direction row for the same
  (ticker, decision_date, lookback_days, horizon_days, model_id) instead of
  colliding. Defaults to `''` (empty string), deliberately not `NULL` --
  SQLite doesn't treat two `NULL`s as equal for uniqueness, so a nullable
  column in a composite primary key would have broken `INSERT OR REPLACE`'s
  ability to find the existing raw-direction row to overwrite.
  `TrainingExampleStore.load()` defaults `benchmark=""` (not "no filter"),
  so code that doesn't know about this variant can never accidentally mix
  relative-return rows into a raw-direction training matrix.
  `DatasetBuilder.build_example`/`build_training_dataset.py` both take an
  optional `benchmark` (CLI: trailing positional arg) that switches which
  label gets computed; sentiment features are computed identically either
  way, only the label/return differ.
- **Found and fixed a real, previously-latent bug this surfaced**:
  `ArticleCache.get_window` filtered articles by the scalar `ticker` column,
  which `store()`'s `INSERT OR REPLACE` silently reassigns whenever a
  *later* ticker's fetch touches the same Polygon article id -- and Polygon
  returns the same id for every ticker query an article matches (a "Big Tech
  roundup" piece is returned by queries for AAPL, MSFT, NVDA, ...). Since the
  multi-stock session fetched six more tickers after AAPL, several
  genuinely-AAPL-tagged articles had been silently "claimed" by MSFT/GOOGL/
  AMZN's later fetches, becoming invisible to any *fresh* rebuild of AAPL's
  dataset (discovered exactly this way: rebuilding AAPL's relative-return
  variant came back 488/502 instead of the expected 493/502). Verified
  directly: 6 articles in one 3-day AAPL window were still correctly tagged
  `"AAPL"` in their `tickers` list but "owned" by MSFT/GOOGL/AMZN in the
  scalar column. **Fixed** by making `get_window` check membership in the
  `tickers` JSON tag list (the real source of truth) instead, falling back
  to the scalar column only for legacy rows where `tickers IS NULL`.
  Every dataset already built and saved (AAPL/NVDA/MSFT/GOOGL/AMZN/META/TSLA,
  and every reported pooling result) predates this bug's relevance to it --
  each was saved immediately after its own fetch, before any later ticker
  could have clobbered it -- so nothing already reported needed correcting.
  But any *future* rebuild of an earlier ticker would have silently lost
  coverage without this fix. Covered by 3 new tests (shared article stays
  visible to both tickers; legacy `tickers IS NULL` rows still fall back to
  the scalar column; ticker matching is case-insensitive). Rebuilt AAPL's
  relative-return dataset after the fix: 493/502, exactly matching the
  raw-direction dataset's date coverage (verified: zero date-set difference).
- **Discovered the raw 0.5% deadband doesn't transfer to relative return**,
  and recalibrated rather than reusing it uncritically. AAPL's raw-direction
  label distribution (189 up / 150 down / 154 flat) is up-skewed, exactly
  why "always predict up" is a hard baseline; applying the *same* 0.5%
  threshold to relative return produced 135 up / 144 down / **214 flat**
  (43.4%, vs. raw's 31.2%) -- relative return's median magnitude (0.58%) is
  meaningfully smaller than raw return's (0.77%), so the same absolute
  cutoff discards far more days for reasons unrelated to the labeling task's
  difficulty. **Locked a new, separate `config.RELATIVE_RETURN_DEADBAND` =
  0.343%** via percentile-matching -- the threshold on AAPL's already-built
  \|relative_return\| distribution that reproduces the *same* ~31.24% flat
  fraction `DEADBAND` produces on \|raw_return\|, decided before training or
  evaluating any classifier on this label variant (not tuned against a
  result -- see Section 9's guardrail on exactly this kind of change).
  Result under the locked value: 171 up / 168 down / 154 flat -- close to an
  even split, and recovering the same ~339 usable (non-flat) rows the
  raw-direction task always had, instead of losing 60 extra rows to an
  inflated flat bucket.
- **Baseline reconsidered for this framing, and used as the primary
  comparison.** With relative-return labels nearly balanced (171/168), a
  50/50 random baseline is the natural primary comparison instead of
  "always predict up" -- `BaselineEvaluator.evaluate` and
  `scripts/train_classifiers.py` both gained a `benchmark` param so
  baselines are scored against the *same* relative-return label a
  classifier trained on that variant is evaluated against, not a different
  task. `always_up` and `momentum` are still reported for reference.
- **Rebuilt all six remaining tickers' relative-return datasets**
  (NVDA/MSFT/GOOGL/AMZN/META/TSLA vs. QQQ) -- each matched its
  raw-direction dataset's row count exactly (e.g. NVDA 501, MSFT 488, GOOGL
  446, AMZN 502, META 467, TSLA 496), confirming the article-ownership fix
  above works correctly across the whole basket, not just AAPL.
- **Trained and evaluated both classifiers on the relative-return label,
  standalone per ticker and pooled across all seven:**

  | Scope | logistic_regression | xgboost | random | always_up |
  |---|---|---|---|---|
  | AAPL | 48.77% | 53.09% | ~51% | 48.77% |
  | NVDA | 56.28% | 48.74% | ~48% | 58.29% |
  | MSFT | 46.62% | 51.35% | ~47% | 54.05% |
  | GOOGL | 53.29% | 48.03% | ~53% | 50.66% |
  | AMZN | 47.16% | 54.55% | ~46% | 46.59% |
  | META | 48.21% | 54.76% | ~55% | 52.98% |
  | TSLA | 50.25% | 49.24% | ~49% | 46.19% |
  | **Pooled (7 tickers)** | **50.58% (608/1202)** | **50.00% (601/1202)** | 48.67% | 51.08% |

  **XGBoost lands on exactly 50.00% pooled -- chance.** Logistic regression
  is 0.58 points above it. Per-ticker accuracy for both models sits in a
  tight band (47-56%) with no consistent winner across tickers, the
  signature of noise rather than a weak-but-real signal. Just as
  importantly, **the pooled "always predict up" baseline itself dropped
  from its dominant ~54-58% under raw direction down to 51.08%** -- direct
  confirmation that netting out shared market drift worked as intended, and
  that drift was doing most of the work behind every earlier near-tie.
- **This is the cleanest negative result in the project so far.** It rules
  out shared market-wide drift as a possible confound behind the earlier
  AAPL/pooled ties, which no prior session could fully exclude. Combined
  with Stage 1 model quality, Stage 2 aggregation, lookback/horizon window,
  ticker-count filtering, and multi-stock pooling all separately ruled out
  (Section 7, prior sessions), this closes out every candidate explanation
  on the original list.
- Test suite grew from 63 to 77 (relative-price-label tests in
  `test_prices.py`, the benchmark migration in `test_database.py`, benchmark
  threading in `test_dataset.py`, the 3 article-ownership-bug tests in
  `test_article_cache.py`, and a `BaselineEvaluator` benchmark test in
  `test_baselines.py`). All passing.

**Not yet implemented (current):**
- A classifier that beats a 50% baseline on the relative-return label, on
  any ticker or pool tested.
- Per Section 9 *and* a deliberate choice beyond it: the sealed test block
  remains untouched not just because nothing beat baseline, but because a
  planned, differently-directed second phase of this project may still
  want to check against it later -- explicitly decided to preserve that
  option rather than spend it on a "just to see" check now.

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
9. ~~Tighten Polygon relevance filtering using the article's own `tickers`
    tag.~~ **Done.** Historical corpus backfilled with the `tickers` field;
    a looser combined title+ticker-count rule was tried and found to hurt
    accuracy (XGBoost fell to 49.39% vs. its 54.27% tie); reverted to the
    strict rule (target ticker plus no more than one other), accepting 9
    zero-article decision dates as a genuine data gap. See Section 7's
    ticker-backfill/insights-investigation session for the full writeup,
    including why logistic regression's accuracy moved (CV-instability,
    not a real change in signal).
10. ~~Expand the entire pipeline from one stock to multiple stocks.~~ **Done.**
    All seven of the Big Seven (AAPL, MSFT, NVDA, GOOGL, AMZN, META, TSLA)
    fetched, built, and evaluated -- both standalone and pooled. Pooling's
    cross-sectional leakage question was resolved empirically rather than
    just designed around in the abstract: same-date sentiment features
    across tickers are uncorrelated (the relevance filter already keeps them
    company-specific), but same-date labels agree 72% of the time (shared
    market beta) -- meaning pooling by concatenation introduces no classic
    leakage (the date-based split is already ticker-agnostic), but a pooled
    validation set's effective sample size is closer to its distinct-date
    count than its raw row count. See Section 7's multi-stock/pooling
    session for the full incremental results (2, 3, then 7 tickers) and the
    final verdict.
11. ~~Reconsider the label itself — predict return *relative to* a
    benchmark, not raw direction.~~ **Done.** The last untried lever from
    the original candidate list. Redefined the label as
    `sign(stock_return - benchmark_return)` (benchmark = QQQ); required a
    real recalibration (`RELATIVE_RETURN_DEADBAND = 0.343%`, percentile-
    matched, since raw return's 0.5% doesn't transfer to relative return's
    smaller natural scale) and surfaced a genuine article-ownership bug
    along the way (fixed). Built and evaluated across all seven Big Seven
    tickers, standalone and pooled. **Result: pooled XGBoost lands on
    exactly 50.00% (601/1202), logistic regression at 50.58% -- both at
    chance against a 50/50 baseline**, and the pooled "always predict up"
    baseline itself dropped from ~54-58% to 51.08% once drift was properly
    netted out. See Section 7's relative-return label session for the full
    per-ticker breakdown. This is the cleanest negative result in the
    project: it rules out shared market drift as a possible confound behind
    every earlier near-tie, closing out the last item on the original
    candidate-explanation list.
12. Run once, at the very end, on the sealed test block. Report that number
    as-is. **Deliberately still not started.** Every step above is now
    complete and every candidate explanation on the original list has been
    tried and ruled out (Section 7) -- by Section 9's guardrail alone, this
    would now be the point to run the test block once and close out the
    validation phase. **Explicitly decided to hold off anyway**: a planned
    second phase of this project, in a fairly different direction, may
    still want to check its own results against this same sealed test
    block later, and that only works if it's never been looked at. Spending
    it now on a "just to see" check -- with no candidate that beat
    baseline, and thus low expected information value given how consistent
    the negative result has been -- was judged not worth foreclosing that
    option. Revisit if/when the second phase is defined and it's clear
    whether it still wants this same held-out set.

    **Update, now that the second phase (2a, `phase_2_summary.md`) is
    underway**: this reservation is superseded. 2a's own date-block split
    is sized for a much longer (~13.5-year) pooled history and its
    validation range (2022-01-01 – 2024-12-31) fully contains this sealed
    block (2024-09-01 – 2024-12-31) by construction -- decided and accepted
    knowingly, not discovered after the fact. This block is no longer
    reserved for anything; it is not available as a pristine check for any
    future phase.

**Context for why these two steps were chosen, and what's left now that
they're both done:** three candidate explanations were tried and ruled out
early on -- Stage 1 sentiment-model quality, Stage 2 aggregation, and
lookback/horizon window choice (Section 7). Two more levers (FinBERT's full
probability distribution and a cheap title-based relevance filter) produced
the first real movement: an exact XGBoost tie with baseline. Steps 9 and 10
were the two levers judged most likely to move past that tie -- a precise
per-article relevance signal, and testing generalization across tickers.
Both are now done, and **neither moved the result past a tie**: the ticker-
count filter, done properly (backfilled, strict threshold kept after the
looser variant measurably hurt), reproduces essentially the same story as
before; the multi-stock/pooling work replicated "no beat" across seven
genuinely different stocks rather than finding it was an AAPL artifact.
Polygon's own `insights` sentiment -- previously "not pursued for now" --
was tried directly and **ruled out** for a structural reason (no historical
coverage before mid-2024), not deferred by choice. **The last remaining
untried lever, reconsidering the label itself, is now also done** (Section
8, step 11): predicting a stock's return *relative to* a benchmark (QQQ)
instead of raw direction, which is exactly the reframing needed given how
much of "always predict up"'s strength came from shared market drift rather
than anything sentiment-related. **It also did not produce a robust beat**
-- pooled across all seven tickers, both classifiers landed almost exactly
on chance (50.58%/50.00%) against a baseline that itself fell to barely
above chance (51.08%) once drift was netted out. Every candidate
explanation from the original list has now been tried and ruled out.

**Honest conclusion, as of this document**: at this timescale (2-day
lookback, 1-session horizon) and with this feature set (FinBERT sentiment,
aggregated into `article_count`/`dispersion`/`recency-weighted mean`/
`confidence`), sentiment does not carry a robust directional edge for the
Big Seven large-cap tech stocks -- under raw direction, relative return,
single-ticker, or pooled evaluation. This is reported as the validation-
phase result, per Section 5's expectation that real results in this space
often land unremarkably in the 52-56% range -- a tie or a coin flip is not
a failure of execution, it's information. **The sealed test block has been
deliberately left untouched, not run**: not only because nothing beat
baseline (Section 9), but because a planned, differently-directed second
phase of this project may still want a genuinely blind check against it
later, which requires it stay unseen. This closes the validation phase
described throughout Sections 6-8 of this document.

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
