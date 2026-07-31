"""
Builds and persists labeled training examples (sentiment features + realized
price label) for every trading day across the locked date-block split
(config.DATE_BLOCKS), using the configured lookback/horizon window.

This is the first step toward training Stage 3 (project_summary.md Section 8,
step 8) -- nothing can be trained until these rows exist. Examples are keyed
by (ticker, decision_date, lookback_days, horizon_days, model_id), so
re-running this under a different lookback/horizon sweep -- or a different
sentiment model entirely -- doesn't collide with a previous run's rows; it
just adds more.

Unlike migrate_json_to_db.py, this hits the live Polygon API and FinBERT for
any decision date not already cached in pipeline.db -- expect it to be slow
(and rate-limited) the first time it covers a date range you haven't fetched
before. Each example is saved as soon as it's built, so an interrupted run
doesn't lose already-processed dates.

Run:
    python -m scripts.build_training_dataset [model_name] [lookback_days] [horizon_days] [ticker] [benchmark]

model_name defaults to ProsusAI/finbert; pass e.g.
models/finbert-finetuned-sentiment to build a second, independently-keyed set
of examples using the fine-tuned classifier instead, for comparison via
train_classifiers.py. lookback_days/horizon_days default to
config.LOOKBACK_DAYS/config.PREDICTION_HORIZON_DAYS (the locked window) --
passing explicit values builds an independently-keyed set under a candidate
window without silently changing the locked config default. ticker defaults
to config.STOCK (AAPL) -- pass e.g. NVDA to build that ticker's examples
under the same locked date-block span, independently keyed so it doesn't
collide with any other ticker's rows. benchmark is unset by default (raw
direction label); pass e.g. QQQ to build the relative-return variant instead
(sign(stock_return - benchmark_return), see prices/labels.py's
get_relative_price_label) -- independently keyed by `benchmark`, so it
doesn't collide with the raw-direction rows for the same ticker/window. The
benchmark's own price cache is primed automatically (via
scripts.warm_benchmark_price_cache, or just by this script directly).
"""

import sys

import config
from pipeline.dataset import DatasetBuilder, TrainingExampleStore, resolve_split
from pipeline.news_client import PolygonNewsClient
from pipeline.sentiment_scorer import FinBertScorer
from prices import PRICE_CACHE_PATH, get_trading_days, warm_price_cache


def _full_date_block_span():
    """The single date range covering all three locked blocks, so one run can
    populate train/validation/test in one pass."""
    starts = [start for start, _ in config.DATE_BLOCKS.values()]
    ends = [end for _, end in config.DATE_BLOCKS.values()]
    return min(starts), max(ends)


def main(ticker=None, lookback_days=None, horizon_days=None, model_name="ProsusAI/finbert", benchmark=None):
    ticker = ticker or config.STOCK
    lookback_days = lookback_days or config.LOOKBACK_DAYS
    horizon_days = horizon_days or config.PREDICTION_HORIZON_DAYS

    window_start, window_end = _full_date_block_span()
    label_desc = f"relative to {benchmark}" if benchmark else "raw direction"
    print(
        f"Building labeled dataset for {ticker}, {window_start}..{window_end} "
        f"(lookback_days={lookback_days}, horizon_days={horizon_days}, model_name={model_name}, label={label_desc})"
    )

    print(f"Priming price cache for {ticker}, {window_start}..{window_end}")
    warm_price_cache(ticker, window_start, window_end, cache_path=PRICE_CACHE_PATH)
    if benchmark:
        print(f"Priming price cache for benchmark {benchmark}, {window_start}..{window_end}")
        warm_price_cache(benchmark, window_start, window_end, cache_path=PRICE_CACHE_PATH)

    decision_dates = get_trading_days(ticker, window_start, window_end, cache_path=PRICE_CACHE_PATH)
    print(f"{len(decision_dates)} trading days to process")

    scorer = FinBertScorer(model_name=model_name)
    news_client = PolygonNewsClient(config.POLYGON_KEY)
    builder = DatasetBuilder(scorer, news_client)
    store = TrainingExampleStore()

    counts = {}
    built = 0
    successful_dates = []
    for index, decision_date in enumerate(decision_dates, start=1):
        example = builder.build_example(ticker, decision_date, lookback_days, horizon_days, benchmark=benchmark)
        if example is not None:
            store.save(example)
            built += 1
            successful_dates.append(decision_date)
            split = resolve_split(decision_date)
            counts[split] = counts.get(split, 0) + 1

        if index % 25 == 0 or index == len(decision_dates):
            print(f"  ...{index}/{len(decision_dates)} dates processed, {built} examples saved so far")

    # Removes stale rows for any date that used to produce a valid example
    # (from a prior run, under old pipeline logic) but no longer does --
    # otherwise a rebuild silently mixes fresh rows with stale ones.
    store.reconcile(ticker, lookback_days, horizon_days, scorer.model_id, decision_dates, successful_dates, benchmark=benchmark or "")

    print(
        f"\nBuilt {built}/{len(decision_dates)} labeled examples "
        f"({len(decision_dates) - built} skipped -- no scored articles or no price label)."
    )
    for split_name in ("train", "validation", "test"):
        print(f"  {split_name}: {counts.get(split_name, 0)}")


if __name__ == "__main__":
    model_name = sys.argv[1] if len(sys.argv) > 1 else "ProsusAI/finbert"
    lookback_days = int(sys.argv[2]) if len(sys.argv) > 2 else None
    horizon_days = int(sys.argv[3]) if len(sys.argv) > 3 else None
    ticker = sys.argv[4] if len(sys.argv) > 4 else None
    benchmark = sys.argv[5] if len(sys.argv) > 5 else None
    main(ticker=ticker, model_name=model_name, lookback_days=lookback_days, horizon_days=horizon_days, benchmark=benchmark)
