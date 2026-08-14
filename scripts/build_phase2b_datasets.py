"""
Builds and caches phase 2b's combined datasets to JSON, so the trial runner
(scripts/run_phase2b_trials.py) is pure computation over fixed rows.

TRAIN AND VALIDATION ONLY. The sealed test blocks are deliberately never
built here -- not filtered out downstream, not built and ignored, but never
constructed at all (phase_2b_summary.md Section 8, step 8). The cheapest way
to honour "the sealed block stays untouched until a candidate is locked" is
for the rows not to exist while the grid is being run.

Separated from the runner because building is the slow part (price cache
reads plus a FinBERT cache lookup per article) and the 26 trials will be run
more than once as the reporting is shaped -- rebuilding every time would be
pure waste, and worse, would tempt shortcuts.

Run:
    python -m scripts.build_phase2b_datasets
"""

import json
import sys
import time as time_module

import config
from pipeline.combined_dataset import (
    SWING_LOOKBACK_DAYS,
    CombinedDatasetBuilder,
    build_swing_combined_builder,
    swing_decision_dates,
)
from pipeline.decision_dates import phase2b_decision_dates
from pipeline.news_client import PolygonNewsClient
from pipeline.sentiment_scorer import FinBertScorer

TICKERS = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA"]
CALENDAR_TICKER = "AAPL"  # trading-day calendar is shared across the pool
BUILT_BLOCKS = ("train", "validation")  # NOT "test" -- see module docstring

NEXT_DAY_PATH = "data/results/phase2b_next_day_rows.json"
SWING_PATH = "data/results/phase2b_swing_rows.json"


def build_next_day(scorer, news_client):
    builder = CombinedDatasetBuilder(scorer, news_client,
                                     date_blocks=config.PHASE2B_NEXT_DAY_DATE_BLOCKS)
    rows = []
    for block in BUILT_BLOCKS:
        start, end = config.PHASE2B_NEXT_DAY_DATE_BLOCKS[block]
        dates = phase2b_decision_dates(CALENDAR_TICKER, start, end)
        block_rows = builder.build_many(TICKERS, dates, horizon_days=1)
        print(f"  next-day {block:11s} {len(dates):3d} dates -> {len(block_rows):5d} rows",
              flush=True)
        rows.extend(block_rows)
    return rows


def build_swing(scorer, news_client):
    builder = build_swing_combined_builder(scorer, news_client)
    rows = []
    for block in BUILT_BLOCKS:
        dates = swing_decision_dates(CALENDAR_TICKER, block)
        block_rows = builder.build_many(
            TICKERS, dates,
            horizon_days=config.PHASE2B_SWING_HORIZON,
            lookback_days=SWING_LOOKBACK_DAYS)
        print(f"  swing    {block:11s} {len(dates):3d} dates -> {len(block_rows):5d} rows",
              flush=True)
        rows.extend(block_rows)
    return rows


def summarize(name, rows):
    with_sentiment = [r for r in rows if r["has_sentiment"]]
    by_split = {}
    for row in rows:
        by_split.setdefault(row["split"], []).append(row)
    print(f"\n{name}: {len(rows)} rows, {len(with_sentiment)} with sentiment "
          f"({100 * len(with_sentiment) / len(rows):.1f}%)")
    for split in BUILT_BLOCKS:
        split_rows = by_split.get(split, [])
        if not split_rows:
            continue
        kept = [r for r in split_rows if r["has_sentiment"]]
        dates = len({r["decision_date"] for r in kept})
        print(f"  {split:11s} {len(split_rows):5d} rows -> {len(kept):5d} usable "
              f"({100 * len(kept) / len(split_rows):.1f}%), {dates} distinct dates")
    splits = {r["split"] for r in rows}
    assert "test" not in splits, "sealed test rows must never be built"


def main():
    scorer = FinBertScorer(model_name="ProsusAI/finbert")
    news_client = PolygonNewsClient(config.POLYGON_KEY)

    began = time_module.monotonic()
    print("Building next-day dataset (train + validation only)...", flush=True)
    next_day = build_next_day(scorer, news_client)
    print("\nBuilding swing dataset (train + validation only)...", flush=True)
    swing = build_swing(scorer, news_client)

    summarize("NEXT-DAY", next_day)
    summarize("SWING", swing)

    with open(NEXT_DAY_PATH, "w") as handle:
        json.dump(next_day, handle)
    with open(SWING_PATH, "w") as handle:
        json.dump(swing, handle)
    print(f"\nWrote {NEXT_DAY_PATH} and {SWING_PATH} "
          f"in {(time_module.monotonic() - began) / 60:.1f} min.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
