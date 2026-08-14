"""
Pre-warm the FinBERT score cache for every article phase 2b will need.

WHY SEPARATELY, when DatasetBuilder scores lazily anyway. Scoring is the
compute pole of this phase (~20k articles), and doing it inside the first
dataset build would mean a long opaque run where a crash halfway loses
nothing but tells you nothing either. Run here, it is resumable, reportable,
and finished before any builder starts -- after this, building a combined
dataset is pure cache reads and arithmetic.

WHAT IT SCORES. Every article in the union of both tracks' locked ranges
(2022-07-01..2026-08-13) that survives filter_relevant_articles for a given
ticker. Deliberately NOT deduped first, unlike the production path: dedup is
a per-window operation (dedupe_articles keys on (date, normalized title) in
the article list handed to one decision date), and an article dropped as a
duplicate in one window can be the surviving copy in another. Scoring is
cached by (article_id, model_id), so scoring a few extra articles costs one
forward pass each and nothing thereafter, while missing one would force a
lazy scoring call mid-build. Over-covering is the cheap direction.

MODEL. ProsusAI/finbert -- phase 1's locked choice (its Section 3). The
fine-tuned checkpoint scores into the same cache under its own model_id and
is not used here: phase 1 found it a better classifier that didn't help
downstream, and reopening that is not in 2b's scope.

Run (long; safe to background, and safe to re-run -- cached scores are
skipped on lookup):
    python -m scripts.score_phase2b_articles
    python -m scripts.score_phase2b_articles --tickers AAPL --limit 500
"""

import argparse
import sys
import time as time_module
from datetime import date

import config
from pipeline.article_cache import ArticleCache
from pipeline.relevance import filter_relevant_articles
from pipeline.sentiment_scorer import FinBertScorer
from scripts.backfill_phase2b_articles import RANGE_START, TICKERS, month_chunks

PROGRESS_EVERY = 250


def collect_articles(cache, ticker, start, end):
    """Relevant articles for one ticker over [start, end], read month by month.

    Monthly reads match the coverage ledger's own granularity, so a range that
    is only partly fetched still yields what exists instead of returning None
    for the whole span (ArticleCache.get_window is all-or-nothing per call).
    """
    by_id, missing = {}, []
    for chunk_start, chunk_end in month_chunks(start, end):
        articles = cache.get_window(ticker, chunk_start, chunk_end)
        if articles is None:
            missing.append(chunk_start[:7])
            continue
        for article in filter_relevant_articles(articles, ticker):
            if article.get("id"):
                by_id[article["id"]] = article
    return list(by_id.values()), missing


def main(tickers, start, end, limit):
    cache = ArticleCache()
    scorer = FinBertScorer(model_name="ProsusAI/finbert")

    print(f"Pre-warming FinBERT scores ({scorer.model_id})")
    print(f"Range: {start} .. {end}   Tickers: {', '.join(tickers)}\n")

    pending, seen_ids = [], set()
    for ticker in tickers:
        articles, missing = collect_articles(cache, ticker, start, end)
        fresh = [a for a in articles if a["id"] not in seen_ids]
        seen_ids.update(a["id"] for a in fresh)
        pending.extend(fresh)
        note = f"  ({len(missing)} month(s) not fetched: {', '.join(missing[:3])}...)" if missing else ""
        print(f"  {ticker:6s} {len(articles):6d} relevant, {len(fresh):6d} new to this run{note}")

    if limit:
        pending = pending[:limit]
    print(f"\n{len(pending)} distinct articles to score "
          f"(already-cached ones are skipped on lookup).\n")

    began = time_module.monotonic()
    scored = 0
    for index, article in enumerate(pending, start=1):
        scorer.score_article(article)
        scored += 1
        if index % PROGRESS_EVERY == 0 or index == len(pending):
            elapsed = time_module.monotonic() - began
            rate = index / elapsed if elapsed else 0
            remaining = (len(pending) - index) / rate if rate else 0
            print(f"  [{index}/{len(pending)}] {rate:.1f}/s, "
                  f"~{remaining / 60:.0f} min left", flush=True)

    print(f"\nDone. {scored} article(s) passed through the scorer "
          f"in {(time_module.monotonic() - began) / 60:.1f} min.")
    print("Cached scores are keyed by (article_id, model_id), so re-running "
          "is cheap.")
    return 0


def parse_args():
    parser = argparse.ArgumentParser(description="Pre-warm FinBERT scores for phase 2b.")
    parser.add_argument("--tickers", default="ALL")
    parser.add_argument("--start", default=RANGE_START)
    parser.add_argument("--end", default=config.PHASE2B_SWING_DATE_BLOCKS["test"][1])
    parser.add_argument("--limit", type=int, default=None,
                        help="score at most this many articles (smoke test)")
    args = parser.parse_args()

    tickers = TICKERS if args.tickers.strip().upper() == "ALL" else [
        t.strip().upper() for t in args.tickers.split(",") if t.strip()
    ]
    return (tickers, date.fromisoformat(args.start), date.fromisoformat(args.end),
            args.limit)


if __name__ == "__main__":
    sys.exit(main(*parse_args()))
