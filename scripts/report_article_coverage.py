"""
Per-ticker, per-month article coverage over phase 2b's range, read entirely
from pipeline.db -- no API calls.

WHY THIS EXISTS. scripts/verify_news_density.py answered "is this window dense
enough" one live request at a time, which is the right tool before you own the
data and the wrong one after. Once scripts/backfill_phase2b_articles.py has
stored the range, the same question is answerable locally and exhaustively, so
the coverage map costs nothing to (re)compute.

WHAT IT'S LOOKING FOR. META's Feb-May 2022 hole proved coverage gaps are
per-ticker and non-monotonic in time -- META had zero articles across a span
where four other tickers were at 100% density. So a single verified boundary
date does not certify the interior. This prints every ticker-month in the
range so a hole anywhere shows up, including in the sealed-test-block era
that no probe has examined.

It reuses verify_news_density.measure() deliberately rather than
reimplementing the calculation: the numbers here must be directly comparable
to the probe's, and the only difference should be where the articles came
from (cache instead of HTTP). saturated=False because a cache read has no
page limit -- everything stored for the window is returned.

Coverage-ledger caveat: a month with no ledger entry prints as "not fetched"
rather than 0%, since ArticleCache deliberately distinguishes never-fetched
from fetched-and-empty. Those two must never be conflated -- one is a to-do,
the other is a real property of the data.

Run:
    python -m scripts.report_article_coverage
    python -m scripts.report_article_coverage --tickers META --start 2022-01-01
"""

import argparse
import sys
from datetime import date

import config
from pipeline.article_cache import ArticleCache
from scripts.backfill_phase2b_articles import RANGE_START, TICKERS, month_chunks
from scripts.verify_news_density import PHASE1_MEAN_RELEVANT_PER_DAY, measure

# Below this mean-relevant-articles-per-window, a month is flagged: phase 1's
# own usable era ran at ~8.7, and its conclusions are the comparison point.
THIN_MEAN_THRESHOLD = 4.0
# A month with any empty windows can still be usable, but a month with many
# is the META-hole pattern and should be seen, not averaged away.
THIN_NON_EMPTY_THRESHOLD = 0.90


def main(tickers, start, end, lookback_days, months_per_chunk):
    # measure() reads config.LOOKBACK_DAYS live, so setting it here is how a
    # swing-scale window gets measured -- the same mechanism GridSearchRunner
    # uses to sweep it, and the reason config.py insists on live attribute
    # lookups instead of import-time copies.
    config.LOOKBACK_DAYS = lookback_days

    cache = ArticleCache()
    chunks = month_chunks(start, end, months_per_chunk=months_per_chunk)

    print(f"Article coverage from pipeline.db, {start} .. {end} "
          f"({config.LOOKBACK_DAYS}-day windows, {months_per_chunk}-month chunks, "
          f"no API calls)")
    if lookback_days > 1:
        # measure() drops days whose lookback reaches before the chunk start,
        # since those windows are only partly observed by this chunk's read.
        print(f"Note: the first ~{lookback_days} days of each chunk are not "
              f"scored (partly-observed windows).")
    print(f"Flagging months below {THIN_NON_EMPTY_THRESHOLD:.0%} non-empty or "
          f"mean < {THIN_MEAN_THRESHOLD} (phase 1's era: "
          f"~{PHASE1_MEAN_RELEVANT_PER_DAY})\n")

    flagged, missing = [], []
    for ticker in tickers:
        print(f"{ticker}")
        for chunk_start, chunk_end in chunks:
            label = chunk_start[:7]
            articles = cache.get_window(ticker, chunk_start, chunk_end)
            if articles is None:
                print(f"  {label}  not fetched")
                missing.append((ticker, label))
                continue

            m = measure(ticker, chunk_start, chunk_end, articles, saturated=False)
            frac = m["non_empty_fraction"]
            mean = m["mean_per_day"]
            frac_text = "n/a" if frac is None else f"{frac * 100:5.1f}%"
            mean_text = "n/a" if mean is None else f"{mean:5.1f}"

            thin = (frac is not None and frac < THIN_NON_EMPTY_THRESHOLD) or \
                   (mean is not None and mean < THIN_MEAN_THRESHOLD)
            marker = "  <-- THIN" if thin else ""
            print(f"  {label}  non-empty {frac_text}  mean {mean_text}  "
                  f"({m['relevant']:4d} relevant / {m['raw']:4d} raw){marker}")
            if thin:
                flagged.append((ticker, label, frac, mean))

    print("\n" + "=" * 68)
    print("SUMMARY")
    print("=" * 68)
    if missing:
        print(f"{len(missing)} ticker-month(s) not fetched yet -- run "
              f"scripts.backfill_phase2b_articles:")
        for ticker, label in missing[:20]:
            print(f"  {ticker} {label}")
        if len(missing) > 20:
            print(f"  ... and {len(missing) - 20} more")

    if not flagged:
        print("No thin ticker-months in range. Coverage is usable throughout, "
              "so the range\nitself imposes no further constraint on the "
              "date-block split.")
    else:
        print(f"{len(flagged)} thin ticker-month(s) -- each is a stretch where "
              f"that ticker's rows\nwould carry weak or absent sentiment "
              f"features while other tickers look fine:")
        for ticker, label, frac, mean in flagged:
            frac_text = "n/a" if frac is None else f"{frac * 100:.1f}%"
            mean_text = "n/a" if mean is None else f"{mean:.1f}"
            print(f"  {ticker} {label}: non-empty {frac_text}, mean {mean_text}")
        print("\nDecide these deliberately before building the combined "
              "dataset: either move the\nrange, or handle the gap explicitly. "
              "Do not let a pooled fold average over them\nsilently "
              "(guardrail 14).")
    return 0


def parse_args():
    parser = argparse.ArgumentParser(description="Local article coverage report.")
    parser.add_argument("--tickers", default="ALL")
    parser.add_argument("--start", default=RANGE_START)
    parser.add_argument("--end", default=date.today().isoformat())
    parser.add_argument("--lookback", type=int, default=config.LOOKBACK_DAYS,
                        help="news-window lookback in days (2 = next-day track, "
                             "5/10/20 = swing grid)")
    parser.add_argument("--chunk-months", type=int, default=1,
                        help="months per reported row; use wider chunks for "
                             "swing lookbacks so most days stay scoreable")
    args = parser.parse_args()

    tickers = TICKERS if args.tickers.strip().upper() == "ALL" else [
        t.strip().upper() for t in args.tickers.split(",") if t.strip()
    ]
    return (tickers, date.fromisoformat(args.start), date.fromisoformat(args.end),
            args.lookback, args.chunk_months)


if __name__ == "__main__":
    sys.exit(main(*parse_args()))
