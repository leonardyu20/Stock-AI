"""
Phase 2b, Section 6 step 1 / Section 8 step 1: reconfirm Polygon's current
oldest-reachable news date, per Big-Seven ticker.

WHY THIS EXISTS. Phase 1's Step-0 spike (scripts/api_spike_test.py) found
"~5 years of history on the tier tested" -- but that check is over a year
old and Polygon's historical depth for a given tier isn't guaranteed
static. phase_2b_summary.md gates its whole date-block decision on this
number: a combined quant+sentiment dataset can't be trained on a period
with no news coverage at all, so the usable train/validation range is
bounded by whichever modality's history is shorter (guardrail 16). This
script produces that bound and nothing else -- it makes no decision, it
just reports what the API actually reaches today.

WHY IT BYPASSES PolygonNewsClient. Two specific reasons, neither of them
"the client is inconvenient":
  1. Finding the OLDEST article needs `sort=published_utc&order=asc`, which
     the client doesn't send. Without ascending sort this would take a
     binary search over date windows -- many calls per ticker instead of
     one, straight into the rate limit.
  2. The client's fetch() calls ArticleCache.record_fetch(), which records
     the queried window as verified-fetched coverage. Probing with a
     decades-wide window would stamp that entire span into the ledger, and
     multi mode would then treat 2003-2026 as "already fetched, 3 articles"
     instead of a cache miss. That's a silent data-integrity hazard, not a
     cosmetic one.
So this probe hits the endpoint directly and writes nothing to pipeline.db.

RATE LIMIT. Polygon's tier here allows 5 requests/minute. This script makes
exactly one request per ticker (7 total) and sleeps PROBE_DELAY_SECONDS
between them, staying at ~4/min. Do not lower the delay.

READING THE OUTPUT. The number that gates Section 4 is not the earliest
oldest-date across tickers -- it's the LATEST of the seven oldest dates,
i.e. the first date on which all seven tickers have news coverage
simultaneously. A pooled Big-Seven dataset can't start before that.

Run:
    python -m scripts.verify_news_history_depth
"""

import time as time_module
from datetime import datetime, timezone

import requests

import config
from pipeline.news_client import POLYGON_NEWS_URL

TICKERS = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA"]

# Deliberately far older than any plausible tier ceiling -- the point is to
# let the API's own limit be what truncates the result, not our query.
PROBE_FLOOR = "2000-01-01T00:00:00Z"
# One request per ticker, 15s apart: 7 calls over ~90s, ~4/min against a
# 5/min limit. See RATE LIMIT above.
PROBE_DELAY_SECONDS = 15.0
# The oldest articles, ascending. Enough to also show how thin coverage is
# at the very start of the reachable range, at no extra request cost.
PROBE_LIMIT = 50
# If the "oldest" article comes back this recent, ascending sort almost
# certainly didn't apply and we're looking at the newest page instead --
# report it as unreliable rather than locking a date block on it.
SORT_SANITY_DAYS = 365


def probe_oldest(ticker):
    """One live request. Returns a result dict; never raises for API errors."""
    params = {
        "ticker": ticker,
        "published_utc.gte": PROBE_FLOOR,
        "sort": "published_utc",
        "order": "asc",
        "limit": PROBE_LIMIT,
        "apiKey": config.POLYGON_KEY,
    }
    try:
        r = requests.get(POLYGON_NEWS_URL, params=params, timeout=30)
    except requests.RequestException as exc:
        return {"ticker": ticker, "error": f"request failed: {exc}"}

    if r.status_code != 200:
        # A 403 here is itself a finding: the tier refused the range rather
        # than silently truncating it.
        return {"ticker": ticker, "error": f"HTTP {r.status_code}: {r.text[:200]}"}

    results = r.json().get("results", [])
    times = []
    missing_timestamps = 0
    for item in results:
        raw = item.get("published_utc")
        if not raw:
            missing_timestamps += 1
            continue
        times.append(datetime.fromisoformat(raw.replace("Z", "+00:00")))

    if not times:
        return {
            "ticker": ticker,
            "error": f"no parseable timestamps in {len(results)} results",
        }

    return {
        "ticker": ticker,
        "oldest": min(times),
        "newest_of_page": max(times),
        "count": len(results),
        "missing_timestamps": missing_timestamps,
    }


def main():
    now = datetime.now(timezone.utc)
    print(f"Probing Polygon news depth for {len(TICKERS)} tickers "
          f"(1 request each, {PROBE_DELAY_SECONDS:.0f}s apart, ~4/min).")
    print(f"Probe floor: {PROBE_FLOOR}   As of: {now.date().isoformat()}\n")

    results = []
    for i, ticker in enumerate(TICKERS):
        if i:
            time_module.sleep(PROBE_DELAY_SECONDS)
        result = probe_oldest(ticker)
        results.append(result)

        if "error" in result:
            print(f"  {ticker:6s} ERROR: {result['error']}")
            continue

        years = (now - result["oldest"]).days / 365.25
        print(f"  {ticker:6s} oldest reachable: {result['oldest'].isoformat()}"
              f"  ({years:.2f} years back)")
        print(f"         {result['count']} oldest articles span "
              f"{result['oldest'].date()} .. {result['newest_of_page'].date()}")
        if result["missing_timestamps"]:
            print(f"         WARNING: {result['missing_timestamps']} article(s) "
                  f"missing a publish timestamp")

    ok = [r for r in results if "error" not in r]
    failed = [r for r in results if "error" in r]

    print("\n" + "=" * 68)
    print("SUMMARY")
    print("=" * 68)

    if failed:
        print(f"{len(failed)} ticker(s) failed to probe: "
              f"{', '.join(r['ticker'] for r in failed)}")
        print("Do NOT lock a date block until every ticker has answered.")
    if not ok:
        print("No usable results.")
        return

    earliest = min(ok, key=lambda r: r["oldest"])
    binding = max(ok, key=lambda r: r["oldest"])

    print(f"Earliest any ticker reaches:  {earliest['oldest'].date()} "
          f"({earliest['ticker']})")
    print(f"Latest of the oldest dates:   {binding['oldest'].date()} "
          f"({binding['ticker']})  <-- BINDING CONSTRAINT")
    print("\nA pooled Big-Seven combined dataset cannot start before the "
          "binding date\nabove -- that is the first date all seven tickers "
          "have news coverage.")

    span_years = (now - binding["oldest"]).days / 365.25
    print(f"Usable pooled news history: {span_years:.2f} years "
          f"({binding['oldest'].date()} .. {now.date()})")

    if (now - binding["oldest"]).days < SORT_SANITY_DAYS:
        print("\nSORT SANITY CHECK FAILED: the 'oldest' articles came back "
              "under a year old.")
        print("Ascending sort likely did not apply, so these are probably the "
              "NEWEST\narticles, not the oldest. Treat every number above as "
              "unreliable and verify\nPolygon's current sort/order parameter "
              "names before locking anything.")

    print("\nphase 1 recorded '~5 years of history on the tier tested' "
          "(phase_1_summary.md\nSection 3). Compare against the binding date "
          "above; if it has moved, record the\nnew number in "
          "phase_2b_summary.md Section 4 before locking the split.")
    print("\nThis script decides nothing and writes nothing to pipeline.db.")


if __name__ == "__main__":
    main()
