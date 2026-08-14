"""
Step 0 API Spike — test candidate historical-news APIs against the four checks:
  1. Historical depth  — how far back does the free tier actually reach?
  2. Density           — how many articles per window? (thin windows kill you)
  3. Timestamps        — precise, immutable publish times present?
  4. Sentiment sanity  — do the per-article scores look reasonable to a human?

HOW TO USE
  - pip install requests
  - Put your free API key(s) in the CONFIG section below.
  - Set STOCK and the test WINDOW to something you actually care about,
    a year or more in the past (that's the part free tiers tend to paywall).
  - Run:  python -m scripts.api_spike_test
  - Then READ a few of the printed articles yourself and judge the scores.

NOTE: Endpoint URLs / parameter names / response fields below reflect each
provider's documented API as of writing, but these change. If a call fails,
open the provider's current API docs and fix the adapter — the four checks
stay the same regardless.
"""

import os
from datetime import datetime, timezone

import requests

# ----------------------------- CONFIG -------------------------------------
STOCK = "AAPL"          # one liquid, heavily-covered ticker
WINDOW_START = "2021-08-03"   # a specific past window, >1 year back ideally
WINDOW_END   = "2021-08-09"

# From the environment, never hardcoded. All four literals that used to sit
# here were committed to git history and pushed, so they must be revoked at
# each provider rather than just deleted from this file. Export whichever ones
# you actually need; a provider with no key reports a failed request, which is
# also how this harness reports a provider that has stopped working:
#
#     export POLYGON_API_KEY="..."      MARKETAUX_API_KEY="..."
#     export ALPHAVANTAGE_API_KEY="..." FINNHUB_API_KEY="..."
KEYS = {
    "marketaux":     os.environ.get("MARKETAUX_API_KEY", ""),
    "alphavantage":  os.environ.get("ALPHAVANTAGE_API_KEY", ""),
    "finnhub":       os.environ.get("FINNHUB_API_KEY", ""),
    "polygon":       os.environ.get("POLYGON_API_KEY", ""),
}
# --------------------------------------------------------------------------


def report(provider, articles):
    """Common four-check summary. `articles` = list of dicts with keys:
       'time' (datetime), 'title' (str), 'sentiment' (float|None)."""
    print(f"\n===== {provider} =====")
    if not articles:
        print("  NO ARTICLES RETURNED for this window.")
        print("  -> Either the free tier doesn't reach this far back,")
        print("     or coverage for this stock/window is empty. Both matter.")
        return

    times = [a["time"] for a in articles if a["time"]]
    # Check 1 + 2: depth & density
    print(f"  [2] Density: {len(articles)} articles in the window")
    if times:
        print(f"  [1] Oldest article reached: {min(times).isoformat()}")
        print(f"      Newest article:        {max(times).isoformat()}")
    # Check 3: timestamps
    missing = sum(1 for a in articles if not a["time"])
    print(f"  [3] Timestamps: {len(articles) - missing}/{len(articles)} have a "
          f"parseable publish time"
          + ("" if missing == 0 else f"  <-- {missing} MISSING, red flag"))
    # Check 4: eyeball a few
    print("  [4] Sample for human sanity-check (read these, judge the score):")
    for a in articles[:5]:
        s = "n/a" if a["sentiment"] is None else f"{a['sentiment']:+.2f}"
        t = a["time"].isoformat() if a["time"] else "NO TIME"
        print(f"      [{s}] {t}  {a['title'][:80]}")


def test_marketaux():
    try:
        r = requests.get(
            "https://api.marketaux.com/v1/news/all",
            params={
                "api_token": KEYS["marketaux"],
                "symbols": STOCK,
                "published_after": WINDOW_START,
                "published_before": WINDOW_END,
                "language": "en",
                "limit": 100,
            }, timeout=30)
        r.raise_for_status()
        data = r.json().get("data", [])
        articles = []
        for item in data:
            # per-entity sentiment: find the score for OUR ticker
            score = None
            for ent in item.get("entities", []):
                if ent.get("symbol") == STOCK:
                    score = ent.get("sentiment_score")
                    break
            t = None
            if item.get("published_at"):
                t = datetime.fromisoformat(
                    item["published_at"].replace("Z", "+00:00"))
            articles.append({"time": t, "title": item.get("title", ""),
                             "sentiment": score})
        report("Marketaux", articles)
    except Exception as e:
        print(f"\n===== Marketaux =====\n  REQUEST FAILED: {e}")


def test_alphavantage():
    try:
        # AV wants compact timestamps: YYYYMMDDTHHMM
        tf = WINDOW_START.replace("-", "") + "T0000"
        tt = WINDOW_END.replace("-", "") + "T2359"
        r = requests.get(
            "https://www.alphavantage.co/query",
            params={
                "function": "NEWS_SENTIMENT",
                "tickers": STOCK,
                "time_from": tf,
                "time_to": tt,
                "limit": 200,
                "apikey": KEYS["alphavantage"],
            }, timeout=30)
        r.raise_for_status()
        feed = r.json().get("feed", [])
        articles = []
        for item in feed:
            # AV gives an overall score + per-ticker score; grab per-ticker
            score = None
            for ts in item.get("ticker_sentiment", []):
                if ts.get("ticker") == STOCK:
                    score = float(ts.get("ticker_sentiment_score"))
                    break
            t = None
            if item.get("time_published"):
                # format: YYYYMMDDTHHMMSS
                t = datetime.strptime(item["time_published"],
                                      "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
            articles.append({"time": t, "title": item.get("title", ""),
                             "sentiment": score})
        report("Alpha Vantage", articles)
    except Exception as e:
        print(f"\n===== Alpha Vantage =====\n  REQUEST FAILED: {e}")


def test_finnhub():
    try:
        # NOTE: Finnhub company-news free tier historically caps how far back
        # you can go, and this endpoint may NOT include a sentiment score
        # (sentiment can be a separate/paid endpoint). This test still tells
        # you depth + density + timestamps, which is what check 1-3 need.
        r = requests.get(
            "https://finnhub.io/api/v1/company-news",
            params={
                "symbol": STOCK,
                "from": WINDOW_START,
                "to": WINDOW_END,
                "token": KEYS["finnhub"],
            }, timeout=30)
        r.raise_for_status()
        data = r.json()
        articles = []
        for item in data:
            t = None
            if item.get("datetime"):
                t = datetime.fromtimestamp(item["datetime"], tz=timezone.utc)
            articles.append({"time": t, "title": item.get("headline", ""),
                             "sentiment": None})  # no native score here
        report("Finnhub", articles)
    except Exception as e:
        print(f"\n===== Finnhub =====\n  REQUEST FAILED: {e}")


def test_polygon():
    try:
        # Polygon's /v2/reference/news endpoint filters by ticker and a
        # published_utc date range. Sentiment isn't native on this endpoint
        # on the free "Basic" tier for most plans (it lives in the paid
        # Benzinga-powered "insights" feed) -- so this mainly answers
        # checks 1-3 (depth/density/timestamps); read the articles yourself
        # for check 4, or plug your own FinBERT scoring on top.
        r = requests.get(
            "https://api.polygon.io/v2/reference/news",
            params={
                "ticker": STOCK,
                "published_utc.gte": WINDOW_START,
                "published_utc.lte": WINDOW_END,
                "limit": 100,
                "apiKey": KEYS["polygon"],
            }, timeout=30)
        r.raise_for_status()
        results = r.json().get("results", [])
        articles = []
        for item in results:
            # Some responses include an "insights" list with per-ticker
            # sentiment (e.g. "positive"/"negative"/"neutral") on plans that
            # have it enabled -- grab it if present, else None.
            score = None
            for ins in item.get("insights", []):
                if ins.get("ticker") == STOCK and ins.get("sentiment"):
                    label = ins["sentiment"].lower()
                    score = {"positive": 1.0, "neutral": 0.0,
                             "negative": -1.0}.get(label)
                    break
            t = None
            if item.get("published_utc"):
                t = datetime.fromisoformat(
                    item["published_utc"].replace("Z", "+00:00"))
            articles.append({"time": t, "title": item.get("title", ""),
                             "sentiment": score})
        report("Polygon.io", articles)
    except Exception as e:
        print(f"\n===== Polygon.io =====\n  REQUEST FAILED: {e}")


PROVIDERS = {
    "marketaux": test_marketaux,
    "alphavantage": test_alphavantage,
    "finnhub": test_finnhub,
    "polygon": test_polygon,
}


def main():
    # Window/ticker are CLI args rather than the edit-the-constants ritual the
    # original spike used -- phase 2b re-runs this against several windows in
    # one sitting (phase_2b_summary.md's provider question), and hand-editing
    # constants between runs is how you end up reporting two providers measured
    # on different windows. The module globals stay the defaults so an
    # argument-less run reproduces the original phase 1 spike exactly.
    global STOCK, WINDOW_START, WINDOW_END

    import argparse
    parser = argparse.ArgumentParser(description="Step-0 news API spike.")
    parser.add_argument("--stock", default=STOCK)
    parser.add_argument("--start", default=WINDOW_START)
    parser.add_argument("--end", default=WINDOW_END)
    parser.add_argument("--providers", default="ALL",
                        help="comma-separated: " + ",".join(PROVIDERS) + ", or ALL")
    args = parser.parse_args()

    STOCK, WINDOW_START, WINDOW_END = args.stock, args.start, args.end
    names = (list(PROVIDERS) if args.providers.strip().upper() == "ALL"
             else [p.strip().lower() for p in args.providers.split(",") if p.strip()])

    print(f"Testing news APIs for {STOCK}, window {WINDOW_START} .. {WINDOW_END}")
    for name in names:
        if name not in PROVIDERS:
            print(f"\n===== {name} =====\n  UNKNOWN PROVIDER")
            continue
        PROVIDERS[name]()

    print("\nDone. Now: (a) compare oldest-date-reached across providers,")
    print("(b) check density is enough to avoid thin windows,")
    print("(c) confirm timestamps are present + precise, and")
    print("(d) READ the sampled articles and judge whether scores make sense.")


if __name__ == "__main__":
    main()