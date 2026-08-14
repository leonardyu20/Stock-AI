"""
Event study: does an article's sentiment relate to the price move around it?

PRE-REGISTRATION. This docstring was written and committed BEFORE the script
was run for the first time. The hypotheses, windows, metrics and exclusions
below are fixed in advance; anything added after seeing output is a new
analysis and must say so.

WHY THIS, AFTER PHASE 2B'S NULL. Phase 2b ran 26 trials and cleared none, but
only 13 were informative, and those had ~55 distinct dates per fold against a
6.7pp standard error -- a design that returns a null whether or not an edge
exists. Before running any more models, this asks the prior question directly,
on the mechanism's own terms, using an estimator that does not throw away the
information the classifier discarded.

THE TWO QUESTIONS, WHICH PHASE 1/2A/2B COULD NOT SEPARATE:

  Q1 (validity, NOT tradeable) -- does sentiment relate to the move that
     CONTAINS the article? For an article published after the close and
     before the next open, that is the overnight return
     close(D-1) -> open(D). This window contains the publication, so it is
     not a trading signal; it asks whether FinBERT's score measures anything
     price-relevant at all.

  Q2 (predictive, tradeable) -- does sentiment relate to the move strictly
     AFTER the first moment you could have acted? For the same article that
     is open(D) -> close(D): you read the article overnight, you trade at the
     open, you hold to the close.

Separating these separates two failure modes the whole project has been unable
to tell apart. Q1 null => the sentiment measurement carries no price-relevant
information, and no model built on it can work. Q1 positive with Q2 null =>
the sentiment is real but already in the price by the open, which is what an
efficient market looks like and is a different (and more interesting) finding
than "sentiment is noise".

WHY THIS HAS MORE POWER THAN 2B'S CLASSIFIERS, despite the same underlying
data. Not from pretending articles are independent -- they cluster by
ticker-day, and the clustered estimate is reported alongside precisely so that
inflated-n claims are visible. The gain is three specific things that each
cost real power in 2b:
  1. the CONTINUOUS return is used, not a thresholded up/down label;
  2. there is no always-up baseline, whose own rate swung ~10pp between folds;
  3. events are aligned on publication time, so a market-moving article is no
     longer averaged with ten routine ones across a 2-day window.

EVENT DEFINITION. One event per (article, ticker) pair surviving phase 1's
strict relevance rule, scored by ProsusAI/finbert (phase 1's locked model).
Events are classified by publication time relative to the session clock:
  - AFTER-HOURS (primary): published between close(D-1) and open(D). Both Q1
    and Q2 are cleanly defined, per above.
  - INTRADAY (secondary): published between open(D-1) and close(D-1). Q1 is
    not cleanly measurable from daily bars (the containing move is partly
    before publication), so only Q2 is reported, anchored at the first
    tradeable point after publication: close(D-1) -> close(D).

METRICS, fixed in advance: Pearson and Spearman correlation between sentiment
and return, with 95% CIs via the Fisher transform; mean return by sentiment
sign; and a long-short spread (top minus bottom sentiment quintile). Reported
twice -- once per event, and once aggregated to (ticker, session) so the
clustered, conservative n is always visible next to the event-level one.

EXCLUSIONS, fixed in advance:
  - Both tracks' SEALED TEST BLOCKS (next-day 2024-04-01..2024-07-31, swing
    2026-01-01..2026-08-13). Phase 2b has no locked candidate, so those blocks
    remain untouched -- "not even to just check" (Section 8, step 8).
  - config.EARLY_CLOSE_DATES, where the 16:00 close assumption is wrong.

Run:
    python -m scripts.news_event_study
"""

import json
import math
import sys
from datetime import datetime, time, timedelta

from scipy import stats

import config
import database
from pipeline.relevance import filter_relevant_articles
from prices.cache import _download_daily
from prices.labels import MARKET_CLOSE, MARKET_TZ

TICKERS = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA"]
MODEL_ID = "ProsusAI/finbert"
MARKET_OPEN = time(9, 30)

RANGE_START = "2022-07-01"
RANGE_END = "2025-12-31"
SEALED_BLOCKS = [
    ("2024-04-01", "2024-07-31"),   # next-day sealed test
    ("2026-01-01", "2026-08-13"),   # swing sealed test
]
OUTPUT_PATH = "data/results/news_event_study.json"


def is_sealed(date_iso):
    return any(start <= date_iso <= end for start, end in SEALED_BLOCKS)


def load_scored_articles():
    """Articles with a FinBERT score, in range, as dicts the relevance filter
    understands."""
    conn = database.connect()
    rows = conn.execute(
        "SELECT a.id, a.time, a.title, a.description, a.tickers, s.score "
        "FROM articles a JOIN sentiment_scores s ON s.article_id = a.id "
        "WHERE s.model_id = ? AND a.time IS NOT NULL AND a.tickers IS NOT NULL "
        "AND a.time >= ? AND a.time < ?",
        (MODEL_ID, RANGE_START, RANGE_END + "T23:59:59"),
    ).fetchall()

    articles = []
    for row in rows:
        published = datetime.fromisoformat(row["time"])
        articles.append({
            "id": row["id"],
            "time": published,
            "title": row["title"] or "",
            "description": row["description"] or "",
            "tickers": json.loads(row["tickers"]),
            "sentiment": row["score"],
        })
    return articles


def session_frames():
    """Per ticker: ordered sessions with open/close prices and their market-time
    open/close instants."""
    frames = {}
    for ticker in TICKERS:
        frame = _download_daily(ticker, datetime.fromisoformat(RANGE_START).date(),
                                datetime.fromisoformat(RANGE_END).date())
        sessions = []
        for session_date, row in frame.iterrows():
            iso = session_date.isoformat()
            if is_sealed(iso) or iso in config.EARLY_CLOSE_DATES:
                continue
            sessions.append({
                "date": iso,
                "open": float(row["Open"]),
                "close": float(row["Close"]),
                "open_dt": datetime.combine(session_date, MARKET_OPEN, tzinfo=MARKET_TZ),
                "close_dt": datetime.combine(session_date, MARKET_CLOSE, tzinfo=MARKET_TZ),
            })
        frames[ticker] = sessions
    return frames


def build_events(articles, frames):
    """One event per (article, ticker), classified after-hours vs intraday."""
    events = []
    for ticker in TICKERS:
        sessions = frames[ticker]
        if not sessions:
            continue
        relevant = filter_relevant_articles(articles, ticker)
        open_times = [s["open_dt"] for s in sessions]

        for article in relevant:
            published = article["time"].astimezone(MARKET_TZ)
            # First session whose OPEN is strictly after publication.
            index = _first_index_after(open_times, published)
            if index is None or index == 0:
                continue
            current, previous = sessions[index], sessions[index - 1]
            # Consecutive-session check: a gap means the intervening sessions
            # were excluded (sealed/early-close), so the windows would span a
            # hole and are not comparable.
            if not _is_next_session(previous["date"], current["date"]):
                continue

            if published > previous["close_dt"]:
                kind = "after_hours"
                reaction = current["open"] / previous["close"] - 1.0
                tradeable = current["close"] / current["open"] - 1.0
                session = current["date"]
            elif published >= previous["open_dt"]:
                kind = "intraday"
                reaction = None
                tradeable = current["close"] / previous["close"] - 1.0
                session = previous["date"]
            else:
                continue

            events.append({
                "ticker": ticker, "article_id": article["id"], "kind": kind,
                "session": session, "sentiment": article["sentiment"],
                "reaction_return": reaction, "tradeable_return": tradeable,
            })
    return events


def _first_index_after(sorted_times, moment):
    low, high = 0, len(sorted_times)
    while low < high:
        middle = (low + high) // 2
        if sorted_times[middle] > moment:
            high = middle
        else:
            low = middle + 1
    return low if low < len(sorted_times) else None


def _is_next_session(previous_iso, current_iso):
    """True if no *excluded* session sits between the two (a weekend/holiday
    gap is fine; a removed sealed or early-close session is not)."""
    previous = datetime.fromisoformat(previous_iso).date()
    current = datetime.fromisoformat(current_iso).date()
    for offset in range(1, (current - previous).days):
        between = (previous + timedelta(days=offset)).isoformat()
        if is_sealed(between) or between in config.EARLY_CLOSE_DATES:
            return False
    return True


def correlations(xs, ys):
    if len(xs) < 10:
        return None
    pearson = stats.pearsonr(xs, ys)
    spearman = stats.spearmanr(xs, ys)
    low, high = _fisher_ci(pearson.statistic, len(xs))
    return {
        "n": len(xs),
        "pearson": pearson.statistic, "pearson_p": pearson.pvalue,
        "pearson_ci": [low, high],
        "spearman": spearman.statistic, "spearman_p": spearman.pvalue,
    }


def _fisher_ci(r, n, confidence=1.96):
    if abs(r) >= 1 or n <= 3:
        return [float("nan"), float("nan")]
    z = 0.5 * math.log((1 + r) / (1 - r))
    half = confidence / math.sqrt(n - 3)
    return [math.tanh(z - half), math.tanh(z + half)]


def quintile_spread(pairs):
    """Mean return of the top sentiment quintile minus the bottom."""
    if len(pairs) < 25:
        return None
    ordered = sorted(pairs)
    size = len(ordered) // 5
    bottom = [value for _, value in ordered[:size]]
    top = [value for _, value in ordered[-size:]]
    return {
        "bottom_mean": sum(bottom) / len(bottom),
        "top_mean": sum(top) / len(top),
        "spread": sum(top) / len(top) - sum(bottom) / len(bottom),
        "per_bucket_n": size,
    }


def sign_means(pairs):
    negative = [value for sentiment, value in pairs if sentiment < 0]
    positive = [value for sentiment, value in pairs if sentiment > 0]
    out = {"n_negative": len(negative), "n_positive": len(positive)}
    if negative:
        out["mean_return_negative"] = sum(negative) / len(negative)
    if positive:
        out["mean_return_positive"] = sum(positive) / len(positive)
    if negative and positive:
        out["difference"] = out["mean_return_positive"] - out["mean_return_negative"]
    return out


def cluster_by_session(events, return_key):
    """Aggregate to (ticker, session): mean sentiment vs that window's return.

    The conservative view. Articles on the same ticker-day share the same
    price move, so treating them as independent observations overstates n --
    exactly the distinct-date-vs-row-count lesson guardrail 8 already encodes.
    """
    buckets = {}
    for event in events:
        if event[return_key] is None:
            continue
        key = (event["ticker"], event["session"])
        bucket = buckets.setdefault(key, {"sentiments": [], "return": event[return_key]})
        bucket["sentiments"].append(event["sentiment"])
    return [(sum(b["sentiments"]) / len(b["sentiments"]), b["return"])
            for b in buckets.values()]


def analyse(label, events, return_key):
    pairs = [(e["sentiment"], e[return_key]) for e in events if e[return_key] is not None]
    if not pairs:
        return None
    event_level = correlations([s for s, _ in pairs], [r for _, r in pairs])
    clustered_pairs = cluster_by_session(events, return_key)
    clustered = correlations([s for s, _ in clustered_pairs],
                             [r for _, r in clustered_pairs])
    return {
        "label": label,
        "event_level": event_level,
        "clustered": clustered,
        "sign_means": sign_means(pairs),
        "quintile_spread": quintile_spread(pairs),
        "clustered_quintile_spread": quintile_spread(clustered_pairs),
    }


def print_block(result):
    if result is None:
        print("  (no events)")
        return
    for name in ("event_level", "clustered"):
        stat = result[name]
        if stat is None:
            print(f"  {name:13s} insufficient n")
            continue
        low, high = stat["pearson_ci"]
        print(f"  {name:13s} n={stat['n']:6d}  pearson={stat['pearson']:+.4f} "
              f"[{low:+.4f}, {high:+.4f}] p={stat['pearson_p']:.3g}   "
              f"spearman={stat['spearman']:+.4f} p={stat['spearman_p']:.3g}")
    signs = result["sign_means"]
    if "difference" in signs:
        print(f"  sign split    positive-sentiment mean {signs['mean_return_positive']:+.5f} "
              f"(n={signs['n_positive']})  negative {signs['mean_return_negative']:+.5f} "
              f"(n={signs['n_negative']})  diff {signs['difference']:+.5f}")
    for key, name in (("quintile_spread", "Q5-Q1 event"), ("clustered_quintile_spread", "Q5-Q1 clustered")):
        spread = result[key]
        if spread:
            print(f"  {name:15s} top {spread['top_mean']:+.5f}  bottom "
                  f"{spread['bottom_mean']:+.5f}  spread {spread['spread']:+.5f} "
                  f"(n={spread['per_bucket_n']}/bucket)")


def main():
    print("Loading scored articles...", flush=True)
    articles = load_scored_articles()
    print(f"  {len(articles)} scored articles in {RANGE_START}..{RANGE_END}")
    print("Loading price sessions (sealed blocks and early closes excluded)...", flush=True)
    frames = session_frames()

    events = build_events(articles, frames)
    after_hours = [e for e in events if e["kind"] == "after_hours"]
    intraday = [e for e in events if e["kind"] == "intraday"]
    print(f"  {len(events)} events: {len(after_hours)} after-hours, "
          f"{len(intraday)} intraday\n")

    results = {}
    print("=" * 96)
    print("Q1 -- VALIDITY (not tradeable): sentiment vs the overnight move CONTAINING the article")
    print("=" * 96)
    results["q1_reaction"] = analyse("q1_reaction", after_hours, "reaction_return")
    print_block(results["q1_reaction"])

    print("\n" + "=" * 96)
    print("Q2 -- PREDICTIVE (tradeable): sentiment vs open->close, strictly after the first tradeable moment")
    print("=" * 96)
    results["q2_after_hours"] = analyse("q2_after_hours", after_hours, "tradeable_return")
    print_block(results["q2_after_hours"])

    print("\n" + "-" * 96)
    print("Secondary -- intraday-published articles, tradeable close->close")
    print("-" * 96)
    results["q2_intraday"] = analyse("q2_intraday", intraday, "tradeable_return")
    print_block(results["q2_intraday"])

    results["counts"] = {"articles": len(articles), "events": len(events),
                         "after_hours": len(after_hours), "intraday": len(intraday)}
    with open(OUTPUT_PATH, "w") as handle:
        json.dump(results, handle, indent=2, default=float)
    print(f"\nWrote {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
