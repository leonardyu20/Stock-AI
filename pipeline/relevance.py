"""
Filters articles to ones actually about the ticker, not just mentioning it.

Strict rule: keep an article only if Polygon's own `tickers` tag (captured
by news_client.py's _parse_articles) includes the target ticker plus at most
`max_other_tickers` (default 1) other tickers -- regardless of title. This
screens out vague multi-company roundups (e.g. a "Big Tech earnings this
week" piece tagged with five-plus tickers) that a title match alone can't
distinguish from genuine single/dual-company news.

A looser variant was tried and rejected: also rescuing articles tagged with
up to 3 other tickers *when the title also names the company*. That did
recover coverage (0 zero-article decision dates instead of 9, ~10.8 mean
articles/day instead of ~8.7), but measurably hurt Stage 3 accuracy on the
locked validation split (XGBoost 49.39% vs. 54.27% under the strict rule,
both below the 54.27% always-up baseline -- see phase_1_summary.md's
ticker-filtering session). The extra recovered articles were, on net, noise
rather than signal, so the strict rule was kept despite the 9 resulting
zero-article decision dates (Section 7's Phase 4 precedent: skip a thin/empty
window rather than force a weak signal into it).

Every article cached before the `tickers` field was captured has
`tickers is None` (not just empty -- see database.py's migration), so for
those we fall back entirely to the title-text proxy: does the ARTICLE'S
TITLE specifically name the company, not just the description.
"""

import re

# Company name(s) per ticker, for title matching. Limited to tickers this
# project has actually dealt with (AAPL live; the rest from the FNSPID
# Big-Seven extraction) -- an unmapped ticker falls back to matching the
# ticker symbol itself in TICKER_ALIASES's default behavior below.
TICKER_ALIASES = {
    "AAPL": ["apple"],
    "MSFT": ["microsoft"],
    "GOOGL": ["google", "alphabet"],
    "GOOG": ["google", "alphabet"],
    "AMZN": ["amazon"],
    "NVDA": ["nvidia"],
    "META": ["meta", "facebook"],
    "FB": ["facebook"],
    "TSLA": ["tesla"],
}


def _title_mentions_ticker(title, ticker):
    """Word-boundary, case-insensitive match against the ticker symbol and
    its known company-name aliases -- word boundaries matter here (e.g.
    "meta" must not match inside "metadata")."""
    if not title:
        return False

    candidates = [ticker] + TICKER_ALIASES.get(ticker.upper(), [])
    title_lower = title.lower()
    return any(re.search(rf"\b{re.escape(candidate.lower())}\b", title_lower) for candidate in candidates)


def _other_ticker_count(tickers, ticker):
    """Number of distinct tickers other than `ticker` in Polygon's tag, or
    None if `ticker` itself isn't even among them."""
    normalized = {t.upper() for t in tickers}
    if ticker.upper() not in normalized:
        return None
    return len(normalized - {ticker.upper()})


def filter_relevant_articles(articles, ticker, max_other_tickers=1):
    """Keeps only articles judged relevant to `ticker` (see module docstring
    for the strict-threshold reasoning and the title-proxy fallback for
    articles whose `tickers` is None)."""
    kept = []
    for article in articles:
        tickers = article.get("tickers")
        if tickers is None:
            if _title_mentions_ticker(article.get("title"), ticker):
                kept.append(article)
            continue

        other_count = _other_ticker_count(tickers, ticker)
        if other_count is not None and other_count <= max_other_tickers:
            kept.append(article)
    return kept
