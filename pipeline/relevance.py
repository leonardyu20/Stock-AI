"""
Filters articles to ones actually about the ticker, not just mentioning it.

Polygon's own per-article `tickers` list (all companies an article is tagged
with) would be the precise way to do this, but that field was never captured
by news_client.py's _parse_articles -- every article already cached (the
whole train/validation/test history) was stored without it. Backfilling it
means re-fetching everything historically, which wasn't judged worth it yet
(project_summary.md's Stage 2 investigation). This is a cheaper proxy that
works on data already cached: does the ARTICLE'S TITLE specifically name the
company, not just the description -- a title mention is a reasonable signal
that the company is the subject, not an incidental mention buried in a
roundup/comparison piece.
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


def filter_relevant_articles(articles, ticker):
    """Keeps only articles whose title mentions the ticker/company name.
    Articles that mention the ticker only in their description (not the
    title) are dropped as likely-incidental, not about-this-company news.
    """
    return [article for article in articles if _title_mentions_ticker(article.get("title"), ticker)]
