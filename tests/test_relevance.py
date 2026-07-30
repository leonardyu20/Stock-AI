import unittest

from pipeline.relevance import filter_relevant_articles


class FilterRelevantArticlesTests(unittest.TestCase):
    def test_keeps_articles_with_company_name_in_title(self):
        articles = [
            {"id": "a1", "title": "Apple unveils new iPhone lineup", "description": "d"},
        ]

        self.assertEqual([a["id"] for a in filter_relevant_articles(articles, "AAPL")], ["a1"])

    def test_keeps_articles_with_ticker_symbol_in_title(self):
        articles = [
            {"id": "a1", "title": "AAPL surges 5% after earnings beat", "description": "d"},
        ]

        self.assertEqual([a["id"] for a in filter_relevant_articles(articles, "AAPL")], ["a1"])

    def test_drops_articles_that_only_mention_the_company_in_the_description(self):
        articles = [
            {"id": "a1", "title": "5 tech stocks to watch this week", "description": "Apple, Nvidia, and Microsoft all had strong quarters."},
        ]

        self.assertEqual(filter_relevant_articles(articles, "AAPL"), [])

    def test_is_case_insensitive(self):
        articles = [
            {"id": "a1", "title": "APPLE stock hits new high", "description": "d"},
        ]

        self.assertEqual([a["id"] for a in filter_relevant_articles(articles, "AAPL")], ["a1"])

    def test_does_not_false_positive_on_substring_matches(self):
        # "meta" must not match inside "metadata" or similar -- word
        # boundaries matter.
        articles = [
            {"id": "a1", "title": "New metadata standard adopted by developers", "description": "d"},
        ]

        self.assertEqual(filter_relevant_articles(articles, "META"), [])

    def test_matches_known_company_name_aliases(self):
        articles = [
            {"id": "fb", "title": "Facebook parent posts record earnings", "description": "d"},
        ]

        self.assertEqual([a["id"] for a in filter_relevant_articles(articles, "META")], ["fb"])

    def test_handles_missing_or_empty_title(self):
        articles = [
            {"id": "a1", "title": "", "description": "About Apple"},
            {"id": "a2", "description": "About Apple"},
        ]

        self.assertEqual(filter_relevant_articles(articles, "AAPL"), [])

    def test_unmapped_ticker_falls_back_to_symbol_matching(self):
        articles = [
            {"id": "a1", "title": "XYZ Corp reports quarterly results", "description": "d"},
            {"id": "a2", "title": "Completely unrelated headline", "description": "d"},
        ]

        self.assertEqual([a["id"] for a in filter_relevant_articles(articles, "XYZ")], ["a1"])

    def test_prefers_tickers_tag_over_title_when_present(self):
        # A title that wouldn't match the text proxy at all should still be
        # kept if Polygon's own tickers tag names the target.
        articles = [
            {"id": "a1", "title": "Q3 roundup", "description": "d", "tickers": ["AAPL"]},
        ]

        self.assertEqual([a["id"] for a in filter_relevant_articles(articles, "AAPL")], ["a1"])

    def test_tickers_tag_drops_article_not_tagged_with_target(self):
        articles = [
            {"id": "a1", "title": "Apple unveils new iPhone lineup", "description": "d", "tickers": ["MSFT"]},
        ]

        self.assertEqual(filter_relevant_articles(articles, "AAPL"), [])

    def test_tickers_tag_keeps_article_with_one_other_ticker(self):
        articles = [
            {"id": "a1", "title": "t", "description": "d", "tickers": ["AAPL", "MSFT"]},
        ]

        self.assertEqual([a["id"] for a in filter_relevant_articles(articles, "AAPL")], ["a1"])

    def test_tickers_tag_drops_article_with_more_than_one_other_ticker(self):
        articles = [
            {"id": "a1", "title": "t", "description": "d", "tickers": ["AAPL", "MSFT", "GOOGL"]},
        ]

        self.assertEqual(filter_relevant_articles(articles, "AAPL"), [])

    def test_max_other_tickers_is_configurable(self):
        articles = [
            {"id": "a1", "title": "t", "description": "d", "tickers": ["AAPL", "MSFT", "GOOGL"]},
        ]

        self.assertEqual(
            [a["id"] for a in filter_relevant_articles(articles, "AAPL", max_other_tickers=2)],
            ["a1"],
        )

    def test_title_match_does_not_rescue_article_beyond_max_other_tickers(self):
        # A title-rescue for articles beyond max_other_tickers was tried and
        # rejected (see module docstring) -- title match alone must not save
        # an article the strict ticker-count rule would otherwise drop.
        articles = [
            {"id": "a1", "title": "Should You Buy Apple (AAPL) Stock?", "description": "d",
             "tickers": ["AAPL", "HPQ", "DELL", "LNVGY"]},
        ]

        self.assertEqual(filter_relevant_articles(articles, "AAPL"), [])

    def test_tickers_tag_matching_is_case_insensitive(self):
        articles = [
            {"id": "a1", "title": "t", "description": "d", "tickers": ["aapl"]},
        ]

        self.assertEqual([a["id"] for a in filter_relevant_articles(articles, "AAPL")], ["a1"])

    def test_falls_back_to_title_proxy_when_tickers_is_none(self):
        # tickers is None (not just missing/empty) means this article was
        # cached before the tickers tag was captured -- must fall back to
        # the title proxy rather than being dropped outright.
        articles = [
            {"id": "a1", "title": "Apple unveils new iPhone lineup", "description": "d", "tickers": None},
        ]

        self.assertEqual([a["id"] for a in filter_relevant_articles(articles, "AAPL")], ["a1"])


if __name__ == "__main__":
    unittest.main()
