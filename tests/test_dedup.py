import unittest
from datetime import datetime, timezone

from pipeline.dedup import dedupe_articles


class DedupeArticlesTests(unittest.TestCase):
    def test_dedupe_articles_collapses_same_day_same_title_copies(self):
        articles = [
            {"id": "wire-1", "time": datetime(2026, 6, 3, 10, 0, tzinfo=timezone.utc), "title": "Apple Reports Earnings", "description": "a"},
            {"id": "wire-2", "time": datetime(2026, 6, 3, 14, 0, tzinfo=timezone.utc), "title": "  apple reports earnings...  ", "description": "b"},
        ]

        deduped = dedupe_articles(articles)

        self.assertEqual([a["id"] for a in deduped], ["wire-1"])

    def test_dedupe_articles_keeps_same_title_on_different_dates(self):
        articles = [
            {"id": "day-1", "time": datetime(2026, 6, 3, 10, 0, tzinfo=timezone.utc), "title": "Apple Reports Earnings", "description": "a"},
            {"id": "day-2", "time": datetime(2026, 6, 4, 10, 0, tzinfo=timezone.utc), "title": "Apple Reports Earnings", "description": "b"},
        ]

        deduped = dedupe_articles(articles)

        self.assertEqual([a["id"] for a in deduped], ["day-1", "day-2"])

    def test_dedupe_articles_keeps_distinct_titles_on_the_same_day(self):
        articles = [
            {"id": "a1", "time": datetime(2026, 6, 3, 10, 0, tzinfo=timezone.utc), "title": "Apple Reports Earnings", "description": "a"},
            {"id": "a2", "time": datetime(2026, 6, 3, 11, 0, tzinfo=timezone.utc), "title": "Apple Announces New Product", "description": "b"},
        ]

        deduped = dedupe_articles(articles)

        self.assertEqual([a["id"] for a in deduped], ["a1", "a2"])

    def test_dedupe_articles_collapses_undated_same_title_copies(self):
        articles = [
            {"id": "no-time-1", "time": None, "title": "Apple Reports Earnings", "description": "a"},
            {"id": "no-time-2", "time": None, "title": "Apple Reports Earnings", "description": "b"},
        ]

        deduped = dedupe_articles(articles)

        self.assertEqual([a["id"] for a in deduped], ["no-time-1"])


if __name__ == "__main__":
    unittest.main()
