import os
import sqlite3
import tempfile
import unittest

import database


class TrainingExamplesMigrationTests(unittest.TestCase):
    def test_training_examples_migration_backfills_model_id_from_old_schema(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = os.path.join(temp_dir, "legacy.db")

            # Simulate a database created before model_id existed in
            # training_examples' primary key.
            legacy_conn = sqlite3.connect(db_path)
            legacy_conn.execute(
                """
                CREATE TABLE training_examples (
                    ticker TEXT NOT NULL,
                    decision_date TEXT NOT NULL,
                    lookback_days INTEGER NOT NULL,
                    horizon_days INTEGER NOT NULL,
                    split TEXT,
                    features TEXT NOT NULL,
                    label TEXT NOT NULL,
                    actual_return REAL,
                    PRIMARY KEY (ticker, decision_date, lookback_days, horizon_days)
                )
                """
            )
            legacy_conn.execute(
                "INSERT INTO training_examples VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ("AAPL", "2023-05-01", 2, 1, "train", '{"mean_sentiment": 0.1}', "up", 0.01),
            )
            legacy_conn.commit()
            legacy_conn.close()

            conn = database.connect(db_path)
            rows = conn.execute("SELECT * FROM training_examples").fetchall()

            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["model_id"], "ProsusAI/finbert")
            self.assertEqual(rows[0]["ticker"], "AAPL")
            self.assertEqual(rows[0]["label"], "up")


class TrainingExamplesBenchmarkMigrationTests(unittest.TestCase):
    def test_training_examples_migration_backfills_benchmark_as_empty_string(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = os.path.join(temp_dir, "legacy.db")

            # Simulate a database created after model_id existed but before
            # benchmark did.
            legacy_conn = sqlite3.connect(db_path)
            legacy_conn.execute(
                """
                CREATE TABLE training_examples (
                    ticker TEXT NOT NULL,
                    decision_date TEXT NOT NULL,
                    lookback_days INTEGER NOT NULL,
                    horizon_days INTEGER NOT NULL,
                    model_id TEXT NOT NULL DEFAULT 'ProsusAI/finbert',
                    split TEXT,
                    features TEXT NOT NULL,
                    label TEXT NOT NULL,
                    actual_return REAL,
                    PRIMARY KEY (ticker, decision_date, lookback_days, horizon_days, model_id)
                )
                """
            )
            legacy_conn.execute(
                "INSERT INTO training_examples VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("AAPL", "2023-05-01", 2, 1, "ProsusAI/finbert", "train", '{"mean_sentiment": 0.1}', "up", 0.01),
            )
            legacy_conn.commit()
            legacy_conn.close()

            conn = database.connect(db_path)
            rows = conn.execute("SELECT * FROM training_examples").fetchall()

            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["benchmark"], "")
            self.assertEqual(rows[0]["ticker"], "AAPL")
            self.assertEqual(rows[0]["label"], "up")


class ArticlesTickersMigrationTests(unittest.TestCase):
    def test_articles_migration_adds_nullable_tickers_column(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = os.path.join(temp_dir, "legacy.db")

            # Simulate a database created before the tickers column existed.
            legacy_conn = sqlite3.connect(db_path)
            legacy_conn.execute(
                """
                CREATE TABLE articles (
                    id TEXT PRIMARY KEY,
                    ticker TEXT NOT NULL,
                    time TEXT,
                    title TEXT,
                    description TEXT
                )
                """
            )
            legacy_conn.execute(
                "INSERT INTO articles VALUES (?, ?, ?, ?, ?)",
                ("a1", "AAPL", "2023-05-01T00:00:00+00:00", "t", "d"),
            )
            legacy_conn.commit()
            legacy_conn.close()

            conn = database.connect(db_path)
            rows = conn.execute("SELECT * FROM articles").fetchall()

            self.assertEqual(len(rows), 1)
            self.assertIsNone(rows[0]["tickers"])
            self.assertEqual(rows[0]["id"], "a1")


class PriceBarsVolumeMigrationTests(unittest.TestCase):
    def test_price_bars_migration_adds_nullable_volume_column(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = os.path.join(temp_dir, "legacy.db")

            # Simulate a database created before the volume column existed.
            legacy_conn = sqlite3.connect(db_path)
            legacy_conn.execute(
                """
                CREATE TABLE price_bars (
                    ticker TEXT NOT NULL,
                    date TEXT NOT NULL,
                    open REAL,
                    close REAL,
                    PRIMARY KEY (ticker, date)
                )
                """
            )
            legacy_conn.execute(
                "INSERT INTO price_bars VALUES (?, ?, ?, ?)",
                ("AAPL", "2023-05-01", 100.0, 101.0),
            )
            legacy_conn.commit()
            legacy_conn.close()

            conn = database.connect(db_path)
            rows = conn.execute("SELECT * FROM price_bars").fetchall()

            self.assertEqual(len(rows), 1)
            self.assertIsNone(rows[0]["volume"])
            self.assertEqual(rows[0]["close"], 101.0)


if __name__ == "__main__":
    unittest.main()
