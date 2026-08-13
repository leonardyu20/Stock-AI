"""
Run-level settings for the sentiment pipeline.

Other modules that need to read or mutate these values (LOOKBACK_DAYS and
PREDICTION_HORIZON_DAYS especially, which GridSearchRunner sweeps mid-run)
must `import config` and use `config.NAME`, never `from config import NAME`.
The latter copies the value at import time, so later mutation elsewhere would
go unnoticed -- e.g. GridSearchRunner setting `config.LOOKBACK_DAYS` needs
every reader to look the attribute up live on the shared module object.
"""

from dataclasses import dataclass

# ----------------------------- CONFIG -------------------------------------
STOCK = "AAPL"
WINDOW_START = "2024-01-01"
WINDOW_END = "2024-04-30"
POLYGON_KEY = "n03_AfJWuwFV0gmpfCmgTghXuL8Kn3wT"

DATABASE_PATH = "pipeline.db"  # shared SQLite file: articles, sentiment_scores, price_bars
CACHE_PATH = DATABASE_PATH   # FinBertScorer's default cache path (kept distinct in case it's ever split out)
ARTICLE_CACHE_PATH = DATABASE_PATH  # PolygonNewsClient's default cache path
RUN_MODE = "multi"  # "single" or "multi"
RUN_GRID_SEARCH = False  # applies when RUN_MODE == "multi"
DECISION_DATE = "2024-05-10"  # used when RUN_MODE == "single"
LOOKBACK_DAYS = 2  # number of calendar days of news history to include before T
PREDICTION_HORIZON_DAYS = 1  # number of trading sessions ahead to compare
DEADBAND = 0.005  # locked per phase_1_summary.md Section 3: moves smaller than
# this (as a fraction of price) are labeled "flat", not forced into up/down.
RELATIVE_RETURN_DEADBAND = 0.00343  # locked per phase_1_summary.md Section 3:
# the deadband for the relative-return label variant (sign(stock_return -
# benchmark_return), see prices/labels.py's get_relative_price_label).
# Deliberately separate from DEADBAND, not a replacement for it -- relative
# return has a smaller natural scale than raw return (much of a day's
# variance is shared market-wide movement that cancels out in the
# difference), so reusing 0.5% would silently label far more days "flat"
# (43% vs. DEADBAND's 31%) for reasons that have nothing to do with the
# labeling task's difficulty. Chosen by percentile-matching on AAPL's
# already-built data: the threshold on |relative_return| that reproduces the
# same ~31.24% flat fraction DEADBAND produces on |raw_return| -- decided
# before training/evaluating any classifier on this label variant, not
# tuned against a result.
PRICE_CACHE_START_BUFFER_DAYS = 7
PRICE_CACHE_END_BUFFER_DAYS = 7
SKIP_CACHING_FOR_TESTING = False  # when True, skip article/FinBERT cache lookup and writing
RUN_BASELINES = True  # when True, run random/always-up/momentum baseline evaluations

# Locked date-block split (phase_1_summary.md Section 4) -- decided in advance,
# not to be adjusted after looking at results. training: model fitting only.
# validation: walk-forward window/feature/hyperparameter tuning only. test:
# touched exactly once, at the very end.
DATE_BLOCKS = {
    "train": ("2023-01-01", "2023-09-30"),
    "validation": ("2023-10-01", "2024-08-31"),
    "test": ("2024-09-01", "2024-12-31"),
}

# Phase 2a's own date-block split (phase_2_summary.md Section 4) -- separate
# from DATE_BLOCKS above, not an overwrite: phase 1 still needs its own
# blocks for reproducibility, and 2a's pooled Big-7 model spans a much
# longer (~13.5-year) range. Note: 2a's validation range fully contains
# phase 1's sealed test block (2024-09-01-2024-12-31) -- a known, accepted
# consequence of this split, not an oversight; that block's original
# reservation for a hypothetical later phase is explicitly released
# (see phase_1_summary.md Section 8, step 12's update note).
PHASE2_DATE_BLOCKS = {
    "train": ("2012-05-18", "2021-12-31"),
    "validation": ("2022-01-01", "2024-12-31"),
    "test": ("2025-01-01", "2026-08-03"),
}

PEER_RELATIVE_DEADBAND = 0.00373  # locked per phase_2_summary.md Section 8:
# the deadband for the next-day track's peer-relative label variant
# (stock_return - mean(pool_return), pool mean includes the stock itself --
# phase_2_summary.md Section 8's decision A). Deliberately separate from
# DEADBAND, same reasoning as RELATIVE_RETURN_DEADBAND above: peer-relative
# return has a smaller natural scale than raw return (shared Big-7/sector
# drift cancels out in the difference). Chosen by percentile-matching,
# pooled across all seven tickers over PHASE2_DATE_BLOCKS train+validation
# (22,225 (ticker, date) rows with full 7-ticker pool coverage): the
# threshold on |peer_relative_return| that reproduces the same ~27.17% flat
# fraction DEADBAND produces on |raw_return| -- decided before
# training/evaluating any classifier on this label variant, not tuned
# against a result.

LONG_HORIZON_DEADBAND = {63: 0.06777, 126: 0.10890, 252: 0.21106}  # locked per
# phase_2_summary.md Section 8 step 3b: one percentile-matched deadband per
# long-horizon grid value (63/126/252 trading days), not a single shared
# number -- each horizon has its own natural return scale (median |return|
# 11.3% / 17.9% / 32.7% respectively), same reasoning as
# RELATIVE_RETURN_DEADBAND/PEER_RELATIVE_DEADBAND above. Chosen by
# percentile-matching: for each horizon, the threshold on |return| that
# reproduces the same ~31.24% flat fraction DEADBAND produces on next-day
# |raw_return| -- computed via scripts/calibrate_long_horizon_deadband.py,
# pooled across all seven tickers over PHASE2_DATE_BLOCKS train+validation
# (22,225 (ticker, date) rows per horizon), decided before running any
# walk-forward validation, not tuned against a result. Used both for the
# realized-return label's own flat call and, at the paired lookback=horizon
# grid this track uses for momentum, MomentumBaseline's own deadband
# override (same natural scale by construction).

LONG_HORIZON_PEER_RELATIVE_DEADBAND = {63: 0.05161, 126: 0.08062, 252: 0.14636}
# locked per phase_2_summary.md Section 8 step 3b's feature-builder
# follow-on: the long-horizon track's own peer-relative deadband, one per
# horizon. Neither PEER_RELATIVE_DEADBAND (next-day-scaled) nor
# LONG_HORIZON_DEADBAND (calibrated on raw return, not peer-relative)
# would be correct here -- peer-relative return has a smaller natural
# scale than raw return at any horizon (shared Big-7 drift cancels out in
# the difference; median |peer_relative_return| 8.8%/13.3%/24.7% vs.
# LONG_HORIZON_DEADBAND's raw-return medians of 11.3%/17.9%/32.7%).
# Computed via scripts/calibrate_long_horizon_peer_relative_deadband.py,
# same percentile-matching methodology (target the same ~31.24% flat
# fraction DEADBAND produces on next-day |raw_return|), pooled across all
# seven tickers over PHASE2_DATE_BLOCKS train+validation, pool mean
# computed fresh per date including the ticker itself (decision A,
# matching PEER_RELATIVE_DEADBAND's own convention) -- decided before
# running any walk-forward validation, not tuned against a result.

SWING_DEADBAND = {5: 0.01524, 10: 0.02221, 20: 0.03342}  # locked per
# phase_2_summary.md Section 8 step 3b (swing track): same methodology as
# LONG_HORIZON_DEADBAND above, one percentile-matched deadband per swing
# grid value (5/10/20 trading days; median |return| 2.6%/3.9%/5.7%
# respectively). Computed via scripts/calibrate_swing_deadband.py, pooled
# across all seven tickers over PHASE2_DATE_BLOCKS train+validation
# (22,225 (ticker, date) rows per horizon), decided before running any
# walk-forward validation, not tuned against a result.

SWING_PEER_RELATIVE_DEADBAND = {5: 0.01033, 10: 0.01525, 20: 0.02344}
# locked per phase_2_summary.md Section 8 step 3b's feature-builder
# follow-on: the swing track's own peer-relative deadband, one per
# horizon. Neither PEER_RELATIVE_DEADBAND (next-day-scaled) nor
# SWING_DEADBAND (calibrated on raw return, not peer-relative) would be
# correct here -- peer-relative return has a smaller natural scale than
# raw return at any horizon (shared Big-7 drift cancels out in the
# difference; median |peer_relative_return| 1.8%/2.7%/4.1% vs.
# SWING_DEADBAND's raw-return medians of 2.6%/3.9%/5.7%). Computed via
# scripts/calibrate_swing_peer_relative_deadband.py, same percentile-
# matching methodology, pooled across all seven tickers over
# PHASE2_DATE_BLOCKS train+validation, pool mean computed fresh per date
# including the ticker itself (decision A) -- decided before running any
# walk-forward validation, not tuned against a result.
# --------------------------------------------------------------------------


@dataclass
class RunConfig:
    """Bundles main()'s run-level settings so it builds one object and wires
    collaborators explicitly, instead of each one reaching for module globals.

    Deeper per-article settings (LOOKBACK_DAYS, RUN_MODE, SKIP_CACHING_FOR_TESTING)
    stay as module globals for now -- GridSearchRunner sweeps them mid-run, and
    tests poke SKIP_CACHING_FOR_TESTING directly; folding those into RunConfig
    too would mean re-plumbing it through every collaborator and rewriting the
    sweep mechanism, which is a bigger change than slimming main().
    """

    stock: str = STOCK
    window_start: str = WINDOW_START
    window_end: str = WINDOW_END
    polygon_key: str = POLYGON_KEY
    sentiment_cache_path: str = CACHE_PATH
    article_cache_path: str = ARTICLE_CACHE_PATH
    run_mode: str = RUN_MODE
    run_grid_search: bool = RUN_GRID_SEARCH
    decision_date: str = DECISION_DATE
    prediction_horizon_days: int = PREDICTION_HORIZON_DAYS
    run_baselines: bool = RUN_BASELINES
