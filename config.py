"""
Run-level settings for the sentiment pipeline.

Other modules that need to read or mutate these values (LOOKBACK_DAYS and
PREDICTION_HORIZON_DAYS especially, which GridSearchRunner sweeps mid-run)
must `import config` and use `config.NAME`, never `from config import NAME`.
The latter copies the value at import time, so later mutation elsewhere would
go unnoticed -- e.g. GridSearchRunner setting `config.LOOKBACK_DAYS` needs
every reader to look the attribute up live on the shared module object.
"""

import os
from dataclasses import dataclass

# ----------------------------- CONFIG -------------------------------------
STOCK = "AAPL"
WINDOW_START = "2024-01-01"
WINDOW_END = "2024-04-30"

# Read from the environment, never hardcoded. The previous literal key was
# committed to git history and pushed, so it must be treated as compromised and
# revoked at Polygon rather than merely deleted from here -- removing a secret
# from the working tree does not retract what was published.
#
#     export POLYGON_API_KEY="..."
#
# Empty by default rather than raising at import time: every module imports
# config, but only live fetches need a key, and multi-mode runs read from the
# article cache without one. A missing key therefore surfaces as a failed
# fetch in the one place it matters, instead of breaking every script and test.
POLYGON_KEY = os.environ.get("POLYGON_API_KEY", "")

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

# Phase 2b's own splits (phase_2b_summary.md Section 4) -- two of them,
# because the two tracks have opposite binding constraints, which guardrail 2
# already allows (independent per-track decisions on a shared calendar).
# Neither reuses PHASE2_DATE_BLOCKS: that block starts in 2012, and no
# sentiment coverage exists before mid-2022 at usable density.
#
# Next-day is bounded by article DENSITY. Polygon's coverage breaks in
# 2024-08 (pooled mean relevant articles per 2-day window drops 8.8 -> 3.0
# and never recovers; AAPL falls to 0.9 by 2025), so 2-day windows are only
# trustworthy through mid-2024. Daily sampling means the short range still
# gives 271/167/85 distinct decision dates.
PHASE2B_NEXT_DAY_DATE_BLOCKS = {
    "train": ("2022-07-01", "2023-07-31"),
    "validation": ("2023-08-01", "2024-03-31"),
    "test": ("2024-04-01", "2024-07-31"),
}

# Swing is bounded by DISTINCT-DATE COUNT instead, and pulls the other way.
# Its decision dates are non-overlapping (dates[::horizon]) and
# min_samples_per_fold=20 counts distinct dates, not rows, so pooling seven
# tickers doesn't help clear the floor -- it needs calendar length, which
# means using the full news range despite its thinner second half (a 5-day
# window tolerates that far better than a 2-day one: AAPL 60.1% non-empty
# vs. ~40%). Validation is deliberately allocated a larger share than phase
# 1's or 2a's splits give it, purely to reach 20+ distinct dates per fold:
# 71 spaced dates -> 23/fold at N_FOLDS=3. Horizon 5 ONLY -- the same split
# yields 11/fold at h=10 and 5/fold at h=20, and no reallocation of a
# 4.1-year range fixes that (h=20 would need ~4.8 years of validation block
# alone). Accepted confound, recorded before running: train is dense-era,
# validation/test are thin-era, so a null result there can't separate "no
# edge" from "features degraded" (phase_2b_summary.md Section 4).
PHASE2B_SWING_DATE_BLOCKS = {
    "train": ("2022-07-01", "2024-07-31"),
    "validation": ("2024-08-01", "2025-12-31"),
    "test": ("2026-01-01", "2026-08-13"),
}
PHASE2B_SWING_HORIZON = 5

# NYSE sessions that close at 13:00 ET instead of 16:00, over phase 2b's full
# range. These are EXCLUDED from 2b's decision dates (phase_2b_summary.md
# Section 6): prices/labels.py's MARKET_CLOSE is a flat 16:00, so on these days
# the news window runs three hours past the session's real close -- meaning
# articles published after the price a trade would have filled at land in that
# date's feature window. That is genuine look-ahead, inherited from phase 1's
# timing rather than introduced here.
#
# Excluding the dates is deliberately a FILTER, not a redefinition: every
# surviving row's features stay bit-for-bit identical to what phase 1 and 2a
# produce, which matters because Section 5's bar compares a combined model
# against phase 1's own sentiment-only baseline. Making MARKET_CLOSE per-date
# instead is the real fix and is planned for 2c (Section 8, step B) -- it would
# change feature values on these days, so it is not a silent mid-phase edit.
#
# Generated, not hand-written: exchange_calendars 4.13.2, calendar XNYS,
# schedule over 2022-07-01..2026-08-13, keeping every session whose close is
# not 16:00 ET. Hand-listing these is a trap -- the rules have edge cases that
# are easy to get confidently wrong (2026-07-03 is NOT here because July 4
# falls on a Saturday that year, making it a full holiday; 2022-12-23 is not
# an early close either). Regenerate this list when the range extends past
# 2026-08-13; it is not open-ended.
EARLY_CLOSE_DATES = frozenset({
    "2022-11-25",  # day after Thanksgiving
    "2023-07-03",  # day before Independence Day
    "2023-11-24",  # day after Thanksgiving
    "2024-07-03",  # day before Independence Day
    "2024-11-29",  # day after Thanksgiving
    "2024-12-24",  # Christmas Eve
    "2025-07-03",  # day before Independence Day
    "2025-11-28",  # day after Thanksgiving
    "2025-12-24",  # Christmas Eve
})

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
