"""
Builds the swing track's dataset (phase_2_summary.md Section 8, step 3b's
follow-on feature-builder step): pairs SwingFeatureBuilder's 15-feature
vector with labeled target variants, per (ticker, decision_date,
horizon_days), pooled across the Big Seven.

Deliberately mirrors pipeline/long_horizon_dataset.py's structure and
applies both lessons learned building that module the hard way, from the
start here rather than retrofitted:

  - build_many uses non-overlapping, horizon-spaced decision dates -- not
    one row per trading day. Adjacent daily rows for the same ticker would
    have heavily overlapping labels (e.g. 19 of 20 days shared at
    horizon=20), which isn't leakage in the temporal sense but inflates an
    ML model's apparent skill, since adjacent rows are near-duplicates,
    not independent observations. This is what SpacedSignalSearch's rule-
    based pass already handles, and what LongHorizonDatasetBuilder only
    got right on its second attempt (session notes) -- built in here from
    the first version instead.
  - Reuses QuantModelSearch's min_samples_per_fold floor, which (as of the
    long-horizon session) checks distinct decision dates per fold, not raw
    row count -- correct by construction here since it was fixed in the
    shared harness, not something this module needs to duplicate.

One row per (ticker, decision_date, horizon_days). horizon_days is not
fixed: the feature vector stays constant across horizons (decided
explicitly in SwingFeatureBuilder), but the label always needs its own
horizon-matched deadband (config.SWING_DEADBAND) and, for peer_relative,
its own recalibrated deadband too (config.SWING_PEER_RELATIVE_DEADBAND,
via scripts/calibrate_swing_peer_relative_deadband.py) -- reusing any
other DEADBAND-family constant here would repeat the same scale mismatch
each of those was built to fix at its own scale.

No overnight/intraday split: that decomposition is motivated by a next-day-
specific mechanism (news-driven overnight reaction vs. intraday informed
trading) that doesn't map cleanly onto a multi-day swing hold either.
"""

import config
from .price_service import PriceLabelService
from .swing_features import SwingFeatureBuilder


def resolve_phase2_split(decision_date):
    """Mirrors pipeline/quant_dataset.py's resolve_phase2_split exactly."""
    for split_name, (start, end) in config.PHASE2_DATE_BLOCKS.items():
        if start <= decision_date <= end:
            return split_name
    return None


class SwingDatasetBuilder:
    def __init__(self, feature_builder=None, price_service=None):
        self.price_service = price_service or PriceLabelService()
        self.feature_builder = feature_builder or SwingFeatureBuilder(self.price_service)

    def build_example(self, ticker, decision_date, horizon_days, pool_tickers=None):
        """Returns a labeled example dict for one (ticker, decision_date,
        horizon_days), or None if features or the raw price label aren't
        available.

        pool_tickers: used for peer_relative_return, pooled fresh per date
        (guardrail 14). Peer-relative columns are only added when
        pool_tickers is given.
        """
        features = self.feature_builder.build_features(ticker, decision_date)
        if features is None:
            return None

        deadband = config.SWING_DEADBAND[horizon_days]
        price_info = self.price_service.get_label(ticker, decision_date, horizon_days=horizon_days, deadband=deadband)
        if price_info is None:
            return None

        example = {
            "ticker": ticker,
            "decision_date": decision_date,
            "horizon_days": horizon_days,
            "split": resolve_phase2_split(decision_date),
            "features": features,
            "label_direction": price_info["label"],
            "return": price_info["return"],
        }

        if pool_tickers:
            peer_relative = self._build_peer_relative(ticker, decision_date, price_info, pool_tickers, horizon_days)
            if peer_relative is not None:
                example.update(peer_relative)

        return example

    def _build_peer_relative(self, ticker, decision_date, price_info, pool_tickers, horizon_days):
        """Mirrors LongHorizonDatasetBuilder._build_peer_relative exactly,
        except for the horizon-matched deadband."""
        pool_returns = []
        for pool_ticker in pool_tickers:
            if pool_ticker == ticker:
                pool_returns.append(price_info["return"])
                continue
            pool_info = self.price_service.get_label(pool_ticker, decision_date, horizon_days=horizon_days, deadband=0.0)
            if pool_info is not None:
                pool_returns.append(pool_info["return"])
        if not pool_returns:
            return None

        pool_mean_return = sum(pool_returns) / len(pool_returns)
        peer_relative_return = price_info["return"] - pool_mean_return

        peer_deadband = config.SWING_PEER_RELATIVE_DEADBAND[horizon_days]
        if abs(peer_relative_return) < peer_deadband:
            label_peer_relative = "flat"
        elif peer_relative_return > 0:
            label_peer_relative = "up"
        else:
            label_peer_relative = "down"

        return {
            "peer_relative_return": peer_relative_return,
            "label_peer_relative": label_peer_relative,
        }

    def build_many(self, tickers, decision_dates, horizon_days, pool_tickers=None):
        """Builds examples for every (ticker, decision_date) pair at this
        horizon_days, using non-overlapping decision dates spaced
        horizon_days apart (see module docstring) -- not every trading day.
        pool_tickers defaults to `tickers` itself if not given."""
        pool = pool_tickers or tickers
        spaced_dates = self._make_spaced_dates(sorted(set(decision_dates)), horizon_days)
        examples = []
        for ticker in tickers:
            for decision_date in spaced_dates:
                example = self.build_example(ticker, decision_date, horizon_days, pool_tickers=pool)
                if example is not None:
                    examples.append(example)
        return examples

    @staticmethod
    def _make_spaced_dates(dates, horizon_days):
        """Non-overlapping decision dates, horizon_days apart -- identical
        convention to SpacedSignalSearch/LongHorizonDatasetBuilder's own
        (duplicated rather than imported: a one-line static method, not
        worth a cross-module dependency)."""
        return dates[::horizon_days]
