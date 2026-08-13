"""
Builds the long-horizon track's dataset (phase_2_summary.md Section 8,
step 3b's follow-on feature-builder step): pairs LongHorizonFeatureBuilder's
8-feature vector with labeled target variants, per (ticker, decision_date,
horizon_days), pooled across the Big Seven.

One row per (ticker, decision_date, horizon_days) -- unlike QuantDatasetBuilder,
horizon_days is not fixed at 1: the feature vector stays constant across
horizons (decided explicitly in the feature builder), but the label always
needs its own horizon-matched deadband (config.LONG_HORIZON_DEADBAND) and,
for peer_relative, its own recalibrated deadband too (see below) -- reusing
either DEADBAND or PEER_RELATIVE_DEADBAND (both next-day-scaled) here would
repeat the exact scale mismatch LONG_HORIZON_DEADBAND was built to fix.

Deliberately skips persistence into training_examples, same reasoning as
QuantDatasetBuilder: cheap to recompute from already-cached price_bars.

Target variants built here:
  - label_direction / return: raw direction/continuous return at
    horizon_days, config.LONG_HORIZON_DEADBAND[horizon_days].
  - label_peer_relative / peer_relative_return: direction/continuous return
    relative to the Big-7 pool's own mean return on that date (pool mean
    includes the stock itself, same convention as QuantDatasetBuilder's
    decision A). Computed fresh per date from each pool ticker's own raw
    return -- never from a precomputed/global average (guardrail 14).
    config.LONG_HORIZON_PEER_RELATIVE_DEADBAND[horizon_days] -- a new,
    separately-calibrated threshold (see
    scripts/calibrate_long_horizon_peer_relative_deadband.py), not
    PEER_RELATIVE_DEADBAND (calibrated for next-day's 1-day peer-relative
    scale, a scale mismatch here just like DEADBAND would be for the raw
    label).

No overnight/intraday split: that decomposition is motivated by a specific
next-day mechanism (news-driven overnight reaction vs. intraday informed
trading) that doesn't generalize to a multi-month holding period -- an
arbitrary slice of the final day of a 63-252-day hold isn't an economically
meaningful decomposition the way it is for next-day, so it's correctly
excluded here, not an oversight.

build_many uses non-overlapping, horizon-spaced decision dates -- not one
row per trading day. At a 252-day horizon, adjacent daily rows for the same
ticker would have labels overlapping ~98% (251 of 252 days shared), which
isn't leakage in the temporal sense but massively inflates the effective
sample size an ML model appears to have: adjacent rows are near-duplicates,
not independent observations. This is the exact problem
SpacedSignalSearch's own spacing already solves for the rule-based
validation pass (Sections 4/7/8's methodological note) -- caught here via
an implausibly strong, horizon-scaling result on a real end-to-end run
(IC climbing from ~0.15 at 63d to ~0.4+ at 252d, tracking the overlap
severity exactly), not found in advance. QuantModelSearch's embargo_days
must be passed as a count of *spaced windows* now, not trading days, since
it steps back positions in the rows' own decision-date list (now this
spaced list) -- embargo_days=1 (one horizon's worth of gap) is the correct
value for these rows, not embargo_days=horizon_days.
"""

import config
from .price_service import PriceLabelService
from .long_horizon_features import LongHorizonFeatureBuilder


def resolve_phase2_split(decision_date):
    """Mirrors pipeline/quant_dataset.py's resolve_phase2_split exactly."""
    for split_name, (start, end) in config.PHASE2_DATE_BLOCKS.items():
        if start <= decision_date <= end:
            return split_name
    return None


class LongHorizonDatasetBuilder:
    def __init__(self, feature_builder=None, price_service=None):
        self.price_service = price_service or PriceLabelService()
        self.feature_builder = feature_builder or LongHorizonFeatureBuilder(self.price_service)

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

        deadband = config.LONG_HORIZON_DEADBAND[horizon_days]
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
        """Mirrors QuantDatasetBuilder._build_peer_relative exactly, except
        for the horizon-matched deadband."""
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

        peer_deadband = config.LONG_HORIZON_PEER_RELATIVE_DEADBAND[horizon_days]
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
        pool_tickers defaults to `tickers` itself if not given, same
        convention as QuantDatasetBuilder.build_many."""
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
        convention to SpacedSignalSearch._make_spaced_dates (duplicated
        rather than imported: a one-line static method, not worth a
        cross-module dependency between a dataset builder and a walk-
        forward harness)."""
        return dates[::horizon_days]
