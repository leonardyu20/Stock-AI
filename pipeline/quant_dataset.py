"""
Builds the main quant model's dataset (phase_2_summary.md Section 8, step 4):
pairs QuantFeatureBuilder's 16-feature vector with multiple labeled target
variants, per (ticker, decision_date), pooled across the Big Seven.

Deliberately skips persistence into training_examples (decision D,
phase_2_summary.md Section 8) -- like TechnicalDatasetBuilder, these
features/labels are cheap to recompute from already-cached price_bars, so
there's no caching benefit yet to justify a new schema/key dimension
distinct from PHASE2_DATE_BLOCKS. Revisit only if a real run shows this is
too slow.

One row per (ticker, decision_date) (decision E), not a separate build per
target -- features are identical regardless of which label is predicted:
  - label_direction / return: raw next-day direction/continuous return
    (config.DEADBAND).
  - label_peer_relative / peer_relative_return: direction/continuous return
    relative to the Big-7 pool's own mean return on that date (pool mean
    includes the stock itself, decision A; config.PEER_RELATIVE_DEADBAND,
    percentile-matched, decision B). Computed fresh per date from each pool
    ticker's own raw return -- never from a precomputed/global average
    (guardrail 14). Only present when pool_tickers is given.
  - overnight_return / intraday_return: continuous-only for now (decision
    C, no deadband/direction yet) -- the next-day return's overnight
    (prior close -> today's open) and intraday (today's open -> today's
    close) components. Both computed from decision time T, same as the
    combined return; neither uses the target day's own realized open as an
    input feature (phase_2_summary.md's refinement note). Only present
    when the underlying future_open is available.
"""

import config
from .price_service import PriceLabelService
from .quant_features import QuantFeatureBuilder


def resolve_phase2_split(decision_date):
    """Return which locked phase-2a date block ("train"/"validation"/"test")
    a decision date falls into, or None if it's outside all three. Mirrors
    pipeline/dataset.py's resolve_split, against PHASE2_DATE_BLOCKS instead
    of DATE_BLOCKS -- phase 1's blocks are untouched by this."""
    for split_name, (start, end) in config.PHASE2_DATE_BLOCKS.items():
        if start <= decision_date <= end:
            return split_name
    return None


class QuantDatasetBuilder:
    def __init__(self, feature_builder=None, price_service=None):
        self.price_service = price_service or PriceLabelService()
        self.feature_builder = feature_builder or QuantFeatureBuilder(self.price_service)

    def build_example(self, ticker, decision_date, pool_tickers=None, horizon_days=1):
        """Returns a labeled example dict for one (ticker, decision_date), or
        None if features or the raw price label aren't available.

        pool_tickers: passed through to QuantFeatureBuilder for
        relative_momentum_10d, and used here for peer_relative_return --
        both pooled fresh per date (guardrail 14), never from a
        precomputed/global average. Peer-relative columns are only added
        when pool_tickers is given (needs the whole pool's returns for this
        date, not just this ticker's own).
        """
        features = self.feature_builder.build_features(ticker, decision_date, pool_tickers=pool_tickers)
        if features is None:
            return None

        price_info = self.price_service.get_label(ticker, decision_date, horizon_days=horizon_days)
        if price_info is None:
            return None

        example = {
            "ticker": ticker,
            "decision_date": decision_date,
            "split": resolve_phase2_split(decision_date),
            "features": features,
            "label_direction": price_info["label"],
            "return": price_info["return"],
        }

        overnight_intraday = self._build_overnight_intraday(price_info)
        if overnight_intraday is not None:
            example.update(overnight_intraday)

        if pool_tickers:
            peer_relative = self._build_peer_relative(ticker, decision_date, price_info, pool_tickers, horizon_days)
            if peer_relative is not None:
                example.update(peer_relative)

        return example

    def _build_overnight_intraday(self, price_info):
        """Splits the next-day return into overnight (prior close -> today's
        open) and intraday (today's open -> today's close) components,
        reusing get_price_label's own ref_close/future_open/future_close --
        both are future-relative-to-T values (the label being predicted),
        never fed back in as input features. Returns None if future_open
        isn't available (e.g. a data gap) -- the row still gets built, just
        without these two columns, rather than being dropped entirely."""
        future_open = price_info.get("future_open")
        if future_open is None:
            return None

        return {
            "overnight_return": future_open / price_info["ref_close"] - 1.0,
            "intraday_return": price_info["future_close"] / future_open - 1.0,
        }

    def _build_peer_relative(self, ticker, decision_date, price_info, pool_tickers, horizon_days):
        """Pool mean return for this date, computed fresh here from each
        pool ticker's own raw return -- includes the ticker itself
        (decision A) -- never from a precomputed/global average
        (guardrail 14). Skips pool tickers with no available return for
        this date rather than treating them as zero (same convention as
        QuantFeatureBuilder's relative_momentum_10d)."""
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

        if abs(peer_relative_return) < config.PEER_RELATIVE_DEADBAND:
            label_peer_relative = "flat"
        elif peer_relative_return > 0:
            label_peer_relative = "up"
        else:
            label_peer_relative = "down"

        return {
            "peer_relative_return": peer_relative_return,
            "label_peer_relative": label_peer_relative,
        }

    def build_many(self, tickers, decision_dates, pool_tickers=None, horizon_days=1):
        """Builds examples for every (ticker, decision_date) pair. pool_tickers
        defaults to `tickers` itself if not given -- the natural pooled-model
        case, where every ticker's peer-relative label is relative to the
        same pool being built."""
        pool = pool_tickers or tickers
        examples = []
        for ticker in tickers:
            for decision_date in decision_dates:
                example = self.build_example(ticker, decision_date, pool_tickers=pool, horizon_days=horizon_days)
                if example is not None:
                    examples.append(example)
        return examples
