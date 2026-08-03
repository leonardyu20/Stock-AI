"""
Pairs TechnicalFeatureBuilder's price-only features with the realized price
label for one decision date -- the price-only counterpart to
pipeline.dataset.DatasetBuilder. Deliberately skips persistence into
training_examples: unlike news+FinBERT scoring, these features are cheap to
recompute from already-cached price_bars, so there's no caching benefit to
justify the extra schema/model_id bookkeeping.
"""

import config
from .price_service import PriceLabelService
from .technical_features import TechnicalFeatureBuilder


class TechnicalDatasetBuilder:
    def __init__(self, feature_builder=None, price_service=None):
        self.price_service = price_service or PriceLabelService()
        self.feature_builder = feature_builder or TechnicalFeatureBuilder(self.price_service)

    def build_example(self, ticker, decision_date, horizon_days=1, benchmark=None):
        """Returns a labeled example dict, or None if the features or a
        leakage-safe price label aren't available for this date.

        benchmark: if given (e.g. "QQQ"), the label is computed relative to
        that benchmark's return over the same window instead of raw
        direction -- same convention as DatasetBuilder.build_example.
        """
        features = self.feature_builder.build_features(ticker, decision_date)
        if features is None:
            return None

        if benchmark:
            price_info = self.price_service.get_relative_label(
                ticker, benchmark, decision_date, horizon_days=horizon_days,
                deadband=config.RELATIVE_RETURN_DEADBAND,
            )
        else:
            price_info = self.price_service.get_label(ticker, decision_date, horizon_days=horizon_days)
        if price_info is None:
            return None

        return {
            "ticker": ticker,
            "decision_date": decision_date,
            "features": features,
            "label": price_info["label"],
            "actual_return": price_info["return"],
        }

    def build_many(self, ticker, decision_dates, horizon_days=1, benchmark=None):
        examples = []
        for decision_date in decision_dates:
            example = self.build_example(ticker, decision_date, horizon_days=horizon_days, benchmark=benchmark)
            if example is not None:
                examples.append(example)
        return examples
