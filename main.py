"""
Fetch news from Polygon.io and score each article with FinBERT.

Pipeline:
  Polygon news API --> FinBERT sentiment --> cached scores keyed by article ID

See project_summary.md for the full architecture. Each stage lives in its own
module now (config.py/database.py at the repo root, the rest under pipeline/):
  config.py                     run-level settings + RunConfig
  database.py                    shared SQLite connection + schema (articles,
                                  sentiment_scores, price_bars)
  pipeline/time_windows.py      date/window utilities
  pipeline/caches.py             ArticleCache, SentimentCache
  pipeline/news_client.py        PolygonNewsClient (Stage A)
  pipeline/sentiment_scorer.py   FinBertScorer (Stage B)
  pipeline/pipeline_stages.py    SentimentAggregator, DirectionClassifier (Stage 2/3)
  pipeline/price_service.py      PriceLabelService
  pipeline/evaluation.py         PredictionEvaluator
  pipeline/baselines.py          RandomBaseline, AlwaysUpBaseline, MomentumBaseline, BaselineEvaluator
  pipeline/orchestration.py      SentimentPipeline, BacktestRunner, GridSearchRunner
This file just resolves decision dates and wires the above together.

Install once:
  pip install requests transformers torch --break-system-packages

Run:
  python main.py
"""

from datetime import datetime, timedelta

import config
from pipeline.baselines import AlwaysUpBaseline, BaselineEvaluator, MomentumBaseline, RandomBaseline
from pipeline.evaluation import PredictionEvaluator
from pipeline.news_client import PolygonNewsClient
from pipeline.orchestration import BacktestRunner, GridSearchRunner, SentimentPipeline
from prices import PRICE_CACHE_PATH, get_trading_days, warm_price_cache
from pipeline.sentiment_scorer import FinBertScorer
from pipeline.time_windows import build_polygon_window_bounds


def resolve_price_cache_window(window_start, window_end, lookback_days=config.PRICE_CACHE_START_BUFFER_DAYS, horizon_days=config.PRICE_CACHE_END_BUFFER_DAYS):
    """Return a broad price window that covers the configured evaluation range."""
    start_date = datetime.strptime(window_start, "%Y-%m-%d").date()
    end_date = datetime.strptime(window_end, "%Y-%m-%d").date()
    cache_start = (start_date - timedelta(days=15 + lookback_days * 3)).isoformat()
    cache_end = (end_date + timedelta(days=horizon_days * 3 + 15)).isoformat()
    return cache_start, cache_end


def resolve_decision_dates(run_mode="multi", decision_date=None, validation_dates=None):
    """Return the decision dates to evaluate for a single-T or multi-T run."""
    if run_mode == "single":
        if not decision_date:
            raise ValueError("decision_date is required when run_mode='single'")
        return [decision_date]

    if validation_dates:
        return list(validation_dates)

    if config.WINDOW_START and config.WINDOW_END:
        return get_trading_days(config.STOCK, config.WINDOW_START, config.WINDOW_END, cache_path=PRICE_CACHE_PATH)

    return []


def run_baseline_evaluations(ticker, decision_dates, horizon_days=config.PREDICTION_HORIZON_DAYS):
    """Run and print all baseline evaluations for the current decision-date set."""
    if not decision_dates:
        print("\nSkipping baselines: no decision dates were resolved.")
        return

    evaluator = BaselineEvaluator()
    random_summary = evaluator.evaluate(
        RandomBaseline(),
        ticker,
        decision_dates,
        horizon_days=horizon_days,
    )
    always_up_summary = evaluator.evaluate(
        AlwaysUpBaseline(),
        ticker,
        decision_dates,
        horizon_days=horizon_days,
    )
    momentum_summary = evaluator.evaluate(
        MomentumBaseline(),
        ticker,
        decision_dates,
        horizon_days=horizon_days,
    )

    print("\nBaseline evaluation summary:")
    print(
        f"  Random (50/50)      : {random_summary['success_rate']:.2%} "
        f"({random_summary['success_count']}/{random_summary['sample_count']})"
    )
    print(
        f"  Always up           : {always_up_summary['success_rate']:.2%} "
        f"({always_up_summary['success_count']}/{always_up_summary['sample_count']})"
    )
    print(
        f"  Momentum            : {momentum_summary['success_rate']:.2%} "
        f"({momentum_summary['success_count']}/{momentum_summary['sample_count']})"
    )


def maybe_run_baselines(ticker, decision_dates, horizon_days=config.PREDICTION_HORIZON_DAYS, enabled=None):
    """Run configured baseline suite if enabled."""
    if enabled is None:
        enabled = config.RUN_BASELINES
    if enabled:
        run_baseline_evaluations(
            ticker,
            decision_dates,
            horizon_days=horizon_days,
        )
    else:
        print("\nBaseline evaluations are disabled (RUN_BASELINES=False).")


def main(run_config=None, validation_dates=None):
    run_config = run_config or config.RunConfig()

    start_dt, end_dt = build_polygon_window_bounds(run_config.window_start, run_config.window_end)
    print(f"Fetching Polygon articles for {run_config.stock}, {run_config.window_start}..{run_config.window_end}")
    print(f"  Window bounds: {start_dt.isoformat()} -> {end_dt.isoformat()}")

    price_cache_start, price_cache_end = resolve_price_cache_window(run_config.window_start, run_config.window_end)
    print(f"Priming yfinance price cache for {run_config.stock}, {price_cache_start}..{price_cache_end} -> {PRICE_CACHE_PATH}")
    warm_price_cache(run_config.stock, price_cache_start, price_cache_end, cache_path=PRICE_CACHE_PATH)

    decision_dates = resolve_decision_dates(
        run_mode=run_config.run_mode,
        decision_date=run_config.decision_date,
        validation_dates=validation_dates,
    )

    if run_config.run_mode == "single":
        scorer = FinBertScorer(cache_path=run_config.sentiment_cache_path)
        news_client = PolygonNewsClient(run_config.polygon_key, cache_path=run_config.article_cache_path)
        runner = BacktestRunner(SentimentPipeline(scorer, news_client))
        results = runner.run_many(
            run_config.stock,
            decision_dates,
            horizon_days=run_config.prediction_horizon_days,
        )

        if results:
            summary = PredictionEvaluator.summarize(results)
            print(f"\nCompleted single-T evaluation for {decision_dates[0]}.")
            print(
                f"Single-run win rate: {summary['success_rate']:.2%} "
                f"({summary['successes']}/{summary['total']})"
            )
        else:
            print("\nNo validation samples were evaluated.")

        maybe_run_baselines(
            run_config.stock,
            decision_dates,
            horizon_days=run_config.prediction_horizon_days,
            enabled=run_config.run_baselines,
        )
        return

    if run_config.run_grid_search:
        output_path = "grid_search_results.json"
        print(f"Running grid search over lookback and horizon values -> {output_path}")
        GridSearchRunner(run_config.stock, decision_dates).run(
            lookback_values=list(range(1, 8)),
            horizon_values=list(range(1, 8)),
            output_path=output_path,
            run_mode=run_config.run_mode,
        )
        print(f"Grid search results written to {output_path}")
    else:
        print(
            f"Running multi-window evaluation without grid search "
            f"(LOOKBACK_DAYS={config.LOOKBACK_DAYS}, PREDICTION_HORIZON_DAYS={run_config.prediction_horizon_days})"
        )
        scorer = FinBertScorer(cache_path=run_config.sentiment_cache_path)
        news_client = PolygonNewsClient(run_config.polygon_key, cache_path=run_config.article_cache_path)
        runner = BacktestRunner(SentimentPipeline(scorer, news_client))
        runner.run_many_and_summarize(
            run_config.stock,
            decision_dates,
            horizon_days=run_config.prediction_horizon_days,
        )

    maybe_run_baselines(
        run_config.stock,
        decision_dates,
        horizon_days=run_config.prediction_horizon_days,
        enabled=run_config.run_baselines,
    )


if __name__ == "__main__":
    main()
