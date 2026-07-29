"""
Fetch news from Polygon.io and score each article with FinBERT.

Pipeline:
  Polygon news API --> FinBERT sentiment --> cached scores keyed by article ID

See project_summary.md for the full architecture and layout (config.py/
database.py at the repo root, prices/ and pipeline/ packages, scripts/ for
standalone entrypoints). This file is the live-pipeline CLI entrypoint: it
wires the scorer/news client/pipeline together for a single run and reports
baseline comparisons; date-resolution logic lives in
pipeline/decision_dates.py.

Install once:
  pip install requests transformers torch --break-system-packages

Run:
  python main.py
"""

import config
from pipeline.baselines import AlwaysUpBaseline, BaselineEvaluator, MomentumBaseline, RandomBaseline
from pipeline.decision_dates import resolve_decision_dates, resolve_price_cache_window
from pipeline.evaluation import PredictionEvaluator
from pipeline.news_client import PolygonNewsClient
from pipeline.grid_search import GridSearchRunner
from pipeline.pipeline_runner import BacktestRunner, SentimentPipeline
from prices import PRICE_CACHE_PATH, warm_price_cache
from pipeline.sentiment_scorer import FinBertScorer
from pipeline.time_windows import build_polygon_window_bounds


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
        output_path = "data/results/grid_search_results.json"
        print(f"Running grid search over lookback and horizon values -> {output_path}")
        GridSearchRunner(run_config.stock, decision_dates).run(output_path=output_path)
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
