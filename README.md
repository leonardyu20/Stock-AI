
# Using Stock News Sentiment to Predict Stock Prices
 
Tests whether news sentiment alone can predict short-term stock price
direction. Articles are fetched, deduplicated, filtered for relevance,
scored with FinBERT, aggregated into features, and classified — validated
with a walk-forward harness and a sealed test block.
 
**Architecture:** two deliberately separate stages — (1) article
fetching + FinBERT sentiment scoring, (2) feature aggregation (article
volume, dispersion, recency-weighted mean, per-class probabilities) into
logistic regression and XGBoost classifiers. Keeping the stages separate
made it possible to isolate *where* the pipeline was underperforming.
 
**Result:** no configuration beat an always-predict-up baseline. Every
plausible explanation was tested individually and ruled out — deduplication,
sentiment model retraining, lookback/horizon window, relevance filtering,
single- vs. multi-stock scope, and reframing against a benchmark to remove
market-wide drift. One filtering change briefly matched baseline, but this
didn't hold up under further testing and was attributed to noise.
 
**Conclusion:** at this timescale and feature set, news sentiment does not
carry a reliable directional edge for large-cap tech stocks, under raw
direction or relative return, individually or pooled. The sealed test block
was left untouched, since it wouldn't add meaningful information given no
candidate beat baseline.
 
A second phase is being considered, combining news sentiment with price
and other quantitative features rather than sentiment alone.
 
See [REPORT_PHASE_1.md](./REPORT_PHASE_1.md) for full methodology and results.
