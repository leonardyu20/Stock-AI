# Using Stock News Sentiment to Predict Stock Prices

## Summary

This project tests whether pure news sentiment about a stock can predict whether the stock will move up or down over a short horizon. To do this, articles are fetched, deduplicated, filtered for relevance, scored for sentiment, aggregated into features, and fed into a classifier. This is validated against a walk-forward evaluation harness with a locked test block. 

The result of this study was that the model was not able to outperform an always up baseline. Every plausible explanation for poor performance was rigorously tested and ruled out. After reframing the goal to beat a benchmark instead of raw increase to account for collective market drift, the model's average success rate was still the same as a random baseline. This indicates that at this timescale and with this feature set, news sentiment does not reliably predict the price of large tech stocks.

## Goal

In this study, a model was created to analyze the sentiment from news articles and return a prediction based on features from the articles and article sentiment. The goal of the study was to see whether a model like this could be made to reliably beat multiple baselines, including a model that always predicts up, a model that predicts based on momentum, and a random model. Initially, the chosen stock to analyze was AAPL, but this was expanded to the big seven tech stocks (AAPL, AMZN, GOOGL, META, MSFT, NVDA, TSLA) as the project went on.

## Architecture

The sentiment analysis was constructed in two stages as follows: 

Stage 1 \- News article fetching and sentiment analysis  
First, news articles are fetched using the [Polygon.io](http://Polygon.io) API. These articles are analyzed using the FinBERT NLP model to return a sentiment value. These articles and sentiment values are all cached for future usage.

Stage 2 \- Feature Aggregation and Classification  
For each lookback window, individual article scores are combined into engineered features, including article volume, score standard deviation, and recency weighted mean. These features are used to train two models: a standard logistic regression model and XGBoost. 

These stages were deliberately kept separate. With multiple stages, it becomes possible to test each stage individually when met with a subpar result. With an end-to-end model, it is much harder to figure out where the model is making errors.

## Locked Decisions

| Lookback Window and Prediction Horizon | Two days lookback,  One day prediction | Initially determined by grid search, no better result found in further validation. |
| :---- | :---- | :---- |
| Deadband (raw direction) | 0.5% | An arbitrarily set number to avoid training on noise. |
| Deadband (relative return) | 0.343% | Matched with the raw direction deadband by percentile. Relative return has a smaller scale than raw direction. |
| Stage 1 news source | Polygon.io | Determined by testing against multiple other news APIs |
| Stage 1 pre-train data | FNSPID | Chosen due to suitable size |
| Stage 1 labeled data | Financial Phrasebank \+ SEntFiN | Chosen due to human labels for single entity headlines. FinMarBa was considered but was ultimately not used due to labels being derived from retroactive price movement instead of news sentiment. |

## Tests

After constructing the basic two-stage architecture, Logistic Regression and XGBoost were tested against the baseline on the validation set. These were the initial results: 

| Model | Accuracy |
| :---- | :---- |
| Always-up baseline | 54.27% (89/164) |
| Logistic regression | 53.66% (88/164) |
| Random baseline | 52.44% (86/164) |
| XGBoost | 51.22% (84/164) |
| Momentum baseline | 43.90% (72/164) |

After this, a tests were done one at a time, each test evaluating an issue with the initial model and finding out if that issue was leading to lower success rates.

### Article Deduplication

The first thing that was tested was article deduplication. With many articles, it was likely that some articles were posted to multiple websites, and the API returned multiple copies of these articles, which could unintentionally shift the mean or lower standard deviation. To fix this, code was added to filter out duplicate articles when the articles were aggregated for training or validation. While this was a valid concern, removing duplicate articles ended up having no effect on the logistic regression model, and ended up making the XGBoost model perform marginally worse.

### Sentiment Retraining

The next thing that was attempted was retraining the sentiment analysis model. To improve the model, FinBERT was first pretrained on a 231 MB slice of the FNSPID dataset, focused on the big seven tech stocks. Then, it was trained on a dataset which combined two human-labeled datasets: SEntFiN and Financial Phrasebank. This training resulted in a model with 90.05% accuracy on a testing set compared to 77.5% on the original model. However, incorporating this model into the pipeline did not result in a significant improvement. 

### Lookback and Horizon Re-Evaluation

The initial value that running grid search on lookback days and evaluation days produced was look two days back, predict one day forward. To investigate whether this was the optimal pair of figures, a walk forward grid search was conducted again. The result was that there was no window that reliably beat the baseline. The most successful alternative, one day lookback and one day horizon, was tested on the actual data, and the result was unchanged.

### Sentiment Probability Distribution Adjustment

The classifier used a single sentiment value from each article to determine whether the stock would go up. But FinBERT actually returns a probability value for Positive, Neutral, and Negative, for a total of three different values. Incorporating these three different probability values into the feature set ended up increasing the success rate by a small amount, but it was still unable to beat the always-up baseline.

### Article Relevance Filtering

The articles returned by the API were all tagged with AAPL, but many of the articles were not fully relevant to AAPL's price at all. Examples include articles stating a list of stocks to keep an eye on, or articles focused on another company that mentioned the Apple in a single sentence. To solve this, name matching was initially used to filter articles. After that didn't work, the dataset of news articles was backfilled with the API's per article ticker tags, which previously weren't stored. Then, articles were filtered by only using articles that tagged the AAPL and no more than one additional stock ticker. A looser combined ticker count and title rule was tested, but this was found to hurt accuracy, so the strict one extra stock filter was kept. This filter was able to match the always-up baseline, but the performance was attributed to noise as later tests were not able to keep this success rate.

### Multiple Stock Analysis

The result achieved on the AAPL ticker may have been an anomaly specific to the individual stock, due to its high performance during the validation window leading to a high always up baseline. To test this, all of the big seven stocks were evaluated both standalone and pooled. Nothing reliably beat the baseline.

### Baseline Adjustment

Due to the market's high performance during the validation window, the always predict up baseline could have been artificially too strong. To test this theory, the label was reconsidered. Instead of predicting whether a stock would go up, it was shifted to predicting whether the stock would outperform a benchmark. This would mitigate the effects of a collective positive market drift. Across all seven tickers, both classifiers underperformed. Linear regression had 50.58% and XGBoost had 50.00% in comparison to always predict up's 51% success rate.

## Conclusion

By this point, every plausible explanation had been tested and ruled out. This leads to an indication that at this time scale (2 day lookback, 1 day prediction horizon) and with this feature set (article count, sentiment dispersion, recency-weighted mean, individual probabilities), sentiment does not carry a reliable directional edge for any of the big seven tech stocks, under raw direction or relative return, individually or pooled. 

The sealed test block was left untouched, as it would not provide any new and meaningful information on a model that is unable to beat the initial baselines. 

## Future Work

A second phase of the project is being considered, which will supplement news data with price data and other relevant information to evaluate whether how effective news data is as a supplement for quantitative trading models.