# Forecasting S&P 500 Returns: Econometrics vs Machine Learning

**Tools:** R (tidyquant, forecast, rugarch, glmnet, randomForest)
**Context:** MSc Financial Analytics, Queen's University Belfast — Advanced Financial Data Analytics

## What I did
- Benchmarked 10 models (ARIMA, GARCH/EGARCH, VAR, LASSO, Decision Tree, Random Forest, EWMA, buy-and-hold) against a random walk on 301 months of S&P 500 and US unemployment data (2000-2025).
- Used an expanding-window one-step-ahead forecast over a 37-month out-of-sample test, with stationarity tests and residual/GARCH diagnostics.

## Key findings
- Random Forest gave the lowest error (RMSE 0.0380 vs 0.0412 for random walk) and highest directional accuracy (59.5% vs 48.6%).
- ARIMA, GARCH and VAR did not beat the benchmark; GARCH volatility estimates correctly flagged high-risk periods.
