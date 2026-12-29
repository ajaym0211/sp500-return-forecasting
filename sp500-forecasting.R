###############################################################################
# Course: FIN7028 Advanced Financial Data Analytics
# Individual Project tittle: Can ARIMA, GARCH, and VAR models outperform a naive random walk when
# forecasting S&P 500 monthly log returns over 2022-2025? 
# Author: "Ajay Mohan"
# StudentID: 40495807
# Email: amohan05@qub.ac.uk
# University: "Queen's University Belfast" 
###############################################################################

setwd("~/OneDrive - Queen's University Belfast/Term2/FIN7028-Financial Data Analytics/Assignment") # Set working directory 
cat("Working directory set to:", getwd(), "\n") # Confirm where files will be saved and loaded from

# All plots saved to working directory
pdf("40495807_plots.pdf", width = 10, height = 6)
cat("PDF plot device opened: 40495807_plots.pdf\n")

# Section 1 Loading Libraries

install.packages(c("tidyverse", "tidyquant", "tseries", "forecast", "lubridate",
                   "zoo", "vars", "FinTS", "rugarch", "slider",
                   "glmnet", "rpart", "rpart.plot", "ranger"))

library(tidyverse)     # Data manipulation and visualization
library(tidyquant)     # Financial data download
library(tseries)       # Statistical tests for time series
library(forecast)      # ARIMA estimation and forecasting 
library(zoo)           # Time series data with flexible time indexes
library(lubridate)     # Date handling 
library(vars)          # Vector Auto regressive models
library(FinTS)         # ARCH effects test
library(rugarch)       # GARCH family estimation 
library(slider)        # Rolling window calculations for ML features
library(glmnet)        # LASSO / Ridge regression
library(rpart)         # Decision tree
library(rpart.plot)    # Decision tree visualisation
library(ranger)        # Fast Random Forest (lecture implementation)

# 1. Data loading

# S&P 500: daily prices -> monthly adjusted close
sp500_raw <- tq_get("^GSPC", from = "2000-01-01", to = "2025-12-31")
write.csv(sp500_raw, "sp500_raw.csv", row.names = FALSE)

# convert from yearmon class
sp500 <- sp500_raw %>%
  tq_transmute(select = adjusted, mutate_fun = to.monthly) %>%
  mutate(date = floor_date(as.Date(date), "month")) %>%
  dplyr::rename(adjusted_close = adjusted) %>%
  dplyr::select(date, adjusted_close)

# US Unemployment Rate (FRED)
unrate_raw <- tq_get("UNRATE", get = "economic.data",
                     from = "2000-01-01", to = "2025-12-31")
write.csv(unrate_raw, "unrate_raw.csv", row.names = FALSE)

unemployrate <- unrate_raw %>%
  dplyr::rename(rate = price) %>%
  mutate(date = floor_date(date, "month")) %>%
  dplyr::select(date, rate)

# Merge, compute returns and features
data <- sp500 %>%
  inner_join(unemployrate, by = "date") %>%
  arrange(date) %>%
  mutate(
    ret      = log(adjusted_close) - log(lag(adjusted_close)),
    d_rate   = rate - lag(rate),
    lag1     = lag(ret, 1),
    lag2     = lag(ret, 2),
    lag3     = lag(ret, 3),
    u_lag1   = lag(d_rate, 1),
    # Additional ML features (from lecture Topic 7)
    mom20    = adjusted_close / lag(adjusted_close, 20) - 1,          # 20-month momentum
    vol20    = slide_dbl(ret, sd,   .before = 19, .complete = TRUE),   # 20-month rolling volatility
    mean5    = slide_dbl(ret, mean, .before = 4,  .complete = TRUE)    # 5-month rolling mean
  ) %>%
  drop_na()

# Train: Jan 2000 - Dec 2021 | Test: Jan 2022 - Jan 2025
train <- data %>% filter(date <  "2022-01-01")
test  <- data %>% filter(date >= "2022-01-01")
n_test <- nrow(test)
actual <- test$ret 

cat("Train:", nrow(train), "months | Test:", n_test, "months\n")
save(data, train, test, file = "40495807-data.RData") 


# Unemployment level and monthly change
ggplot(data, aes(date, rate)) +
  geom_line(colour = "darkred") +
  labs(title = "US Unemployment Rate (2000-2025)", x = NULL, y = "Percent") +
  theme_classic()

ggplot(data, aes(date, d_rate)) +
  geom_line(colour = "darkred", linewidth = 0.4) +
  geom_hline(yintercept = 0, linetype = "dashed", colour = "grey60") +
  labs(title = "Unemployment Rate: Monthly Change (2000-2025)",
       x = NULL, y = "Percentage Points") +
  theme_classic() 

# 2. EXPLORATORY DATA ANALYSIS 

# Skewness and excess kurtosis helpers
skew <- function(x) mean(((x - mean(x)) / sd(x))^3)
kurt <- function(x) mean(((x - mean(x)) / sd(x))^4) - 3

stats <- data.frame(
  Stat  = c("N", "Mean", "Std Dev", "Min", "Max", "Skewness", "Exc. Kurtosis"),
  Value = c(nrow(train),
            round(mean(train$ret),  5),
            round(sd(train$ret),    5),
            round(min(train$ret),   5),
            round(max(train$ret),   5),
            round(skew(train$ret),  3),
            round(kurt(train$ret),  3))
)
cat("\n=== Descriptive Statistics (Training Set) ===\n")
print(stats)

# Normality, stationarity and white noise tests
m <- round(log(nrow(train)))   # Ljung-Box lags: m = ln(T)
cat("\nJarque-Bera p =", round(jarque.bera.test(train$ret)$p.value, 4),
    " (H0: normal)\n")
cat("ADF (adjusted_close) p =", round(adf.test(train$adjusted_close)$p.value, 4),
    " (H0: unit root)\n")
cat("ADF (ret)   p =", round(adf.test(train$ret)$p.value, 4),
    " (H0: unit root)\n")
cat("Ljung-Box   p =", round(Box.test(train$ret, lag = m, type = "Ljung-Box")$p.value, 4),
    " (H0: white noise)\n")

# KPSS tests (H0: stationary — opposite null to ADF)
cat("KPSS (ret)     p =", round(kpss.test(train$ret)$p.value,      4), " (H0: stationary)\n")
cat("ADF (d_rate) p =", round(adf.test(train$d_rate)$p.value,  4), " (H0: unit root)\n")
cat("KPSS (d_rate)p =", round(kpss.test(train$d_rate)$p.value, 4), " (H0: stationary)\n")
cat("=> Consistent ADF reject + KPSS non-reject confirms I(0) for ret and d_rate\n")

# ts object for ACF/PACF
ret_ts <- ts(train$ret,
             start     = c(year(min(train$date)), month(min(train$date))),
             frequency = 12)

# EDA Plots

# adjusted_close series
ggplot(data, aes(date, adjusted_close)) +
  geom_line(colour = "steelblue") +
  labs(title = "S&P 500 Monthly Adjusted Close adjusted_close (2000-2025)",
       x = NULL, y = "adjusted_close (USD)") +
  theme_classic()

# Return series
ggplot(data, aes(date, ret)) +
  geom_line(colour = "steelblue", linewidth = 0.4) +
  geom_hline(yintercept = 0, linetype = "dashed", colour = "grey60") +
  labs(title = "S&P 500 Monthly Log Returns (2000-2025)",
       x = NULL, y = "Log Return") +
  theme_classic()

# Return distribution vs normal
ggplot(train, aes(ret)) +
  geom_histogram(aes(y = after_stat(density)), bins = 30,
                 fill = "steelblue", colour = "white", alpha = 0.7) +
  stat_function(fun  = dnorm,
                args = list(mean = mean(train$ret), sd = sd(train$ret)),
                colour = "red", linewidth = 1, linetype = "dashed") +
  labs(title = "Return Distribution vs Normal (red = normal)",
       x = "Log Return", y = "Density") +
  theme_classic()

# SMA and EWMA smoothers on returns
alpha_ema <- 2 / (12 + 1)
data %>%
  mutate(sma12  = SMA(ret, n = 12),
         ewma12 = EMA(ret, ratio = alpha_ema)) %>%
  ggplot(aes(x = date)) +
  geom_line(aes(y = ret,    colour = "Return"),   linewidth = 0.3, alpha = 0.6) +
  geom_line(aes(y = sma12,  colour = "SMA(12)"),  linewidth = 0.8) +
  geom_line(aes(y = ewma12, colour = "EWMA(12)"), linewidth = 0.8, linetype = "dashed") +
  scale_colour_manual(values = c(Return = "grey70", "SMA(12)" = "steelblue",
                                 "EWMA(12)" = "darkred")) +
  labs(title = "S&P 500 Returns with SMA and EWMA Smoothers",
       x = NULL, y = "Log Return", colour = NULL) +
  theme_classic()

alpha_ema <- 2 / (12 + 1)

data %>%
  mutate(
    sma21  = SMA(adjusted_close, n = 21),
    ewma12 = EMA(adjusted_close, ratio = alpha_ema)
  ) %>%
  ggplot(aes(x = date)) +
  geom_line(aes(y = adjusted_close, colour = "Price"), linewidth = 0.4, alpha = 0.7) +
  geom_line(aes(y = sma21,  colour = "SMA(21)"),  linewidth = 0.9) +
  geom_line(aes(y = ewma12, colour = "EWMA(12)"), linewidth = 0.9, linetype = "dashed") +
  scale_colour_manual(values = c(Price = "grey40","SMA(21)" = "steelblue",
    "EWMA(12)" = "darkred")) +
  labs(title = "S&P 500 Adjusted Price with SMA and EWMA", x = NULL,
    y = "Adjusted Price",colour = NULL ) +
  theme_classic()


# Returns vs unemployment change scatter (VAR motivation)
ggplot(train, aes(d_rate, ret)) +
  geom_point(colour = "steelblue", alpha = 0.5, size = 1.5) +
  geom_smooth(method = "lm", colour = "red", se = TRUE) +
  labs(title = "S&P 500 Returns vs Unemployment Change (Training Set)",
       subtitle = "Negative slope supports using unemployment as a VAR predictor",
       x = "Unemployment MoM Change (pp)", y = "Log Return") +
  theme_classic()

# ACF / PACF and squared returns (ARCH check)
par(mfrow = c(2, 1))
acf(ret_ts,   lag.max = 24, main = "ACF: Monthly Log Returns")
pacf(ret_ts,  lag.max = 24, main = "PACF: Monthly Log Returns")
par(mfrow = c(1, 1))
acf(ret_ts^2, lag.max = 24, main = "ACF: Squared Returns (ARCH Effect Check)")


#3. MODEL ESTIMATION  (training set only) 

# --- ARIMA: select order by AIC ---
orders <- list(c(1,0,0), c(0,0,1), c(1,0,1), c(2,0,0), c(0,0,2))
aic_vals   <- sapply(orders, function(o)
  AIC(Arima(ret_ts, order = o, include.mean = TRUE)))
best_order <- orders[[which.min(aic_vals)]]
arima_fit  <- Arima(ret_ts, order = best_order, include.mean = TRUE)
cat("\nBest ARIMA order:", unlist(best_order),
    "| AIC:", round(min(aic_vals), 2), "\n")
summary(arima_fit)

# AIC comparison across candidate ARIMA orders
tibble(
  Order = sapply(orders, function(o) paste0("(", paste(o, collapse=","), ")")),
  AIC   = aic_vals
) %>%
  arrange(AIC) %>%
  ggplot(aes(x = reorder(Order, AIC), y = AIC, group = 1)) +
  geom_line() +
  geom_point(size = 3) +
  coord_flip() +
  labs(title = "ARIMA Model Comparison (AIC lower = better)",
       x = "AIC ", y = "Model") +
  theme_classic() 

# ARIMA in-sample fitted vs actual
tibble(date   = train$date,
       Actual = train$ret,
       Fitted = as.numeric(fitted(arima_fit))) %>%
  pivot_longer(-date, names_to = "Series", values_to = "Value") %>%
  ggplot(aes(date, Value, colour = Series, linewidth = Series)) +
  geom_line() +
  scale_colour_manual(values = c(Actual = "grey60", Fitted = "steelblue")) +
  scale_linewidth_manual(values = c(Actual = 0.4, Fitted = 0.8)) +
  labs(title = "ARIMA: In-Sample Fitted vs Actual Returns",
       x = NULL, y = "Log Return", colour = NULL) +
  guides(linewidth = "none") +
  theme_classic()

# --- GARCH(1,1) ---
garch_spec <- ugarchspec(
  variance.model     = list(model = "sGARCH", garchOrder = c(1, 1)),
  mean.model         = list(armaOrder = c(0, 0), include.mean = TRUE),
  distribution.model = "norm"
)
garch_fit <- ugarchfit(garch_spec, train$ret, solver = "hybrid")
show(garch_fit)

coef_g      <- coef(garch_fit)
persistence <- round(coef_g["alpha1"] + coef_g["beta1"], 4)
cat("GARCH(1,1) persistence (alpha1 + beta1):", persistence, "\n")

# GARCH conditional volatility plot
tibble(date = train$date, vol = as.numeric(sigma(garch_fit))) %>%
  ggplot(aes(date, vol)) +
  geom_line(colour = "steelblue") +
  labs(title = "GARCH(1,1) Conditional Volatility (Training Period)",
       x = NULL, y = "Conditional Std Dev") +
  theme_classic()

# Returns overlaid with GARCH ±2 sigma bands (shows volatility clustering)
tibble(
  date  = train$date,
  ret   = train$ret,
  upper =  2 * as.numeric(sigma(garch_fit)),
  lower = -2 * as.numeric(sigma(garch_fit))
) %>%
  ggplot(aes(x = date)) +
  geom_ribbon(aes(ymin = lower, ymax = upper), fill = "steelblue", alpha = 0.2) +
  geom_line(aes(y = ret), colour = "black", linewidth = 0.4) +
  labs(title = "S&P 500 Returns with GARCH(1,1) +/-2 Sigma Volatility Bands",
       subtitle = "Shaded band widens during high-volatility regimes",
       x = NULL, y = "Log Return") +
  theme_classic()

# --- EGARCH(1,1): captures asymmetric leverage effect ---
# Negative shocks typically increase volatility more than positive shocks
egarch_spec <- ugarchspec(
  variance.model     = list(model = "eGARCH", garchOrder = c(1, 1)),
  mean.model         = list(armaOrder = c(0, 0), include.mean = TRUE),
  distribution.model = "norm"
)
egarch_fit <- ugarchfit(egarch_spec, train$ret, solver = "hybrid")
show(egarch_fit)

# Leverage parameter (gamma1 < 0 confirms leverage effect in equity returns)
cat("EGARCH gamma1 (leverage):", round(coef(egarch_fit)["gamma1"], 4),
    " (negative = bad news raises vol more)\n")

# Compare GARCH vs EGARCH by information criteria
cat("\nGARCH(1,1) AIC:", round(infocriteria(garch_fit)[1],  4), "
")
cat("EGARCH(1,1) AIC:", round(infocriteria(egarch_fit)[1], 4), "
")

# --- VAR ---
var_mat <- train[, c("ret", "d_rate")]
var_p   <- min(VARselect(var_mat, lag.max = 6, type = "const")$selection["AIC(n)"], 4)
var_fit <- VAR(var_mat, p = var_p, type = "const")
cat("\nVAR lag selected:", var_p, "\n")
summary(var_fit)

cat("Granger (rate -> ret) p =",
    round(causality(var_fit, cause = "d_rate")$Granger$p.value, 4), "\n")
plot(irf(var_fit, impulse = "d_rate", response = "ret", n.ahead = 12))

# Variance decomposition: proportion of return variance explained by each shock
plot(fevd(var_fit, n.ahead = 10))

# --- Machine Learning Models (following Topic 7 lecture practice) ---

# Evaluation helper: RMSE, MAE, directional accuracy
evaluate_model <- function(actual, predicted, model_name) {
  tibble(
    model                = model_name,
    rmse                 = sqrt(mean((actual - predicted)^2)),
    mae                  = mean(abs(actual - predicted)),
    directional_accuracy = mean(sign(actual) == sign(predicted))
  )
}

# ML feature matrix (richer than time-series lags alone)
ml_features <- c("lag1", "lag2", "lag3", "u_lag1", "mom20", "vol20", "mean5")

# --- LASSO ---
x_train_ml <- as.matrix(train[, ml_features])
y_train_ml  <- train$ret
x_test_ml   <- as.matrix(test[, ml_features])

lasso_cv  <- cv.glmnet(x_train_ml, y_train_ml, alpha = 1)
pred_lasso <- as.numeric(predict(lasso_cv, newx = x_test_ml, s = "lambda.1se"))

cat("\nLASSO selected coefficients (lambda.1se):\n")
print(coef(lasso_cv, s = "lambda.1se"))

# --- Decision Tree ---
tree_formula <- as.formula(
  paste("ret ~", paste(ml_features, collapse = " + "))
)
tree_fit  <- rpart(
  tree_formula,
  data    = train,
  method  = "anova",
  control = rpart.control(maxdepth = 3, cp = 0.001)
)
pred_tree <- predict(tree_fit, newdata = test)

# Visualise tree structure
rpart.plot(tree_fit, type = 3, fallen.leaves = TRUE,
           main = "Decision Tree: S&P 500 Monthly Log Returns")

# --- Random Forest (ranger) ---
rf_formula <- as.formula(
  paste("ret ~", paste(ml_features, collapse = " + "))
)
set.seed(123)
rf_fit <- ranger(
  rf_formula,
  data          = train,
  num.trees     = 300,
  mtry          = 4,
  min.node.size = 20,
  importance    = "impurity",
  seed          = 123
)
pred_rf <- predict(rf_fit, data = test)$predictions

cat("\nRandom Forest OOB R-squared:", round(rf_fit$r.squared, 4), "\n")

# Variable importance (lecture-style: enframe + bar chart)
importance_tbl <- enframe(rf_fit$variable.importance,
                           name  = "Feature",
                           value = "Importance") %>%
  arrange(desc(Importance))

cat("\nRandom Forest Variable Importance:\n")
print(importance_tbl)

ggplot(importance_tbl,
       aes(x = reorder(Feature, Importance), y = Importance)) +
  geom_col(fill = "steelblue", alpha = 0.8) +
  coord_flip() +
  labs(title = "Random Forest: Variable Importance (Impurity)",
       x = NULL, y = "Importance") +
  theme_classic()

# 4. FORECAST EVALUATION  (expanding window, Jan 2022 - Jan 2025) 

# ARIMA: tsCV computes expanding-window 1-step forecast errors
fc_arima <- numeric(n_test)
for (i in seq_len(n_test)) {
  sub_ts <- ts(data$ret[1:(nrow(train) + i - 1)],
               start = c(year(min(data$date)), month(min(data$date))),
               frequency = 12)
  fit <- tryCatch(
    Arima(sub_ts, order = best_order, include.mean = TRUE),
    error = function(e) NULL
  )
  fc_arima[i] <- if (!is.null(fit)) as.numeric(forecast(fit, h = 1)$mean) else
    mean(data$ret[1:(nrow(train) + i - 1)])
}

# GARCH: ugarchroll handles expanding window internally
garch_roll <- ugarchroll(garch_spec,
                         data            = data$ret,
                         n.ahead         = 1,
                         forecast.length = n_test,
                         refit.every     = 1,
                         refit.window    = "expanding",
                         solver          = "hybrid",
                         calculate.VaR   = FALSE)
fc_garch   <- as.data.frame(garch_roll)[["Mu"]]

# EGARCH expanding window forecasts
egarch_roll <- ugarchroll(egarch_spec,
                          data            = data$ret,
                          n.ahead         = 1,
                          forecast.length = n_test,
                          refit.every     = 1,
                          refit.window    = "expanding",
                          solver          = "hybrid",
                          calculate.VaR   = FALSE)
fc_egarch   <- as.data.frame(egarch_roll)[["Mu"]]

# VAR: short expanding window loop (unavoidable for multivariate)
fc_var <- numeric(n_test)
for (i in seq_len(n_test)) {
  w          <- data[1:(nrow(train) + i - 1), c("ret", "d_rate")]
  fc_var[i]  <- predict(VAR(w, p = var_p, type = "const"),
                        n.ahead = 1)$fcst$ret[1, "fcst"]
}

# RF: vectorized - model trained on full training set, predict on test features
fc_rf   <- as.numeric(predict(rf_fit, data = test)$predictions)

# LASSO and Decision Tree test forecasts (already computed above in ML section)
fc_lasso <- pred_lasso
fc_tree  <- pred_tree

# Baselines (instructions §4.1: random walk, buy-and-hold, EDA smoother)
fc_rw   <- data$ret[nrow(train):(nrow(train) + n_test - 1)]  # random walk: last observed value
fc_bah  <- rep(mean(train$ret), n_test)                       # buy-and-hold: long-only average return
fc_ewma <- {                                                   # EWMA smoother: last smoothed value
  alpha  <- 2 / (12 + 1)
  ewma_v <- EMA(data$ret[1:nrow(train)], ratio = alpha)
  rep(tail(na.omit(ewma_v), 1), n_test)
}

# 5. METRICS AND COMPARISON TABLE 

rmse <- function(a, f) sqrt(mean((a - f)^2))
mae  <- function(a, f) mean(abs(a - f))
ssr  <- function(a, f) mean(sign(a) == sign(f))  # directional accuracy

models <- c("Random Walk", "Buy-and-Hold", "EWMA", "ARIMA",
            "GARCH(1,1)", "EGARCH(1,1)", "VAR", "LASSO",
            "Decision Tree", "Random Forest")
fcs    <- list(fc_rw, fc_bah, fc_ewma, fc_arima, fc_garch, fc_egarch, fc_var,
               fc_lasso, fc_tree, fc_rf)

# Lecture-style evaluate_model table (ML models vs benchmarks)
ml_comparison <- bind_rows(
  evaluate_model(actual, fc_rw,    "Random Walk"),
  evaluate_model(actual, fc_bah,   "Buy-and-Hold"),
  evaluate_model(actual, fc_arima, "ARIMA"),
  evaluate_model(actual, fc_lasso, "LASSO"),
  evaluate_model(actual, fc_tree,  "Decision Tree"),
  evaluate_model(actual, fc_rf,    "Random Forest")
) %>% arrange(rmse)

cat("\n=== ML Model Comparison (lecture evaluate_model format) ===\n")
print(ml_comparison)

results <- data.frame(
  Model = models,
  RMSE  = round(sapply(fcs, function(f) rmse(actual, f)), 6),
  MAE   = round(sapply(fcs, function(f) mae(actual,  f)), 6),
  SSR   = round(sapply(fcs, function(f) ssr(actual,  f)), 4)
) %>% arrange(RMSE)

cat("\n=== Forecast Comparison Table (Jan 2022 - Jan 2025) ===\n")
cat("RMSE/MAE: lower is better | SSR: higher is better (0.5 = random)\n\n")
print(results)

# --- Forecast Plots ---
fc_df <- tibble(
  date              = test$date,
  Actual            = actual,
  `Random Walk`     = fc_rw,
  `Buy-and-Hold`    = fc_bah,
  EWMA              = fc_ewma,
  ARIMA             = fc_arima,
  `GARCH(1,1)`      = fc_garch,
  `EGARCH(1,1)`     = fc_egarch,
  VAR               = fc_var,
  LASSO             = fc_lasso,
  `Decision Tree`   = fc_tree,
  `Random Forest`   = fc_rf
)

# Actual vs all model forecasts
fc_df %>%
  pivot_longer(-date, names_to = "Model", values_to = "Return") %>%
  ggplot(aes(date, Return, colour = Model, linetype = Model)) +
  geom_line(linewidth = 0.6) +
  scale_linetype_manual(values = c(Actual = "solid", `Random Walk` = "dotted",
                                   `Buy-and-Hold` = "dotted", EWMA = "longdash",
                                   ARIMA = "dashed", `GARCH(1,1)` = "dotdash",
                                   VAR = "longdash", LASSO = "dashed",
                                   `Decision Tree` = "twodash",
                                   `Random Forest` = "twodash")) +
  labs(title = "Out-of-Sample Forecasts vs Actual Returns (2022-2025)",
       x = NULL, y = "Monthly Log Return") +
  theme_classic()

# Lecture-style: ML models faceted vs actual (Topic 7 plot style)
fc_df %>%
  dplyr::select(date, Actual, ARIMA, LASSO, `Decision Tree`, `Random Forest`) %>%
  pivot_longer(
    cols      = c(ARIMA, LASSO, `Decision Tree`, `Random Forest`),
    names_to  = "Model",
    values_to = "Prediction"
  ) %>%
  ggplot(aes(x = date)) +
  geom_line(aes(y = Actual),     colour = "black",     linewidth = 0.4) +
  geom_line(aes(y = Prediction, colour = Model), alpha = 0.8, linewidth = 0.6) +
  facet_wrap(~Model, ncol = 1) +
  labs(title = "ML Models vs Actual Returns (2022-2025)",
       subtitle = "Black line = actual return",
       x = NULL, y = "Monthly Log Return") +
  theme_classic() +
  theme(legend.position = "none")

# RMSE bar chart
ggplot(results, aes(x = reorder(Model, -RMSE), y = RMSE, fill = Model)) +
  geom_col(show.legend = FALSE, alpha = 0.8) +
  coord_flip() +
  labs(title = "Model Comparison: RMSE (lower = better)",
       x = NULL, y = "RMSE") +
  theme_classic()

# SSR (directional accuracy) bar chart — red line = 0.5 (random)
results %>%
  ggplot(aes(x = reorder(Model, SSR), y = SSR, fill = SSR > 0.5)) +
  geom_col(show.legend = FALSE, alpha = 0.8) +
  geom_hline(yintercept = 0.5, linetype = "dashed", colour = "red", linewidth = 0.8) +
  coord_flip() +
  scale_fill_manual(values = c("FALSE" = "grey70", "TRUE" = "steelblue")) +
  labs(title = "Directional Accuracy (SSR) by Model",
       subtitle = "Above red line = better than random (50%)",
       x = NULL, y = "Sign Success Ratio") +
  theme_classic()

# Forecast error distribution by model (bias and spread)
tibble(
  `Random Walk`   = actual - fc_rw,
  `Buy-and-Hold`  = actual - fc_bah,
  EWMA            = actual - fc_ewma,
  ARIMA           = actual - fc_arima,
  `GARCH(1,1)`    = actual - fc_garch,
  VAR             = actual - fc_var,
  LASSO           = actual - fc_lasso,
  `Decision Tree` = actual - fc_tree,
  `Random Forest` = actual - fc_rf
) %>%
  pivot_longer(everything(), names_to = "Model", values_to = "Error") %>%
  ggplot(aes(x = Model, y = Error, fill = Model)) +
  geom_boxplot(show.legend = FALSE, alpha = 0.7, outlier.colour = "red",
               outlier.size = 1.5) +
  geom_hline(yintercept = 0, linetype = "dashed", colour = "grey40") +
  coord_flip() +
  labs(title = "Forecast Error Distribution by Model",
       subtitle = "Centred at zero = unbiased | Narrow box = consistent",
       x = NULL, y = "Forecast Error (Actual - Forecast)") +
  theme_classic()

# Cumulative squared errors (shows where each model fails over time)
tibble(
  date              = test$date,
  `Random Walk`     = cumsum((actual - fc_rw)^2),
  ARIMA             = cumsum((actual - fc_arima)^2),
  `GARCH(1,1)`      = cumsum((actual - fc_garch)^2),
  VAR               = cumsum((actual - fc_var)^2),
  LASSO             = cumsum((actual - fc_lasso)^2),
  `Decision Tree`   = cumsum((actual - fc_tree)^2),
  `Random Forest`   = cumsum((actual - fc_rf)^2)
) %>%
  pivot_longer(-date, names_to = "Model", values_to = "CumSSE") %>%
  ggplot(aes(date, CumSSE, colour = Model)) +
  geom_line(linewidth = 0.7) +
  labs(title = "Cumulative Squared Errors Over Test Period",
       x = NULL, y = "Cumulative SSE") +
  theme_classic()

# 6. MODEL STABILITY & SENSITIVITY

# Stability: check if best ARIMA order is consistent across sub-samples
cuts <- c(0.6, 0.7, 0.8, 0.9, 1.0)
stability <- sapply(cuts, function(p) {
  n     <- floor(nrow(train) * p)
  sub   <- ts(train$ret[1:n], frequency = 12)
  aics  <- sapply(orders, function(o)
    AIC(Arima(sub, order = o, include.mean = TRUE)))
  ord   <- orders[[which.min(aics)]]
  paste0("(", paste(ord, collapse=","), ")")
})
stab_df <- data.frame(
  Subsample = paste0(cuts * 100, "%"),
  Best_ARIMA_Order = stability
)
cat("\n=== ARIMA Order Stability Across Sub-samples ===\n")
print(stab_df)
cat("Consistent order = stable specification\n")

# Sensitivity: re-compute RMSE and SSR on shorter window (2023-2025)
sens_idx <- test$date >= "2023-01-01"
sens_act <- actual[sens_idx]
sens_fcs <- lapply(fcs, function(f) f[sens_idx])
sens_res <- data.frame(
  Model     = models,
  RMSE_full = round(sapply(fcs,      function(f) rmse(actual,  f)), 6),
  RMSE_2023 = round(sapply(sens_fcs, function(f) rmse(sens_act, f)), 6),
  SSR_full  = round(sapply(fcs,      function(f) ssr(actual,  f)), 4),
  SSR_2023  = round(sapply(sens_fcs, function(f) ssr(sens_act, f)), 4)
)
cat("\n=== Sensitivity: RMSE/SSR by Evaluation Window ===\n")
cat("(Full = Jan 2022-Jan 2025 | 2023 = Jan 2023-Jan 2025)\n\n")
print(sens_res)

rank_corr <- cor(rank(sens_res$RMSE_full), rank(sens_res$RMSE_2023),
                 method = "spearman")
cat("\nSpearman rank correlation (RMSE full vs 2023):",
    round(rank_corr, 3), "\n")
cat(ifelse(rank_corr > 0.7,
           "=> Rankings consistent across windows - results are robust.",
           "=> Rankings differ - results are sensitive to period choice."), "\n")

# 7. DIAGNOSTICS 

a_resid <- as.numeric(residuals(arima_fit))
z_garch <- as.numeric(residuals(garch_fit, standardize = TRUE))

cat("\n=== ARIMA Diagnostics ===\n")
cat("Ljung-Box (residuals)  : p =",
    round(Box.test(a_resid,   lag = m, type = "Ljung-Box")$p.value, 4),
    "(H0: white noise - should NOT reject)\n")
cat("Ljung-Box (sq.residuals): p =",
    round(Box.test(a_resid^2, lag = m, type = "Ljung-Box")$p.value, 4),
    "(H0: no ARCH - rejection justifies GARCH)\n")
cat("ARCH-LM test           : p =",
    round(ArchTest(a_resid, lags = m)$p.value, 4),
    "(H0: no ARCH effects)\n")

cat("\n=== GARCH(1,1) Diagnostics ===\n")
z_egarch <- as.numeric(residuals(egarch_fit, standardize = TRUE))
cat("ARCH-LM EGARCH std.resid: p =",
    round(ArchTest(z_egarch, lags = 12)$p.value, 4), "\n")
cat("ARCH-LM (std. residuals): p =",
    round(ArchTest(z_garch, lags = 12)$p.value, 4),
    "(should NOT reject - ARCH effects removed)\n")
cat("Ljung-Box (std. residuals): p =",
    round(Box.test(z_garch, lag = m, type = "Ljung-Box")$p.value, 4), "\n")
cat("alpha1:", round(coef_g["alpha1"], 4),
    "| beta1:", round(coef_g["beta1"], 4),
    "| Persistence:", persistence, "\n")

cat("\n=== VAR Diagnostics ===\n")
print(serial.test(var_fit, lags.pt = m, type = "PT.asymptotic"))

# Residual ACF plots
par(mfrow = c(1, 2))
acf(a_resid,   lag.max = 24, main = "ACF: ARIMA Residuals")
acf(a_resid^2, lag.max = 24, main = "ACF: Squared Residuals")
par(mfrow = c(1, 1))

# Q-Q plot: are ARIMA residuals normally distributed?
tibble(residual = a_resid) %>%
  ggplot(aes(sample = residual)) +
  stat_qq(colour = "steelblue", size = 1.5) +
  stat_qq_line(colour = "red", linetype = "dashed", linewidth = 0.8) +
  labs(title = "Q-Q Plot: ARIMA Residuals",
       subtitle = "Points on red line = normally distributed",
       x = "Theoretical Quantiles", y = "Sample Quantiles") +
  theme_classic()

# Standardized GARCH residuals
tibble(date = train$date, z = z_garch) %>%
  ggplot(aes(date, z)) +
  geom_line(colour = "steelblue", linewidth = 0.5) +
  geom_hline(yintercept = c(-2, 0, 2),
             linetype   = c("dashed","dotted","dashed"),
             colour     = c("red","grey60","red")) +
  labs(title = "GARCH(1,1) Standardized Residuals (should stay within ±2)",
       x = NULL, y = "Standardized Residual") +
  theme_classic() 

# 8. SAVE 

save(data, train, test,
     arima_fit, garch_fit, egarch_fit, var_fit,
     lasso_cv, tree_fit, rf_fit,
     results, ml_comparison, fc_df, stab_df, sens_res,
     file = "40495807-data.RData")

cat("\nDone. All objects saved to 40495807.RData\n")

# Close PDF device — all plots now written to 40495807_plots.pdf
dev.off()
cat("All plots saved to: 40495807_plots.pdf\n")


