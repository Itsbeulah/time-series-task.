import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import mean_squared_error
from math import sqrt

from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.holtwinters import SimpleExpSmoothing, ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

# -----------------------------
# Paths
# -----------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "time_series_monthly_2015_2024.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True, parents=True)

# -----------------------------
# Load data
# -----------------------------
df = pd.read_csv(DATA, parse_dates=["date"])
df = df.sort_values("date")
df = df.set_index("date").asfreq("MS")  # ensure monthly start frequency
ts = df["value"]

# -----------------------------
# 1) Plot raw series
# -----------------------------
plt.figure(figsize=(10, 4))
plt.plot(ts)
plt.title("Monthly Time Series (2015–2024)")
plt.xlabel("Date")
plt.ylabel("Value")
plt.tight_layout()
plt.savefig(OUT / "01_series.png", dpi=150)
plt.close()

# -----------------------------
# 2) Decomposition (additive)
# -----------------------------
# You can switch to model="multiplicative" if the seasonal amplitude grows with trend
decomp = seasonal_decompose(ts, model="additive", period=12)

fig = decomp.plot()
fig.set_size_inches(10, 8)
plt.tight_layout()
fig.savefig(OUT / "02_decomposition.png", dpi=150)
plt.close(fig)

# -----------------------------
# 3) Moving Average (12-month)
# -----------------------------
ma_12 = ts.rolling(window=12, min_periods=1).mean()

plt.figure(figsize=(10, 4))
plt.plot(ts, label="Original")
plt.plot(ma_12, label="12-Month Moving Average")
plt.legend()
plt.title("Moving Average Smoothing")
plt.xlabel("Date")
plt.ylabel("Value")
plt.tight_layout()
plt.savefig(OUT / "03_moving_average.png", dpi=150)
plt.close()

# -----------------------------
# 4) Exponential Smoothing
#    - Simple Exp Smoothing (no trend/seasonality)
#    - Holt-Winters (trend + seasonality)
# -----------------------------
# Simple Exp Smoothing (SES)
ses_model = SimpleExpSmoothing(ts, initialization_method="estimated").fit()
ses_fitted = ses_model.fittedvalues

plt.figure(figsize=(10, 4))
plt.plot(ts, label="Original")
plt.plot(ses_fitted, label="SES Fitted")
plt.legend()
plt.title("Simple Exponential Smoothing")
plt.xlabel("Date")
plt.ylabel("Value")
plt.tight_layout()
plt.savefig(OUT / "04a_ses.png", dpi=150)
plt.close()

# Holt-Winters: trend + seasonal (additive)
hw_model = ExponentialSmoothing(
    ts,
    trend="add",
    seasonal="add",
    seasonal_periods=12,
    initialization_method="estimated"
).fit()
hw_fitted = hw_model.fittedvalues

plt.figure(figsize=(10, 4))
plt.plot(ts, label="Original")
plt.plot(hw_fitted, label="Holt-Winters Fitted")
plt.legend()
plt.title("Holt-Winters (Additive)")
plt.xlabel("Date")
plt.ylabel("Value")
plt.tight_layout()
plt.savefig(OUT / "04b_holt_winters.png", dpi=150)
plt.close()

# -----------------------------
# 5) Train/Test split for forecasting
# -----------------------------
# Use last 12 months as test
horizon = 12
train = ts.iloc[:-horizon]
test = ts.iloc[-horizon:]

# -----------------------------
# 6) SARIMA model
#    You can adjust orders based on ACF/PACF or try a few combos.
#    Since data is monthly with yearly seasonality, include seasonal order (P,D,Q,12).
# -----------------------------
# A reasonable starting point:
order = (1,1,1)          # ARIMA(p,d,q)
seasonal_order = (1,1,1,12)  # (P,D,Q,s)

sarima = SARIMAX(train, order=order, seasonal_order=seasonal_order, enforce_stationarity=False, enforce_invertibility=False)
sarima_fit = sarima.fit(disp=False)

# Forecast on test horizon
sarima_forecast = sarima_fit.get_forecast(steps=horizon)
y_pred = sarima_forecast.predicted_mean
y_pred_ci = sarima_forecast.conf_int()

# -----------------------------
# 7) Evaluate (RMSE)
# -----------------------------
rmse = sqrt(mean_squared_error(test, y_pred))
print(f"SARIMA{order}x{seasonal_order} RMSE: {rmse:.3f}")

# Save forecast plot
plt.figure(figsize=(10, 4))
plt.plot(train.index, train, label="Train")
plt.plot(test.index, test, label="Test")
plt.plot(y_pred.index, y_pred, label="SARIMA Forecast")
plt.fill_between(y_pred_ci.index, y_pred_ci.iloc[:,0], y_pred_ci.iloc[:,1], alpha=0.2, label="95% CI")
plt.legend()
plt.title(f"SARIMA Forecast vs Test (RMSE: {rmse:.2f})")
plt.xlabel("Date")
plt.ylabel("Value")
plt.tight_layout()
plt.savefig(OUT / "05_forecast_test.png", dpi=150)
plt.close()

# -----------------------------
# 8) Refit on full data & future forecast (next 12 months)
# -----------------------------
sarima_full = SARIMAX(ts, order=order, seasonal_order=seasonal_order, enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
future_steps = 12
future_forecast = sarima_full.get_forecast(steps=future_steps)
f_pred = future_forecast.predicted_mean
f_ci = future_forecast.conf_int()

# Save future forecast plot
plt.figure(figsize=(10, 4))
plt.plot(ts.index, ts, label="History")
plt.plot(f_pred.index, f_pred, label="Future Forecast")
plt.fill_between(f_ci.index, f_ci.iloc[:,0], f_ci.iloc[:,1], alpha=0.2, label="95% CI")
plt.legend()
plt.title("Next 12 Months Forecast (SARIMA)")
plt.xlabel("Date")
plt.ylabel("Value")
plt.tight_layout()
plt.savefig(OUT / "06_future_forecast.png", dpi=150)
plt.close()

# -----------------------------
# 9) Save numeric outputs
# -----------------------------
# Save test vs pred for reference
pd.DataFrame({
    "actual": test,
    "pred": y_pred
}).to_csv(OUT / "test_vs_pred.csv")

# Save future forecast values & CIs
f_df = pd.concat([f_pred.rename("forecast"), f_ci], axis=1)
f_df.to_csv(OUT / "future_forecast.csv")

print("All figures and CSVs saved to:", OUT.resolve())
