"""
Predictive Analytics: Forecasting Revenue from Historical Data
=================================================================
A complete, reusable workflow for time-series forecasting with
regression models.

Pipeline:
  1. Load/generate historical data (with realistic messiness: a few
     missing months, a couple of outliers) and clean it
  2. Engineer features: trend index, seasonal (Fourier) terms, lags,
     rolling averages
  3. Time-based train/holdout split (never shuffle time series data)
  4. Fit three models of increasing complexity and a naive baseline:
       - Seasonal naive (baseline)
       - Linear Regression (trend + seasonality)
       - Random Forest Regressor (trend + seasonality + lag features)
       - Gradient Boosting Regressor (same features as Random Forest)
  5. Evaluate each on the held-out months: MAE, RMSE, MAPE, R^2
  6. Refit the best model on all available data and produce a
     recursive multi-step forecast with residual-based confidence
     bands that widen with the forecast horizon
  7. Export results (CSV + JSON) for reporting/dashboards

Swap `generate_historical_revenue()` for `pd.read_csv("your_series.csv")`
(one row per period with a date and a target column) and the rest of the
pipeline runs unchanged, provided you rename your columns to `date` and
`revenue` or adjust TARGET_COL below.
"""

import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RNG_SEED = 7
TARGET_COL = "revenue"
N_HISTORY_MONTHS = 42
HOLDOUT_MONTHS = 6
FORECAST_HORIZON = 6

# --------------------------------------------------------------------------
# 1. Data generation + cleaning (swap for real data)
# --------------------------------------------------------------------------
def generate_historical_revenue(n_months=N_HISTORY_MONTHS, seed=RNG_SEED):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-06-01", periods=n_months, freq="MS")

    base = 82000
    trend = np.linspace(0, 46000, n_months)  # steady growth over the window
    month_of_year = dates.month
    seasonal = 14000 * np.sin(2 * np.pi * (month_of_year - 3) / 12) + 9000 * (month_of_year >= 11)
    noise = rng.normal(0, 4200, n_months)
    revenue = base + trend + seasonal + noise

    df = pd.DataFrame({"date": dates, TARGET_COL: revenue})

    # Inject realistic messiness: a couple of missing months and one outlier spike
    missing_idx = rng.choice(np.arange(4, n_months - 6), size=2, replace=False)
    df.loc[missing_idx, TARGET_COL] = np.nan
    outlier_idx = rng.choice(np.arange(4, n_months - 6), size=1)
    df.loc[outlier_idx, TARGET_COL] *= 1.55

    return df


def clean_data(df):
    df = df.sort_values("date").reset_index(drop=True)
    n_missing = df[TARGET_COL].isna().sum()

    # Outlier detection via rolling z-score, then winsorize (cap, don't drop --
    # dropping a month breaks the time index for lag features)
    rolling_mean = df[TARGET_COL].rolling(5, center=True, min_periods=2).mean()
    rolling_std = df[TARGET_COL].rolling(5, center=True, min_periods=2).std()
    z = (df[TARGET_COL] - rolling_mean) / rolling_std.replace(0, np.nan)
    outliers = z.abs() > 2.8
    n_outliers = int(outliers.sum())
    df.loc[outliers, TARGET_COL] = rolling_mean[outliers]

    # Interpolate missing months on the time axis, then fill any remaining
    # edge NaNs with forward/back fill
    df[TARGET_COL] = df[TARGET_COL].interpolate(method="linear").ffill().bfill()

    print(f"Cleaning: interpolated {n_missing} missing months, capped {n_outliers} outlier(s).")
    return df


# --------------------------------------------------------------------------
# 2. Feature engineering
# --------------------------------------------------------------------------
def add_features(df):
    df = df.copy()
    df["t"] = np.arange(len(df))  # trend index
    df["month"] = df["date"].dt.month
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["lag_1"] = df[TARGET_COL].shift(1)
    df["lag_3"] = df[TARGET_COL].shift(3)
    df["lag_12"] = df[TARGET_COL].shift(12)
    df["roll_mean_3"] = df[TARGET_COL].shift(1).rolling(3).mean()
    return df

TREND_SEASON_FEATURES = ["t", "month_sin", "month_cos"]
FULL_FEATURES = TREND_SEASON_FEATURES + ["lag_1", "lag_3", "lag_12", "roll_mean_3"]


# --------------------------------------------------------------------------
# 3-5. Train / holdout split, fit models, evaluate
# --------------------------------------------------------------------------
def seasonal_naive_forecast(train, test):
    """Predict each month using the value from 12 months prior; fall back
    to the last observed value if no such month exists yet."""
    combined = pd.concat([train, test]).reset_index(drop=True)
    preds = []
    for i in test.index:
        pos = combined.index[combined["date"] == test.loc[i, "date"]][0]
        if pos - 12 >= 0:
            preds.append(combined.loc[pos - 12, TARGET_COL])
        else:
            preds.append(combined.loc[pos - 1, TARGET_COL])
    return np.array(preds)


def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)
    r2 = r2_score(y_true, y_pred)
    return dict(mae=round(mae, 1), rmse=round(rmse, 1), mape=round(mape, 2), r2=round(r2, 3))


def main():
    raw = generate_historical_revenue()
    clean = clean_data(raw)
    feat = add_features(clean)

    train = feat.iloc[:-HOLDOUT_MONTHS].copy()
    test = feat.iloc[-HOLDOUT_MONTHS:].copy()
    # Rows used for lag-based models need complete lag history
    train_full = train.dropna(subset=FULL_FEATURES)

    results = {}
    predictions = {}

    # --- Baseline: seasonal naive --------------------------------------
    preds_naive = seasonal_naive_forecast(clean[["date", TARGET_COL]].iloc[:-HOLDOUT_MONTHS],
                                           clean[["date", TARGET_COL]].iloc[-HOLDOUT_MONTHS:])
    results["Seasonal naive"] = evaluate(test[TARGET_COL].values, preds_naive)
    predictions["Seasonal naive"] = preds_naive

    # --- Linear Regression: trend + seasonality only --------------------
    lr = LinearRegression()
    lr.fit(train[TREND_SEASON_FEATURES], train[TARGET_COL])
    preds_lr = lr.predict(test[TREND_SEASON_FEATURES])
    results["Linear Regression"] = evaluate(test[TARGET_COL].values, preds_lr)
    predictions["Linear Regression"] = preds_lr

    # --- Random Forest: trend + seasonality + lags -----------------------
    rf = RandomForestRegressor(n_estimators=300, max_depth=5, random_state=RNG_SEED)
    rf.fit(train_full[FULL_FEATURES], train_full[TARGET_COL])
    preds_rf = rf.predict(test[FULL_FEATURES])
    results["Random Forest"] = evaluate(test[TARGET_COL].values, preds_rf)
    predictions["Random Forest"] = preds_rf

    # --- Gradient Boosting: same features as Random Forest ---------------
    gb = GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.06, random_state=RNG_SEED)
    gb.fit(train_full[FULL_FEATURES], train_full[TARGET_COL])
    preds_gb = gb.predict(test[FULL_FEATURES])
    results["Gradient Boosting"] = evaluate(test[TARGET_COL].values, preds_gb)
    predictions["Gradient Boosting"] = preds_gb

    print("\nModel comparison on holdout (last {} months):".format(HOLDOUT_MONTHS))
    for name, m in results.items():
        print(f"  {name:20s} MAE={m['mae']:>9,.0f}  RMSE={m['rmse']:>9,.0f}  MAPE={m['mape']:>5.2f}%  R2={m['r2']:.3f}")

    best_model_name = min(results, key=lambda k: results[k]["mae"])
    print(f"\nBest model by MAE: {best_model_name}")

    # --------------------------------------------------------------------
    # 6. Refit best model on full data, forecast forward recursively
    # --------------------------------------------------------------------
    full_feat = add_features(clean)
    history_resid_std = (test[TARGET_COL].values - predictions[best_model_name])
    resid_std = float(np.std(history_resid_std))

    use_lags = best_model_name in ("Random Forest", "Gradient Boosting")
    if best_model_name == "Random Forest":
        final_model = RandomForestRegressor(n_estimators=300, max_depth=5, random_state=RNG_SEED)
        final_model.fit(full_feat.dropna(subset=FULL_FEATURES)[FULL_FEATURES], full_feat.dropna(subset=FULL_FEATURES)[TARGET_COL])
    elif best_model_name == "Gradient Boosting":
        final_model = GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.06, random_state=RNG_SEED)
        final_model.fit(full_feat.dropna(subset=FULL_FEATURES)[FULL_FEATURES], full_feat.dropna(subset=FULL_FEATURES)[TARGET_COL])
    elif best_model_name == "Linear Regression":
        final_model = LinearRegression()
        final_model.fit(full_feat[TREND_SEASON_FEATURES], full_feat[TARGET_COL])
    else:
        final_model = None  # seasonal naive handled separately below

    last_date = clean["date"].max()
    future_dates = pd.date_range(last_date + pd.offsets.MonthBegin(1), periods=FORECAST_HORIZON, freq="MS")
    working = clean[["date", TARGET_COL]].copy()

    forecast_rows = []
    for h, fdate in enumerate(future_dates, start=1):
        row = pd.DataFrame({"date": [fdate], TARGET_COL: [np.nan]})
        tmp = pd.concat([working, row], ignore_index=True)
        tmp_feat = add_features(tmp)
        x_new = tmp_feat.iloc[[-1]]

        if best_model_name == "Seasonal naive":
            pos = len(tmp_feat) - 1
            pred = tmp_feat.loc[pos - 12, TARGET_COL] if pos - 12 >= 0 else working[TARGET_COL].iloc[-1]
        elif use_lags:
            pred = float(final_model.predict(x_new[FULL_FEATURES])[0])
        else:
            pred = float(final_model.predict(x_new[TREND_SEASON_FEATURES])[0])

        working = pd.concat([working, pd.DataFrame({"date": [fdate], TARGET_COL: [pred]})], ignore_index=True)
        band = resid_std * (h ** 0.5) * 1.28  # ~80% interval, widening with horizon
        forecast_rows.append(dict(
            date=fdate.strftime("%Y-%m-%d"),
            forecast=round(pred, 0),
            lower=round(pred - band, 0),
            upper=round(pred + band, 0),
        ))

    # --------------------------------------------------------------------
    # Feature importance (best tree model, if applicable)
    # --------------------------------------------------------------------
    feature_importance = []
    if best_model_name in ("Random Forest", "Gradient Boosting") and final_model is not None:
        importances = final_model.feature_importances_
        feature_importance = sorted(
            [{"feature": f, "importance": round(float(v), 4)} for f, v in zip(FULL_FEATURES, importances)],
            key=lambda d: d["importance"], reverse=True,
        )
    elif best_model_name == "Linear Regression" and final_model is not None:
        coefs = np.abs(final_model.coef_)
        total = coefs.sum() or 1.0
        feature_importance = sorted(
            [{"feature": f, "importance": round(float(c) / float(total), 4)} for f, c in zip(TREND_SEASON_FEATURES, coefs)],
            key=lambda d: d["importance"], reverse=True,
        )

    # --------------------------------------------------------------------
    # 7. Export
    # --------------------------------------------------------------------
    historical = [
        {"date": d.strftime("%Y-%m-%d"), "actual": round(float(v), 0)}
        for d, v in zip(clean["date"], clean[TARGET_COL])
    ]
    backtest = [
        {"date": d.strftime("%Y-%m-%d"), "actual": round(float(a), 0), "predicted": round(float(p), 0)}
        for d, a, p in zip(test["date"], test[TARGET_COL], predictions[best_model_name])
    ]

    export = dict(
        target=TARGET_COL,
        best_model=best_model_name,
        holdout_months=HOLDOUT_MONTHS,
        forecast_horizon=FORECAST_HORIZON,
        model_comparison=[{"model": k, **v} for k, v in results.items()],
        historical=historical,
        backtest=backtest,
        forecast=forecast_rows,
        feature_importance=feature_importance,
        residual_std=round(resid_std, 1),
    )
    with open("/home/claude/forecast_results.json", "w") as f:
        json.dump(export, f, indent=2)

    out_df = pd.DataFrame(historical)
    out_df.to_csv("/home/claude/historical_clean.csv", index=False)
    pd.DataFrame(forecast_rows).to_csv("/home/claude/forecast_output.csv", index=False)

    # --------------------------------------------------------------------
    # Diagnostic plots
    # --------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    names = list(results.keys())
    maes = [results[n]["mae"] for n in names]
    axes[0].barh(names, maes, color=["#8B94A3", "#6EA8FE", "#4FD1A5", "#F5B942"][:len(names)])
    axes[0].set_xlabel("MAE (lower is better)")
    axes[0].set_title("Model comparison")
    axes[0].invert_yaxis()

    resid = test[TARGET_COL].values - predictions[best_model_name]
    axes[1].scatter(predictions[best_model_name], resid, color="#4FD1A5")
    axes[1].axhline(0, color="#F2665A", linestyle="--")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Residual")
    axes[1].set_title(f"Residuals — {best_model_name}")
    fig.tight_layout()
    fig.savefig("/home/claude/model_evaluation.png", dpi=140)
    plt.close(fig)

    print("\nSaved: forecast_results.json, historical_clean.csv, forecast_output.csv, model_evaluation.png")


if __name__ == "__main__":
    main()
