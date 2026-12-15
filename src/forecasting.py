"""Sales forecasts turned into cash forecasts, with leakage-free backtesting.

At an origin day t everything up to t is known. A model forecasts daily sales for
t+1..t+H, then the cash flow engine runs on history + forecast. Payments already
committed by past sales, and scheduled payroll and rent, are therefore exact.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .cashflow import build_cashflow
from .runtime import get_device

BASELINES = ["mean_28d", "month_average", "last_year"]
CATEGORICAL = ["month", "weekday"]
MIN_HISTORY = 372  # days needed before "same period last year" exists


def make_features(sales, origins, horizon):
    """One row per (origin, step ahead). Uses only sales up to each origin."""
    values, dates = sales.to_numpy(float), sales.index
    rows = []
    for t in origins:
        if t < MIN_HISTORY:
            raise ValueError("Origin has less than a year of history")
        past = values[: t + 1]
        means = {f"mean_{w}d": past[-w:].mean() for w in (7, 28, 91, 365)}
        month_totals = np.bincount(dates.month[: t + 1], weights=past, minlength=13)
        month_counts = np.bincount(dates.month[: t + 1], minlength=13)
        for k in range(1, horizon + 1):
            day = dates[t] + pd.Timedelta(days=k)
            j = t + k - 364  # same weekday last year, always <= t for k <= 364
            rows.append({
                "origin": t, "step": k, **means,
                "month": day.month, "weekday": day.day_of_week, "day_of_month": day.day,
                "year_sin": np.sin(2 * np.pi * day.day_of_year / 365.25),
                "year_cos": np.cos(2 * np.pi * day.day_of_year / 365.25),
                "month_average": month_totals[day.month] / month_counts[day.month],
                "last_year": past[j - 7: j + 8].mean(),
            })
    return pd.DataFrame(rows)


def training_data(sales, train_end, horizon):
    """All (origin, step) pairs whose TARGET day is not after train_end."""
    X = make_features(sales, range(MIN_HISTORY, train_end), horizon)
    target_pos = X["origin"] + X["step"]
    keep = target_pos <= train_end
    return X[keep], sales.to_numpy(float)[target_pos[keep]]


def make_models():
    """Small, fixed settings. Nothing is tuned on the test folds."""
    features = [f"mean_{w}d" for w in (7, 28, 91, 365)] + ["day_of_month", "year_sin", "year_cos",
                                                           "month_average", "last_year", "step"]
    models = {
        "ridge": make_pipeline(
            ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
                               ("num", StandardScaler(), features)]),
            Ridge(alpha=10.0)),
        "hist_gbm": make_pipeline(
            ColumnTransformer([("all", "passthrough", CATEGORICAL + features)]),
            HistGradientBoostingRegressor(max_depth=3, learning_rate=0.03, max_iter=200,
                                          min_samples_leaf=200, random_state=0)),
    }
    try:
        from xgboost import XGBRegressor
        models["xgboost"] = make_pipeline(
            ColumnTransformer([("all", "passthrough", CATEGORICAL + features)]),
            XGBRegressor(max_depth=3, learning_rate=0.03, n_estimators=200, min_child_weight=200,
                         tree_method="hist", device=get_device(), random_state=0))
    except ImportError:
        print("xgboost not installed; skipping it")
    return models


def ridge_forecast(daily, days=30):
    """Ridge forecast of daily sales for the days after the data ends, trained on all history."""
    last = len(daily) - 1
    X, y = training_data(daily["sales"], last, days)
    model = make_models()["ridge"].fit(X, y)
    return np.clip(model.predict(make_features(daily["sales"], [last], days)), 0, None)


def cash_forecast(daily, origin, sales_forecast, cash, time):
    """Net cash flow for the days after origin, given a daily sales forecast."""
    history = daily.iloc[: origin + 1]
    recent = history.iloc[-365:]
    total = recent["sales"].sum()
    index = pd.date_range(history.index[-1] + pd.Timedelta(days=1), periods=len(sales_forecast), name="Date")
    future = pd.DataFrame({
        "sales": sales_forecast,
        "list_value": np.asarray(sales_forecast) * recent["list_value"].sum() / total,
        "refunds": np.asarray(sales_forecast) * recent["refunds"].sum() / total,
        "marketing_signal": recent["marketing_signal"].mean(),
    }, index=index)
    cf, _ = build_cashflow(pd.concat([history[future.columns], future]), cash, time)
    return cf["net_cash_flow"].iloc[-len(sales_forecast):].to_numpy()


def make_splits(n_days, validation):
    """TimeSeriesSplit over forecast origins; every origin keeps a full horizon of actuals."""
    horizon = max(validation["horizons_days"])
    splitter = TimeSeriesSplit(n_splits=validation["n_splits"], test_size=validation["test_size_days"],
                               gap=horizon)
    return list(splitter.split(np.arange(n_days - horizon)))


def backtest(daily, cfg):
    """Forecast from every test-fold origin with every model. Returns one row per forecast."""
    cash, time, validation = cfg["cash"], cfg["time"], cfg["validation"]
    horizons = validation["horizons_days"]
    horizon = max(horizons)
    actual, baseline = build_cashflow(daily, cash, time)
    sales = daily["sales"]
    results = []
    for fold, (train, test) in enumerate(make_splits(len(daily), validation), start=1):
        train_end = int(train[-1])
        if daily.index[train_end] <= baseline["calibration_end"]:
            raise ValueError("Training must end after the calibration window")
        X_train, y_train = training_data(sales, train_end, horizon)
        X_test = make_features(sales, test, horizon)
        predictions = {name: X_test[name].to_numpy() for name in BASELINES}
        for name, model in make_models().items():
            predictions[name] = np.clip(model.fit(X_train, y_train).predict(X_test), 0, None)
        for i, t in enumerate(test):
            day = daily.index[t]
            balance = actual.at[day, "cash_balance"]
            window = actual.loc[day:].iloc[1: horizon + 1]
            true_sales = sales.iloc[t + 1: t + horizon + 1].to_numpy()
            for name, pred in predictions.items():
                sales_hat = pred[i * horizon: (i + 1) * horizon]
                ncf_hat = cash_forecast(daily, t, sales_hat, cash, time)
                balance_hat = balance + np.cumsum(ncf_hat)
                for h in horizons:
                    results.append({
                        "fold": fold, "origin": day, "model": name, "horizon": h,
                        "sales_actual": true_sales[:h].sum(), "sales_forecast": sales_hat[:h].sum(),
                        "ncf_actual": window["net_cash_flow"].iloc[:h].sum(), "ncf_forecast": ncf_hat[:h].sum(),
                        "low_actual": window["cash_balance"].iloc[:h].min(), "low_forecast": balance_hat[:h].min(),
                    })
    return pd.DataFrame(results)


def summarize(results):
    """Mean absolute error per model and horizon."""
    r = results.copy()
    for key in ["sales", "ncf", "low"]:
        r[f"{key}_mae"] = (r[f"{key}_forecast"] - r[f"{key}_actual"]).abs()
    return r.groupby(["horizon", "model"])[["sales_mae", "ncf_mae", "low_mae"]].mean()
