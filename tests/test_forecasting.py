import numpy as np
import pandas as pd

from src.cashflow import build_cashflow
from src.config import load_config
from src.forecasting import (MIN_HISTORY, cash_forecast, make_features, make_splits,
                             training_data)


def test_features_ignore_everything_after_the_origin(make_daily):
    sales = make_daily(500)["sales"]
    changed = sales.copy()
    changed.iloc[401:] *= 10
    pd.testing.assert_frame_equal(make_features(sales, [400], 30), make_features(changed, [400], 30))


def test_training_targets_stop_at_train_end(make_daily):
    X, y = training_data(make_daily(500)["sales"], 420, 30)
    assert (X["origin"] + X["step"]).max() == 420
    assert X["origin"].min() == MIN_HISTORY and len(X) == len(y)


def test_splits_are_ordered_with_a_gap():
    validation = load_config()["validation"]
    for train, test in make_splits(1461, validation):
        assert test[0] - train[-1] - 1 == 30
        assert test[-1] + 30 < 1461


def test_perfect_sales_forecast_gives_exact_cash_flow(make_daily):
    """With the true future inputs, history + forecast must reproduce the actual cash flow."""
    cfg = load_config()
    daily = make_daily(500)
    daily["marketing_signal"] = 3000.0
    actual, _ = build_cashflow(daily, cfg["cash"], cfg["time"])
    ncf = cash_forecast(daily, 400, daily["sales"].iloc[401:431].to_numpy(), cfg["cash"], cfg["time"])
    assert np.allclose(ncf, actual["net_cash_flow"].iloc[401 - cfg["time"]["warmup_days"]:][:30])
