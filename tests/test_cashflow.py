import numpy as np
import pandas as pd
import pytest

from src.cashflow import build_cashflow, lagged
from src.config import load_config
from src.data import build_daily


def test_lagged_moves_money_forward_only():
    out = lagged(pd.Series([100.0, 0, 0]), {0: 0.25, 2: 0.75})
    assert out.tolist() == [25, 0, 75]


@pytest.mark.parametrize("schedule", [{0: 0.5}, {-1: 1.0}])
def test_bad_schedules_are_rejected(schedule):
    with pytest.raises(ValueError):
        lagged(pd.Series([1.0]), schedule)


def test_identities_hold(make_daily):
    cfg = load_config()
    cf, base = build_cashflow(make_daily(), cfg["cash"], cfg["time"])
    assert np.allclose(cf["net_cash_flow"], cf["total_inflow"] - cf["total_outflow"])
    assert np.allclose(cf["cash_balance"], base["opening_cash"] + cf["net_cash_flow"].cumsum())
    assert np.allclose(cf["liquidity_gap"], np.maximum(0, base["min_cash_buffer"] - cf["cash_balance"]))


def test_future_sales_do_not_change_the_past(make_daily):
    cfg = load_config()
    daily = make_daily()
    changed = daily.copy()
    changed.iloc[150:] *= 10
    a, _ = build_cashflow(daily, cfg["cash"], cfg["time"])
    b, _ = build_cashflow(changed, cfg["cash"], cfg["time"])
    cutoff = daily.index[149]
    pd.testing.assert_frame_equal(a.loc[:cutoff], b.loc[:cutoff])


def test_build_daily_fills_gaps_and_caps_returns():
    tx = pd.DataFrame({"Transaction_ID": [1, 2], "Date": pd.to_datetime(["2024-01-01", "2024-01-03"]),
                       "Units_Sold": [2, 1], "Unit_Price": [10.0, 10.0], "Sales_Amount": [20.0, 10.0],
                       "Returns": [5, 0], "Marketing_Spend": [1.0, 1.0]})
    daily = build_daily(tx)
    assert len(daily) == 3 and daily["sales"].iloc[1] == 0
    assert daily["refunds"].iloc[0] == 20
