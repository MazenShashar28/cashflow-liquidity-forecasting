import numpy as np
import pandas as pd
import pytest

from src.cashflow import build_cashflow
from src.config import load_config
from src.scenarios import max_safe_sales_drop, simulate


def test_shock_leaves_the_past_and_the_buffer_unchanged(make_daily):
    cfg, daily = load_config(), make_daily(400)
    start = daily.index[300]
    base, base_info = build_cashflow(daily, cfg["cash"], cfg["time"])
    for shock in cfg["scenarios"]["cases"].values():
        out, info = build_cashflow(daily, cfg["cash"], cfg["time"], shock, start)
        pd.testing.assert_frame_equal(out.loc[:daily.index[299]], base.loc[:daily.index[299]])
        assert info["min_cash_buffer"] == base_info["min_cash_buffer"]


def test_new_payment_terms_apply_only_to_new_sales(make_daily):
    cfg, daily = load_config(), make_daily(400)
    start = daily.index[300]
    out, _ = build_cashflow(daily, cfg["cash"], cfg["time"],
                            {"supplier_payment_schedule": {15: 1.0}}, start)
    cost = daily["list_value"] * cfg["cash"]["cogs_ratio"]
    # day 316 pays both the last 30-day invoice group and the first 15-day ones
    assert np.isclose(out.at[daily.index[316], "supplier_payments"], cost.iloc[286] + cost.iloc[301])


def test_sales_drop_lowers_cash_and_break_even_is_consistent(make_daily):
    cfg, daily = load_config(), make_daily(400)
    base, _ = simulate(daily, cfg, {})
    low, _ = simulate(daily, cfg, {"sales_multiplier": 0.8})
    assert low["cash_balance"].iloc[-1] < base["cash_balance"].iloc[-1]
    drop = max_safe_sales_drop(daily, cfg)
    safe, _ = simulate(daily, cfg, {"sales_multiplier": 1 - drop})
    assert (safe["liquidity_gap"] == 0).all()


def test_misspelled_shock_is_rejected(make_daily):
    cfg, daily = load_config(), make_daily(400)
    with pytest.raises(ValueError):
        build_cashflow(daily, cfg["cash"], cfg["time"], {"sales_multipler": 0.5}, daily.index[300])


def test_supplied_forecast_sets_horizon_and_is_shocked(make_daily):
    cfg, daily = load_config(), make_daily(400)
    sales = np.full(30, 1000.0)
    base, _ = simulate(daily, cfg, {}, 5000.0, sales)
    down, _ = simulate(daily, cfg, {"sales_multiplier": 0.5}, 5000.0, sales)
    assert len(base) == len(down) == 30
    assert down["total_inflow"].sum() < base["total_inflow"].sum()
