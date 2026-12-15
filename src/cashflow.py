"""Net Cash Flow, cash balance and Liquidity Gap (see docs/PROJECT_DETAILS.md)."""
import numpy as np
import pandas as pd


def lagged(series, schedule):
    """Spread each day's amount over later days according to {lag_days: share}."""
    if not np.isclose(sum(schedule.values()), 1.0):
        raise ValueError(f"Payment shares must sum to 1: {schedule}")
    if any(lag < 0 for lag in schedule):
        raise ValueError("Negative lags would use future data")
    return sum(series.shift(int(lag), fill_value=0) * share for lag, share in schedule.items())


SHOCK_KEYS = {"sales_multiplier", "fixed_cost_multiplier", "cogs_ratio",
              "collection_schedule", "supplier_payment_schedule"}


def build_cashflow(daily, cash, time, shock=None, shock_start=None):
    """Return (cash flow table after warm-up, dict of fixed baseline quantities).

    A what-if `shock` changes only sales and payments dated from `shock_start` on:
    earlier sales keep their original payment terms.
    """
    shock = shock or {}
    if set(shock) - SHOCK_KEYS:
        raise ValueError(f"Unknown shock settings: {sorted(set(shock) - SHOCK_KEYS)}")
    calib_days, warmup = time["calibration_days"], time["warmup_days"]
    longest_lag = max(*cash["collection_schedule"], *cash["supplier_payment_schedule"],
                      cash["refund_lag_days"], cash["marketing_payment_lag_days"])
    if warmup <= longest_lag:
        raise ValueError("warmup_days must exceed the longest payment lag")
    if warmup > calib_days:
        raise ValueError("warmup_days must not exceed calibration_days")
    if len(daily) <= calib_days:
        raise ValueError("Not enough history for the calibration window")

    # Scale of fixed costs comes from the earliest days only, never from the future.
    calib = daily.iloc[:calib_days]
    base_sales = calib["sales"].mean()
    base_signal = calib["marketing_signal"].mean()
    if not base_signal > 0:
        raise ValueError("Marketing_Spend is zero throughout the calibration window")

    after = np.zeros(len(daily), dtype=bool)
    if shock:
        if shock_start is None or pd.Timestamp(shock_start) <= daily.index[calib_days - 1]:
            raise ValueError("A shock must start after the calibration window")
        after = daily.index >= pd.Timestamp(shock_start)
        factor = np.where(after, shock.get("sales_multiplier", 1.0), 1.0)
        daily = daily.assign(**{c: daily[c] * factor for c in ["sales", "list_value", "refunds"]})
    fixed_factor = np.where(after, shock.get("fixed_cost_multiplier", 1.0), 1.0)
    cogs_ratio = np.where(after, shock.get("cogs_ratio", cash["cogs_ratio"]), cash["cogs_ratio"])

    def terms(series, key):
        old = lagged(series.where(~after, 0), cash[key])
        return old + lagged(series.where(after, 0), shock.get(key, cash[key]))

    cf = pd.DataFrame(index=daily.index)
    cf["collections"] = terms(daily["sales"], "collection_schedule")
    cf["refunds"] = lagged(daily["refunds"], {cash["refund_lag_days"]: 1.0})
    cf["supplier_payments"] = terms(daily["list_value"] * cogs_ratio, "supplier_payment_schedule")
    # Daily shape from the data, level from an assumed share of baseline sales.
    marketing = daily["marketing_signal"] / base_signal * base_sales * cash["marketing_ratio"]
    cf["marketing"] = lagged(marketing, {cash["marketing_payment_lag_days"]: 1.0})
    cf["variable_opex"] = (daily["sales"] - daily["refunds"]) * cash["variable_opex_ratio"]

    day = cf.index.day
    monthly_payroll = base_sales * 365.25 / 12 * cash["payroll_ratio"]
    cf["payroll"] = np.where(day.isin(cash["payroll_days"]), monthly_payroll / len(cash["payroll_days"]), 0.0) * fixed_factor
    cf["rent"] = np.where(day == 1, base_sales * 365.25 / 12 * cash["rent_ratio"], 0.0) * fixed_factor

    month = cf.index.to_period("M")
    net_by_month = (daily["sales"] - daily["refunds"]).groupby(month).sum()
    previous = net_by_month.shift(1, fill_value=0).reindex(month).to_numpy()
    cf["tax"] = np.where(day == cash["tax_payment_day"], previous * cash["tax_rate"], 0.0)

    outflow_cols = ["refunds", "supplier_payments", "marketing", "variable_opex",
                    "payroll", "rent", "tax"]
    cf["total_inflow"] = cf["collections"]
    cf["total_outflow"] = cf[outflow_cols].sum(axis=1)
    cf["net_cash_flow"] = cf["total_inflow"] - cf["total_outflow"]

    base_daily_outflow = cf["total_outflow"].iloc[warmup:calib_days].mean()
    opening = base_sales * cash["opening_cash_days"]
    buffer = base_daily_outflow * cash["min_cash_buffer_days"]

    cf = cf.iloc[warmup:].copy()
    cf["cash_balance"] = opening + cf["net_cash_flow"].cumsum()
    cf["min_cash_buffer"] = buffer
    cf["headroom"] = cf["cash_balance"] - buffer
    cf["liquidity_gap"] = (-cf["headroom"]).clip(lower=0)

    baseline = {"base_daily_sales": float(base_sales), "base_daily_outflow": float(base_daily_outflow),
                "opening_cash": float(opening), "min_cash_buffer": float(buffer),
                "calibration_end": daily.index[calib_days - 1]}
    return cf, baseline
