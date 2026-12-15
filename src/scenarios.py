"""What-if scenarios on a projection beyond the end of the data."""
import numpy as np
import pandas as pd

from .cashflow import build_cashflow


def project_sales(daily, days, sales=None):
    """Append future days: `sales` if given, otherwise the calendar-month average."""
    index = pd.date_range(daily.index[-1] + pd.Timedelta(days=1), periods=days, name="Date")
    if sales is None:
        sales = daily["sales"].groupby(daily.index.month).mean().loc[index.month].to_numpy()
    sales = np.asarray(sales, dtype=float)
    recent = daily.iloc[-365:]
    future = pd.DataFrame({
        "sales": sales,
        "list_value": sales * recent["list_value"].sum() / recent["sales"].sum(),
        "refunds": sales * recent["refunds"].sum() / recent["sales"].sum(),
        "marketing_signal": recent["marketing_signal"].mean(),
    }, index=index)
    return pd.concat([daily[future.columns], future]), index[0]


def simulate(daily, cfg, shock, starting_cash=None, sales=None):
    """Daily cash position over the projection under one shock."""
    days = cfg["scenarios"]["horizon_days"] if sales is None else len(sales)
    extended, start = project_sales(daily, days, sales)
    cf, baseline = build_cashflow(extended, cfg["cash"], cfg["time"], shock, start)
    if starting_cash is None:  # where the base case stands at the end of the data
        starting_cash = cf["cash_balance"].loc[:start].iloc[-2]
    out = cf.loc[start:, ["total_inflow", "total_outflow", "net_cash_flow"]].copy()
    out["cash_balance"] = starting_cash + out["net_cash_flow"].cumsum()
    out["liquidity_gap"] = (baseline["min_cash_buffer"] - out["cash_balance"]).clip(lower=0)
    return out, baseline


def lean_cash(daily, cfg):
    """A thinner starting position: N days of baseline sales."""
    _, baseline = build_cashflow(daily, cfg["cash"], cfg["time"])
    return baseline["base_daily_sales"] * cfg["scenarios"]["lean_cash_days"]


def summarize_run(out):
    breach = out.index[out["liquidity_gap"] > 0]
    negative = out.index[out["cash_balance"] < 0]
    return {
        "net_cash_flow": out["net_cash_flow"].sum(),
        "lowest_balance": out["cash_balance"].min(),
        "gap_days": len(breach),
        "first_gap_date": str(breach[0].date()) if len(breach) else "none",
        "cash_runs_out": str(negative[0].date()) if len(negative) else "none",
        "largest_gap": out["liquidity_gap"].max(),
    }


def run_scenarios(daily, cfg, starting_cash=None, sales=None):
    rows = {name: summarize_run(simulate(daily, cfg, shock, starting_cash, sales)[0])
            for name, shock in cfg["scenarios"]["cases"].items()}
    return pd.DataFrame(rows).T


def max_safe_sales_drop(daily, cfg, starting_cash=None, tolerance=0.001):
    """Largest lasting sales drop with no Liquidity Gap in the projection (bisection)."""
    def has_gap(drop):
        out, _ = simulate(daily, cfg, {"sales_multiplier": 1 - drop}, starting_cash)
        return bool((out["liquidity_gap"] > 0).any())

    low, high = 0.0, 1.0
    if has_gap(low):
        return None
    if not has_gap(high):
        return 1.0
    while high - low > tolerance:
        mid = (low + high) / 2
        low, high = (low, mid) if has_gap(mid) else (mid, high)
    return low
