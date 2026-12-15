"""Loading, temporal inspection and daily aggregation."""
import numpy as np
import pandas as pd

REQUIRED = ["Transaction_ID", "Date", "Units_Sold", "Unit_Price", "Discount_Percent",
            "Sales_Amount", "Returns", "Marketing_Spend"]


def load_transactions(path, date_column="Date"):
    df = pd.read_csv(path)
    missing = sorted(set(REQUIRED) - set(df.columns))
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    df[date_column] = pd.to_datetime(df[date_column], errors="coerce").dt.normalize()
    return df.sort_values(date_column, kind="stable").reset_index(drop=True)


def inspect_temporal(df):
    """Facts that decide whether daily time-series modelling is reasonable."""
    dates = df["Date"].dropna()
    calendar = pd.date_range(dates.min(), dates.max(), freq="D")
    per_day = dates.value_counts().reindex(calendar, fill_value=0)
    return {
        "rows": len(df),
        "start": dates.min().date(),
        "end": dates.max().date(),
        "calendar_days": len(calendar),
        "days_without_transactions": int((per_day == 0).sum()),
        "median_transactions_per_day": float(per_day.median()),
        "unparseable_dates": int(df["Date"].isna().sum()),
        "duplicate_transaction_ids": int(df["Transaction_ID"].duplicated().sum()),
        "missing_values_required_columns": int(df[REQUIRED].isna().sum().sum()),
    }


def check_sales_identity(df, tolerance=0.01):
    """Which formula does Sales_Amount follow? Returns share of rows matching each."""
    list_value = df["Units_Sold"] * df["Unit_Price"]
    candidates = {
        "units*price": list_value,
        "units*price*(1-discount)": list_value * (1 - df["Discount_Percent"] / 100),
    }
    return {name: float(np.isclose(df["Sales_Amount"], value, rtol=tolerance, atol=0.05).mean())
            for name, value in candidates.items()}


def build_daily(df):
    """One row per calendar day. Days with no transactions are real zeros."""
    df = df.dropna(subset=["Date"]).drop_duplicates("Transaction_ID").copy()
    for col in ["Units_Sold", "Unit_Price", "Sales_Amount", "Returns", "Marketing_Spend"]:
        if df[col].isna().any() or (df[col] < 0).any():
            raise ValueError(f"{col} has missing or negative values; inspect before aggregating")

    units = df["Units_Sold"]
    # Refunds cannot exceed the units sold on the same transaction.
    returned = np.minimum(df["Returns"], units)
    unit_revenue = df["Sales_Amount"] / units.replace(0, np.nan)
    df["refund_value"] = (returned * unit_revenue).fillna(0)
    df["list_value"] = units * df["Unit_Price"]

    daily = df.groupby("Date").agg(
        sales=("Sales_Amount", "sum"),
        list_value=("list_value", "sum"),
        refunds=("refund_value", "sum"),
        # Mean, not sum: the column behaves like a campaign-level figure repeated on each row.
        marketing_signal=("Marketing_Spend", "mean"),
        units=("Units_Sold", "sum"),
        transactions=("Transaction_ID", "count"),
    )
    calendar = pd.date_range(daily.index.min(), daily.index.max(), freq="D", name="Date")
    return daily.reindex(calendar, fill_value=0)
