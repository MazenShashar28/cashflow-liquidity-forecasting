"""Rebuild the README charts. Usage: python -m scripts.make_figures path/to/daily_sales.csv"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

from src.cashflow import build_cashflow
from src.config import load_config
from src.forecasting import backtest, summarize
from src.scenarios import lean_cash, simulate

OUT = Path("docs/images")
BLUE, ORANGE, GREY, RED, INK = "#2a78d6", "#eb6834", "#b4b2ac", "#d03b3b", "#3d3c38"
thousands = FuncFormatter(lambda v, _: f"{v / 1000:,.0f}K")

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "axes.grid.axis": "y", "grid.color": "#e8e7e3", "axes.axisbelow": True,
                     "axes.edgecolor": GREY, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "font.size": 10,
                     "axes.titlelocation": "left", "figure.facecolor": "white"})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)


def cash_position(daily, cfg):
    cf, base = build_cashflow(daily, cfg["cash"], cfg["time"])
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(cf.index, cf["cash_balance"], color=BLUE, lw=2)
    ax.axhline(base["min_cash_buffer"], color=RED, ls="--", lw=1.5)
    ax.annotate("minimum buffer", (cf.index[0], base["min_cash_buffer"]), (0, 5),
                textcoords="offset points", color=INK)
    ax.set_ylim(0)
    ax.yaxis.set_major_formatter(thousands)
    ax.set_title("Base case: daily cash balance")
    save(fig, "cash_position.png")


def model_comparison(daily, cfg):
    table = summarize(backtest(daily, cfg))
    names = {"month_average": "Monthly average", "ridge": "Ridge", "xgboost": "XGBoost",
             "hist_gbm": "Hist. gradient boosting", "last_year": "Last year", "mean_28d": "28-day average"}
    colors = [BLUE if m == "month_average" else ORANGE if m == "ridge" else GREY for m in names]
    horizons = table.index.get_level_values("horizon").unique()
    fig, axes = plt.subplots(2, len(horizons), figsize=(12, 6.2), sharey=True)
    for row, (column, label) in zip(axes, [("ncf_mae", "Net cash flow"), ("low_mae", "Lowest balance")]):
        for ax, h in zip(row, horizons):
            values = table.loc[h, column].loc[list(names)]
            bars = ax.barh(list(names.values()), values, height=0.7, color=colors)
            ax.bar_label(bars, labels=[f"{v / 1000:.1f}K" for v in values], padding=3, fontsize=9)
            ax.set_xlim(0, values.max() * 1.2)
            ax.set_title(f"{label}, {h} days ahead", fontsize=10)
            ax.xaxis.set_visible(False)
            ax.spines["bottom"].set_visible(False)
            ax.grid(False)
            ax.tick_params(axis="y", length=0)
    axes[0, 0].invert_yaxis()
    fig.suptitle("Forecast error (MAE): shorter is better. Each panel has its own scale.", x=0.01, ha="left")
    save(fig, "model_comparison.png")


def scenarios(daily, cfg):
    start_cash = lean_cash(daily, cfg)
    runs = {name: simulate(daily, cfg, shock, start_cash) for name, shock in cfg["scenarios"]["cases"].items()}
    base, info = runs.pop("base")
    titles = {"sales_drop_20": "Sales down 20%", "slow_collections": "Slower customer payments",
              "supplier_terms_15d": "Suppliers paid in 15 days", "cost_inflation": "Higher costs",
              "combined_stress": "Combined stress"}
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True, sharey=True)
    for ax, (name, (out, _)) in zip(axes.flat, runs.items()):
        ax.plot(base.index, base["cash_balance"], color=GREY, lw=1.5, label="Base case")
        ax.plot(out.index, out["cash_balance"], color=BLUE, lw=2, label="Scenario")
        ax.axhline(info["min_cash_buffer"], color=RED, ls="--", lw=1.2, label="Minimum buffer")
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_title(titles[name])
        ax.yaxis.set_major_formatter(thousands)
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        ax.tick_params(axis="x", labelsize=8)
    legend_ax = axes.flat[-1]
    legend_ax.axis("off")
    legend_ax.legend(*axes.flat[0].get_legend_handles_labels(), frameon=False, loc="center",
                     title="12 months, lean starting cash")
    save(fig, "scenarios_lean_cash.png")


if __name__ == "__main__":
    daily = pd.read_csv(sys.argv[1], parse_dates=["Date"], index_col="Date")
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    for figure in (cash_position, model_comparison, scenarios):
        figure(daily, cfg)
    print("Saved charts to", OUT)
