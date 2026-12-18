# Final test run was successful 
# Cash Flow & Liquidity Forecasting for Retail

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MazenShashar28/cashflow-liquidity-forecasting/blob/main/notebooks/01_data_inspection_cashflow.ipynb)
![Python](https://img.shields.io/badge/python-3.13%20tested-blue)
![Tests](https://img.shields.io/badge/tests-15%20passing-brightgreen)

An end-to-end system that forecasts a retailer's **daily cash position**, flags when it will fall below a required buffer, and stress-tests the business with **what-if scenarios**. Everything is validated with leakage-free time-series backtesting.

> **Read this first:** the dataset is synthetic and records sales, not cash. Payment timing and most costs are **my explicit assumptions** (all in [`config/config.yaml`](config/config.yaml)). The project demonstrates a method, not findings about a real business.

## Highlights
- **Cash modelling from sales data:** turned transaction-level sales into daily Net Cash Flow, a cash balance and a Liquidity Gap, using collection lags, supplier terms, payroll, rent and tax.
- **Leakage-free validation:** `TimeSeriesSplit` with 12 test periods and a gap equal to the longest horizon, plus tests proving that changing future data cannot change features or past cash flows.
- **Honest model comparison:** six models, including simple baselines, at 7, 14 and 30 days. The simple calendar-month average turned out to be hard to beat, and the results say so.
- **Scenario engine:** sales drop, slower customer payments, shorter supplier terms, cost inflation and a combined stress case, each applied only from a start date so earlier sales keep their original terms.
- **Reproducible:** runs in Google Colab (CPU, optional GPU for XGBoost) and locally, with 15 unit tests and charts rebuilt by one script.

## Results at a glance
| Question | Answer |
|---|---|
| Is the base case healthy? | Yes: 3.7% net cash margin, lowest balance 905K against a 349K buffer, 0 gap days |
| How sensitive is that? | Very. At a purchase cost ratio of 0.60 instead of 0.52, **1,065 of 1,399 days** fall below the buffer |
| Does machine learning help? | Barely. Ridge and the monthly average are tied on net cash flow; Ridge's best case is 16% lower error on the 30-day lowest balance, not statistically conclusive |
| What breaks the business? | With only 30 days of cash in hand, slower customer payments breach the buffer within about two months, and combined stress runs out of cash in August 2027 |
| What about the next 30 days? | No scenario breaches the buffer; the risks build over months |

![Base case cash balance](docs/images/cash_position.png)
![Forecast error by model](docs/images/model_comparison.png)
![Scenarios with lean starting cash](docs/images/scenarios_lean_cash.png)

## The problem
A profitable retailer can still run out of cash: customers pay after the sale, suppliers must be paid on fixed terms, and payroll and rent do not move with demand. The project answers three questions:

1. What will net cash flow be over the next 7, 14 and 30 days?
2. Will the cash balance fall below the minimum buffer, and by how much?
3. What happens if sales drop, customers pay later or costs rise?

## Dataset and assumptions
[Retail Sales Forecast Dataset 2026](https://www.kaggle.com/datasets/mmumairkhattak/retail-sales-forecast-dataset-2026) (Kaggle, MIT license): 25,000 transactions from 2023-01-01 to 2026-12-31, tagged synthetic. Daily sales show a November-December peak, almost no weekday pattern and weak autocorrelation (about 0.05 at lags 1 and 7).

| Term | Definition |
|---|---|
| Inflow | Sales collected: 35% same day, 45% after 2 days, 20% after 30 days (assumed) |
| Outflow | Refunds + supplier payments + marketing + variable opex + payroll + rent + tax |
| Net Cash Flow | Inflow minus outflow, per day |
| Cash balance | Opening cash (30 days of baseline sales) + cumulative Net Cash Flow |
| Liquidity Gap | `max(0, minimum cash buffer - cash balance)`; buffer is 14 days of baseline outflow |

Two data decisions worth knowing:
- **Marketing:** summing `Marketing_Spend` per transaction gives 194% of sales, so it cannot be a per-transaction cost. The pipeline uses its daily average as the shape of spend and assumes a 4% level.
- **Purchase cost:** `cogs_ratio` is set to 0.52 so that the base business is viable. It is a judgment, not an estimate, which is why the sensitivity above matters.

Full definitions, formulas and limitations are in [`docs/PROJECT_DETAILS.md`](docs/PROJECT_DETAILS.md).

## Method
Models forecast **daily sales**, and the cash flow engine converts the forecast into cash. Payments already committed by past sales, plus payroll and rent, are therefore exact rather than predicted.

- **Features** use only data up to the forecast date: calendar fields, 7/28/91/365-day average sales, the same period last year, the historical average for that month and the number of days ahead.
- **Models:** calendar-month average, 28-day average, last year, Ridge, histogram gradient boosting and XGBoost, with fixed settings and no tuning on test data.
- **Validation:** 12 consecutive 30-day test periods (forecast dates December 2025 to December 2026), each trained only on earlier data with a 30-day gap.

## Model comparison
Ridge and the calendar-month average are close. Ridge beats it on Net Cash Flow error in only 6-7 of 12 folds, which is no reliable difference. At 7 days the monthly average has the lower Net Cash Flow error (15.8K against 16.2K). Ridge's largest advantage is the 30-day lowest balance (16% lower error, 9 of 12 folds), but this is not conclusive: a rough two-sided sign test gives p = 0.15, and one period (starting September 2026) supplies almost half of the advantage. Without it the improvement is about 10%. Gradient boosting does not beat Ridge.

<details>
<summary>Full error table (mean absolute error)</summary>

| Horizon | Model | Sales MAE | Net Cash Flow MAE | Lowest balance MAE |
|---|---|---|---|---|
| 7 days | month_average | 24,332 | **15,791** | 7,224 |
| 7 days | ridge | 24,765 | 16,218 | **6,857** |
| 7 days | xgboost | 26,106 | 17,069 | 7,196 |
| 7 days | hist_gbm | 25,696 | 16,752 | 7,069 |
| 7 days | last_year | 26,351 | 17,153 | 7,795 |
| 7 days | mean_28d | 29,874 | 19,067 | 8,470 |
| 14 days | month_average | 33,975 | 23,785 | 11,725 |
| 14 days | ridge | 32,914 | **22,820** | **11,074** |
| 14 days | xgboost | 37,013 | 25,837 | 11,766 |
| 14 days | hist_gbm | 36,275 | 25,380 | 11,646 |
| 14 days | last_year | 38,253 | 26,714 | 13,418 |
| 14 days | mean_28d | 49,623 | 33,903 | 15,065 |
| 30 days | month_average | 37,774 | 26,319 | 18,959 |
| 30 days | ridge | 38,493 | **26,101** | **15,905** |
| 30 days | xgboost | 44,414 | 30,889 | 16,232 |
| 30 days | hist_gbm | 45,714 | 31,821 | 16,262 |
| 30 days | last_year | 56,176 | 38,873 | 22,812 |
| 30 days | mean_28d | 86,794 | 59,850 | 26,928 |

</details>

## Scenario simulations
A 12-month projection beyond the data (2027). Each shock starts on day one and earlier sales keep their old terms. "Lean cash" means starting with 30 days of sales (935K) instead of the accumulated 2.51M.

| Case | Change from base |
|---|---|
| sales_drop_20 | Sales 20% lower |
| slow_collections | 20% same day, 30% at 2 days, 20% at 30, 30% at 60 |
| supplier_terms_15d | Suppliers paid after 15 days instead of 30 |
| cost_inflation | `cogs_ratio` 0.57 instead of 0.52, payroll and rent 10% higher |
| combined_stress | Sales 15% lower, `cogs_ratio` 0.55, slow collections |

With accumulated cash, no case breaches the 349K buffer within 12 months. With lean cash, slower collections, cost inflation and the combined case do; the combined case runs out of cash on 2027-08-01 and needs 504K to restore the buffer. The largest lasting sales drop with no gap is about 74% with accumulated cash and 21% with lean cash.

These are deterministic what-ifs on assumed costs and synthetic data, not probabilities.

<details>
<summary>12-month results by case</summary>

| Case | Accumulated cash (2.51M): lowest balance | Gap days | Lean cash (935K): lowest balance | Gap days | First gap |
|---|---|---|---|---|---|
| base | 2.37M | 0 | 794K | 0 | none |
| sales_drop_20 | 1.94M | 0 | 370K | 0 | none |
| slow_collections | 1.82M | 0 | 244K | 63 | 2027-03-01 |
| supplier_terms_15d | 2.08M | 0 | 510K | 0 | none |
| cost_inflation | 1.82M | 0 | 247K | 46 | 2027-10-01 |
| combined_stress | 1.42M | 0 | -155K | 318 | 2027-02-17 |

</details>

<details>
<summary>Next 30 days, using the Ridge forecast</summary>

| Case | Accumulated cash: lowest balance | Lean cash: lowest balance | Gap days (either) |
|---|---|---|---|
| base | 2.38M | 810K | 0 |
| sales_drop_20 | 2.29M | 719K | 0 |
| slow_collections | 2.18M | 604K | 0 |
| supplier_terms_15d | 2.17M | 601K | 0 |
| cost_inflation | 2.37M | 793K | 0 |
| combined_stress | 2.13M | 555K | 0 |

No case breaches the buffer within 30 days. The shortfalls in the 12-month view build up over longer periods.
</details>

## Limitations
- Synthetic data: results show a method, not a real business.
- Payment terms and cost ratios are assumptions, and the Liquidity Gap is very sensitive to them.
- The model comparison has 12 overlapping test periods, so differences between close models are not conclusive. Point forecasts only, with no prediction intervals.
- Scenarios assume permanent, immediate shocks with no management response.

**With real data**, I would replace the assumed terms with bank, receivable and payable records, then add prediction intervals so that a warning carries a probability.

## Run it
**In Google Colab** (free tier is enough):
1. Open the [Step 1 notebook](https://colab.research.google.com/github/MazenShashar28/cashflow-liquidity-forecasting/blob/main/notebooks/01_data_inspection_cashflow.ipynb) and add your Kaggle credentials under **Secrets** (`KAGGLE_API_TOKEN`, or `KAGGLE_USERNAME` and `KAGGLE_KEY`). It downloads the data with `kaggle datasets download -d mmumairkhattak/retail-sales-forecast-dataset-2026 --unzip`, or asks you to upload the file.
2. Run the [forecasting notebook](https://colab.research.google.com/github/MazenShashar28/cashflow-liquidity-forecasting/blob/main/notebooks/02_forecasting.ipynb), then the [scenario notebook](https://colab.research.google.com/github/MazenShashar28/cashflow-liquidity-forecasting/blob/main/notebooks/03_scenarios.ipynb).
3. Allow Google Drive access so that data and outputs survive runtime resets.

**Locally:**
```bash
pip install -r requirements.txt
python -m pytest
# rebuild the README charts from the daily file saved by notebook 01
python -m scripts.make_figures path/to/daily_sales.csv
```

## Repository structure
```
config/     assumptions and settings
src/        data loading, cash flow engine, forecasting, scenarios, Colab helpers
notebooks/  01 inspection and cash flow, 02 forecasting, 03 scenarios
scripts/    chart generation
tests/      unit tests, including no-future-leakage checks
docs/       technical documentation and chart images
```
