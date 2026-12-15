# Cash Flow & Liquidity Forecasting for Retail

Forecast a retailer's daily cash position, flag when it will fall below a required buffer, and test what-if scenarios.

## Key findings
- **Base case:** 3.7% net cash margin, and cash never falls below the 349K buffer (lowest 905K).
- **Forecasting:** machine learning adds little. Ridge and a calendar-month average are effectively tied on net cash flow. At 7 days ahead the monthly average has the lower net cash flow error. Ridge's best result is 16% lower error on the lowest balance 30 days ahead, but it wins only 9 of 12 test periods, which is not statistically conclusive. Gradient boosting did not beat Ridge.
- **Timing risk:** starting with 30 days of sales in cash, slower customer payments breach the buffer within about two months, and combined stress runs out of cash in August 2027.
- **Next 30 days:** no scenario breaches the buffer. The shortfalls build over longer periods.

These findings come from **synthetic data and assumed payment terms and costs**. They show a method, not facts about a real business.

![Base case cash balance](docs/images/cash_position.png)
![Forecast error by model](docs/images/model_comparison.png)
![Scenarios with lean starting cash](docs/images/scenarios_lean_cash.png)

**What would matter most in a real deployment:** actual bank, receivable and payable records in place of the assumed terms, then prediction intervals so that a warning carries a probability.

## The problem
A profitable retailer can still run out of cash: customers pay after the sale, suppliers must be paid on fixed terms, and payroll and rent do not move with demand. The questions are:

1. What will net cash flow be over the next 7, 14 and 30 days?
2. Will the cash balance fall below the minimum buffer, and by how much?
3. What happens if sales drop, customers pay later or costs rise?

## Dataset
[Retail Sales Forecast Dataset 2026](https://www.kaggle.com/datasets/mmumairkhattak/retail-sales-forecast-dataset-2026) by Muhammad Umair (MIT license). About 25,000 retail transactions with 35 columns. **It is synthetic**, according to its Kaggle tags.

It contains sales, not cash. **Cash timing and most costs are assumptions**, so results illustrate a method and are not findings about a real business.

## Key definitions
| Term | Definition |
|---|---|
| Inflow | Sales collected: 35% same day, 45% after 2 days, 20% after 30 days |
| Outflow | Refunds + supplier payments + marketing + variable opex + payroll + rent + tax |
| Net Cash Flow | Inflow minus outflow, per day |
| Cash balance | Opening cash + cumulative Net Cash Flow |
| Liquidity Gap | `max(0, minimum cash buffer - cash balance)` |

## Base case
On 2023-03-04 to 2026-12-31, the base case has a 3.7% net cash margin, a lowest balance of 905K against a 349K buffer, and **no Liquidity Gap days**. At a purchase cost ratio of 0.60 instead of 0.52, there are 1,065 gap days. These depend on assumed costs and synthetic data.

All assumptions are editable in [`config/config.yaml`](config/config.yaml). Full detail is in [`docs/PROJECT_DETAILS.md`](docs/PROJECT_DETAILS.md).

## Run in Google Colab
1. Open [the Step 1 notebook](https://colab.research.google.com/github/MazenShashar28/cashflow-liquidity-forecasting/blob/main/notebooks/01_data_inspection_cashflow.ipynb).
2. Add your Kaggle credentials under **Secrets** (key icon): `KAGGLE_API_TOKEN`, or `KAGGLE_USERNAME` and `KAGGLE_KEY`, and allow notebook access.
3. Run all cells. The notebook downloads the data with:
   ```bash
   kaggle datasets download -d mmumairkhattak/retail-sales-forecast-dataset-2026 --unzip
   ```
   If that fails, it asks you to upload the CSV or zip.
4. Then run [the Step 2 notebook](https://colab.research.google.com/github/MazenShashar28/cashflow-liquidity-forecasting/blob/main/notebooks/02_forecasting.ipynb).
5. Run [the scenario notebook](https://colab.research.google.com/github/MazenShashar28/cashflow-liquidity-forecasting/blob/main/notebooks/03_scenarios.ipynb).
6. Allow Google Drive access to keep data and outputs across runtime resets.

All notebooks run on CPU. XGBoost uses a GPU if one is present, with CPU fallback.

If the repository is private, the Colab link and the clone inside the notebook need your GitHub authorization.

## Run locally
```bash
pip install -r requirements.txt
python -m pytest
# rebuild the README charts from the daily file saved by notebook 01
python -m scripts.make_figures path/to/daily_sales.csv
```

## Forecasting method
Models forecast daily sales, and the cash flow engine converts the forecast into cash. Amounts already committed by past sales, plus payroll and rent, are exact.

Features use only data up to the forecast date: calendar fields, 7/28/91/365-day average sales, the same period last year, the historical average for that month and the number of days ahead.

## Model comparison
Twelve 30-day `TimeSeriesSplit` test periods (forecast dates December 2025 to December 2026), 30-day gap, no tuning on test data. Mean absolute error:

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

**Takeaway:** Ridge and the calendar-month average are close. Ridge beats it on Net Cash Flow error in only 6-7 of 12 folds, which is no reliable difference. At 7 days the monthly average has the lower Net Cash Flow error (15.8K against 16.2K). Ridge's largest advantage is the 30-day lowest balance (16% lower error, 9 of 12 folds), but this is not conclusive: a rough two-sided sign test gives p = 0.15, and one period (starting September 2026) supplies almost half of the advantage. Without it the improvement is about 10%. Gradient boosting does not beat Ridge.

## Scenario simulations
A 12-month projection beyond the data (2027). Each shock starts on day one; earlier sales keep their old terms.

| Case | Change from base |
|---|---|
| sales_drop_20 | Sales 20% lower |
| slow_collections | 20% same day, 30% at 2 days, 20% at 30, 30% at 60 |
| supplier_terms_15d | Suppliers paid after 15 days instead of 30 |
| cost_inflation | `cogs_ratio` 0.57 instead of 0.52, payroll and rent 10% higher |
| combined_stress | Sales 15% lower, `cogs_ratio` 0.55, slow collections |

| Case | Accumulated cash (2.51M): lowest balance | Gap days | Lean cash (935K): lowest balance | Gap days | First gap |
|---|---|---|---|---|---|
| base | 2.37M | 0 | 794K | 0 | none |
| sales_drop_20 | 1.94M | 0 | 370K | 0 | none |
| slow_collections | 1.82M | 0 | 244K | 63 | 2027-03-01 |
| supplier_terms_15d | 2.08M | 0 | 510K | 0 | none |
| cost_inflation | 1.82M | 0 | 247K | 46 | 2027-10-01 |
| combined_stress | 1.42M | 0 | -155K | 318 | 2027-02-17 |

**Takeaway:** With accumulated cash, no case breaches the 349K buffer within 12 months. With lean cash, slower collections, cost inflation and the combined case do; the combined case runs out of cash on 2027-08-01 and needs 504K to restore the buffer. The largest lasting sales drop with no gap is about 74% with accumulated cash and 21% with lean cash.

These are deterministic what-ifs on assumed costs and synthetic data, not probabilities.

### Next 30 days (Ridge forecast)
Same shocks, January 2027, using the Ridge sales forecast. Buffer 349K.

| Case | Accumulated cash: lowest balance | Lean cash: lowest balance | Gap days (either) |
|---|---|---|---|
| base | 2.38M | 810K | 0 |
| sales_drop_20 | 2.29M | 719K | 0 |
| slow_collections | 2.18M | 604K | 0 |
| supplier_terms_15d | 2.17M | 601K | 0 |
| cost_inflation | 2.37M | 793K | 0 |
| combined_stress | 2.13M | 555K | 0 |

No case breaches the buffer within 30 days. The shortfalls in the 12-month view build up over longer than one month.

## Roadmap
- [x] Step 1: structure, temporal inspection, Net Cash Flow and Liquidity Gap
- [x] Step 2: features, leakage-free validation, model comparison
- [x] Step 3: what-if scenarios
- [x] Step 4: final results and write-up

## Structure
```
config/     assumptions and settings
src/        data loading, cash flow engine, forecasting, scenarios, Colab helpers
notebooks/  Colab notebooks
scripts/    chart generation
tests/      unit tests, including a no-future-leakage check
docs/       technical documentation
```
