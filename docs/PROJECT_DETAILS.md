# Project details

## 1. Data
Source: Kaggle `mmumairkhattak/retail-sales-forecast-dataset-2026`, version 1 (2026-06-08), MIT license, tagged synthetic.

Columns listed by Kaggle: Transaction_ID, Date, Year, Month, Week, Day, Day_Of_Week, Quarter, Store_ID, Store_Type, Region, City, Product_ID, Product_Category, Product_Subcategory, Brand, Units_Sold, Unit_Price, Discount_Percent, Promotion, Holiday, Season, Inventory_Level, Competitor_Price, Customer_Footfall, Marketing_Spend, Weather_Condition, Economic_Index, Online_Orders, Returns, Customer_Satisfaction, Shipping_Time, Supplier_Rating, Sales_Amount, Demand_Level.

Observed in the Step 1 run: 25,000 rows, 2023-01-01 to 2026-12-31 (1,461 days, none empty), median 17 transactions per day, no duplicate IDs, unparseable dates or missing values in required columns.

## 2. Aggregation
- Grain: company-wide, one row per calendar day. Days without transactions are zeros and are counted in the inspection.
- Duplicate `Transaction_ID`s and unparseable dates are dropped (both are counted first).
- Missing or negative amounts stop the pipeline.
- `Returns` is assumed to be units. It is capped at `Units_Sold` and valued at `Sales_Amount / Units_Sold`.

## 3. Cash flow definitions
With `S` = daily sales, `R` = refund value, `L` = units x list price:

| Component | Formula | Basis |
|---|---|---|
| collections_t | 0.35 S_t + 0.45 S_{t-2} + 0.20 S_{t-30} | assumption |
| refunds_t | R_{t-7} | data + assumed lag |
| supplier_payments_t | 0.52 L_{t-30} | assumption |
| marketing_t | 4% of baseline sales x (mean Marketing_Spend_{t-14} / baseline mean) | data shape + assumed level and lag |
| variable_opex_t | 0.05 (S_t - R_t) | assumption |
| payroll | 12% of monthly baseline sales, split over the 1st and 15th | assumption |
| rent | 6% of monthly baseline sales, on the 1st | assumption |
| tax | 5% of previous month's (S - R), on the 20th | assumption |

- `net_cash_flow = collections - sum of outflows`
- `cash_balance_t = opening_cash + cumulative net_cash_flow`
- `opening_cash` = 30 days of baseline sales
- `min_cash_buffer` = 14 days of baseline outflow
- `headroom = cash_balance - min_cash_buffer`
- `liquidity_gap = max(0, -headroom)`

## 4. Design choices
- **Cost on list value:** discounts lower revenue, not purchase cost.
- **Purchases follow sales:** replenishment equals units sold. `Inventory_Level` is not used for purchasing.
- **Baseline sales** (scale of payroll, rent, opening cash) come from the first 90 days only. Every validation fold must start after this window.
- **Warm-up:** the first 62 days are dropped because collections and payables from before the data starts are unknown.
- **Deterministic and dependency-light:** Step 1 needs no model and no GPU.

## 5. Leakage controls
Implemented: non-negative payment lags only; fixed costs scaled from the calibration window; a test that changing future sales leaves earlier cash flows unchanged.

Forecasting:
- `TimeSeriesSplit` over forecast dates, 12 folds of 30 days, 30-day gap, no shuffling.
- Training pairs are kept only if the target day is inside the training period.
- Features end at the forecast date. Unknown future fields (footfall, promotions, `Demand_Level`, etc.) are not used.
- Refund and list-value ratios and marketing level for future days come from the previous 365 days.
- Encoders and scalers are fitted on training data only.
- Tests check that changing future data leaves features unchanged, and that a perfect sales forecast reproduces actual cash flow.

## 6. Experiment results

### Step 1 findings
- Daily sales peak in November and December. Weekdays are nearly flat.
- Daily sales autocorrelation is weak (about 0.05 at lags 1 and 7, 0.09 at lag 365), so recent sales alone will predict little.
- **Marketing_Spend:** summed per transaction it equals 194% of sales. The first version did that, and the balance fell to about -82M. It was a modelling error, now fixed.
- **Cost ratio:** with `cogs_ratio` 0.60 the business still loses money. It was lowered to 0.52. This is a judgment chosen so the base case is viable, not something estimated from data.

### Base case (historical)
| Measure (2023-03-04 to 2026-12-31) | Value |
|---|---|
| Net cash margin on inflows | 3.7% |
| Days with negative Net Cash Flow | 331 of 1,399 |
| Lowest cash balance | 905K |
| Minimum cash buffer | 349K |
| Liquidity Gap days | 0 |

### Sensitivity to `cogs_ratio`
| cogs_ratio | Net cash margin | Lowest balance | Gap days |
|---|---|---|---|
| 0.48 | 8.4% | 925K | 0 |
| 0.50 | 6.1% | 923K | 0 |
| 0.52 | 3.7% | 905K | 0 |
| 0.55 | 0.2% | 692K | 0 |
| 0.60 | -5.7% | -1,662K | 1,065 |

### Step 2: model comparison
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

Ridge and the calendar-month average are close. Ridge beats it on Net Cash Flow error in only 6-7 of 12 folds, which is no reliable difference. At 7 days the monthly average has the lower Net Cash Flow error (15.8K against 16.2K). Ridge's largest advantage is the 30-day lowest balance (16% lower error, 9 of 12 folds), but this is not conclusive: a rough two-sided sign test gives p = 0.15, and one period (starting September 2026) supplies almost half of the advantage. Without it the improvement is about 10%. Gradient boosting does not beat Ridge.

#### 30-day lowest balance, fold by fold
| Test period starts | Monthly average MAE | Ridge MAE | Lower |
|---|---|---|---|
| 2025-12-07 | 28.3K | 23.4K | Ridge |
| 2026-01-06 | 26.3K | 20.6K | Ridge |
| 2026-02-05 | 10.3K | 9.2K | Ridge |
| 2026-03-07 | 18.2K | 9.6K | Ridge |
| 2026-04-06 | 30.2K | 23.4K | Ridge |
| 2026-05-06 | 6.8K | 5.1K | Ridge |
| 2026-06-05 | 13.9K | 11.1K | Ridge |
| 2026-07-05 | 18.1K | 12.6K | Ridge |
| 2026-08-04 | 30.2K | 34.4K | Monthly average |
| 2026-09-03 | 26.9K | 10.5K | Ridge |
| 2026-10-03 | 12.5K | 22.2K | Monthly average |
| 2026-11-02 | 5.9K | 8.7K | Monthly average |

The sign test treats folds as independent, which consecutive periods only approximately are.

Settings: Ridge alpha 10; gradient boosting depth 3, learning rate 0.03, 200 rounds, minimum leaf 200. These are fixed, not tuned.

### Step 3: what-if scenarios
Method: 365 projected days. Sales follow the calendar-month average; refund and list-value ratios and marketing level come from the last 365 days. A shock applies to sales and payments dated from the first projected day. Buffer, payroll base and rent base stay at calibration values. Settings are in `config/config.yaml`.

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

With accumulated cash, no case breaches the 349K buffer within 12 months. With lean cash, slower collections, cost inflation and the combined case do; the combined case runs out of cash on 2027-08-01 and needs 504K to restore the buffer. The largest lasting sales drop with no gap is about 74% with accumulated cash and 21% with lean cash.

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

## 7. Limitations
- The data is synthetic, with weak autocorrelation. Models did not clearly beat the calendar-month average.
- The cost ratios add up to close to sales, so the Liquidity Gap is very sensitive to them. Read gap results together with scenarios.
- Supplier payments assume `Sales_Amount` is consistent with `Units_Sold x Unit_Price`. Check the sales identity and implied gross margin in the notebook.
- The meaning of `Marketing_Spend` is undocumented. Its level is assumed.
- Dates run to 2026-12-31, past the date of this analysis, which is consistent with synthetic data.
- No capital spending, debt, interest, inventory build-up or seasonal staffing.
- One company-wide account; no store-level cash.
- Forecast windows overlap, so the 360 forecast dates are far fewer independent observations.
- The best model was chosen on the same folds that report its error.
- Point forecasts only, with no prediction intervals.
- The base case never breaches the buffer, so the accuracy of gap warnings could not be scored.
- Refunds, purchases and marketing are simple ratios of forecast sales, not separate models.
- Scenarios use a monthly average that was tested only up to 30 days ahead, and give no probabilities.
- Shocks are permanent and immediate, with no management response such as cutting costs or borrowing.
- Purchases fall as soon as sales do; stock already ordered is not modelled.
- Results were produced from the daily file exported by notebook 01. XGBoost was run on CPU only; GPU results were not checked.
