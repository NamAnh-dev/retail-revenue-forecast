# Retail Revenue Forecasting

[![tests](https://github.com/NamAnh-dev/retail-revenue-forecast/actions/workflows/tests.yml/badge.svg)](https://github.com/NamAnh-dev/retail-revenue-forecast/actions/workflows/tests.yml)

### Olist Brazil E-commerce · Time Series · Machine Learning · Customer Analytics

> Forecast **daily revenue 7 days ahead** for a Brazilian e-commerce marketplace, check whether ML is actually better than a rule a planner could build in Excel, and find out what drives that revenue.

**Key results**

- Simple rules are hard to beat. On the last 90 days the best ML model (tuned Gradient Boosting) has **22.6% WAPE** vs **25.1%** for the 4-week average (24.3% for "same day last week"), but the gap to the 4-week average is inside the noise (95% interval −6.8 to +2.0 points). In cross-validation the plain **4-week average was better than every ML model** (23.0% vs 25.4%).
- So the recommendation is the simple rule, with ML as a challenger. The useful signal (weekday pattern + recent level) is already in the naive forecast; the big errors come from events the data does not contain (a truck drivers' strike, promotions).
- **97% of customers buy only once** (month-1 retention below 1%), so revenue growth comes from acquisition, not retention. The best lever is a second-purchase campaign for the ~22k "Promising" customers.

---

## Business Problem

Operations teams plan staff, warehouse capacity and stock about **one week ahead**. They need to know: *how much revenue will each day of next week bring?*

**Questions answered**

- How accurately can we forecast daily revenue 7 days ahead, and is ML better than simple rules?
- Which patterns drive daily revenue (trend, weekday, holidays, Black Friday)?
- Is revenue driven by returning customers or new ones?

---

## Dataset

**Source**: [Olist Brazilian E-commerce Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (Kaggle), real anonymised marketplace data.

| Property                          | Value                    |
| --------------------------------- | ------------------------ |
| Raw period                        | Sep 2016 – Oct 2018      |
| Period used (see checks below)    | 2017-01-05 to 2018-08-19 (592 days) |
| Delivered orders (all / in period) | 96,477 / 95,041         |
| Unique customers (all / in period) | 93,357 / 91,977         |
| Revenue in period                 | 15.2M BRL (about 25.7k per day) |
| Product categories                | 73                       |
| Model features                    | 25                       |

**Revenue** here means `payment_value` (items + freight) of delivered orders, grouped by purchase date.

---

## Data & Methodology Checks

Things that give wrong numbers if they are ignored, and how they are handled:

| Issue                                                                  | Impact if ignored                              | What I did                                                    |
| ---------------------------------------------------------------------- | ---------------------------------------------- | ------------------------------------------------------------- |
| `payment_value` is per **order** but the joined table is per **item**  | Revenue over-counted by **+28%**               | Revenue built from an order-level table (`build_order_df`)    |
| 2016 is a ramp-up with a 2-month gap; orders fade out after 22 Aug 2018 | Model learns a fake "collapse" at the end      | Analysis window 2017-01-05 to 2018-08-19                      |
| Forecasting 7 days ahead but using yesterday's revenue as a feature    | Leakage: great backtest, useless in practice   | All revenue features are at least 7 days old (unit test)      |
| Training on days right before the test period                          | The model learns from days it could not have seen yet | 6-day gap between train and test, in CV and for the hold-out |
| Black Friday and public holidays in one flag                           | Opposite effects cancel (+7% instead of about −20%) | Separate `is_holiday` and `is_black_friday`              |
| RFM frequency quartiles when 97% of customers have 1 order             | Identical customers get different scores       | F replaced by a "repeat buyer" flag                           |

---

## Results

**Setup**: the last 90 days (2018-05-22 to 2018-08-19) are held out. Models are compared with 5-fold `TimeSeriesSplit` on the earlier data, Gradient Boosting is tuned with a small grid search on the same folds, and the best ML model by CV is chosen **before** looking at the hold-out.

| Model                       | CV WAPE (%) mean ± std | Hold-out MAE (BRL) | Hold-out WAPE (%) |
| --------------------------- | ---------------------: | -----------------: | ----------------: |
| Naive: same day last week   |             24.3 ± 5.2 |              8,371 |              24.3 |
| Naive: 4-week average       |         **23.0** ± 6.6 |              8,636 |              25.1 |
| Ridge                       |            58.1 ± 42.6 |              8,037 |              23.3 |
| Random Forest               |             29.9 ± 9.4 |              7,783 |              22.6 |
| Random Forest (log target)  |            33.8 ± 10.3 |              7,862 |              22.8 |
| Gradient Boosting           |             26.9 ± 6.9 |              8,237 |              23.9 |
| Gradient Boosting (tuned)   |             25.4 ± 5.9 |          **7,785** |          **22.6** |

WAPE = total absolute error / total revenue. Average daily revenue in the hold-out is about 34,000 BRL.

**How to read this**

- In CV the 4-week average wins. ML is weakest when history is short (fold 1) and when revenue jumps to a new level (Jan 2018): tree models cannot predict above the levels they were trained on.
- On the hold-out the tuned Gradient Boosting is 1.7–2.5 points ahead of the naive rules. That is not a reliable win: a bootstrap over the 13 test weeks gives a 95% interval of −6.8 to +2.0 points for the difference, and only changing the random seed moves the model between 22.3% and 24.7%.
- For weekly totals "last week's revenue" is the best (15.1% vs 16.6% for Gradient Boosting).
- Conclusion: with 19 months of data and only revenue-history and calendar features, ML is **not better** than the simple rules.

The same numbers are produced by `python -m src.train` and saved in [`reports/`](reports/) (`cv_results.csv`, `holdout_results.csv`, `metrics.json`).

**Next week's forecast** (`python -m src.predict` → [`reports/next_week_forecast.csv`](reports/next_week_forecast.csv)): for 20–26 Aug 2018 the 4-week average gives about 301k BRL and Gradient Boosting about 199k. The rule is pulled up by a strong first half of August; the model expects a return to the usual ~35k per day. The snapshot ends before that week, so neither can be checked. A planner would get the rule as the default and the model as a second opinion.

![CV folds](images/cv_folds.png)

![Actual vs Predicted](images/actual_vs_predicted.png)

![Feature Importance](images/feature_importance.png)
Permutation importance on the hold-out: the model mostly uses the day of week, the same weekday last week (`lag_7`) and the recent level (`rolling_mean_30`). This is the same information the naive rules use, which explains why they are so close.

---

## Key Visualizations

### Data quality: which days can we trust?

![Data window](images/data_window.png)
Grey = excluded: the 2016 ramp-up/gap and the incomplete end of the snapshot.

### Monthly revenue

![Monthly Revenue](images/monthly_revenue.png)
Revenue grew from 0.13M BRL in January 2017 to about 1.1M per month in early 2018, peaked in November 2017 (Black Friday) and stayed around 1.0–1.1M per month in 2018.

### Weekly cycle

![Revenue by day of week](images/revenue_by_dow.png)
Monday is the strongest day; weekends are **26% lower** than weekdays.

### Customers: RFM segments and cohort retention

![RFM Segments](images/rfm_segments.png)

![Cohort retention](images/cohort_retention.png)
Fewer than 1% of customers order again in the month after their first purchase, in every cohort.

---

## Business Insights

1. **The weekly cycle is the most regular signal.** Monday is the best day, weekends are −26%. Daily staffing should follow this shape.
2. **Black Friday cannot be learned from one example.** 175k BRL in one day, about 5x the Fridays around it. Planners should add a manual uplift for that week.
3. **Public holidays lower revenue.** All 18 holidays in the data are below the same weekday in the neighbouring weeks, typically by about 20% (Christmas and New Year: −70% to −80%).
4. **Use the simple forecast for now.** "Same weekday, average of the last 4 weeks" is as accurate as ML on this data and needs no training. To do better the model needs demand drivers (promotions, marketing, regional events), not a more complex algorithm.
5. **Growth comes from new customers.** 97% buy once; repeat buyers are 3% of customers and about 6% of revenue. *Promising* (recent, high first order) and *Hibernating* (older, high first order) customers bring about 75% of revenue, so a second-purchase campaign on *Promising* customers, measured with an A/B test, is the first thing to try.

---

## What I Learned

- **Check the grain before summing.** One join turned order payments into item rows and inflated revenue by 28%; a unit test now guards it.
- **The split matters more than the algorithm.** An earlier version trained right up to the test day, and Gradient Boosting looked clearly better than the rule (19.7% vs 24.3% WAPE). After adding the 6-day gap (and a small holiday-feature fix) it scored 23.9%, and the advantage was gone.
- **Pick the model before the hold-out, then check if the win is real.** A 2-point gap looked like a result until a weekly bootstrap and a seed check showed it was within noise.
- **A baseline is a result, not a formality.** Telling a planner "the 4-week average is as good as ML" is a useful, cheap answer.

---

## Limitations & Next Steps

- Only ~19 months of usable data: yearly effects (Black Friday, Christmas) are seen at most once.
- No demand drivers (promotions, marketing spend, active sellers). The largest forecast errors are a truck drivers' strike (late May 2018) and unexplained spikes.
- The hold-out is 13 weeks, too short to confirm a 2-point difference between models.
- Revenue uses *delivered* orders. In a live system the delivery status of last week's orders is not known yet, so the series would be built from approved orders.

Next: add demand drivers, model revenue relative to its recent level so tree models can follow growth, compare with ETS/SARIMA on the same folds, and output prediction intervals instead of a single number.

---

## Project Structure

```
retail-revenue-forecast/
│
├── README.md
├── requirements.txt                   ← pinned versions (Python 3.12)
├── pytest.ini
├── .github/workflows/tests.yml        ← runs the tests on every push
│
├── data/                              ← Olist CSVs (not in git, see data/README.md)
│
├── notebooks/
│   ├── 01_EDA.ipynb                   ← Grain check, data window, revenue patterns
│   ├── 02_feature_engineering.ipynb   ← Lag/rolling/calendar/holiday features, leakage check
│   ├── 03_modeling.ipynb              ← Baselines, CV, tuning, hold-out, robustness, next-week forecast
│   └── 04_customer_segmentation.ipynb ← RFM segments & cohort retention
│
├── src/
│   ├── config.py                      ← Paths, analysis window, horizon, gap, test size
│   ├── data_loader.py                 ← CSVs → item table → order table → daily revenue
│   ├── features.py                    ← Time-series features (history and next 7 days)
│   ├── evaluate.py                    ← Metrics, naive baseline, time-series CV, plots
│   ├── models.py                      ← Candidate models, split, tuning grid, weekly bootstrap
│   ├── train.py                       ← CV → choose → hold-out → save model and reports
│   ├── predict.py                     ← Forecast for the next 7 days
│   └── customers.py                   ← RFM & cohort retention
│
├── tests/                             ← 22 tests on tiny hand-made data, one file per module
│
├── reports/                           ← Result tables written by src/train.py and src/predict.py
└── images/                            ← Charts used in this README
```

The notebooks and the scripts use the same functions from `src/`, so they give the same numbers.

---

## How to Run

```bash
python -m venv venv
venv\Scripts\activate             # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
pytest -q                          # 22 unit tests, no Kaggle data needed
```

With the Olist CSVs in `data/` (see [`data/README.md`](data/README.md)):

```bash
python -m src.train       # CV, tuning, hold-out  -> reports/*.csv, reports/metrics.json, models/
python -m src.predict     # next 7 days           -> reports/next_week_forecast.csv
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

---

## Tech Stack

`Python 3.12` · `pandas` · `numpy` · `scikit-learn` · `matplotlib` · `seaborn` · `pytest`
