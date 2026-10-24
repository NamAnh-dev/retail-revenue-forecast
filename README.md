# Retail Revenue Forecasting

### Olist Brazil E-commerce · Time Series · Machine Learning · Customer Analytics

> Forecast **daily revenue 7 days ahead** for Brazil's largest e-commerce marketplace, and find out what drives that revenue. End-to-end DS workflow: data cleaning → EDA → leakage-free features → baselines & time-series validation → business insights.

**Key results**

- **Gradient Boosting: 19.7% WAPE** on the last 90 days vs **24.3%** for the "same day last week" rule → **19% less daily error**.
- But results are honest, not cherry-picked: in cross-validation on 2017 data the ML models did **not** beat simple baselines, and for **weekly totals** ML ≈ baseline (~15%). ML adds value for *day-level* planning in stable periods.
- **97% of customers buy only once** (month-1 retention < 1%) → revenue growth is driven by acquisition, not retention. The best lever is a second-purchase campaign for ~22k "Promising" customers.

---

## Business Problem

Operations teams plan staff, warehouse capacity and stock about **one week ahead**. They need to know: *how much revenue will each day of next week bring?*

**Questions answered**

- How accurately can we forecast daily revenue 7 days ahead — and is ML better than simple rules?
- Which patterns drive daily revenue (trend, weekday, holidays, Black Friday)?
- Is revenue driven by returning customers or new ones?

---

## Dataset

**Source**: [Olist Brazilian E-commerce Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (Kaggle) — real, anonymised marketplace data.

| Property                       | Value                    |
| ------------------------------ | ------------------------ |
| Raw period                     | Oct 2016 – Aug 2018     |
| Period used (see data quality) | 2017-01-05 → 2018-08-19 |
| Delivered orders (total)       | 96,477                   |
| Unique customers               | 93,357                   |
| Product categories             | 73                       |
| Model features                 | 25                       |

---

## Data & Methodology Checks

Problems found in the data and the analysis, and how they were handled:

| Issue                                                                               | Impact if ignored                                  | Fix                                                                |
| ----------------------------------------------------------------------------------- | -------------------------------------------------- | ------------------------------------------------------------------ |
| `payment_value` is per **order** but the joined table is per **item** | Revenue over-counted by **+28%**             | Revenue built from an order-level table (`build_order_df`)       |
| Data before 2017 is a ramp-up with a 2-month gap; the snapshot ends mid-Aug 2018    | Model learns a fake "collapse" at the end          | Analysis window 2017-01-05 → 2018-08-19                           |
| Forecasting 7 days ahead but using yesterday's revenue as a feature                 | Leakage — great backtest, useless in practice     | All revenue features are ≥ 7 days old; checked by a unit test     |
| Black Friday mixed with public holidays in one flag                                 | Opposite effects cancel (+7% instead of −25%)     | Separate `is_holiday` and `is_black_friday`                    |
| RFM frequency quartiles when 97% of customers have 1 order                          | Identical customers get different scores at random | F replaced by a "repeat buyer" flag                                |
| Residuals / importance measured on training data                                    | Looks better than reality                          | Out-of-sample residuals and permutation importance on the hold-out |

---

## Results

**Setup**: last 90 days (2018-05-22 → 2018-08-19) held out. Models compared with 5-fold `TimeSeriesSplit` on the earlier data; the best ML model by CV was chosen **before** looking at the hold-out.

| Model                       | CV WAPE (%) mean ± std | Hold-out MAE (BRL) | Hold-out WAPE (%) |
| --------------------------- | ----------------------: | -----------------: | ----------------: |
| Naive: same day last week   |             24.6 ± 4.4 |              8,371 |              24.3 |
| Naive: 4-week average       |   **23.1** ± 6.0 |              8,636 |              25.1 |
| Ridge                       |            35.5 ± 20.1 |              8,044 |              23.3 |
| Random Forest               |             27.2 ± 6.2 |              7,175 |              20.8 |
| Random Forest (log target)  |             32.0 ± 9.7 |              7,528 |              21.9 |
| **Gradient Boosting** |             26.6 ± 6.4 |    **6,795** |    **19.7** |

WAPE = total absolute error / total revenue. Average daily revenue in the hold-out ≈ 34,000 BRL.

**How to read this**

- On the hold-out (stable 2018, 15 months of training history), Gradient Boosting is clearly best.
- In CV, ML lost when history was short (fold 1) and when revenue jumped to a new level (Jan 2018): tree models cannot predict above the levels they were trained on.
- Summed per week, Gradient Boosting (15.0%) ≈ "last week's revenue" (15.1%). The ML gain is in the **daily shape** of the week.

![CV folds](images/cv_folds.png)

![Actual vs Predicted](images/actual_vs_predicted.png)

![Feature Importance](images/feature_importance.png)
Permutation importance on the hold-out: the model relies on the recent revenue level (`rolling_mean_30`), the day of week and the same weekday last week (`lag_7`).

---

## Key Visualizations

### Data quality — which days can we trust?

![Data window](images/data_window.png)
Grey = excluded: 2016 ramp-up/gap and the incomplete end of the snapshot.

### Monthly revenue

![Monthly Revenue](images/monthly_revenue.png)
Revenue grew ~8x during 2017, peaked in November 2017 (Black Friday) and flattened at ~1.0–1.1M BRL/month in 2018.

### Weekly cycle

![Revenue by day of week](images/revenue_by_dow.png)
Monday is the strongest day; weekends are **26% lower** than weekdays.

### Customers — RFM segments and cohort retention

![RFM Segments](images/rfm_segments.png)

![Cohort retention](images/cohort_retention.png)
Fewer than 1% of customers order again in the month after their first purchase, in every cohort.

---

## Business Insights

1. **Weekly cycle is the most regular signal** — Monday is the best day, weekends are −26%. Daily staffing should follow this shape.
2. **Black Friday is an outlier no model can learn from one example** — 175k BRL in one day (~7x normal). Planners should add a manual uplift for that week.
3. **Public holidays reduce revenue by ~25%** (18 days observed; noisy estimate).
4. **ML beats simple rules at daily level only in stable periods** — keep the naive forecast as a benchmark and fallback, and re-evaluate monthly.
5. **Growth comes from new customers** — 97% buy once; repeat buyers are 3% of customers and ~6% of revenue. *Promising* (recent, high first order) + *Hibernating* (older, high first order) customers bring ~75% of revenue → test a second-purchase campaign on *Promising* customers with an A/B test.

---

## Limitations & Next Steps

- Only ~19 months of usable data: yearly effects (Black Friday, Christmas) are seen at most once.
- No demand drivers (promotions, marketing spend, active sellers) — the largest forecast errors are unexplained spikes.
- Hyper-parameters not tuned; the hold-out is 13 weeks.

Next: add demand drivers, compare with trend-aware models (ETS/SARIMA, Prophet) on the same folds, and output prediction intervals instead of a single number.

---

## Project Structure

```
retail-revenue-forecast/
│
├── README.md
├── requirements.txt
├── pytest.ini
│
├── data/                              ← Olist CSVs (not in git, see data/README.md)
│
├── notebooks/
│   ├── 01_EDA.ipynb                   ← Grain check, data window, revenue patterns
│   ├── 02_feature_engineering.ipynb   ← Leakage-free lag/rolling/calendar/holiday features
│   ├── 03_modeling.ipynb              ← Baselines, TimeSeriesSplit CV, hold-out, diagnostics
│   └── 04_customer_segmentation.ipynb ← RFM segments & cohort retention
│
├── src/
│   ├── config.py                      ← Paths, analysis window, horizon, test size
│   ├── data_loader.py                 ← CSVs → item table → order table → daily revenue
│   ├── features.py                    ← Time-series features
│   ├── customers.py                   ← RFM & cohort retention
│   └── evaluate.py                    ← Metrics, baselines, CV, plots
│
├── tests/
│   └── test_pipeline.py               ← No double counting, no leakage, RFM rules
│
└── images/                            ← Charts used in this README
```

---

## How to Run

```bash
# 1. Clone and set up (Python 3.12)
git clone https://github.com/NamAnh-dev/retail-revenue-forecast.git
cd retail-revenue-forecast
python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt

# 2. Download the dataset from Kaggle and unzip the CSVs into data/

# 3. Check the core logic
pytest -q

# 4. Run the notebooks in order (01 → 04)
jupyter notebook
```

---

## Tech Stack

`Python 3.12` · `pandas` · `numpy` · `scikit-learn` · `matplotlib` · `seaborn` · `pytest`
