"""Tests for the logic that silently gives wrong numbers when it breaks.

Run from the project root:  pytest -q
"""
import numpy as np
import pandas as pd

from src.customers import compute_rfm
from src.data_loader import build_daily_series, build_order_df
from src.evaluate import wape
from src.features import FEATURE_COLS, add_holiday_features, build_feature_matrix, build_future_features


def test_multi_item_order_is_counted_once():
    # Order A has 2 items -> its payment (100) appears on 2 rows but must be counted once
    items = pd.DataFrame({
        "order_id":              ["A", "A", "B"],
        "payment_value":         [100.0, 100.0, 50.0],
        "date":                  pd.to_datetime(["2018-01-01", "2018-01-01", "2018-01-02"]),
        "product_id":            ["p1", "p2", "p3"],
        "price":                 [60.0, 40.0, 50.0],
        "freight_value":         [0.0, 0.0, 0.0],
        "product_category_name": ["x", "y", "x"],
        "category_en":           ["x", "y", "x"],
    })

    orders = build_order_df(items)
    daily = build_daily_series(orders, start_date="2018-01-01", end_date="2018-01-03")

    assert len(orders) == 2
    assert daily["revenue"].tolist() == [100.0, 50.0, 0.0]   # the day without orders is 0, not missing


def test_features_do_not_use_the_last_horizon_days():
    # Forecasting 7 days ahead: changing the 7 most recent days must not change
    # the features of the last row, because they were unknown at forecast time.
    dates = pd.date_range("2018-01-01", periods=100, freq="D")
    daily = pd.DataFrame({"date": dates, "revenue": np.arange(100, dtype=float)})

    changed = daily.copy()
    changed.loc[changed.index[-7:], "revenue"] = 1e9

    last_row = build_feature_matrix(daily, horizon=7)[FEATURE_COLS].tail(1)
    last_row_changed = build_feature_matrix(changed, horizon=7)[FEATURE_COLS].tail(1)

    pd.testing.assert_frame_equal(last_row, last_row_changed)


def test_only_repeat_buyers_are_loyal_or_at_risk():
    dates = pd.to_datetime([
        "2018-01-01", "2018-03-01",                 # customer c0 buys twice
        "2018-01-10", "2018-02-01", "2018-02-20",
        "2018-03-10", "2018-04-01", "2018-04-20", "2018-05-01",
    ])
    orders = pd.DataFrame({
        "order_id":           [f"o{i}" for i in range(9)],
        "customer_unique_id": ["c0", "c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7"],
        "date":               dates,
        "payment_value":      [50, 50, 20, 300, 40, 500, 30, 250, 10],
    })

    rfm = compute_rfm(orders).set_index("customer_unique_id")

    assert rfm.loc["c0", "segment"] in {"Loyal", "At Risk"}
    one_time = rfm.drop(index="c0")
    assert not one_time["segment"].isin({"Loyal", "At Risk"}).any()


def test_days_since_holiday_uses_the_calendar_not_the_data():
    # The series starts on 3 Jan 2018, two days after New Year. The holiday itself is not in the data.
    daily = pd.DataFrame({"date": pd.date_range("2018-01-03", periods=3, freq="D")})

    out = add_holiday_features(daily)

    assert out["days_since_holiday"].tolist() == [2, 3, 4]


def test_future_features_are_complete_for_the_next_7_days():
    dates = pd.date_range("2018-01-01", periods=100, freq="D")
    daily = pd.DataFrame({"date": dates, "revenue": np.arange(100, dtype=float)})

    future = build_future_features(daily, horizon=7)

    assert future["date"].tolist() == list(pd.date_range("2018-04-11", periods=7, freq="D"))
    assert not future[FEATURE_COLS].isna().any().any()   # every feature is known without future revenue
    assert future["lag_7"].tolist() == [93.0, 94.0, 95.0, 96.0, 97.0, 98.0, 99.0]


def test_wape():
    # errors 10 and 20 on a total of 200 -> 15%
    assert wape([100, 100], [90, 120]) == 15.0
