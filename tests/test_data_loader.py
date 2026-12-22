import pandas as pd
import pytest

from src.data_loader import build_daily_series, build_order_df


def make_items(order_ids, payments, dates):
    """Item-level rows like build_master_df() returns: payment_value repeats on every item of an order."""
    n = len(order_ids)
    return pd.DataFrame({
        "order_id":              order_ids,
        "payment_value":         payments,
        "date":                  pd.to_datetime(dates),
        "product_id":            [f"p{i}" for i in range(n)],
        "price":                 [10.0] * n,
        "freight_value":         [0.0] * n,
        "product_category_name": ["x"] * n,
        "category_en":           ["x"] * n,
    })


def test_multi_item_order_is_counted_once():
    # Order A has 2 items -> its payment (100) appears on 2 rows but must be counted once
    items = make_items(["A", "A", "B"], [100.0, 100.0, 50.0], ["2018-01-01", "2018-01-01", "2018-01-02"])

    orders = build_order_df(items)
    daily = build_daily_series(orders, start_date="2018-01-01", end_date="2018-01-03")

    assert len(orders) == 2
    assert orders.set_index("order_id")["n_items"].to_dict() == {"A": 2, "B": 1}
    assert daily["revenue"].tolist() == [100.0, 50.0, 0.0]   # the day without orders is 0, not missing


def test_daily_series_keeps_only_the_analysis_window():
    items = make_items(["A", "B", "C"], [10.0, 20.0, 30.0], ["2017-12-31", "2018-01-01", "2018-01-03"])

    daily = build_daily_series(build_order_df(items), start_date="2018-01-01", end_date="2018-01-02")

    assert daily["date"].dt.strftime("%Y-%m-%d").tolist() == ["2018-01-01", "2018-01-02"]
    assert daily["revenue"].sum() == 20.0     # orders before and after the window are left out


def test_daily_series_refuses_the_item_level_table():
    items = make_items(["A", "A"], [100.0, 100.0], ["2018-01-01", "2018-01-01"])

    with pytest.raises(ValueError):
        build_daily_series(items)             # summing here would count order A twice
