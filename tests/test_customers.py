import numpy as np
import pandas as pd
import pytest

from src.customers import compute_cohort_retention, compute_rfm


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
    assert rfm.loc["c0", "monetary"] == 100
    one_time = rfm.drop(index="c0")
    assert not one_time["segment"].isin({"Loyal", "At Risk"}).any()


def test_rfm_refuses_the_item_level_table():
    items = pd.DataFrame({
        "order_id": ["A", "A"], "customer_unique_id": ["c0", "c0"],
        "date": pd.to_datetime(["2018-01-01", "2018-01-01"]), "payment_value": [100, 100],
    })
    with pytest.raises(ValueError):
        compute_rfm(items)                    # would count order A twice


def test_cohort_retention():
    orders = pd.DataFrame({
        "customer_unique_id": ["a", "a", "b", "c"],
        "date": pd.to_datetime(["2018-01-05", "2018-02-10", "2018-01-20", "2018-02-01"]),
    })
    # cohort Jan 2018 = {a, b}: a comes back in Feb -> 50%
    # cohort Feb 2018 = {c}: the data ends in Feb, so its month 1 cannot be observed yet

    retention = compute_cohort_retention(orders)

    assert retention[0].tolist() == [100.0, 100.0]       # month 0 is always 100%
    assert retention.loc["2018-01", 1] == 50.0
    assert np.isnan(retention.loc["2018-02", 1])          # unknown, not 0%
