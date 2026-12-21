import numpy as np
import pandas as pd

from src.evaluate import NaiveBaseline, mape, time_series_cv, wape


def test_wape():
    # errors 10 and 20 on a total of 200 -> 15%
    assert wape([100, 100], [90, 120]) == 15.0


def test_mape_skips_days_without_revenue():
    # the day with 0 revenue would divide by zero -> only the second day counts (10% error)
    assert mape([0, 100], [5, 90]) == 10.0


def test_naive_baseline_averages_the_lag_columns():
    X = pd.DataFrame({"lag_7": [10.0, 20.0], "lag_14": [30.0, 40.0], "month_sin": [99.0, 99.0]})

    rule = NaiveBaseline(["lag_7", "lag_14"]).fit(X, y=None)

    assert rule.predict(X).tolist() == [20.0, 30.0]


class RememberRows:
    """Fake model that records which rows it was trained and tested on."""

    def __init__(self):
        self.folds = []

    def fit(self, X, y):
        self.folds.append({"train": X.index})
        return self

    def predict(self, X):
        self.folds[-1]["test"] = X.index
        return np.zeros(len(X))


def test_cv_leaves_a_gap_between_train_and_test():
    X = pd.DataFrame({"x": np.arange(60.0)})
    y = pd.Series(np.arange(1.0, 61.0))
    model = RememberRows()

    time_series_cv(model, X, y, n_splits=3, gap=6, verbose=False)

    assert len(model.folds) == 3
    for fold in model.folds:
        assert fold["test"].min() - fold["train"].max() == 7   # 6 days left out in between
