import numpy as np
import pandas as pd

from src.models import BASELINES, make_models, pick_best, split_train_test, weekly_bootstrap_wape_diff


def test_split_keeps_the_last_days_for_test_and_leaves_a_gap():
    feature_df = pd.DataFrame({"date": pd.date_range("2018-01-01", periods=200, freq="D")})

    train, test = split_train_test(feature_df, test_days=90, gap=6)

    assert len(test) == 90 and test["date"].max() == feature_df["date"].max()
    assert (test["date"].min() - train["date"].max()).days == 7   # 6 days between train and test
    assert len(train) == 200 - 90 - 6


def test_pick_best_chooses_ml_and_rule_separately():
    cv_wape = pd.Series({"Naive: last week": 24.3, "Naive: 4-week avg": 23.0,
                         "Ridge": 58.1, "Gradient Boosting (tuned)": 25.4})

    best_ml, best_rule = pick_best(cv_wape)

    assert best_ml == "Gradient Boosting (tuned)"     # the best ML model, even though a rule is better
    assert best_rule == "Naive: 4-week avg"


def test_candidates_include_both_naive_rules():
    assert set(BASELINES) <= set(make_models())


def test_bootstrap_difference():
    y = np.full(91, 100.0)                              # 13 weeks
    same = weekly_bootstrap_wape_diff(y, y + 10, y + 10, n_boot=200)
    better = weekly_bootstrap_wape_diff(y, y + 5, y + 10, n_boot=200)

    assert np.allclose(same, 0)
    assert np.allclose(better, -5)                      # a is 5 points better on every draw
