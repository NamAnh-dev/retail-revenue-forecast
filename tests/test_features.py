import pandas as pd
import pytest

from src.features import (FEATURE_COLS, add_holiday_features, build_feature_matrix, build_future_features)


def test_features_do_not_use_the_last_horizon_days(daily):
    # Forecasting 7 days ahead: changing the 7 most recent days must not change
    # the features of the last row, because they were unknown at forecast time.
    changed = daily.copy()
    changed.loc[changed.index[-7:], "revenue"] = 1e9

    last_row = build_feature_matrix(daily, horizon=7)[FEATURE_COLS].tail(1)
    last_row_changed = build_feature_matrix(changed, horizon=7)[FEATURE_COLS].tail(1)

    pd.testing.assert_frame_equal(last_row, last_row_changed)


def test_lags_and_rolling_mean_end_seven_days_before_the_target(daily):
    # revenue on day t is t, so every value can be checked by hand
    row = build_feature_matrix(daily, horizon=7).set_index("revenue").loc[60.0]

    assert row["lag_7"] == 53 and row["lag_28"] == 32
    assert row["rolling_mean_7"] == 50.0      # mean of days 47..53
    assert row["rolling_mean_30"] == 38.5     # mean of days 24..53


def test_horizon_longer_than_the_shortest_lag_is_refused(daily):
    with pytest.raises(ValueError):
        build_feature_matrix(daily, horizon=14)   # lag_7 would then be unknown at forecast time


def test_black_friday_is_not_mixed_with_holidays():
    daily = pd.DataFrame({"date": pd.to_datetime(["2017-11-14", "2017-11-15", "2017-11-16", "2017-11-24"])})

    out = add_holiday_features(daily).set_index(daily["date"].dt.strftime("%m-%d"))

    assert out.loc["11-15", "is_holiday"] == 1          # Republic Day
    assert out.loc["11-14", "is_pre_holiday"] == 1
    assert out.loc["11-16", "is_post_holiday"] == 1
    assert out.loc["11-24", "is_black_friday"] == 1
    assert out.loc["11-24", "is_holiday"] == 0          # a shopping event, not a day off


def test_days_since_holiday_uses_the_calendar_not_the_data():
    # The series starts on 3 Jan 2018, two days after New Year. The holiday itself is not in the data.
    daily = pd.DataFrame({"date": pd.date_range("2018-01-03", periods=3, freq="D")})

    out = add_holiday_features(daily)

    assert out["days_since_holiday"].tolist() == [2, 3, 4]


def test_future_features_are_complete_for_the_next_7_days(daily):
    future = build_future_features(daily, horizon=7)

    assert future["date"].tolist() == list(pd.date_range("2018-04-11", periods=7, freq="D"))
    assert not future[FEATURE_COLS].isna().any().any()   # every feature is known without future revenue
    assert future["lag_7"].tolist() == [93.0, 94.0, 95.0, 96.0, 97.0, 98.0, 99.0]


def test_future_features_match_the_training_features(daily):
    # The same day must get the same features whether it is built as "history" or as "future".
    history = daily.iloc[:-7]
    future = build_future_features(history, horizon=7)
    train = build_feature_matrix(daily, horizon=7).tail(7)

    pd.testing.assert_frame_equal(future[FEATURE_COLS].reset_index(drop=True),
                                  train[FEATURE_COLS].reset_index(drop=True), check_dtype=False)
