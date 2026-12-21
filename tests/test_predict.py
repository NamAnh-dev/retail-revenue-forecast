from sklearn.linear_model import LinearRegression

from src.features import FEATURE_COLS, TARGET_COL, build_feature_matrix
from src.predict import make_forecast

from .conftest import make_daily


def test_forecast_gives_the_rule_and_the_model_for_the_next_7_days():
    daily = make_daily(step=2.0)             # revenue on day t is 2t
    table = build_feature_matrix(daily)
    saved = {
        "model": LinearRegression().fit(table[FEATURE_COLS], table[TARGET_COL]),
        "baseline": "Naive: 4-week avg",
        "features": FEATURE_COLS,
    }

    forecast = make_forecast(daily, saved)

    assert len(forecast) == 7
    assert str(forecast["date"].iloc[0]) == "2018-04-11"
    # 4-week average for day t = 2 * mean(t-7, t-14, t-21, t-28) = 2t - 35, for t = 100..106
    assert forecast["recommended"].tolist() == [165.0, 167.0, 169.0, 171.0, 173.0, 175.0, 177.0]
    assert forecast["ml_challenger"].notna().all()
