"""Candidate models, the train/test split and the checks used to compare them.

Used by notebooks/03_modeling.ipynb and by src/train.py, so both give the same numbers.
"""
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import GAP, RANDOM_STATE, TEST_DAYS
from .evaluate import NaiveBaseline

BASELINES = ["Naive: last week", "Naive: 4-week avg"]
TUNED_NAME = "Gradient Boosting (tuned)"

# Small on purpose (18 settings): with about 460 training days a large search would mostly fit noise.
GB_PARAM_GRID = {
    "max_depth":     [2, 3, 4],
    "n_estimators":  [100, 300],
    "learning_rate": [0.02, 0.05, 0.1],
}


def split_train_test(feature_df: pd.DataFrame, test_days: int = TEST_DAYS, gap: int = GAP):
    """Hold-out = the last `test_days` rows. Training stops `gap` days before the hold-out starts.

    The forecast for day T is made on day T-7, so the newest revenue we could have trained on is T-7.
    """
    train_df = feature_df.iloc[:-(test_days + gap)]
    test_df = feature_df.iloc[-test_days:]
    return train_df, test_df


def make_models(random_state: int = RANDOM_STATE) -> dict:
    """New, untrained candidate models: two rules without learning and four ML models."""
    return {
        "Naive: last week":  NaiveBaseline(["lag_7"]),
        "Naive: 4-week avg": NaiveBaseline(["lag_7", "lag_14", "lag_21", "lag_28"]),
        "Ridge": Pipeline([
            ("scaler", StandardScaler()),   # Ridge needs features on the same scale
            ("model",  Ridge(alpha=1.0)),
        ]),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, max_depth=10, min_samples_leaf=5,
            random_state=random_state, n_jobs=-1,
        ),
        "Random Forest (log)": TransformedTargetRegressor(   # does shrinking the spikes help?
            regressor=RandomForestRegressor(
                n_estimators=300, max_depth=10, min_samples_leaf=5,
                random_state=random_state, n_jobs=-1,
            ),
            func=np.log1p,
            inverse_func=np.expm1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8,
            random_state=random_state,
        ),
    }


def tune_gradient_boosting(X_train, y_train, n_splits: int = 5, gap: int = GAP,
                           random_state: int = RANDOM_STATE) -> GridSearchCV:
    """Grid search on the same TimeSeriesSplit folds that are used to compare the models."""
    search = GridSearchCV(
        GradientBoostingRegressor(subsample=0.8, random_state=random_state),
        GB_PARAM_GRID,
        cv=TimeSeriesSplit(n_splits=n_splits, gap=gap),
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
    )
    return search.fit(X_train, y_train)


def pick_best(cv_wape: pd.Series) -> tuple[str, str]:
    """(best ML model, best baseline) by mean CV WAPE. Decided BEFORE looking at the hold-out."""
    is_baseline = cv_wape.index.isin(BASELINES)
    return cv_wape[~is_baseline].idxmin(), cv_wape[is_baseline].idxmin()


def weekly_bootstrap_wape_diff(y_true, pred_a, pred_b, n_boot: int = 5000,
                               random_state: int = RANDOM_STATE) -> np.ndarray:
    """Bootstrap of WAPE(a) - WAPE(b) in points, drawing whole 7-day blocks with replacement.

    Whole weeks are drawn because days inside a week are not independent (same level, same events).
    Negative values = model a has the smaller error.
    """
    y_true = np.asarray(y_true, dtype=float)
    err_a = np.abs(y_true - np.asarray(pred_a, dtype=float))
    err_b = np.abs(y_true - np.asarray(pred_b, dtype=float))
    week = np.arange(len(y_true)) // 7
    n_weeks = week.max() + 1

    rng = np.random.default_rng(random_state)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        picked = rng.choice(n_weeks, size=n_weeks)
        idx = np.concatenate([np.where(week == w)[0] for w in picked])
        diffs[i] = (err_a[idx].sum() - err_b[idx].sum()) / y_true[idx].sum() * 100
    return diffs
