"""Compare the models, test the chosen one once on the hold-out, and save the model for next week's forecast.

  1. Hold-out = the last 90 days. Training stops 6 days before it (GAP), see config.py.
  2. Every candidate (2 naive rules + 4 ML models) is scored with 5-fold TimeSeriesSplit on the training period.
     Gradient Boosting is also tuned with a small grid on the same folds.
  3. The best ML model and the best rule by CV WAPE are fixed BEFORE the hold-out is used.
  4. All models are scored once on the hold-out. A weekly bootstrap checks whether the gap between the
     best ML model and the best rule is larger than the noise of a 13-week test period.
  5. The best ML model is refit on ALL days and saved to models/, so src/predict.py can forecast the next 7 days.

Same steps and same numbers as notebooks/03_modeling.ipynb, without the charts.

Usage (from the repo root, with the Olist CSVs in data/):
    python -m src.train
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from .config import GAP, MODEL_PATH, REPORTS_DIR, TEST_DAYS
from .data_loader import load_daily_revenue
from .evaluate import compute_metrics, time_series_cv, wape
from .features import FEATURE_COLS, TARGET_COL, build_feature_matrix
from .models import (BASELINES, TUNED_NAME, make_models, pick_best, split_train_test,
                     tune_gradient_boosting, weekly_bootstrap_wape_diff)


def cross_validate_all(models: dict, X_train, y_train) -> pd.DataFrame:
    """Mean and std of each metric over the 5 CV folds, one row per model."""
    rows = {}
    for name, model in models.items():
        r = time_series_cv(model, X_train, y_train, n_splits=5, gap=GAP, verbose=False)
        rows[name] = {"MAE": r["mean_MAE"], "RMSE": r["mean_RMSE"], "WAPE": r["mean_WAPE"], "WAPE_std": r["std_WAPE"]}
    return pd.DataFrame(rows).T


def evaluate_on_holdout(models: dict, X_train, y_train, X_test, y_test) -> tuple[pd.DataFrame, dict]:
    """Fit each model on the whole training period and score it once on the hold-out."""
    rows, preds = {}, {}
    for name, model in models.items():
        preds[name] = model.fit(X_train, y_train).predict(X_test)
        rows[name] = compute_metrics(y_test, preds[name])
    return pd.DataFrame(rows).T[["MAE", "RMSE", "WAPE", "MAPE"]], preds


def main():
    daily = load_daily_revenue()
    feature_df = build_feature_matrix(daily)
    train_df, test_df = split_train_test(feature_df)
    X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL]
    X_test, y_test = test_df[FEATURE_COLS], test_df[TARGET_COL]
    print(f"\nTrain: {train_df['date'].min().date()} to {train_df['date'].max().date()} ({len(train_df)} days)")
    print(f"Test : {test_df['date'].min().date()} to {test_df['date'].max().date()} ({len(test_df)} days)")

    # 1) Cross-validation on the training period
    models = make_models()
    search = tune_gradient_boosting(X_train, y_train)
    models[TUNED_NAME] = search.best_estimator_
    print(f"\nTuned Gradient Boosting: {search.best_params_}")

    cv_table = cross_validate_all(models, X_train, y_train)
    print("\nCross-validation (mean of 5 folds):")
    print(cv_table.round(1).to_string())

    # 2) Choose before looking at the hold-out
    best_name, best_baseline = pick_best(cv_table["WAPE"])
    print(f"\nBest ML model by CV: {best_name} | best rule by CV: {best_baseline}")

    # 3) Hold-out, used once
    test_table, preds = evaluate_on_holdout(models, X_train, y_train, X_test, y_test)
    print(f"\nHold-out ({TEST_DAYS} days):")
    print(test_table.round(1).to_string())

    diffs = weekly_bootstrap_wape_diff(y_test, preds[best_name], preds[best_baseline])
    low, high = np.percentile(diffs, [2.5, 97.5])
    gap_points = test_table.loc[best_name, "WAPE"] - test_table.loc[best_baseline, "WAPE"]
    print(f"\nWAPE {best_name} minus {best_baseline}: {gap_points:+.1f} points, 95% interval [{low:+.1f}, {high:+.1f}]")

    weekly = pd.DataFrame({"actual": y_test.to_numpy(), **{n: preds[n] for n in [best_name, *BASELINES]}},
                          index=test_df["date"]).resample("W").sum()
    weekly_wape = {n: wape(weekly["actual"], weekly[n]) for n in [best_name, *BASELINES]}

    # 4) Save the results
    REPORTS_DIR.mkdir(exist_ok=True)
    cv_table.round(2).to_csv(REPORTS_DIR / "cv_results.csv", index_label="model")
    test_table.round(2).to_csv(REPORTS_DIR / "holdout_results.csv", index_label="model")
    metrics = {
        "train_period": [str(train_df["date"].min().date()), str(train_df["date"].max().date())],
        "test_period": [str(test_df["date"].min().date()), str(test_df["date"].max().date())],
        "best_ml_model": best_name,
        "best_baseline": best_baseline,
        "tuned_params": search.best_params_,
        "cv_wape": {best_name: round(cv_table.loc[best_name, "WAPE"], 2),
                    best_baseline: round(cv_table.loc[best_baseline, "WAPE"], 2)},
        "holdout_wape": {n: round(test_table.loc[n, "WAPE"], 2) for n in [best_name, *BASELINES]},
        "holdout_wape_diff_points": round(gap_points, 2),
        "holdout_wape_diff_95_interval": [round(low, 2), round(high, 2)],
        "holdout_weekly_wape": {n: round(v, 2) for n, v in weekly_wape.items()},
    }
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # 5) Refit on all days for the real forecast
    final_model = clone(models[best_name]).fit(feature_df[FEATURE_COLS], feature_df[TARGET_COL])
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({
        "model": final_model,
        "model_name": best_name,
        "baseline": best_baseline,
        "features": FEATURE_COLS,
        "trained_until": str(feature_df["date"].max().date()),
    }, MODEL_PATH)
    print(f"\nSaved: reports/cv_results.csv, reports/holdout_results.csv, reports/metrics.json, models/{MODEL_PATH.name}")


if __name__ == "__main__":
    main()
