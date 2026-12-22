"""Forecast daily revenue for the 7 days after the data ends.

Two forecasts side by side:
  - recommended: the best naive rule by CV (no training, easy to explain to a planner)
  - ml_challenger: the best ML model, refit on all days by src/train.py
They are about equally accurate on past data (see README), so the rule is the default
and the ML model is kept as a challenger to re-check when more data arrives.

Usage (from the repo root, after python -m src.train):
    python -m src.predict
"""
import joblib
import pandas as pd

from .config import MODEL_PATH, REPORTS_DIR
from .data_loader import load_daily_revenue
from .features import build_future_features
from .models import make_models


def make_forecast(daily: pd.DataFrame, saved: dict) -> pd.DataFrame:
    """One row per future day: the rule's forecast and the ML model's forecast (BRL)."""
    future = build_future_features(daily)
    rule = make_models()[saved["baseline"]]      # a naive rule: nothing to fit
    return pd.DataFrame({
        "date": future["date"].dt.date,
        "weekday": future["date"].dt.day_name(),
        "recommended": rule.predict(future).round(0),
        "ml_challenger": saved["model"].predict(future[saved["features"]]).round(0),
    })


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"{MODEL_PATH} not found. Run python -m src.train first.")
    saved = joblib.load(MODEL_PATH)

    daily = load_daily_revenue()
    if str(daily["date"].max().date()) != saved["trained_until"]:
        print(f"Warning: the model was trained until {saved['trained_until']}, "
              f"but the data now ends on {daily['date'].max().date()}. Re-run python -m src.train.")

    forecast = make_forecast(daily, saved)
    print(f"\nrecommended   = {saved['baseline']}\nml_challenger = {saved['model_name']}\n")
    print(forecast.to_string(index=False))
    print(f"\nWeek total: {forecast['recommended'].sum():,.0f} BRL (recommended) | "
          f"{forecast['ml_challenger'].sum():,.0f} BRL (ml_challenger)")

    REPORTS_DIR.mkdir(exist_ok=True)
    forecast.to_csv(REPORTS_DIR / "next_week_forecast.csv", index=False)
    print("Saved: reports/next_week_forecast.csv")


if __name__ == "__main__":
    main()
