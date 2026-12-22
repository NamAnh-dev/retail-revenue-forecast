"""Project settings in one place, so every notebook uses the same values."""
from pathlib import Path

ROOT_DIR   = Path(__file__).resolve().parents[1]
DATA_DIR   = ROOT_DIR / "data"
IMAGES_DIR = ROOT_DIR / "images"
REPORTS_DIR = ROOT_DIR / "reports"          # result tables written by src/train.py and src/predict.py
MODELS_DIR  = ROOT_DIR / "models"           # trained model (not in git, re-create with python -m src.train)
MODEL_PATH  = MODELS_DIR / "forecast_model.joblib"

# Analysis window (see 01_EDA.ipynb, "Data quality: which days can we trust?")
# - Before 2017 Olist was still ramping up: very few orders, then almost none from Nov 2016 to early Jan 2017.
# - The number of orders in the Kaggle snapshot fades out after 2018-08-22 (about 250 orders/day -> 14 on Aug 29),
#   so the last days are incomplete. We stop on Sunday 2018-08-19 to keep full weeks.
START_DATE = "2017-01-05"
END_DATE   = "2018-08-19"

# Forecast setup
HORIZON   = 7    # predict revenue 7 days ahead -> features may only use data that is at least 7 days old
TEST_DAYS = 90   # final hold-out = last 90 days, never used while choosing the model

# Labels follow the same rule as features: the forecast for day T is made on day T-7, so the newest
# revenue the model may be trained on is T-7. We leave HORIZON-1 days between train and test.
GAP = HORIZON - 1

RANDOM_STATE = 42
