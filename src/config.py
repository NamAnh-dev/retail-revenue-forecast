"""Project settings in one place, so every notebook uses the same values."""
from pathlib import Path

ROOT_DIR   = Path(__file__).resolve().parents[1]
DATA_DIR   = ROOT_DIR / "data"
IMAGES_DIR = ROOT_DIR / "images"

# Analysis window (see 01_EDA.ipynb, "Data quality: which days can we trust?")
# - Before 2017 Olist was still ramping up: very few orders, then almost none from Nov 2016 to early Jan 2017.
# - The Kaggle snapshot stops in early Sep 2018, so orders from the last days of Aug 2018 are incomplete.
START_DATE = "2017-01-05"
END_DATE   = "2018-08-19"

# Forecast setup
HORIZON   = 7    # predict revenue 7 days ahead -> features may only use data that is at least 7 days old
TEST_DAYS = 90   # final hold-out = last 90 days, never used while choosing the model

RANDOM_STATE = 42
