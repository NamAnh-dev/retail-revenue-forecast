"""Tiny hand-made data shared by the tests. No Kaggle files are needed to run them.

Run from the project root:  pytest -q
"""
import numpy as np
import pandas as pd
import pytest


def make_daily(n_days: int = 100, start: str = "2018-01-01", step: float = 1.0) -> pd.DataFrame:
    """Daily revenue 0, step, 2*step, ... so every lag and rolling mean can be checked by hand."""
    return pd.DataFrame({
        "date": pd.date_range(start, periods=n_days, freq="D"),
        "revenue": np.arange(n_days, dtype=float) * step,
    })


@pytest.fixture
def daily() -> pd.DataFrame:
    return make_daily()
