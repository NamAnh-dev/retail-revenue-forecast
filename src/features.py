import pandas as pd
import numpy as np

from .config import HORIZON


# Brazilian national holidays, including the moving ones (Carnival Mon/Tue, Good Friday, Corpus Christi)
NATIONAL_HOLIDAYS = pd.to_datetime([
    "2016-01-01", "2016-02-08", "2016-02-09", "2016-03-25", "2016-04-21", "2016-05-01",
    "2016-05-26", "2016-09-07", "2016-10-12", "2016-11-02", "2016-11-15", "2016-12-25",
    "2017-01-01", "2017-02-27", "2017-02-28", "2017-04-14", "2017-04-21", "2017-05-01",
    "2017-06-15", "2017-09-07", "2017-10-12", "2017-11-02", "2017-11-15", "2017-12-25",
    "2018-01-01", "2018-02-12", "2018-02-13", "2018-03-30", "2018-04-21", "2018-05-01",
    "2018-05-31", "2018-09-07", "2018-10-12", "2018-11-02", "2018-11-15", "2018-12-25",
])

# Black Friday is a shopping event, not a day off -> kept separate from the holidays above.
# Mixing both in one flag hides the effect: holidays lower online sales, Black Friday multiplies them.
BLACK_FRIDAYS = pd.to_datetime(["2016-11-25", "2017-11-24", "2018-11-23"])

# Same weekday as the target, 1 to 4 weeks earlier. All >= HORIZON, so they are known at forecast time.
LAGS = (7, 14, 21, 28)


def add_lag_features(df: pd.DataFrame, lags=LAGS):
    df = df.copy()
    for lag in lags:
        df[f"lag_{lag}"] = df["revenue"].shift(lag)
    return df


def add_rolling_features(df: pd.DataFrame, windows=(7, 14, 30), shift: int = HORIZON):
    """Rolling stats over a window that ends `shift` days before the target day."""
    df = df.copy()
    past = df["revenue"].shift(shift)   # the latest value we know at forecast time
    for w in windows:
        df[f"rolling_mean_{w}"] = past.rolling(w).mean()
        df[f"rolling_std_{w}"] = past.rolling(w).std()
    df["ewm_mean_7"] = past.ewm(span=7, adjust=False).mean()
    df["ewm_mean_30"] = past.ewm(span=30, adjust=False).mean()
    return df


def add_calendar_features(df: pd.DataFrame):
    """Calendar features are known in advance for any future date -> no leakage risk."""
    df = df.copy()
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter
    df["dayofweek"] = df["date"].dt.dayofweek
    df["day"] = df["date"].dt.day
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["days_to_month_end"] = df["date"].dt.days_in_month - df["date"].dt.day
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["dayofweek_sin"] = np.sin(2 * np.pi * df["dayofweek"] / 7)
    df["dayofweek_cos"] = np.cos(2 * np.pi * df["dayofweek"] / 7)
    return df


def add_holiday_features(df: pd.DataFrame):
    df = df.copy()
    df["is_holiday"] = df["date"].isin(NATIONAL_HOLIDAYS).astype(int)
    df["is_pre_holiday"] = df["date"].isin(NATIONAL_HOLIDAYS - pd.Timedelta(days=1)).astype(int)
    df["is_post_holiday"] = df["date"].isin(NATIONAL_HOLIDAYS + pd.Timedelta(days=1)).astype(int)
    df["is_black_friday"] = df["date"].isin(BLACK_FRIDAYS).astype(int)

    # Days since the most recent holiday. Looked up in the holiday calendar (not in the data),
    # so the first rows of the series also get a real value.
    days_since = []
    for dt in df["date"]:
        last_holiday = NATIONAL_HOLIDAYS[NATIONAL_HOLIDAYS <= dt].max()
        days_since.append((dt - last_holiday).days)
    df["days_since_holiday"] = days_since
    return df


def build_feature_matrix(daily: pd.DataFrame, horizon: int = HORIZON):
    """One row per target day. Features only use revenue from `horizon` or more days earlier."""
    if min(LAGS) < horizon:
        raise ValueError(f"All lags must be >= horizon ({horizon}), otherwise we use unknown future data.")

    daily = daily.sort_values("date").reset_index(drop=True)
    daily = add_lag_features(daily)
    daily = add_rolling_features(daily, shift=horizon)
    daily = add_calendar_features(daily)
    daily = add_holiday_features(daily)
    daily = daily.dropna().reset_index(drop=True)

    print(f"Feature matrix: {daily.shape[0]} rows x {daily.shape[1]} cols "
          f"({daily['date'].min().date()} to {daily['date'].max().date()})")
    return daily


def build_future_features(daily: pd.DataFrame, horizon: int = HORIZON):
    """Feature rows for the `horizon` days AFTER the last day in `daily` (revenue not known yet).

    This works because every feature is either calendar-based or at least `horizon` days old.
    """
    daily = daily.sort_values("date").reset_index(drop=True)
    future_dates = pd.date_range(daily["date"].max() + pd.Timedelta(days=1), periods=horizon, freq="D")
    future = pd.DataFrame({"date": future_dates, "revenue": np.nan})

    full = pd.concat([daily[["date", "revenue"]], future], ignore_index=True)
    full = add_lag_features(full)
    full = add_rolling_features(full, shift=horizon)
    full = add_calendar_features(full)
    full = add_holiday_features(full)
    return full.tail(horizon).reset_index(drop=True)


FEATURE_COLS = [
    # past revenue (all at least HORIZON days old)
    "lag_7", "lag_14", "lag_21", "lag_28",
    "rolling_mean_7", "rolling_std_7",
    "rolling_mean_14", "rolling_std_14",
    "rolling_mean_30", "rolling_std_30",
    "ewm_mean_7", "ewm_mean_30",
    # calendar (known in advance)
    "month_sin", "month_cos",
    "dayofweek_sin", "dayofweek_cos",
    "quarter", "is_weekend",
    "days_to_month_end", "week_of_year",
    # holidays & events (known in advance)
    "is_holiday", "is_pre_holiday", "is_post_holiday", "days_since_holiday",
    "is_black_friday",
]
TARGET_COL = "revenue"
