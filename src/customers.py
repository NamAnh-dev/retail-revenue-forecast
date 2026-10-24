import numpy as np
import pandas as pd


def compute_rfm(orders: pd.DataFrame) -> pd.DataFrame:
    """Recency / Frequency / Monetary per customer, from an order-level table."""
    if not orders["order_id"].is_unique:
        raise ValueError("Expected one row per order -> call build_order_df() first.")

    snapshot_date = orders["date"].max() + pd.Timedelta(days=1)

    rfm = orders.groupby("customer_unique_id").agg(
        last_purchase = ("date", "max"),
        frequency     = ("order_id", "nunique"),
        monetary      = ("payment_value", "sum"),
    ).reset_index()
    rfm["recency"] = (snapshot_date - rfm["last_purchase"]).dt.days

    # R and M: quartile scores from 1 (worst) to 4 (best)
    rfm["R_score"] = pd.qcut(rfm["recency"], 4, labels=[4, 3, 2, 1]).astype(int)  # fewer days = better
    rfm["M_score"] = pd.qcut(rfm["monetary"], 4, labels=[1, 2, 3, 4]).astype(int)

    # F is NOT scored by quartile: ~97% of Olist customers bought only once, so quartiles
    # would split identical one-time buyers into F = 1, 2, 3 at random.
    rfm["is_repeat"] = rfm["frequency"] >= 2

    rfm["segment"] = rfm.apply(_assign_segment, axis=1)

    print("\n=== RFM Summary ===")
    print(f"  Customers     : {len(rfm):,}")
    print(f"  Repeat buyers : {rfm['is_repeat'].mean():.1%}")
    print(rfm["segment"].value_counts().to_string())
    return rfm


def _assign_segment(row: pd.Series) -> str:
    recent     = row["R_score"] >= 3   # last order in the most recent half of customers
    high_value = row["M_score"] >= 3   # spent more than the median customer

    if row["is_repeat"]:
        return "Loyal" if recent else "At Risk"
    if recent:
        return "Promising" if high_value else "New"
    return "Hibernating" if high_value else "Lost"


def compute_cohort_retention(orders: pd.DataFrame, max_months: int = 6) -> pd.DataFrame:
    """% of each cohort (month of first purchase) that orders again k months later."""
    data = orders[["customer_unique_id", "date"]].copy()
    data["order_month"] = data["date"].dt.year * 12 + data["date"].dt.month - 1  # month as an integer
    data["cohort"] = data.groupby("customer_unique_id")["order_month"].transform("min")
    data["months_since_first"] = data["order_month"] - data["cohort"]

    counts = (
        data.groupby(["cohort", "months_since_first"])["customer_unique_id"]
        .nunique()
        .unstack(fill_value=0)
    )
    retention = counts.div(counts[0], axis=0) * 100

    # Hide cells we cannot observe yet (e.g. month 6 for a cohort that started 2 months before the data ends)
    last_month = data["order_month"].max()
    for cohort in retention.index:
        retention.loc[cohort, retention.columns > last_month - cohort] = np.nan

    retention.index = [f"{m // 12}-{m % 12 + 1:02d}" for m in retention.index]
    retention.index.name = "cohort"
    return retention.loc[:, :max_months]
