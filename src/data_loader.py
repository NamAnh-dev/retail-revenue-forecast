import pandas as pd
from pathlib import Path

from .config import DATA_DIR, START_DATE, END_DATE

# Columns that describe one ITEM, not the whole order
ITEM_LEVEL_COLS = ["product_id", "price", "freight_value", "product_category_name", "category_en"]


def load_raw_tables(data_dir=DATA_DIR) -> dict[str, pd.DataFrame]:

    data_dir = Path(data_dir)
    if not (data_dir / "olist_orders_dataset.csv").exists():
        raise FileNotFoundError(
            f"Olist CSV files not found in {data_dir.resolve()}.\n"
            "Download them from https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce "
            "and unzip them into the data/ folder."
        )

    tables = {
        "orders": pd.read_csv(
            data_dir / "olist_orders_dataset.csv",
            parse_dates=[
                "order_purchase_timestamp",
                "order_approved_at",
                "order_delivered_customer_date",
                "order_estimated_delivery_date",
            ],
        ),
        "order_items": pd.read_csv(data_dir / "olist_order_items_dataset.csv"),
        "products": pd.read_csv(data_dir / "olist_products_dataset.csv"),
        "payments": pd.read_csv(data_dir / "olist_order_payments_dataset.csv"),
        "customers": pd.read_csv(data_dir / "olist_customers_dataset.csv"),
        "category_translation": pd.read_csv(
            data_dir / "product_category_name_translation.csv"
        )
    }

    return tables


def build_master_df(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Join the Olist tables into ONE ROW PER ORDER ITEM (delivered orders only).

    Careful: `payment_value` is the total paid for the whole order, so it is repeated on
    every item row of the same order. Never sum it at this grain -> use build_order_df() first.
    For revenue per category use `price` (item level) instead.
    """
    orders      = tables["orders"]
    order_items = tables["order_items"]
    products    = tables["products"]
    payments    = tables["payments"]
    customers   = tables["customers"]
    cat_trans   = tables["category_translation"]

    products = products.merge(cat_trans, on="product_category_name", how="left")
    products["category_en"] = products["product_category_name_english"].fillna(
        products["product_category_name"]
    )

    payment_agg = (
        payments.groupby("order_id")["payment_value"].sum().reset_index()
    )

    df = (
        orders
        .merge(order_items[["order_id", "product_id", "price", "freight_value"]], on="order_id")
        .merge(products[["product_id", "product_category_name", "category_en"]], on="product_id")
        .merge(payment_agg, on="order_id")
        .merge(
            customers[["customer_id", "customer_unique_id", "customer_state", "customer_city"]],
            on="customer_id",
        )
    )

    df = df[df["order_status"] == "delivered"].copy()

    df["date"]    = df["order_purchase_timestamp"].dt.normalize()
    df["year"]    = df["order_purchase_timestamp"].dt.year
    df["month"]   = df["order_purchase_timestamp"].dt.month
    df["quarter"] = df["order_purchase_timestamp"].dt.quarter
    df["hour"]    = df["order_purchase_timestamp"].dt.hour
    df["dayofweek"] = df["order_purchase_timestamp"].dt.dayofweek

    df["delivery_days"] = (
        df["order_delivered_customer_date"] - df["order_purchase_timestamp"]
    ).dt.days

    missing_pct = (df.isnull().mean() * 100).round(2)

    print("\n=== Master DataFrame (one row per item) ===")
    print(f"  Shape      : {df.shape}")
    print(f"  Date range : {df['date'].min().date()} to {df['date'].max().date()}")
    print(f"  Orders     : {df['order_id'].nunique():,}")
    print(f"  Customers  : {df['customer_unique_id'].nunique():,}")
    print(f"  Categories : {df['category_en'].nunique()}")
    print(f"  Missing %  :\n{missing_pct[missing_pct > 0].to_string()}")

    return df


def build_order_df(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse the item-level table to ONE ROW PER ORDER.

    payment_value is already the order total, so we keep one row per order instead of
    summing (summing would count a 2-item order twice).
    """
    orders = (
        df.drop(columns=ITEM_LEVEL_COLS)
        .drop_duplicates("order_id")
        .reset_index(drop=True)
    )
    orders["n_items"] = orders["order_id"].map(df["order_id"].value_counts())

    print("\n=== Order DataFrame (one row per order) ===")
    print(f"  Orders           : {len(orders):,}")
    print(f"  Multi-item orders: {(orders['n_items'] > 1).mean():.1%}")
    print(f"  Total revenue    : {orders['payment_value'].sum():,.0f} BRL")

    return orders


def build_daily_series(
    orders: pd.DataFrame,
    start_date: str | None = START_DATE,
    end_date: str | None = END_DATE,
) -> pd.DataFrame:
    """Daily revenue between start_date and end_date (None = use the whole data range).

    Days without any order are filled with 0 so the series has no missing dates.
    """
    if not orders["order_id"].is_unique:
        raise ValueError("Expected one row per order -> call build_order_df() first.")

    daily = orders.groupby("date")["payment_value"].sum().rename("revenue")

    start = start_date or daily.index.min()
    end   = end_date or daily.index.max()
    full_range = pd.date_range(start, end, freq="D")
    daily = daily.reindex(full_range, fill_value=0).rename_axis("date").reset_index()

    print("\n=== Daily Series ===")
    print(f"  Range : {daily['date'].min().date()} to {daily['date'].max().date()}")
    print(f"  Days  : {len(daily)}")
    print(f"  Mean  : {daily['revenue'].mean():,.0f} BRL/day")
    print(f"  Max   : {daily['revenue'].max():,.0f} BRL")
    print(f"  Zeros : {(daily['revenue'] == 0).sum()} days")

    return daily


def load_daily_revenue(data_dir=DATA_DIR) -> pd.DataFrame:
    """All steps in one call: Olist CSVs -> item table -> order table -> daily revenue in the analysis window."""
    tables = load_raw_tables(data_dir)
    orders = build_order_df(build_master_df(tables))
    return build_daily_series(orders)
