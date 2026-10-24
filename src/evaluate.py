import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit


# ── Metrics ────────────────────────────────────────────────────────────────
def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    if not mask.any():
        return np.nan
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Total absolute error as % of total revenue. Robust to small days, unlike MAPE."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.sum(np.abs(y_true))
    if denom == 0:
        return np.nan
    return np.sum(np.abs(y_true - y_pred)) / denom * 100


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "MAE":  mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "MAPE": mape(y_true, y_pred),
        "WAPE": wape(y_true, y_pred),
    }


# ── Baselines ──────────────────────────────────────────────────────────────
class NaiveBaseline:
    """A "model" with no learning: predicts the average of some feature columns.

    NaiveBaseline(["lag_7"])                             -> same day last week
    NaiveBaseline(["lag_7", "lag_14", "lag_21", "lag_28"]) -> same weekday, average of last 4 weeks

    It has fit/predict like sklearn models, so it goes through exactly the same evaluation.
    """

    def __init__(self, cols: list[str]):
        self.cols = cols

    def fit(self, X, y):
        return self

    def predict(self, X):
        return X[self.cols].mean(axis=1).to_numpy()


# ── Evaluation ─────────────────────────────────────────────────────────────
def time_series_cv(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    verbose: bool = True,
) -> dict:
    """Expanding-window CV: each fold trains on the past and tests on the next block of days."""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    fold_results = {"MAE": [], "RMSE": [], "MAPE": [], "WAPE": []}

    for fold, (train_idx, test_idx) in enumerate(tscv.split(X), 1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        metrics = compute_metrics(y_test.values, preds)
        for k, v in metrics.items():
            fold_results[k].append(v)

        if verbose:
            print(
                f"  Fold {fold}/{n_splits} — "
                f"MAE: {metrics['MAE']:>8,.0f} | "
                f"RMSE: {metrics['RMSE']:>8,.0f} | "
                f"WAPE: {metrics['WAPE']:>5.1f}% | "
                f"MAPE: {metrics['MAPE']:>5.1f}%"
            )

    summary = {}
    for k in ["MAE", "RMSE", "MAPE", "WAPE"]:
        summary[k]             = fold_results[k]
        summary[f"mean_{k}"]   = np.mean(fold_results[k])
        summary[f"std_{k}"]    = np.std(fold_results[k])

    return summary


def fit_and_evaluate(model, X_train, y_train, X_test, y_test) -> tuple[dict, np.ndarray]:
    """Train once on the full training period, score on the hold-out period."""
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    return compute_metrics(y_test, preds), preds


# ── Visualization ──────────────────────────────────────────────────────────
def plot_model_comparison(results: dict[str, dict], title: str, save_path: str | None = None):
    models = list(results.keys())
    mae    = [results[m]["MAE"]  for m in models]
    rmse   = [results[m]["RMSE"] for m in models]
    wape_  = [results[m]["WAPE"] for m in models]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    base_colors = ["#888780", "#B4B2A9", "#378ADD", "#1D9E75", "#D85A30", "#7F77DD"]
    if len(models) <= len(base_colors):
        colors = base_colors[:len(models)]
    else:
        cmap = plt.get_cmap("tab10")
        colors = [cmap(i) for i in range(len(models))]

    for ax, vals, metric_name, fmt in zip(
        axes,
        [mae, rmse, wape_],
        ["MAE (BRL)", "RMSE (BRL)", "WAPE (%)"],
        ["{:,.0f}", "{:,.0f}", "{:.1f}%"],
    ):
        bars = ax.bar(models, vals, color=colors, width=0.6)
        ax.set_title(metric_name, fontsize=13, fontweight="bold", pad=10)
        ax.tick_params(axis="x", rotation=30, labelsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))

        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() * 1.01,
                fmt.format(val),
                ha="center", va="bottom", fontsize=9,
            )

    plt.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {Path(save_path).name}")
    plt.show()


def plot_predictions(
    dates: pd.Series,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Actual vs Predicted",
    save_path: str | None = None,
):
    metrics = compute_metrics(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(dates, y_true, label="Actual",    color="#378ADD", alpha=0.8)
    ax.plot(dates, y_pred, label="Predicted", color="#D85A30", alpha=0.9)
    ax.fill_between(dates, y_true, y_pred, alpha=0.12, color="#D85A30")
    ax.set_title(
        f"{title}\nMAE: {metrics['MAE']:,.0f} BRL | WAPE: {metrics['WAPE']:.1f}%",
        fontsize=13,
    )
    ax.set_ylabel("Revenue (BRL)")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {Path(save_path).name}")
    plt.show()


def plot_feature_importance(
    importance: pd.Series,
    top_n: int = 15,
    title: str = "Feature Importance",
    xlabel: str = "Importance",
    value_fmt: str = "{:.3f}",
    save_path: str | None = None,
):
    """importance: a Series with feature names as index (e.g. impurity or permutation importance)."""
    importance = importance.sort_values().tail(top_n)

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(importance.index, importance.values, color="#1D9E75", height=0.6)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.spines[["top", "right"]].set_visible(False)

    for bar in bars:
        ax.text(
            bar.get_width(),
            bar.get_y() + bar.get_height() / 2,
            " " + value_fmt.format(bar.get_width()),
            va="center", fontsize=9,
        )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {Path(save_path).name}")
    plt.show()
