"""Метрики регрессии и ранжирования, общие для проектов."""

from __future__ import annotations

import numpy as np
import pandas as pd


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true, y_pred) -> float:
    d = np.asarray(y_true) - np.asarray(y_pred)
    return float(np.sqrt(np.mean(d * d)))


def mape(y_true, y_pred, eps: float = 1e-9) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.abs(y_true) > eps
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def r2(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def daily_mape_share(
    df: pd.DataFrame,
    y_true_col: str,
    y_pred_col: str,
    date_col: str = "date",
    threshold: float = 5.0,
) -> float:
    """Доля суток, у которых суточный MAPE не выше порога, %."""
    rows = []
    for _, g in df.groupby(date_col):
        rows.append(mape(g[y_true_col], g[y_pred_col]))
    rows = [r for r in rows if not np.isnan(r)]
    if not rows:
        return float("nan")
    return float(np.mean(np.array(rows) <= threshold) * 100)


def regression_report(df: pd.DataFrame, y_true_col: str, y_pred_col: str) -> dict:
    return {
        "n": int(len(df)),
        "mae": mae(df[y_true_col], df[y_pred_col]),
        "rmse": rmse(df[y_true_col], df[y_pred_col]),
        "mape": mape(df[y_true_col], df[y_pred_col]),
        "r2": r2(df[y_true_col], df[y_pred_col]),
    }
