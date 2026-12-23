"""Модели и оценка качества прогноза давления."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common.metrics import mae, mape, r2, rmse
from common.paths import MODELS, ensure

KINDS = ("naive", "seasonal", "linear", "hgb", "hgb_mae", "lgbm", "mlp")


def make_model(kind: str, seed: int = 42):
    if kind in ("hgb", "hgb_mae"):
        return HistGradientBoostingRegressor(
            loss="absolute_error" if kind == "hgb_mae" else "squared_error",
            max_iter=500,
            learning_rate=0.04,
            max_depth=6,
            min_samples_leaf=40,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=seed,
        )
    if kind == "lgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            objective="mae",
            n_estimators=800,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=30,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=seed,
            verbosity=-1,
        )
    if kind == "mlp":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "mlp",
                    MLPRegressor(
                        hidden_layer_sizes=(64, 32),
                        alpha=1e-3,
                        learning_rate_init=1e-3,
                        batch_size=256,
                        max_iter=400,
                        early_stopping=True,
                        n_iter_no_change=15,
                        validation_fraction=0.1,
                        random_state=seed,
                    ),
                ),
            ]
        )
    if kind == "linear":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("linear", LinearRegression()),
            ]
        )
    raise ValueError(f"Неизвестная модель: {kind}")


def model_path(station: str, target: str, kind: str) -> Path:
    return MODELS / "pressure" / f"{station}_{target}_{kind}.joblib"


def save_model(model, station: str, target: str, kind: str, features: list[str]) -> Path:
    """Сохраняем модель вместе со списком признаков: набор столбцов может
    отличаться по станциям (например, Schema2 пуста на КС-19)."""
    ensure(MODELS / "pressure")
    path = model_path(station, target, kind)
    joblib.dump({"model": model, "features": features, "kind": kind}, path)
    return path


def load_model(station: str, target: str, kind: str) -> dict:
    return joblib.load(model_path(station, target, kind))


def usable_features(df: pd.DataFrame, feats: list[str]) -> list[str]:
    return [f for f in feats if f in df.columns and df[f].nunique(dropna=True) > 1]


def score(df: pd.DataFrame, target: str, pred_col: str) -> dict:
    y = df[f"y_{target}"].to_numpy(dtype=float)
    p = df[pred_col].to_numpy(dtype=float)
    daily = (
        df.assign(_pe=np.abs((y - p) / np.where(y == 0, np.nan, y)) * 100)
        .groupby("date")["_pe"]
        .mean()
        .dropna()
    )
    return {
        "n": int(len(df)),
        "mae": mae(y, p),
        "rmse": rmse(y, p),
        "mape": mape(y, p),
        "r2": r2(y, p),
        "daily_mape_le5_share": float((daily <= 5).mean() * 100) if len(daily) else float("nan"),
    }


def summarize(scores: dict[str, dict]) -> pd.DataFrame:
    return pd.DataFrame([{"model": name, **s} for name, s in scores.items()])
