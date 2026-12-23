"""Формирование обучающей выборки: момент планирования T0 + горизонт h.

Все признаки считаются только по данным до T0 включительно. Целевые значения
берутся из реальных замеров (такт 2 ч), поэтому строки с пропущенной целью
остаются в выборке для прогноза, но исключаются из обучения и оценки.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pressure.src.data import AUX_COLUMNS, TARGETS

HORIZON = 24

CAL_FEATURES = [
    "h",
    "hour",
    "dow",
    "month",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
]

TARGET_FEATURES = [
    "last",
    "mean_1d",
    "std_1d",
    "lag_1d",
    "lag_7d",
    "trend_1d",
    "diff_2h",
    "diff_6h",
    "diff_24h",
    "mean_3h",
    "mean_6h",
    "min_1d",
    "max_1d",
    "range_1d",
    "lag_2d",
]

AUX_FEATURES = ["T_in", "T_out", "Tnv", "E", "6p", "GPAinwork", "Schema1", "Schema2"]

# Набор MVP по ТЗ п. 3.2: только входное/выходное давление и календарь.
MVP_TARGET_FEATURES = ["last", "mean_1d", "std_1d", "lag_1d", "lag_7d"]
MVP_CAL_FEATURES = ["h", "hour", "dow", "month"]


def mvp_feature_names(targets=TARGETS) -> list[str]:
    return list(MVP_CAL_FEATURES) + [f"{t}_{f}" for t in targets for f in MVP_TARGET_FEATURES]


def feature_names(use_aux: bool = True, targets=TARGETS) -> list[str]:
    names = list(CAL_FEATURES)
    for t in targets:
        names += [f"{t}_{f}" for f in TARGET_FEATURES]
    if use_aux:
        names += [f"aux_{c}_last" for c in AUX_FEATURES]
    return names


def build_station_samples(
    df: pd.DataFrame,
    station: str,
    *,
    horizon: int = HORIZON,
    min_history_days: int = 8,
    use_aux: bool = True,
) -> pd.DataFrame:
    idx = df.index
    n = len(idx)
    if n < min_history_days * 24:
        return pd.DataFrame()

    # причинные ряды: только прошлое (ffill), без интерполяции из будущего
    series = {t: df[t].ffill(limit=6).to_numpy(dtype=float) for t in TARGETS}
    aux = {}
    if use_aux:
        for c in AUX_FEATURES:
            if c in df.columns:
                aux[c] = df[c].to_numpy(dtype=float)

    first_day = idx.min().normalize() + pd.Timedelta(days=min_history_days)
    last_day = idx.max().normalize() - pd.Timedelta(days=1)
    planning = pd.date_range(first_day, last_day, freq="D")
    if len(planning) == 0:
        return pd.DataFrame()

    rows: list[dict] = []
    for t0 in planning:
        pos = int(idx.searchsorted(t0, side="right") - 1)
        if pos < 24:
            continue

        base: dict[str, float] = {}
        ok = True
        for t in TARGETS:
            arr = series[t]
            last = arr[pos]
            if np.isnan(last):
                ok = False
                break
            win = arr[max(0, pos - 23) : pos + 1]
            win = win[~np.isnan(win)]
            mean_1d = float(np.mean(win)) if len(win) else np.nan
            std_1d = float(np.std(win)) if len(win) else np.nan
            base[t] = {
                "last": float(last),
                "mean_1d": mean_1d,
                "std_1d": std_1d,
                "trend_1d": float(last) - mean_1d if not np.isnan(mean_1d) else np.nan,
                "diff_2h": float(last) - arr[pos - 2] if pos >= 2 else np.nan,
                "diff_6h": float(last) - arr[pos - 6] if pos >= 6 else np.nan,
                "diff_24h": float(last) - arr[pos - 24] if pos >= 24 else np.nan,
                "mean_3h": float(np.nanmean(arr[max(0, pos - 2) : pos + 1])),
                "mean_6h": float(np.nanmean(arr[max(0, pos - 5) : pos + 1])),
                "min_1d": float(np.min(win)) if len(win) else np.nan,
                "max_1d": float(np.max(win)) if len(win) else np.nan,
                "range_1d": float(np.max(win) - np.min(win)) if len(win) else np.nan,
            }
        if not ok:
            continue

        aux_last = {}
        if use_aux:
            for c, a in aux.items():
                aux_last[c] = float(a[pos]) if not np.isnan(a[pos]) else np.nan

        for h in range(1, horizon + 1):
            p = pos + h
            if p >= n:
                break
            tt = idx[p]
            rec: dict = {
                "station": station,
                "t0": t0,
                "h": h,
                "target_time": tt,
                "hour": tt.hour,
                "dow": tt.dayofweek,
                "month": tt.month,
                "is_weekend": int(tt.dayofweek >= 5),
                "hour_sin": np.sin(2 * np.pi * tt.hour / 24),
                "hour_cos": np.cos(2 * np.pi * tt.hour / 24),
                "dow_sin": np.sin(2 * np.pi * tt.dayofweek / 7),
                "dow_cos": np.cos(2 * np.pi * tt.dayofweek / 7),
            }
            for t in TARGETS:
                arr = series[t]
                for f in ("last", "mean_1d", "std_1d", "trend_1d", "diff_2h", "diff_6h", "diff_24h", "mean_3h", "mean_6h", "min_1d", "max_1d", "range_1d"):
                    rec[f"{t}_{f}"] = base[t][f]
                rec[f"{t}_lag_1d"] = float(arr[p - 24]) if p >= 24 else np.nan
                rec[f"{t}_lag_7d"] = float(arr[p - 168]) if p >= 168 else np.nan
                rec[f"{t}_lag_2d"] = float(arr[p - 48]) if p >= 48 else np.nan

                measured = bool(df[f"measured_{t}"].iloc[p])
                rec[f"measured_{t}"] = measured
                rec[f"y_{t}"] = float(df[t].iloc[p]) if measured else np.nan

            for c, v in aux_last.items():
                rec[f"aux_{c}_last"] = v
            rows.append(rec)

    return pd.DataFrame(rows)


def build_all(use_aux: bool = True, stations: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    if stations is None:
        from pressure.src.data import load_all_stations

        stations = load_all_stations()
    parts = [
        build_station_samples(df, s, use_aux=use_aux)
        for s, df in stations.items()
    ]
    parts = [p for p in parts if len(p)]
    out = pd.concat(parts, ignore_index=True)
    out["date"] = out["target_time"].dt.date
    return out


def split_masks(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Разбиение по времени с зазором, как в ТЗ п. 2.4."""
    t0 = pd.to_datetime(df["t0"])
    return {
        "train": t0 <= pd.Timestamp("2022-12-31 23:59:59"),
        "val": (t0 >= pd.Timestamp("2023-01-01")) & (t0 <= pd.Timestamp("2023-08-31 23:59:59")),
        "gap": (t0 >= pd.Timestamp("2023-09-01")) & (t0 <= pd.Timestamp("2023-09-30 23:59:59")),
        "test": (t0 >= pd.Timestamp("2023-10-01")) & (t0 <= pd.Timestamp("2023-12-31 23:59:59")),
    }
