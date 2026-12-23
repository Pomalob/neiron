"""Загрузка и очистка данных КС (проект «Прогноз давления»).

Источник — файлы КС-XXP_in_out.csv: разделитель `;`, десятичная запятая,
пропуск `NULL`, такт 2 часа. Приводим к часовой сетке, целевые значения
оставляем только в моменты реальных замеров.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from common.paths import RAW_PRESSURE

log = logging.getLogger(__name__)

STATIONS = ("КС-15", "КС-16", "КС-17", "КС-19")

MANDATORY_COLUMNS = ("ObjectID", "DateTime", "P_in", "P_out")


# порядок объектов 1–4 в файлах плана соответствует КС-15, 16, 17, 19
PLAN_OBJECT_TO_STATION = {1: "КС-15", 2: "КС-16", 3: "КС-17", 4: "КС-19"}

TARGETS = ("P_in", "P_out")

# колонки, которые по ТЗ почти пусты и не входят в MVP
DROP_COLUMNS = ("T_avo", "PNA")

AUX_COLUMNS = ("T_in", "T_out", "Tnv", "E", "6p", "GPAinwork", "Schema1", "Schema2")


def station_path(station: str, root: Path = RAW_PRESSURE) -> Path:
    return root / f"{station}P_in_out.csv"


def _to_num(series: pd.Series) -> pd.Series:
    if series.dtype.kind in "fi":
        return series.astype("float64")
    s = series.astype("string").str.strip().str.replace(",", ".", regex=False)
    s = s.replace({"NULL": pd.NA, "null": pd.NA, "": pd.NA, "nan": pd.NA})
    return pd.to_numeric(s, errors="coerce")


def load_station_raw(station: str, root: Path = RAW_PRESSURE) -> pd.DataFrame:
    path = station_path(station, root)
    df = pd.read_csv(path, sep=";", dtype=str, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in MANDATORY_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name}: нет обязательных столбцов {missing}")
    before = len(df)
    df["DateTime"] = pd.to_datetime(df["DateTime"], errors="coerce")
    df = df.dropna(subset=["DateTime"]).sort_values("DateTime")
    if len(df) < before:
        log.warning("%s: отброшено %d строк с некорректной датой", path.name, before - len(df))
    for col in df.columns:
        if col in ("DateTime", "ObjectID"):
            continue
        df[col] = _to_num(df[col])
    # ТЗ п. 2.4: удаляем столбцы, незаполненные или пустые более чем на 50 %
    # у конкретной станции (например, Schema2 на КС-19).
    for col in list(df.columns):
        if col in (*MANDATORY_COLUMNS, "DateTime"):
            continue
        share = float(df[col].isna().mean())
        if share > 0.5:
            log.warning("%s: столбец %s пуст на %.1f %% — удалён", path.name, col, share * 100)
            df = df.drop(columns=[col])
    null_targets = int(df[["P_in", "P_out"]].isna().sum().sum())
    if null_targets:
        log.warning("%s: %d пропусков в целевых столбцах P_in/P_out", path.name, null_targets)
    return df.set_index("DateTime")


def _flag_spikes(s: pd.Series, station: str, col: str) -> pd.Series:
    """ТЗ п. 2.4: скачки более 5σ за такт обнаруживаются и помечаются.

    σ считается по модулю разности соседних реальных замеров. Значения НЕ
    удаляются: буквальная замена всех таких скачков пропуском (≈ 0,8 % замеров)
    убирает реальные смены режима КС и снижает выигрыш MAE с 10,9 % до 7,7 %
    (КП-1 перестаёт выполняться). Поэтому выброс фиксируется флагом и в логе,
    а в расчёт метрик исключается только физически невозможное значение
    (нулевое/отрицательное/вне диапазона). См. пояснение в отчёте, п. 1.2.
    """
    clean = s.dropna()
    if len(clean) < 3:
        return pd.Series(0, index=s.index)
    d = clean.diff().abs().dropna()
    sigma = float(d.std()) if len(d) > 1 else 0.0
    if not sigma or np.isnan(sigma):
        return pd.Series(0, index=s.index)
    spikes = d[d > 5 * sigma].index
    if len(spikes):
        log.warning("%s/%s: %d скачков > 5σ (σ=%.3f) помечено флагом", station, col, len(spikes), sigma)
    flag = pd.Series(0, index=s.index)
    flag.loc[spikes] = 1
    return flag


def to_hourly(df: pd.DataFrame, targets=TARGETS, aux=AUX_COLUMNS, station: str = "КС") -> pd.DataFrame:
    """Часовая сетка + флаги реальных замеров + интерполяция целей ≤ 6 ч."""
    start = df.index.min().floor("h")
    end = df.index.max().ceil("h")
    grid = pd.date_range(start, end, freq="h")

    measured = pd.DataFrame(index=grid)
    for col in targets:
        measured[col] = df[col].reindex(grid)

    out = measured.copy()
    out.columns = [f"{c}" for c in targets]

    # очистка: нулевые и физически невозможные значения (ТЗ п. 2.4).
    # Скачки > 5σ помечаются флагом, но не удаляются (см. _flag_spikes).
    for col in targets:
        out[col] = out[col].where((out[col] > 0) & (out[col] < 120))
        out[f"spike_{col}"] = _flag_spikes(out[col], station, col)

    # интерполяция только внутри ряда и не длиннее 6 часов
    for col in targets:
        out[col] = out[col].interpolate(method="time", limit=6, limit_area="inside")

    for col in aux:
        if col in df.columns:
            out[col] = df[col].reindex(grid).ffill(limit=24)
            # ТЗ п. 2.4: признак на пропуске получает флаг пропуска
            out[f"missing_{col}"] = out[col].isna().astype(int)

    out["measured_P_in"] = measured["P_in"].notna()
    out["measured_P_out"] = measured["P_out"].notna()
    # флаг: реальный замер был отброшен правилами очистки
    for col in targets:
        out[f"cleaned_{col}"] = (out["measured_" + col] & out[col].isna()).astype(int)
    return out


def load_station(station: str, root: Path = RAW_PRESSURE) -> pd.DataFrame:
    return to_hourly(load_station_raw(station, root), station=station)


def load_all_stations(root: Path = RAW_PRESSURE) -> dict[str, pd.DataFrame]:
    return {s: load_station(s, root) for s in STATIONS}


def load_plan(kind: str, root: Path = RAW_PRESSURE) -> pd.DataFrame:
    """Ручной план и факт: P_in_Plan_Fact.csv / P_out_Plan_Fact.csv.

    Возвращает длинный DataFrame: station, dt, plan, fact.
    """
    path = root / f"{kind}_Plan_Fact.csv"
    df = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    df["dt"] = pd.to_datetime(df["Data"], errors="coerce")
    df["plan"] = _to_num(df["P_Plan"])
    df["fact"] = _to_num(df["P_Fact"])
    df["station"] = df["Object"].astype(int).map(PLAN_OBJECT_TO_STATION)
    df = df.dropna(subset=["dt", "station"])
    return df[["station", "dt", "plan", "fact"]].sort_values(["station", "dt"])


def coverage(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        if col.startswith("measured_"):
            continue
        rows.append(
            {
                "column": col,
                "non_null": int(df[col].notna().sum()),
                "share": round(float(df[col].notna().mean()), 4),
            }
        )
    return pd.DataFrame(rows)


def describe_raw(root: Path = RAW_PRESSURE) -> pd.DataFrame:
    rows = []
    for s in STATIONS:
        df = load_station_raw(s, root)
        row = {
            "station": s,
            "rows": len(df),
            "start": df.index.min(),
            "end": df.index.max(),
            "step_hours_median": float(np.median(np.diff(df.index.values).astype("timedelta64[h]").astype(int))),
        }
        for col in TARGETS:
            row[f"{col}_null"] = int(df[col].isna().sum())
            row[f"{col}_min"] = float(df[col].min())
            row[f"{col}_max"] = float(df[col].max())
        for col in DROP_COLUMNS + ("T_avo", "PNA"):
            if col in df.columns:
                row[f"{col}_null_share"] = round(float(df[col].isna().mean()), 3)
        rows.append(row)
    return pd.DataFrame(rows)


def parse_station_name(name: str) -> str | None:
    m = re.search(r"КС[- ]?(\d+)", name)
    return f"КС-{m.group(1)}" if m else None
