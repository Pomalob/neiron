"""Инференс прогноза давления для веб-интерфейса.

    from pressure.src.serve import PressureService
    svc = PressureService()
    svc.dates("КС-15")          # доступные сутки планирования
    svc.predict("КС-15", "2023-12-01")
    svc.history("КС-15", "2023-12-01")   # факт за 7 суток (ФТ-11)

ФТ-1/ФТ-9: можно указать произвольную директорию с CSV КС — выборка
собирается из неё на лету, без переобучения модели.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from common.paths import DATA_INTERIM, MODELS, RAW_PRESSURE
from pressure.src.models import load_model

CACHE = DATA_INTERIM / "pressure_samples.pkl"
SELECTION = MODELS / "pressure" / "selection.json"


class PressureService:
    def __init__(self, directory: str | Path | None = None) -> None:
        self.selection = json.loads(SELECTION.read_text(encoding="utf-8"))
        self._models: dict[tuple[str, str], dict] = {}
        self.root = Path(directory) if directory else RAW_PRESSURE
        if directory:
            if not self.root.is_dir():
                raise FileNotFoundError(f"директория с данными КС не найдена: {self.root}")
            from pressure.src.data import load_all_stations
            from pressure.src.features import build_all

            stations = load_all_stations(root=self.root)
            self.df = build_all(use_aux=False, stations=stations)
        else:
            if not CACHE.exists():
                raise FileNotFoundError(
                    "нет data/interim/pressure_samples.pkl — запустите python -m tools.bootstrap"
                )
            self.df = pd.read_pickle(CACHE)

    def _bundle(self, station: str, target: str) -> dict:
        key = (station, target)
        if key not in self._models:
            kind = self.selection[station][target]["kind"]
            self._models[key] = load_model(station, target, kind)
        return self._models[key]

    def stations(self) -> list[str]:
        return sorted(self.selection)

    def dates(self, station: str) -> list[str]:
        t0 = pd.to_datetime(self.df.loc[self.df["station"] == station, "t0"])
        return [d.strftime("%Y-%m-%d") for d in sorted(t0.dt.normalize().unique())]

    def history(self, station: str, date: str, days: int = 7) -> list[dict]:
        """Фактическое давление за `days` суток до даты прогноза (ФТ-11)."""
        if station not in self.selection:
            return []
        from pressure.src.data import load_station

        try:
            raw = load_station(station, root=self.root)
        except (FileNotFoundError, ValueError):
            return []
        end = pd.Timestamp(date)
        start = end - pd.Timedelta(days=days)
        part = raw.loc[(raw.index >= start) & (raw.index < end)]
        out = []
        for ts, row in part.iterrows():
            pin = row["P_in"] if row["measured_P_in"] else np.nan
            pout = row["P_out"] if row["measured_P_out"] else np.nan
            if np.isnan(pin) and np.isnan(pout):
                continue
            out.append(
                {
                    "datetime": ts.strftime("%Y-%m-%d %H:%M"),
                    "P_in": None if np.isnan(pin) else round(float(pin), 3),
                    "P_out": None if np.isnan(pout) else round(float(pout), 3),
                }
            )
        return out

    def predict(self, station: str, date: str) -> list[dict]:
        day = pd.Timestamp(date).normalize()
        part = self.df[(self.df["station"] == station) & (pd.to_datetime(self.df["t0"]).dt.normalize() == day)]
        if part.empty:
            raise ValueError(f"нет плановой даты {date} для {station}")
        part = part.sort_values("target_time").copy()
        out = part[["target_time", "hour"]].copy()
        out["target_time"] = pd.to_datetime(out["target_time"]).dt.strftime("%Y-%m-%d %H:%M")
        for target in ("P_in", "P_out"):
            info = self.selection[station][target]
            bundle = self._bundle(station, target)
            X = part[bundle["features"]].to_numpy(float)
            alpha = float(info.get("alpha", 1.0))
            last = part[f"{target}_last"].to_numpy(float)
            out[target] = np.round(last + alpha * bundle["model"].predict(X), 3)
            out[f"{target}_last"] = np.round(last, 3)
            measured = part[f"measured_{target}"].to_numpy(bool)
            y = part[f"y_{target}"].to_numpy(float)
            out[f"{target}_fact"] = [round(float(v), 3) if m and not np.isnan(v) else None for v, m in zip(y, measured)]
        # ФТ-6 / ФТ-14: строка без прогноза получает статус error
        out["status"] = np.where(out[["P_in", "P_out"]].isna().any(axis=1), "error", "ok")
        return out.to_dict(orient="records")
