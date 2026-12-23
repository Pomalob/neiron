"""Проверка критериев приёмки ТЗ по времени и формату выгрузки.

    python -m tools.acceptance

- давление: прогноз 24 ч для 4 КС + CSV, НФТ-6 ≤ 10 с;
- номенклатуры: файл из 100 позиций, НФТ-5/КП-3 ≤ 2 мин; проверка XLSX;
- маркировка: время берётся из reports/metrics_ocr_*.json (там уже посчитано).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common.paths import REPORTS, ensure
from nomenclature.src.data import build_pairs, load_all
from nomenclature.src.serve import NomenclatureService
from pressure.src.serve import PressureService


def check_pressure() -> dict:
    svc = PressureService()
    started = time.time()
    frames = []
    skipped = []
    for station in svc.stations():
        dates = svc.dates(station)
        if not dates:
            # ФТ-13/ФТ-14: ошибка данных одной станции не роняет остальные
            skipped.append(station)
            frames.append(
                pd.DataFrame(
                    {
                        "station": [station],
                        "datetime": [pd.NaT],
                        "P_in": [np.nan],
                        "P_out": [np.nan],
                        "status": ["error"],
                    }
                )
            )
            continue
        rows = svc.predict(station, dates[-1])
        part = pd.DataFrame(
            {
                "station": station,
                "datetime": [r["target_time"] for r in rows],
                "P_in": [r["P_in"] for r in rows],
                "P_out": [r["P_out"] for r in rows],
                "status": [r["status"] for r in rows],
            }
        )
        frames.append(part)
    elapsed = time.time() - started
    result = pd.concat(frames, ignore_index=True)
    out = REPORTS / "acceptance_pressure.csv"
    result.to_csv(out, index=False, encoding="utf-8-sig")
    return {
        "seconds": round(elapsed, 2),
        "stations": [s for s in svc.stations() if s not in skipped],
        "stations_with_error": skipped,
        "rows": len(result),
        "columns": list(result.columns),
        "csv": str(out),
        "limit_seconds": 10,
        "passed": elapsed <= 10 and not skipped,
    }


def check_nomenclature() -> dict:
    pairs = build_pairs(load_all())
    test = pairs[pairs["year"] == 2023].drop_duplicates("query").head(100)
    queries = pd.DataFrame({"query": test["query"].tolist(), "sheet": test["sheet"].tolist()})
    svc = NomenclatureService()
    started = time.time()
    result = svc.match(queries)
    elapsed = time.time() - started
    out_xlsx = REPORTS / "acceptance_nomenclature_100.xlsx"
    result.to_excel(out_xlsx, index=False)
    return {
        "seconds": round(elapsed, 2),
        "rows": len(result),
        "xlsx": str(out_xlsx),
        "limit_seconds": 120,
        "passed": elapsed <= 120,
    }


def main() -> int:
    ensure(REPORTS)
    report = {
        "pressure": check_pressure(),
        "nomenclature": check_nomenclature(),
    }
    for engine in ("easyocr", "paddleocr", "paddleocr_mobile"):
        path = REPORTS / f"metrics_ocr_{engine}.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            report.setdefault("ocr", {})[engine] = {
                "mean_seconds_test": data.get("test", {}).get("mean_seconds"),
                "limit_seconds": 3,
                "passed": (data.get("test", {}).get("mean_seconds") or 99) <= 3,
            }
    out = REPORTS / "acceptance.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
