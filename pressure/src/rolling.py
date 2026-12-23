"""Скользящая проверка по месяцам 2023 г. (ТЗ «Прогноз давления», риск Р-7).

    python -m pressure.src.rolling

Считает MAPE и долю суток с суточным MAPE ≤ 5 % для каждого месяца 2023 г.
на уже обученной прод-модели (без переобучения), чтобы показать, что тестовый
IV квартал не скрывает ухудшения на летних режимах.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common.paths import DATA_INTERIM, MODELS, REPORTS, ensure
from pressure.src.evaluate import add_predictions
from pressure.src.models import score

CACHE = DATA_INTERIM / "pressure_samples.pkl"
SELECTION = MODELS / "pressure" / "selection.json"


def main() -> int:
    ensure(REPORTS)
    df = pd.read_pickle(CACHE)
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    df = add_predictions(df, selection)
    df["month"] = pd.to_datetime(df["target_time"]).dt.to_period("M").astype(str)

    rows = []
    for month, g in df[df["month"].str.startswith("2023-")].groupby("month"):
        for target in ("P_in", "P_out"):
            m = g[f"measured_{target}"] & g[f"y_{target}"].notna() & g[f"pred_model_{target}"].notna()
            part = g[m].copy()
            if part.empty:
                continue
            sc = score(part, target, f"pred_model_{target}")
            rows.append(
                {
                    "month": month,
                    "target": target,
                    "n": len(part),
                    "MAPE, %": round(sc["mape"], 3),
                    "MAE": round(sc["mae"], 4),
                    "суток с MAPE ≤ 5 %, %": round(sc["daily_mape_le5_share"], 1),
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(REPORTS / "pressure_monthly_mape.csv", index=False, encoding="utf-8-sig")

    lines = [
        "# Проверка по месяцам 2023 г. (Р-7)\n",
        "Прод-модель (`models/pressure/selection.json`), без переобучения; "
        "метрики только на реальных 2-часовых замерах.\n",
        out.to_markdown(index=False),
        "",
        "Цели ТЗ: MAPE ≤ 1,7 %, доля суток с MAPE ≤ 5 % ≥ 95 %.",
        "",
    ]
    (REPORTS / "pressure_monthly_mape.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
