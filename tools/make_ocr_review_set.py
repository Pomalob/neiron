"""Выборка для ручной проверки 300 изображений (ТЗ п. 2.4, КП-3, Р-2).

    python -m tools.make_ocr_review_set

Фиксирует детерминированную стратифицированную по форматам В/Z/V выборку
300 кадров и эталонные значения из имён файлов. Колонки
``marking_present`` / ``readable`` / ``name_matches`` / ``label_error``
заполняются оператором вручную: до заполнения КП-3 считается **непроверенным**,
а доля ошибок разметки в отчёте не приводится.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common.paths import REPORTS, ensure
from ocr.src.data import read_index, split_masks

N = 300


def main() -> int:
    ensure(REPORTS)
    df = read_index()
    masks = split_masks(df)
    df["split"] = np.select(
        [masks["train"], masks["val"], masks["test"]], ["train", "val", "test"], default=""
    )
    rng = np.random.default_rng(42)
    parts = []
    counts = df["series"].value_counts()
    alloc = {s: max(1, int(round(N * c / len(df)))) for s, c in counts.items()}
    while sum(alloc.values()) > N:
        s = max(alloc, key=alloc.get)
        alloc[s] -= 1
    for fmt, k in alloc.items():
        g = df[df["series"] == fmt]
        pick = g.sample(n=min(k, len(g)), random_state=42)
        parts.append(pick)
    sample = pd.concat(parts).drop_duplicates("file").head(N).reset_index(drop=True)

    rows = []
    for i, r in enumerate(sample.itertuples(), 1):
        rows.append(
            {
                "n": i,
                "file": r.file,
                "split": r.split,
                "format": r.series,
                "heat_from_name": r.heat,
                "sheet_from_name": r.sheet,
                "marking_present": "",
                "readable": "",
                "name_matches": "",
                "label_error": "",
                "verified_by": "",
                "note": "",
            }
        )
    out = REPORTS / "ocr_manual_review_300.csv"
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"Шаблон: {out} ({len(rows)} кадров).")
    print("КП-3 будет проверен после ручной разметки колонок marking_present/readable/name_matches.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
