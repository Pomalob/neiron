"""Шаблон контрольной группы из 100 позиций для F1 извлечения признаков (ТЗ п. 1.3, Р-4).

    python -m tools.make_nomenclature_review_set

Фиксирует детерминированную выборку 100 запросов 2023 г. и автоматически
извлечённые признаки. Колонки ``*_true`` и ``verified`` заполняются вручную:
пока они пусты, метрика F1 считается **неизмеренной**, а не «выполненной».
"""
from __future__ import annotations

import pandas as pd

from common.paths import REPORTS, ensure
from nomenclature.src.data import build_pairs, extract_attrs, load_all

ATTRS = ("kind", "diam", "wall", "klass", "group", "standard", "conn")


def main() -> int:
    ensure(REPORTS)
    pairs = build_pairs(load_all())
    q23 = pairs[pairs["year"] == 2023][["query", "sheet"]].drop_duplicates("query").reset_index(drop=True)
    sample = q23.sample(n=min(100, len(q23)), random_state=42).reset_index(drop=True)
    rows = []
    for _, r in sample.iterrows():
        a = extract_attrs(r["query"])
        rec = {"n": len(rows) + 1, "query": r["query"], "sheet": r["sheet"]}
        rec.update({f"pred_{k}": a[k] for k in ATTRS})
        rec.update({f"true_{k}": "" for k in ATTRS})
        rec["verified"] = ""
        rows.append(rec)
    out = REPORTS / "nomenclature_review_100.csv"
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"Шаблон: {out} ({len(rows)} позиций).")
    print("F1 извлечения признаков будет измерена после ручного заполнения колонок true_*.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
