"""Проверка ручной разметки 100 позиций номенклатур и расчёт F1 извлечения признаков.

    python -m tools.evaluate_nomenclature_review

Читает ``reports/nomenclature_review_100.csv`` (шаблон создаёт
``tools.make_nomenclature_review_set``), проверяет заполнение колонок
``true_*`` / ``verified`` и считает F1 по 7 ключевым атрибутам.

Правила расчёта:
  * учитываются только строки с непустым ``verified``;
  * пустая ячейка ``true_*`` означает «признак в запросе не указан»;
  * совпадение значения с ``pred_*`` — TP, лишнее предсказание — FP,
    пропуск или неверное значение — FN (при неверном значении также FP).
    Пустые эталон и предсказание (true negative) в F1 не входят;
  * F1 = 2*TP / (2*TP + FP + FN), micro по всем атрибутам и строкам.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pandas as pd

from common.paths import REPORTS

ATTRS = ("kind", "diam", "wall", "klass", "group", "standard", "conn")
THRESHOLD = 0.95
SRC = REPORTS / "nomenclature_review_100.csv"
OUT_JSON = REPORTS / "nomenclature_review_results.json"
OUT_MD = REPORTS / "nomenclature_review_results.md"


def _blank(value) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return str(value).strip() == ""


def normalize_attr(attr: str, value) -> str:
    if _blank(value) or (isinstance(value, float) and math.isnan(value)):
        return ""
    if attr in ("diam", "wall"):
        text = str(value).strip().replace(",", ".")
        try:
            number = float(text)
            return f"{number:g}"
        except ValueError:
            return text
    text = str(value).strip().lower().replace("ё", "е")
    text = re.sub(r"\s+", " ", text)
    return text


def verify_ready(df: pd.DataFrame) -> tuple[list[int], list[str]]:
    """Вернуть индексы полностью проверенных строк и список проблем."""
    errors: list[str] = []
    ready: list[int] = []
    for idx, row in df.iterrows():
        line = int(row.get("n", idx + 1))
        if _blank(row.get("verified")):
            continue
        filled_true = sum(not _blank(row.get(f"true_{a}")) for a in ATTRS)
        if filled_true == 0:
            errors.append(
                f"строка {line}: verified заполнено, но ни один true_* не указан "
                "(если все признаки отсутствуют — это подозрительно, проверьте запрос)"
            )
            continue
        ready.append(idx)
    return ready, errors


def main() -> int:
    if not SRC.exists():
        raise SystemExit(f"Нет файла разметки: {SRC}. Сначала выполните python -m tools.make_nomenclature_review_set")
    df = pd.read_csv(SRC, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    required = ["n", "query"] + [f"pred_{a}" for a in ATTRS] + [f"true_{a}" for a in ATTRS] + ["verified"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SystemExit(f"В {SRC.name} нет обязательных колонок: {missing}")

    ready, errors = verify_ready(df)
    if not ready:
        print(f"Проверенных строк (verified) нет: файл {SRC} ещё не заполнен.")
        print("Заполните true_* и verified по инструкции docs/РУЧНАЯ_РАЗМЕТКА.md.")
        return 1

    by_attr = {a: {"tp": 0, "fp": 0, "fn": 0} for a in ATTRS}
    tp = fp = fn = 0
    for idx in ready:
        row = df.loc[idx]
        for a in ATTRS:
            t = normalize_attr(a, row.get(f"true_{a}"))
            p = normalize_attr(a, row.get(f"pred_{a}"))
            if not t and not p:
                continue
            if t and p and t == p:
                by_attr[a]["tp"] += 1
                tp += 1
            elif not t and p:
                by_attr[a]["fp"] += 1
                fp += 1
            elif t and not p:
                by_attr[a]["fn"] += 1
                fn += 1
            else:  # оба непустые и различаются
                by_attr[a]["fp"] += 1
                by_attr[a]["fn"] += 1
                fp += 1
                fn += 1

    def f1(tp_: int, fp_: int, fn_: int) -> float:
        denom = 2 * tp_ + fp_ + fn_
        return 1.0 if denom == 0 else 2 * tp_ / denom

    total_f1 = f1(tp, fp, fn)
    n_verified = len(ready)
    complete = n_verified == len(df) == 100 and not errors
    summary = {
        "source": str(SRC),
        "n_rows": int(len(df)),
        "n_verified": int(n_verified),
        "complete_100": bool(complete),
        "threshold": THRESHOLD,
        "f1": round(total_f1, 4),
        "passed": bool(complete and total_f1 >= THRESHOLD),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "by_attr": {
            a: {
                **by_attr[a],
                "f1": round(f1(by_attr[a]["tp"], by_attr[a]["fp"], by_attr[a]["fn"]), 4),
            }
            for a in ATTRS
        },
        "errors": errors,
    }
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Ручная разметка номенклатур: проверка и F1",
        "",
        f"Проверено строк: **{n_verified}** из {len(df)}; порог F1 ≥ {THRESHOLD * 100:.0f} %.",
        "",
        f"**F1 извлечения признаков (micro): {total_f1 * 100:.1f} %** "
        f"(TP={tp}, FP={fp}, FN={fn}).",
        "",
        "| Признак | TP | FP | FN | F1 |",
        "|---|---|---|---|---|",
    ]
    for a in ATTRS:
        m = summary["by_attr"][a]
        lines.append(f"| {a} | {m['tp']} | {m['fp']} | {m['fn']} | {m['f1'] * 100:.1f} % |")
    if errors:
        lines += ["", "Замечания к заполнению:"] + [f"- {e}" for e in errors]
    if not complete:
        lines += ["", "Статус: разметка не завершена (нужны все 100 строк с verified и без ошибок)."]
    elif total_f1 >= THRESHOLD:
        lines += ["", "Статус: порог F1 выполнен."]
    else:
        lines += ["", "Статус: порог F1 не выполнен."]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Проверено: {n_verified}/{len(df)}; F1 = {total_f1 * 100:.1f} % (TP={tp}, FP={fp}, FN={fn}).")
    for err in errors:
        print("  !", err)
    if not complete:
        print("Разметка не завершена: нужны все 100 строк с verified.")
    print(f"Сохранено: {OUT_JSON.name}, {OUT_MD.name}")
    return 0 if summary["passed"] or not complete else 2


if __name__ == "__main__":
    raise SystemExit(main())
