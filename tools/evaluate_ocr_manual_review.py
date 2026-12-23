"""Проверка ручной разметки 300 кадров OCR (п. 2.4, КП-3) и расчёт доли ошибок разметки.

    python -m tools.evaluate_ocr_manual_review
    python -m tools.evaluate_ocr_manual_review --check-kp3

Без ``--check-kp3`` только проверяет заполнение CSV и считает статистику
(долю ошибок разметки). С ``--check-kp3`` дополнительно прогоняет движок
``paddleocr_mobile`` по кадрам без читаемой маркировки и проверяет, что
система не выставила им ``needs_review = false`` (КП-3).
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import pandas as pd

from common.paths import RAW_OCR, REPORTS

CSV = REPORTS / "ocr_manual_review_300.csv"
OUT_JSON = REPORTS / "ocr_manual_review_summary.json"
OUT_MD = REPORTS / "ocr_manual_review_summary.md"

TRUE_VALUES = {"да", "yes", "y", "1", "true", "истина", "д"}
FALSE_VALUES = {"нет", "no", "n", "0", "false", "ложь", "н"}


def _blank(value) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return str(value).strip() == "" or str(value).strip().lower() == "nan"


def parse_bool(value) -> bool | None:
    if _blank(value):
        return None
    text = str(value).strip().lower()
    if text in TRUE_VALUES:
        return True
    if text in FALSE_VALUES:
        return False
    raise ValueError(f"ожидается да/нет, получено {value!r}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-kp3", action="store_true", help="прогнать OCR и проверить needs_review для нечитаемых кадров")
    args = ap.parse_args()

    if not CSV.exists():
        raise SystemExit(f"Нет файла разметки: {CSV}. Сначала выполните python -m tools.make_ocr_review_set")
    df = pd.read_csv(CSV, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    cols = ["n", "file", "heat_from_name", "sheet_from_name",
            "marking_present", "readable", "name_matches", "label_error", "verified_by"]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise SystemExit(f"В {CSV.name} нет обязательных колонок: {missing}")

    problems: list[str] = []
    parsed: dict[int, dict] = {}
    for idx, row in df.iterrows():
        line = int(row.get("n", idx + 1))
        try:
            mp = parse_bool(row.get("marking_present"))
            rd = parse_bool(row.get("readable"))
            nm = parse_bool(row.get("name_matches"))
            le = parse_bool(row.get("label_error"))
        except ValueError as exc:
            problems.append(f"строка {line}: {exc}")
            continue
        who = str(row.get("verified_by", "")).strip()
        if mp is None or rd is None or nm is None or le is None:
            if any(x is not None for x in (mp, rd, nm, le)) or who:
                problems.append(f"строка {line}: заполнены не все четыре оценки (marking_present/readable/name_matches/label_error)")
            continue
        if not who:
            problems.append(f"строка {line}: не указан verified_by")
            continue
        if mp is False and rd is True:
            problems.append(f"строка {line}: marking_present=нет, но readable=да")
        if rd is False and nm is True:
            problems.append(f"строка {line}: readable=нет, но name_matches=да")
        expected_error = bool(mp and rd and nm is False)
        if le != expected_error and rd is True:
            problems.append(
                f"строка {line}: label_error={'да' if le else 'нет'}, "
                f"но по readable/name_matches ожидается {'да' if expected_error else 'нет'}"
            )
        parsed[int(idx)] = {"mp": mp, "rd": rd, "nm": nm, "le": le, "who": who, "file": str(row["file"])}

    n = len(parsed)
    complete = n == len(df) == 300 and not problems
    if n == 0:
        print(f"Проверенных строк нет: файл {CSV} ещё не заполнен.")
        print("Заполните колонки по инструкции docs/РУЧНАЯ_РАЗМЕТКА.md.")
        return 1

    counts = {
        "marking_present_no": sum(not v["mp"] for v in parsed.values()),
        "unreadable": sum(not v["rd"] for v in parsed.values()),
        "name_mismatch": sum(v["rd"] and not v["nm"] for v in parsed.values()),
        "label_errors": sum(v["le"] for v in parsed.values()),
        "no_marking_or_unreadable": sum((not v["mp"]) or (not v["rd"]) for v in parsed.values()),
    }
    label_error_share = counts["label_errors"] / n if n else 0.0
    summary: dict = {
        "source": str(CSV),
        "n_rows": int(len(df)),
        "n_verified": n,
        "complete_300": bool(complete),
        "counts": counts,
        "label_error_share": round(label_error_share, 4),
        "problems": problems,
    }

    if args.check_kp3:
        from ocr.src.engine import read_image
        from ocr.src.evaluate import load_engine
        from ocr.src.fields import parse_fields
        from ocr.src.run import threshold_for

        engine = load_engine("paddleocr_mobile")
        threshold = threshold_for("paddleocr_mobile")
        must_review = [
            v for v in parsed.values() if (not v["mp"]) or (not v["rd"])
        ]
        violations = []
        checked = 0
        for v in must_review:
            path = RAW_OCR / v["file"]
            checked += 1
            try:
                items, _ = read_image(engine, str(path), try_flip=False)
                f = parse_fields(items)
                review = f.status != "ok" or f.confidence < threshold
            except Exception as exc:  # ошибка обработки тоже даёт needs_review=true
                review = True
                f = None
            if not review:
                violations.append({"file": v["file"], "heat": getattr(f, "heat", None),
                                   "sheet": getattr(f, "sheet", None),
                                   "confidence": getattr(f, "confidence", None)})
        summary["kp3"] = {
            "threshold": threshold,
            "n_nonreadable": len(must_review),
            "n_checked": checked,
            "violations": violations,
            "passed": bool(complete and len(violations) == 0),
        }

    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Ручная проверка 300 кадров OCR",
        "",
        f"Проверено строк: **{n}** из {len(df)}.",
        f"Ошибок разметки (label_error=да): **{counts['label_errors']}** "
        f"({label_error_share * 100:.1f} %).",
        f"Без маркировки: {counts['marking_present_no']}; нечитаемых/не попавших в кадр: "
        f"{counts['unreadable']}; несовпадений имени файла с маркировкой: {counts['name_mismatch']}.",
        "",
    ]
    if "kp3" in summary:
        k = summary["kp3"]
        lines += [
            f"КП-3 (кадры без читаемой маркировки, порог {k['threshold']:.2f}): "
            f"проверено {k['n_checked']} из {k['n_nonreadable']}, "
            f"нарушений needs_review=false: **{len(k['violations'])}**.",
            f"Статус КП-3: {'выполнен' if k['passed'] else 'не выполнен / разметка не завершена'}.",
            "",
        ]
    if problems:
        lines += ["Замечания к заполнению:"] + [f"- {p}" for p in problems] + [""]
    if not complete:
        lines += ["Статус: разметка не завершена (нужны все 300 строк без замечаний).", ""]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")

    print(f"Проверено: {n}/{len(df)}; ошибок разметки {counts['label_errors']} ({label_error_share * 100:.1f} %).")
    for p in problems[:20]:
        print("  !", p)
    if len(problems) > 20:
        print(f"  … ещё {len(problems) - 20} замечаний")
    if "kp3" in summary:
        print(f"КП-3: проверено {summary['kp3']['n_checked']} нечитаемых кадров, нарушений {len(summary['kp3']['violations'])}.")
    print(f"Сохранено: {OUT_JSON.name}, {OUT_MD.name}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
