"""Скопировать 300 кадров ручной проверки в ocr/review_300/ в порядке n.

    python -m tools.make_ocr_review_folder

Источник — `reports/ocr_manual_review_300.csv` (колонка `file`) и `data/raw/ocr/`.
Имена файлов: `0001_<исходное имя>`, `0002_<исходное имя>` … — порядок для
просмотра задаётся префиксом, исходное имя сохраняется для сверки с разметкой.
В папке создаётся `INDEX.csv` с соответствием номера, нового имени и исходника.
"""
from __future__ import annotations

import csv
import shutil
from pathlib import Path

from common.paths import RAW_OCR, REPORTS

SRC_CSV = REPORTS / "ocr_manual_review_300.csv"
OUT = Path(__file__).resolve().parents[1] / "ocr" / "review_300"


def main() -> int:
    if not SRC_CSV.is_file():
        raise SystemExit(f"Нет файла разметки: {SRC_CSV}")
    with SRC_CSV.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    rows.sort(key=lambda r: int(r["n"]))

    OUT.mkdir(parents=True, exist_ok=True)
    index: list[dict[str, str]] = []
    for row in rows:
        n = int(row["n"])
        original = row["file"]
        src = RAW_OCR / original
        if not src.is_file():
            raise SystemExit(f"Нет изображения: {src}")
        suffix = src.suffix
        new_name = f"{n:04d}_{original}"
        dst = OUT / new_name
        shutil.copy2(src, dst)
        index.append({
            "n": f"{n:04d}",
            "file": new_name,
            "original": original,
            "heat_from_name": row.get("heat_from_name", ""),
            "sheet_from_name": row.get("sheet_from_name", ""),
            "format": row.get("format", ""),
            "split": row.get("split", ""),
        })

    with (OUT / "INDEX.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(index[0]))
        writer.writeheader()
        writer.writerows(index)

    print(f"Скопировано {len(index)} кадров в {OUT}")
    print("First:", OUT / index[0]["file"])
    print("Last: ", OUT / index[-1]["file"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
