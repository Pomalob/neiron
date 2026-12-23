"""Сборка markdown-таблиц для отчёта из experiments/experiments.jsonl.

Использование:
    python tools/make_report_tables.py            # все проекты
    python tools/make_report_tables.py --project ocr
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.experiment import load_experiments  # noqa: E402

TITLES = {
    "pressure": "Прогноз давления",
    "nomenclature": "Поиск номенклатур",
    "ocr": "Считывание маркировки",
}


def fmt(v: object) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def table(rows: list[dict]) -> str:
    if not rows:
        return "_прогонов пока нет_\n"
    metric_keys: list[str] = []
    for r in rows:
        for k in r.get("metrics", {}):
            if k not in metric_keys:
                metric_keys.append(k)

    head = ["#", "Дата", "Прогон", *metric_keys, "Что меняли"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for i, r in enumerate(rows, 1):
        cells = [
            str(i),
            r.get("ts", "")[:16].replace("T", " "),
            r.get("name", ""),
            *[fmt(r.get("metrics", {}).get(k, "")) for k in metric_keys],
            r.get("notes", "").replace("|", "/"),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", choices=sorted(TITLES), action="append")
    ap.add_argument("--out", type=Path, help="сохранить в файл вместо печати")
    args = ap.parse_args()

    projects = args.project or list(TITLES)
    parts = []
    for p in projects:
        parts.append(f"\n## {TITLES[p]}\n\n{table(load_experiments(p))}")
    text = "\n".join(parts)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"Записано: {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
