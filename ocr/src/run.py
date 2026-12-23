"""Пакетная обработка директории с изображениями (ФТ-8…ФТ-11, ФТ-17).

    python -m ocr.src.run --dir data/raw/ocr --engine paddleocr --out reports/ocr_result.json

Схема записи (ФТ-9): file, heat, sheet, format, confidence, needs_review,
status, error. Ошибка одного файла не прерывает обработку.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Callable

from common.paths import REPORTS
from ocr.src.fields import parse_fields

SUFFIXES = {".jpg", ".jpeg", ".png"}
Progress = Callable[[int, int, str], None]


def threshold_for(engine: str) -> float:
    path = REPORTS / f"metrics_ocr_{engine}.json"
    if path.exists():
        try:
            return float(json.loads(path.read_text(encoding="utf-8"))["threshold"])
        except Exception:
            pass
    return 0.5


def list_images(directory: str | Path) -> list[Path]:
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(directory)
    return sorted(p for p in root.iterdir() if p.suffix.lower() in SUFFIXES)


def process_directory(
    directory: str | Path,
    engine_name: str = "paddleocr_mobile",
    *,
    progress: Progress | None = None,
    limit: int | None = None,
    flip: bool = False,
    timings: list[float] | None = None,
) -> list[dict]:
    """Обработать директорию. Записи JSON строго по схеме ФТ-9 (без времени):
    время обработки выносится в отдельный список ``timings`` (КП-9/НФТ-3).
    """
    from ocr.src.engine import read_image
    from ocr.src.evaluate import load_engine

    files = list_images(directory)
    if limit:
        files = files[:limit]
    engine = load_engine(engine_name)
    threshold = threshold_for(engine_name)
    out: list[dict] = []
    for i, path in enumerate(files, 1):
        t0 = time.time()
        try:
            items, _ = read_image(engine, str(path), try_flip=flip)
            f = parse_fields(items)
            review = f.status != "ok" or f.confidence < threshold
            rec = {
                "file": path.name,
                "heat": f.heat,
                "sheet": f.sheet,
                "format": f.fmt,
                "confidence": round(float(f.confidence), 4),
                "needs_review": bool(review),
                "status": f.status,
                "error": None if f.status != "error" else f.reason,
            }
        except Exception as exc:
            rec = {
                "file": path.name,
                "heat": None,
                "sheet": None,
                "format": None,
                "confidence": 0.0,
                "needs_review": True,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
            }
        if timings is not None:
            timings.append(round(time.time() - t0, 4))
        out.append(rec)
        if progress:
            progress(i, len(files), path.name)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--engine", default="paddleocr_mobile", choices=["paddleocr", "paddleocr_mobile", "easyocr"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--flip", action="store_true", help="пробовать и перевёрнутый на 180° кадр (ФТ-3)")
    args = ap.parse_args()

    def show(done: int, total: int, name: str) -> None:
        if done % 10 == 0 or done == total:
            print(f"  {done}/{total} {name}", flush=True)

    timings: list[float] = []
    rows = process_directory(args.dir, args.engine, progress=show, limit=args.limit, flip=args.flip, timings=timings)
    out = Path(args.out) if args.out else REPORTS / f"ocr_result_{args.engine}.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    review = sum(r["needs_review"] for r in rows)
    mean = sum(timings) / max(len(timings), 1)
    print(f"Готово: {len(rows)} кадров, на проверку {review} ({review / max(len(rows), 1) * 100:.1f} %), "
          f"среднее время {mean:.2f} с")
    print(f"JSON: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
