"""Подготовка окружения на чистой машине (ТЗ КП-5, НФТ-2, НФТ-7/НФТ-10).

    python -m tools.bootstrap

Проверяет наличие весов моделей и, если их нет, обучает табличные модели из
смонтированных сырых данных и переносит веса OCR из пользовательского кэша в
``models/ocr/`` (чтобы система работала без доступа в интернет — КП-11).
Вызывается автоматически из ``docker-entrypoint.sh``.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from common.paths import DATA_RAW, MODELS, ensure


def run(args: list[str]) -> None:
    print(f"  $ {' '.join(args)}", flush=True)
    subprocess.run(args, check=True)


def prepare_pressure(raw_ok: bool) -> str:
    target = MODELS / "pressure" / "selection.json"
    if target.is_file():
        return f"готово: {target}"
    if not raw_ok:
        return "пропущено: нет data/raw/pressure (распакуйте NeuroCource.zip)"
    run([sys.executable, "-m", "pressure.src.train", "--rebuild"])
    return f"обучено: {target}"


def prepare_nomenclature(raw_ok: bool) -> str:
    target = MODELS / "nomenclature" / "ranker.joblib"
    if target.is_file():
        return f"готово: {target}"
    if not raw_ok:
        return "пропущено: нет data/raw/nomenclature (распакуйте NeuroCource.zip)"
    run([sys.executable, "-m", "nomenclature.src.train"])
    return f"обучено: {target}"


def prepare_ocr() -> str:
    from ocr.src.weights import (
        EASY_MODELS,
        EASY_MODEL_DIR,
        PADDLE_MODELS,
        PADDLE_MODELS_DIR,
        local_weights_ready,
    )

    if local_weights_ready():
        return "готово: веса уже в models/ocr/"

    home = Path.home()
    src_easy = home / ".EasyOCR" / "model"
    src_pdx = home / ".paddlex" / "official_models"
    if not src_easy.is_dir() or not src_pdx.is_dir():
        return (
            "ВНИМАНИЕ: локальных весов OCR нет и пользовательский кэш не найден. "
            "Первый запуск OCR потребует интернета; для offline-режима положите "
            "веса в models/ocr/ (см. README)."
        )

    ensure(EASY_MODEL_DIR, PADDLE_MODELS_DIR)
    for name in EASY_MODELS:
        src = src_easy / name
        if src.is_file():
            shutil.copy2(src, EASY_MODEL_DIR / name)
    for name in PADDLE_MODELS:
        src = src_pdx / name
        dst = PADDLE_MODELS_DIR / name
        if src.is_dir() and not dst.is_dir():
            shutil.copytree(src, dst)
    if local_weights_ready():
        return "готово: веса скопированы в models/ocr/"
    return "ВНИМАНИЕ: скопированы не все веса OCR, проверьте models/ocr/"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-ocr", action="store_true", help="не переносить веса OCR")
    args = ap.parse_args()

    print("Подготовка окружения MVP…")
    pressure_raw = (DATA_RAW / "pressure").is_dir()
    nom_raw = (DATA_RAW / "nomenclature").is_dir()
    print(f"  сырые данные: pressure={pressure_raw}, nomenclature={nom_raw}")

    print("  давление:", prepare_pressure(pressure_raw))
    print("  номенклатуры:", prepare_nomenclature(nom_raw))
    if not args.skip_ocr:
        print("  маркировка:", prepare_ocr())

    print("Готово. Запуск: uvicorn web.app:app --host 127.0.0.1 --port 8000")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
