"""Локальные веса OCR (ТЗ НФТ-10, КП-11, ЗОР-1).

Готовые движки EasyOCR / PaddleOCR при первом запуске скачивают веса в
пользовательский кэш (~/.EasyOCR, ~/.paddlex). Чтобы система работала без
интернета, веса переносятся в ``models/ocr/`` скриптом ``tools.bootstrap``
и включаются в Docker-образ. Модуль задаёт переменные окружения ДО импорта
easyocr / paddleocr (иначе их конфигурация уже прочитана).
"""
from __future__ import annotations

import os
from pathlib import Path

from common.paths import MODELS

OCR_CACHE: Path = MODELS / "ocr"
EASY_MODEL_DIR: Path = OCR_CACHE / "easyocr" / "model"
PADDLE_MODELS_DIR: Path = OCR_CACHE / "paddlex" / "official_models"

# только те модели, которые реально использует ocr.src.engine
PADDLE_MODELS = (
    "PP-OCRv5_mobile_det",
    "PP-OCRv5_server_det",
    "eslav_PP-OCRv5_mobile_rec",
)
EASY_MODELS = ("craft_mlt_25k.pth", "cyrillic_g2.pth")


def local_weights_ready() -> bool:
    return all((EASY_MODEL_DIR / f).is_file() for f in EASY_MODELS) and all(
        (PADDLE_MODELS_DIR / m).is_dir() for m in PADDLE_MODELS
    )


def use_local_weights() -> bool:
    """Переключить движки на локальные веса, если они есть.

    Возвращает True, когда система может работать без интернета.
    Если локальных весов нет, переменные не трогаются: движки используют
    свой обычный кэш (первый запуск может потребовать загрузки весов).
    """
    if not local_weights_ready():
        return False
    os.environ["EASYOCR_MODULE_PATH"] = str(OCR_CACHE / "easyocr")
    os.environ["PADDLE_PDX_CACHE_HOME"] = str(OCR_CACHE / "paddlex")
    return True


# Вызывается при импорте ocr.src.engine, до ленивого импорта библиотек.
LOCAL: bool = use_local_weights()
