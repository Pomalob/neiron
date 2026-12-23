"""Обёртки над готовыми OCR-системами.

EasyOCR — базовый ориентир из ТЗ (без дообучения).
PaddleOCR (PP-OCRv5) — кандидат 1: лучше читает сплошные/нарисованные
символы, но на точечной ударной маркировке без дообучения также слаб.

Обе системы получают уже выровненный кадр (см. preprocess.py), потому что
их детекторы не находят строку под углом 30–90°.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ocr.src.fields import TextItem
from ocr.src.preprocess import deskew, enhance, estimate_angle, load_gray, mask_camera
# Импорт ДО ленивого импорта easyocr/paddleocr: выставляет EASYOCR_MODULE_PATH
# и PADDLE_PDX_CACHE_HOME на локальные веса из models/ocr/ (ТЗ КП-11).
from ocr.src.weights import EASY_MODEL_DIR, LOCAL


def requested_device() -> str:
    """Устройство инференса: ``cpu`` по умолчанию, ``gpu``/``gpu:0`` — через
    переменную окружения ``NEIRON_OCR_DEVICE`` (НФТ-5: штатный режим — CPU)."""
    return (os.environ.get("NEIRON_OCR_DEVICE") or "cpu").strip().lower()


def _enable_cuda_dlls() -> None:
    """Пaddle GPU на Windows ищет CUDA/cuDNN DLL в PATH.

    В GPU-окружении они приходят вместе с CUDA-сборкой torch (``torch/lib``);
    добавление каталога позволяет не ставить отдельные пакеты nvidia-*.
    """
    import site

    for root in (*site.getsitepackages(), site.getusersitepackages()):
        dll_dir = Path(root) / "torch" / "lib"
        if dll_dir.is_dir():
            os.add_dll_directory(str(dll_dir))
            os.environ["PATH"] = str(dll_dir) + os.pathsep + os.environ.get("PATH", "")
            return


class EasyOcrEngine:
    name = "easyocr"

    def __init__(self, langs: tuple[str, ...] = ("ru", "en")):
        import easyocr

        use_gpu = requested_device() not in ("cpu", "none", "false", "0")
        # При наличии локальных весов загрузка из интернета запрещена (КП-11).
        self.reader = easyocr.Reader(
            list(langs),
            gpu=use_gpu,
            verbose=False,
            model_storage_directory=str(EASY_MODEL_DIR) if LOCAL else None,
            download_enabled=not LOCAL,
        )

    def read_array(self, rgb: np.ndarray) -> list[TextItem]:
        result = self.reader.readtext(rgb, detail=1, paragraph=False)
        items = []
        for box, text, conf in result:
            xs = [float(p[0]) for p in box]
            ys = [float(p[1]) for p in box]
            items.append(TextItem(text, float(conf), (min(xs), min(ys), max(xs), max(ys))))
        return items


class PaddleOcrEngine:
    name = "paddleocr"

    def __init__(self, mobile: bool = False):
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        os.environ.setdefault("FLAGS_use_mkldnn", "0")
        if requested_device().startswith("gpu"):
            _enable_cuda_dlls()
        from paddleocr import PaddleOCR

        kwargs: dict = {}
        if mobile:
            kwargs = {
                "text_detection_model_name": "PP-OCRv5_mobile_det",
                "text_recognition_model_name": "eslav_PP-OCRv5_mobile_rec",
            }
        self.mobile = mobile
        self.reader = PaddleOCR(
            lang="ru",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            enable_mkldnn=False,
            device=requested_device(),
            **kwargs,
        )

    def read_array(self, rgb: np.ndarray) -> list[TextItem]:
        result = self.reader.predict(rgb)
        items: list[TextItem] = []
        for page in result:
            data = page.json["res"]
            for text, conf, poly in zip(data["rec_texts"], data["rec_scores"], data["rec_polys"]):
                xs = [float(p[0]) for p in poly]
                ys = [float(p[1]) for p in poly]
                items.append(TextItem(text, float(conf), (min(xs), min(ys), max(xs), max(ys))))
        return items


def prepare(path: str) -> tuple[np.ndarray, float]:
    """Маска подписи камеры + оценка угла + выравнивание. Возвращает серый кадр и угол."""
    gray = mask_camera(load_gray(path))
    angle, _ = estimate_angle(gray)
    return deskew(gray, angle), angle


def read_image(engine, path: str, try_flip: bool = False) -> tuple[list[TextItem], float]:
    """Прочитать выровненный кадр; при try_flip — ещё и перевёрнутый на 180°."""
    gray, angle = prepare(path)
    rgb = np.repeat(enhance(gray)[:, :, None], 3, axis=2)
    items = engine.read_array(rgb)
    if try_flip:
        rgb2 = np.repeat(enhance(np.rot90(gray, 2))[:, :, None], 3, axis=2)
        items = items + engine.read_array(rgb2)
    return items, angle
