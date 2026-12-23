"""Единые пути проекта. Все скрипты импортируют их отсюда, чтобы не
дублировать относительные пути и не зависеть от текущей директории."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"
DATA_RAW = DATA / "raw"
DATA_INTERIM = DATA / "interim"
DATA_PROCESSED = DATA / "processed"

MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
EXPERIMENTS = ROOT / "experiments"
CONFIGS = ROOT / "configs"

PRESSURE = ROOT / "pressure"
NOMENCLATURE = ROOT / "nomenclature"
OCR = ROOT / "ocr"

# сырые данные после tools/extract_data.py
RAW_PRESSURE = DATA_RAW / "pressure"
RAW_NOMENCLATURE = DATA_RAW / "nomenclature"
RAW_OCR = DATA_RAW / "ocr"


def ensure(*paths: Path) -> None:
    for p in paths:
        p.mkdir(parents=True, exist_ok=True)
