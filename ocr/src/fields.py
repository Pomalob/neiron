"""Извлечение полей маркировки из текста OCR.

Правила формата (ТЗ, п. 2.2) читаются из ``ocr/configs/formats.yaml``:
    2023-В + 6 цифр, лист 9 цифр;
    2023-Z + 5 цифр, лист 1–2 цифры;
    2023-V + 5 цифр, лист 1–2 цифры.

OCR ошибается на похожих символах (О/0, B/В, З/3), поэтому в цифровых
позициях выполняется замена, а номер плавки ищется регулярным выражением
по всему распознанному тексту.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "formats.yaml"

# Значения по умолчанию — на случай, если конфиг не найден.
_DEFAULT = {
    "series": {
        "В": {"heat_digits": 6, "sheet_digits": 9},
        "Z": {"heat_digits": 5, "sheet_digits": 2},
        "V": {"heat_digits": 5, "sheet_digits": 2},
    },
    "heat_regex": r"(\d{4})\s*[-–—]?\s*([A-Za-zА-Яа-я])\s*(\d{1,9})",
    "sheet9_regex": r"\d(?:[ \t]?\d){8}",
    "small_num_regex": r"(?<!\d)(\d{1,2})(?!\d)",
    "digit_map": {"О": "0", "O": "0", "З": "3", "S": "5", "I": "1", "l": "1"},
}


@lru_cache(maxsize=1)
def load_config() -> dict:
    if CONFIG_PATH.exists():
        data = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}
        cfg = {**_DEFAULT, **data}
        cfg["series"] = {**_DEFAULT["series"], **data.get("series", {})}
        return cfg
    return _DEFAULT


CFG = load_config()
HEAT_DIGITS = {k: int(v["heat_digits"]) for k, v in CFG["series"].items()}
SHEET_DIGITS = {k: int(v["sheet_digits"]) for k, v in CFG["series"].items()}

# год, необязательный дефис, серия, цифры; допускаем латинскую B вместо В
HEAT_RE = re.compile(CFG["heat_regex"])
SHEET9_RE = re.compile(CFG["sheet9_regex"])
SMALL_NUM_RE = re.compile(CFG["small_num_regex"])
DIGIT_MAP = str.maketrans(CFG["digit_map"])


@dataclass
class TextItem:
    text: str
    conf: float
    box: tuple[float, float, float, float]  # x0, y0, x1, y1

    @property
    def cx(self) -> float:
        return (self.box[0] + self.box[2]) / 2

    @property
    def cy(self) -> float:
        return (self.box[1] + self.box[3]) / 2


@dataclass
class Fields:
    heat: str | None
    sheet: str | None
    fmt: str | None
    confidence: float
    heat_conf: float
    sheet_conf: float
    status: str  # ok | partial | not_found
    reason: str


def canon_heat(year: str, series: str, digits: str) -> tuple[str | None, str]:
    series = {"B": "В", "b": "В"}.get(series, series.upper())
    digits = digits.translate(DIGIT_MAP)
    need = HEAT_DIGITS.get(series)
    if need is None:
        return None, "неизвестная серия"
    if len(digits) != need:
        return None, f"длина цифр {len(digits)} вместо {need}"
    return f"{year}-{series}{digits}", ""


def parse_fields(items: list[TextItem], image_w: int = 1280) -> Fields:
    """Собрать номер плавки и листа из элементов OCR."""
    if not items:
        return Fields(None, None, None, 0.0, 0.0, 0.0, "not_found", "текст не найден")

    # 1. Номер плавки: ищем по всем распознанным фрагментам.
    heat, heat_conf, fmt, heat_reason = None, 0.0, None, "шаблон не найден"
    heat_item = None
    for item in sorted(items, key=lambda i: -i.conf):
        text = item.text.translate(DIGIT_MAP)
        for m in HEAT_RE.finditer(text):
            cand, why = canon_heat(m.group(1), m.group(2), m.group(3))
            if cand:
                heat, heat_conf, fmt = cand, item.conf, cand.split("-")[1][0]
                heat_item = item
                heat_reason = ""
                break
            heat_reason = why
        if heat:
            break

    # 2. Номер листа. Длина берётся из конфига формата.
    sheet, sheet_conf, sheet_reason = None, 0.0, "шаблон не найден"
    sheet_digits = SHEET_DIGITS.get(fmt) if fmt else None
    if sheet_digits == 9:
        # 9 цифр, допускаем пробелы внутри («19200 1001»)
        for item in sorted(items, key=lambda i: -i.conf):
            for m in SHEET9_RE.finditer(item.text.translate(DIGIT_MAP)):
                cand = re.sub(r"\s+", "", m.group(0))
                if len(cand) == 9:
                    sheet, sheet_conf = cand, item.conf
                    sheet_reason = ""
                    break
            if sheet:
                break
    elif sheet_digits:
        # длина номера листа берётся из конфигурации формата (КП-8)
        small = re.compile(rf"(?<!\d)(\d{{1,{min(int(sheet_digits), 9)}}})(?!\d)")
        # предпочитаем фрагмент рядом с номером плавки
        best = None
        for item in items:
            for m in small.finditer(item.text.translate(DIGIT_MAP)):
                cand = m.group(1)
                if len(cand) > sheet_digits:
                    continue
                dist = 0.0
                if heat_item is not None:
                    dist = abs(item.cy - heat_item.cy) + 0.3 * abs(item.cx - heat_item.cx)
                key = (dist, -item.conf)
                if best is None or key < best[0]:
                    best = (key, cand, item.conf)
        if best is not None:
            sheet, sheet_conf = best[1], best[2]
            sheet_reason = ""

    if heat and sheet:
        status, reason = "ok", ""
    elif heat or sheet:
        status, reason = "partial", heat_reason or sheet_reason
    else:
        status, reason = "not_found", heat_reason
    # ТЗ п. 3: уверенность — произведение уверенностей найденных полей.
    # Готовые OCR-движки не отдают посимвольные уверенности, поэтому
    # перемножаются уверенности текстовых фрагментов полей; при отсутствии
    # одного из полей уверенность равна 0 (такой кадр уходит на проверку).
    conf = float(heat_conf * sheet_conf) if (heat and sheet) else 0.0
    return Fields(heat, sheet, fmt, float(conf), float(heat_conf), float(sheet_conf), status, reason)
