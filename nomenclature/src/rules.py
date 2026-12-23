"""Конфигурация правил замены (ТЗ НФТ-3).

Читает ``nomenclature/configs/rules.yaml``; при отсутствии файла использует
встроенные значения, равные проверенной конфигурации MVP.
"""
from __future__ import annotations

from pathlib import Path

import yaml

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "rules.yaml"

DEFAULTS = {
    "diameter_limit_mm": 530,
    "min_confidence": 0.50,
    "group4": "4",
    "wall_steps_ahead": 2,
    "standard_walls": [4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40],
    "class_alternatives": {"К48": "К52", "К50": "К52", "К52": "К48"},
    "connections": ["ОТТГ", "ОТТМ"],
    "tu": {
        "bes_group": "ТУ 14-3Р-167-2019",
        "bes_main": "ТУ 24.20.13.110-128-00186654-2019",
        "bes_plain": "ТУ 14-3Р-167-2019",
        "bes_type1": "ГОСТ 20295-85",
        "bes_gost": "ГОСТ 32528-2013",
        "bes_gost_old": "ГОСТ 8732-78, ГОСТ 8731-74",
        "electro_group": "ТУ 24.20.21-016-53570464-2020",
        "electro_gost": "ГОСТ 20295-85",
        "obesadnaya": "ГОСТ 632-80",
        "nkt": "ГОСТ 633-80",
        "nkt_a": "ГОСТ 633-80А",
    },
}


def load_rules() -> dict:
    if CONFIG_PATH.is_file():
        data = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}
        merged = {**DEFAULTS, **data}
        merged["tu"] = {**DEFAULTS["tu"], **data.get("tu", {})}
        return merged
    return DEFAULTS


RULES = load_rules()
