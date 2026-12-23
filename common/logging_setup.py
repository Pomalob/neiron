"""Единая настройка логирования предупреждений о качестве данных (ФТ-15)."""

from __future__ import annotations

import logging

from common.paths import REPORTS, ensure


def setup_warning_log(name: str = "pressure_warnings.log") -> None:
    """Писать предупреждения одновременно в stderr и в reports/<name>."""
    ensure(REPORTS)
    root = logging.getLogger()
    if any(getattr(h, "_neiron_file", None) for h in root.handlers):
        return
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    file_handler = logging.FileHandler(REPORTS / name, encoding="utf-8")
    file_handler.setFormatter(formatter)
    file_handler._neiron_file = True  # type: ignore[attr-defined]
    root.addHandler(file_handler)
    root.setLevel(logging.INFO)
