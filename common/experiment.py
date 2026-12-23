"""Журнал экспериментов.

Каждый прогон обучения или оценки добавляет одну JSON-строку в
experiments/experiments.jsonl. Из журнала собираются таблицы отчёта,
поэтому в notes пишем по-русски то, что потом пойдёт в текст отчёта:
что изменили и почему.
"""

from __future__ import annotations

import json
import platform
from datetime import datetime
from pathlib import Path
from typing import Any

from common.paths import EXPERIMENTS, ensure

LOG_PATH = EXPERIMENTS / "experiments.jsonl"


def log_experiment(
    project: str,
    name: str,
    *,
    params: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    notes: str = "",
    artifacts: list[str] | None = None,
) -> dict[str, Any]:
    """Дописать прогон в журнал и вернуть запись."""
    ensure(EXPERIMENTS)
    record = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "project": project,
        "name": name,
        "params": params or {},
        "metrics": metrics or {},
        "notes": notes,
        "artifacts": artifacts or [],
        "python": platform.python_version(),
    }
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def load_experiments(project: str | None = None) -> list[dict[str, Any]]:
    if not LOG_PATH.exists():
        return []
    rows = []
    with LOG_PATH.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if project is None or rec.get("project") == project:
                rows.append(rec)
    return rows


def best(project: str, metric: str, higher_is_better: bool = True) -> dict[str, Any] | None:
    rows = [r for r in load_experiments(project) if metric in r.get("metrics", {})]
    if not rows:
        return None
    key = lambda r: r["metrics"][metric]  # noqa: E731
    return max(rows, key=key) if higher_is_better else min(rows, key=key)
