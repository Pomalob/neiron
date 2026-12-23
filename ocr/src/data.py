"""Данные проекта «Считывание маркировки».

Разметка берётся из имени файла:

    Труба №18985 Плавка №2023-В303529 Лист №191201002.jpg
    Труба №42105 Плавка №2023-Z32255 Лист №15.jpg

Три формата номера плавки, встречающиеся в наборе:

    2023-В + 6 цифр   (кириллическая «В»)
    2023-Z + 5 цифр   (латинская «Z»)
    2023-V + 5 цифр   (латинская «V»)

Изображения одной плавки сняты подряд, поэтому случайное разбиение
подмешивает почти одинаковые кадры в train и test. Разбиение — только
по плавкам (group split), иначе метрики завышаются.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from common.paths import RAW_OCR

NAME_RE = re.compile(
    r"^Труба\s*№\s*(?P<pipe>\d+)\s+"
    r"Плавка\s*№\s*(?P<heat>[0-9]{4}-[A-ZА-Я][0-9]+)\s+"
    r"Лист\s*№\s*(?P<sheet>\d+)$"
)

HEAT_RE = re.compile(r"^(?P<year>\d{4})-(?P<series>[A-ZА-Я])(?P<digits>\d+)$")

# формат плавки → длина цифровой части
HEAT_DIGITS = {"В": 6, "Z": 5, "V": 5}


@dataclass(frozen=True)
class Marking:
    pipe: str
    heat: str
    sheet: str
    year: str
    series: str
    digits: str

    @property
    def pair(self) -> str:
        return f"{self.heat}|{self.sheet}"


def parse_name(stem: str) -> Marking | None:
    m = NAME_RE.match(stem)
    if not m:
        return None
    heat = m.group("heat")
    hm = HEAT_RE.match(heat)
    if not hm:
        return None
    return Marking(
        pipe=m.group("pipe"),
        heat=heat,
        sheet=m.group("sheet"),
        year=hm.group("year"),
        series=hm.group("series"),
        digits=hm.group("digits"),
    )


def read_index(folder: Path | str = RAW_OCR) -> pd.DataFrame:
    """Индекс изображений: путь, эталонные поля, формат, группа плавки."""
    folder = Path(folder)
    rows = []
    bad = []
    for path in sorted(folder.glob("*")):
        if path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        mark = parse_name(path.stem)
        if mark is None:
            bad.append(path.name)
            continue
        rows.append(
            {
                "path": str(path),
                "file": path.name,
                "pipe": mark.pipe,
                "heat": mark.heat,
                "sheet": mark.sheet,
                "year": mark.year,
                "series": mark.series,
                "digits": mark.digits,
                "heat_len": len(mark.heat),
                "sheet_len": len(mark.sheet),
                # группа = плавка: кадры одной плавки не разъезжаются по выборкам
                "group": mark.heat,
            }
        )
    df = pd.DataFrame(rows)
    if bad:
        print(f"не разобрано имён: {len(bad)}, например {bad[:3]}")
    return df


def group_folds(groups: pd.Series, n_splits: int = 5, seed: int = 42) -> pd.Series:
    """K-fold по группам: каждой плавке — свой фолд, размеры близки."""
    uniq = sorted(groups.unique())
    rng = pd.Series(uniq).sample(frac=1.0, random_state=seed).tolist()
    # жадно раскладываем плавки в самый маленький фолд
    load = [0] * n_splits
    fold_of: dict[str, int] = {}
    for group in rng:
        k = int(min(range(n_splits), key=lambda i: load[i]))
        fold_of[group] = k
        load[k] += int((groups == group).sum())
    return groups.map(fold_of).astype(int)


def split_masks(
    df: pd.DataFrame,
    seed: int = 42,
    train_share: float = 0.70,
    val_share: float = 0.15,
) -> dict[str, pd.Series]:
    """Train/val/test по плавкам, 70/15/15, с сохранением пропорций форматов.

    Плавки не пересекаются между выборками. Внутри каждого формата (В/Z/V)
    плавки перемешиваются и жадно набираются в train, затем в val; остаток —
    test, поэтому доли кадров близки к заданным.
    """
    train_groups: set[str] = set()
    val_groups: set[str] = set()
    for _, part in df.groupby("series"):
        counts = part.groupby("group").size().sort_index()
        groups = counts.sample(frac=1.0, random_state=seed).index.tolist()
        total = int(counts.sum())
        acc = 0
        for g in groups:
            if acc < train_share * total:
                train_groups.add(g)
                acc += int(counts[g])
            elif acc < (train_share + val_share) * total:
                val_groups.add(g)
                acc += int(counts[g])
    return {
        "train": df["group"].isin(train_groups),
        "val": df["group"].isin(val_groups),
        "test": ~df["group"].isin(train_groups | val_groups),
    }
