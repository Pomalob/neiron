"""Данные проекта «Поиск номенклатур»: загрузка, нормализация, признаки.

Источник — 2022год_НГП.xlsx и 2023год_НГП.xlsx, листы «НГП» и «ОБС, НКТ».
Столбцы: запрос заказчика и замены (одна или две через «или», либо слитно).
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from common.paths import RAW_NOMENCLATURE

SHEETS = ("НГП", "ОБС, НКТ")
YEARS = (2022, 2023)

_CYR = str.maketrans("abcehkmoptxy", "авсенкмортху")
# латиница в тексте встречается в ТУ/ГОСТ; заменяем только буквы-двойники

_STANDARD_RE = re.compile(r"\b(гост|ту)\s*([а-я0-9.\-/]+)", re.IGNORECASE)
_SIZE_RE = re.compile(r"(\d{2,4}(?:[.,]\d+)?)\s*[хx×*]\s*(\d{1,2}(?:[.,]\d+)?)")
_KLASS_RE = re.compile(r"\bК(\d{2})\b")
_GROUP_RE = re.compile(r"\bИ(\d)\b|группа\s*(\d)", re.IGNORECASE)


def normalize(text: str) -> str:
    if not isinstance(text, str):
        return ""
    s = text.lower().replace("ё", "е").translate(_CYR)
    s = s.replace("×", "х").replace("*", "х").replace("x", "х")
    s = re.sub(r"(\d),(\d)", r"\1.\2", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip(" ;,.")


def split_variants(text: str) -> list[str]:
    """Разделить ячейку замен на отдельные варианты.

    Встречаются: «… или …», слитное «…-2019Труба …», запятые в конце.
    """
    if not isinstance(text, str) or not text.strip():
        return []
    s = re.sub(r"\s+или\s+", " || ", text, flags=re.IGNORECASE)
    s = re.sub(r"(?<=[\d)])(?=Труба\b)", " || ", s)
    parts = [p.strip(" ,;") for p in s.split("||")]
    out = []
    for p in parts:
        if not p:
            continue
        if p.lower().startswith(("труба", "патрубок")):
            out.append(p)
        elif out:
            # продолжение предыдущего варианта (доп. условия), не отдельный вариант
            out[-1] = out[-1] + " " + p
    return out


def looks_like_pipe(text: str) -> bool:
    """Есть ли в строке признак наименования трубы и размер."""
    s = normalize(text)
    return "труб" in s and bool(_SIZE_RE.search(s))


def extract_attrs(text: str) -> dict:
    """Ключевые атрибуты наименования. Неуказанный признак = None."""
    s = normalize(text)
    attrs: dict = {}

    kind = None
    for key, pattern in (
        ("бесшовная", r"\bбесшовн"),
        ("электросварная", r"\bэлектросварн"),
        ("обсадная", r"\bобсадн"),
        ("нкт", r"\bнкт\b"),
        ("горячекатаная", r"\bгорячекатан"),
    ):
        if re.search(pattern, s):
            kind = key
            break
    attrs["kind"] = kind

    m = _SIZE_RE.search(s)
    attrs["diam"] = float(m.group(1).replace(",", ".")) if m else None
    attrs["wall"] = float(m.group(2).replace(",", ".")) if m else None

    m = _KLASS_RE.search(s.upper())
    attrs["klass"] = f"К{m.group(1)}" if m else None
    if attrs["klass"] is None:
        m = re.search(r"\b(09г2с|17г1с|10г2фбю|13хфа|20а|30хма)\b", s)
        attrs["klass"] = m.group(1).upper() if m else None

    m = _GROUP_RE.search(s)
    attrs["group"] = (m.group(1) or m.group(2)) if m else None

    m = _STANDARD_RE.search(s)
    if m:
        num = re.sub(r"\s+", "", m.group(2)).strip("-./")
        attrs["standard"] = f"{m.group(1).upper()} {num}"
    else:
        attrs["standard"] = None

    if re.search(r"оттм", s):
        attrs["conn"] = "ОТТМ"
    elif re.search(r"оттг", s):
        attrs["conn"] = "ОТТГ"
    else:
        attrs["conn"] = None

    attrs["outer_coat"] = bool(re.search(r"наружн\w* покрыт", s))
    attrs["inner_coat"] = bool(re.search(r"внутренн\w* покрыт", s))
    return attrs


def attrs_match(cand: dict, ref: dict, ignore=("outer_coat", "inner_coat")) -> bool:
    """Совпадают ли ключевые атрибуты кандидата с эталоном (ТЗ п. 1.3).

    Сравниваются: тип трубы, диаметр, стенка, класс и группа прочности,
    ТУ/ГОСТ и **тип соединения**. Признаки покрытия в список ключевых
    атрибутов ТЗ не входят и игнорируются. ТУ/ГОСТ сравниваются после
    нормализации (п. 2.4): допускается сокращённая запись номера ТУ, поэтому
    используется совпадение по префиксу, а не побуквенное равенство.
    Признак эталона, отсутствующий у кандидата, считается несовпадением.
    """
    for key, value in ref.items():
        if key in ignore:
            continue
        if value is None:
            continue
        if cand.get(key) is None:
            return False
        if key in ("diam", "wall"):
            if abs(float(cand[key]) - float(value)) > 1e-6:
                return False
        elif key == "standard":
            a = re.sub(r"\s+", "", str(cand[key])).lower()
            b = re.sub(r"\s+", "", str(value)).lower()
            if not (a.startswith(b) or b.startswith(a)):
                return False
        elif str(cand[key]).lower() != str(value).lower():
            return False
    return True


def load_sheet(year: int, sheet: str, root: Path = RAW_NOMENCLATURE) -> pd.DataFrame:
    path = root / f"{year}год_НГП.xlsx"
    df = pd.read_excel(path, sheet_name=sheet)
    df = df.iloc[:, :2]
    df.columns = ["query", "replacement"]
    df = df.dropna(how="all")
    df["query"] = df["query"].astype("string").fillna("").str.strip()
    df["replacement"] = df["replacement"].astype("string")
    df = df[df["query"] != ""]
    df["sheet"] = sheet
    df["year"] = year
    return df.reset_index(drop=True)


def load_all(root: Path = RAW_NOMENCLATURE) -> pd.DataFrame:
    return pd.concat(
        [load_sheet(y, s, root) for y in YEARS for s in SHEETS], ignore_index=True
    )


def is_valid_query(q: str) -> bool:
    s = normalize(q)
    if "труб" not in s:
        return False
    return _SIZE_RE.search(s) is not None


def build_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """Строка = уникальная пара «запрос, вариант замены»."""
    rows = []
    for _, r in df.iterrows():
        if not is_valid_query(r["query"]):
            continue
        for v in split_variants(r["replacement"]):
            rows.append(
                {
                    "year": int(r["year"]),
                    "sheet": r["sheet"],
                    "query": r["query"].strip(),
                    "query_norm": normalize(r["query"]),
                    "replacement": v,
                    "replacement_norm": normalize(v),
                }
            )
    out = pd.DataFrame(rows).drop_duplicates(subset=["year", "sheet", "query_norm", "replacement_norm"])
    return out.reset_index(drop=True)
