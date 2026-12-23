"""Генерация кандидатов замены: правила + история.

Два источника, как в ТЗ:
1. шаблоны номенклатуры предприятия — наименование собирается из признаков
   запроса, числа берутся из запроса, тип трубы определяется правилом замен;
2. история — замены похожих запросов прошлых лет.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from nomenclature.src.data import extract_attrs, normalize
from nomenclature.src.rules import RULES

TU = RULES["tu"]


def fmt_num(x: float | None) -> str:
    if x is None:
        return ""
    if float(x).is_integer():
        return str(int(x))
    return f"{float(x):.1f}".replace(".", ",")


class WallMap:
    """Модальная толщина стенки замены по (тип замены, диаметр, стенка запроса)."""

    def __init__(self, pairs: pd.DataFrame):
        counts: dict[tuple, Counter] = defaultdict(Counter)
        by_diam: dict[tuple, Counter] = defaultdict(Counter)
        for _, r in pairs.iterrows():
            qa = extract_attrs(r["query"])
            ra = extract_attrs(r["replacement"])
            if not qa["diam"] or not ra["diam"]:
                continue
            target_kind = resolve_kind(r["sheet"], qa)
            key = (target_kind, qa["diam"], qa["wall"])
            counts[key][ra["wall"]] += 1
            by_diam[(target_kind, qa["diam"])][ra["wall"]] += 1
        self.counts = counts
        self.by_diam = by_diam

    def best(self, kind: str, diam: float, wall: float | None) -> float | None:
        c = self.counts.get((kind, diam, wall))
        if c:
            return c.most_common(1)[0][0]
        c = self.by_diam.get((kind, diam))
        if c:
            return c.most_common(1)[0][0]
        return wall


def resolve_kind(sheet: str, qa: dict) -> str | None:
    kind = qa.get("kind")
    diam = qa.get("diam")
    if kind == "электросварная":
        if sheet == "ОБС, НКТ":
            return "обсадная"
        if diam is not None and diam < RULES["diameter_limit_mm"]:
            return "бесшовная"
    if kind == "нкт":
        return "нкт"
    return kind


STANDARD_WALLS = list(RULES["standard_walls"])


def next_walls(w: float | None, n: int | None = None) -> list[float]:
    if w is None:
        return []
    n = int(RULES["wall_steps_ahead"] if n is None else n)
    greater = [x for x in STANDARD_WALLS if x > w]
    return greater[:n]


def _templates_besshovnaya(d: float, w: float, k: str | None, g: str | None) -> list[str]:
    out = []
    d_, w_ = fmt_num(d), fmt_num(w)
    k_ = f"-{k}" if k else ""
    g_ = f"-{g}" if g else ""
    if g:
        out.append(f"Труба бесшовная И{g}-{d_}х{w_}{k_} {TU['bes_group']}")
    out.append(f"Труба бесшовная {d_}х{w_}{k_}{g_} {TU['bes_main']}")
    if not g:
        out.append(f"Труба бесшовная {d_}х{w_}{k_} {TU['bes_plain']}")
    out.append(f"Труба тип 1-Т – {d_}х{w_}{k_} {TU['bes_type1']}")
    return out


def _templates_obesadnaya(d: float, w: float, grade: str | None, conn: str | None) -> list[str]:
    d_, w_ = fmt_num(d), fmt_num(w)
    g_ = f"-{grade}" if grade else ""
    conns = [conn] if conn else list(RULES["connections"])
    return [f"Труба обсадная {c}-{d_}х{w_}{g_} {TU['obesadnaya']}" for c in conns]


def _templates_nkt(d: float, w: float, grade: str | None) -> list[str]:
    d_, w_ = fmt_num(d), fmt_num(w)
    g_ = f"-{grade}" if grade else ""
    return [
        f"Труба НКТ {d_}х{w_}{g_} {TU['nkt']}",
        f"Труба НКТ {d_}х{w_}{g_} {TU['nkt_a']}",
    ]


def _templates_electrosw(d: float, w: float, k: str | None, g: str | None) -> list[str]:
    d_, w_ = fmt_num(d), fmt_num(w)
    k_ = f"-{k}" if k else ""
    out = []
    if g:
        out.append(f"Труба электросварная И{g}-{d_}х{w_}{k_} {TU['electro_group']}")
    out.append(f"Труба электросварная {d_}х{w_}{k_} {TU['electro_gost']}")
    out.append(f"Труба тип 3-Т – {d_}х{w_}{k_} {TU['electro_gost']}")
    return out


def extract_grade(text: str) -> str | None:
    """Одиночная буква прочности после размера: 146х8,5-Е, 89х6,5-Л."""
    s = normalize(text)
    m = re.search(r"х\d+(?:\.\d+)?-([длекм])(?=\s|$|-)", s)
    if m:
        return m.group(1).upper()
    return None


class CandidateGenerator:
    def __init__(self, history: pd.DataFrame):
        self.history = history.reset_index(drop=True)
        self.wall_map = WallMap(history)
        self.by_query = history.groupby("query_norm")["replacement"].apply(
            lambda s: list(dict.fromkeys(s))
        ).to_dict()
        # индекс истории по атрибутам
        self.hist_attrs = []
        for _, r in self.history.iterrows():
            qa = extract_attrs(r["query"])
            self.hist_attrs.append(
                {
                    "query_norm": r["query_norm"],
                    "sheet": r["sheet"],
                    "kind": qa["kind"],
                    "diam": qa["diam"],
                    "wall": qa["wall"],
                    "klass": qa["klass"],
                    "group": qa["group"],
                    "replacement": r["replacement"],
                }
            )

    def templates(self, sheet: str, query: str) -> tuple[list[str], str | None]:
        qa = extract_attrs(query)
        target = resolve_kind(sheet, qa)
        if not qa["diam"] or not qa["wall"]:
            return [], target
        walls = [qa["wall"]]
        modal = self.wall_map.best(target, qa["diam"], qa["wall"])
        if modal is not None and modal != qa["wall"]:
            walls.append(modal)
        grade = extract_grade(query)
        out: list[str] = []
        for w in walls:
            if target == "бесшовная":
                out.extend(_templates_besshovnaya(qa["diam"], w, qa["klass"], qa["group"]))
            elif target == "обсадная":
                out.extend(_templates_obesadnaya(qa["diam"], w, grade, qa["conn"]))
            elif target == "нкт":
                out.extend(_templates_nkt(qa["diam"], w, grade))
            elif target == "электросварная":
                out.extend(_templates_electrosw(qa["diam"], w, qa["klass"], qa["group"]))

        if target == "бесшовная":
            d = qa["diam"]
            k, g = qa["klass"], qa["group"]
            # стенка на шаг больше: 4→5, 6→8, 8→10 (табличные толщины)
            for w in next_walls(qa["wall"]):
                out.extend(_templates_besshovnaya(d, w, k, g)[:2])
            # группа прочности 4 — частая замена при повышении требований
            if g and g != RULES["group4"]:
                w = self.wall_map.best(target, d, qa["wall"]) or qa["wall"]
                out.extend(_templates_besshovnaya(d, w, k, RULES["group4"])[:2])
            # соседний класс прочности
            alt = RULES["class_alternatives"].get(k or "")
            if alt:
                out.extend(_templates_besshovnaya(d, qa["wall"], alt, g)[:2])
            # трубы по ГОСТ на бесшовные
            w0 = fmt_num(qa["wall"])
            k_ = f"-{k}" if k else ""
            out.append(f"Труба бесшовная {fmt_num(d)}х{w0}{k_} {TU['bes_gost']}")
            out.append(f"Труба бесшовная {fmt_num(d)}х{w0} {k or ''}-В {TU['bes_gost_old']}")
        return list(dict.fromkeys(out)), target

    def attribute_neighbours(self, sheet: str, query: str, limit: int = 5) -> list[str]:
        qa = extract_attrs(query)
        target = resolve_kind(sheet, qa)
        scored = []
        for h in self.hist_attrs:
            if h["sheet"] != sheet:
                continue
            score = 0.0
            if h["kind"] == target:
                score += 4
            if h["diam"] == qa["diam"]:
                score += 4
            if h["wall"] == qa["wall"]:
                score += 2
            if h["klass"] == qa["klass"]:
                score += 1
            if h["group"] == qa["group"]:
                score += 1
            scored.append((score, h))
        scored.sort(key=lambda x: -x[0])
        out = []
        for score, h in scored[: limit * 3]:
            if score < 6:
                break
            out.append(h["replacement"])
            if len(out) >= limit:
                break
        return out

    def candidates_sources(self, sheet: str, query: str, tfidf_rank=None, n_neighbours: int = 10) -> dict[str, set[str]]:
        """Кандидаты с указанием источников: exact / template / attr / tfidf."""
        qn = normalize(query)
        out: dict[str, set[str]] = {}

        def add(items, source):
            for x in items:
                out.setdefault(x, set()).add(source)

        if qn in self.by_query:
            add(self.by_query[qn], "exact")
        templ, _ = self.templates(sheet, query)
        add(templ, "template")
        add(self.attribute_neighbours(sheet, query, limit=n_neighbours), "attr")
        if tfidf_rank is not None:
            add(tfidf_rank(qn), "tfidf")
        return out

    def candidates(self, sheet: str, query: str, tfidf_rank=None, n_neighbours: int = 10) -> list[str]:
        return list(self.candidates_sources(sheet, query, tfidf_rank, n_neighbours).keys())
