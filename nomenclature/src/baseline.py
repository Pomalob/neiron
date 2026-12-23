"""Оценка кандидатов и TF-IDF-ориентир для проекта «Поиск номенклатур»."""

from __future__ import annotations

import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from nomenclature.src.data import attrs_match, extract_attrs


def refs_by_query(pairs: pd.DataFrame) -> dict[str, list[str]]:
    return pairs.groupby("query_norm")["replacement"].apply(list).to_dict()


def is_correct(candidate: str, refs: list[str]) -> bool:
    ca = extract_attrs(candidate)
    return any(attrs_match(ca, extract_attrs(r)) for r in refs)


def evaluate_ranked(
    queries: pd.DataFrame,
    refs: dict[str, list[str]],
    ranked_fn,
) -> tuple[pd.DataFrame, dict]:
    """queries: уникальные запросы (query_norm, query, seen_2022).

    ranked_fn(query_norm) -> список кандидатов (строки) по убыванию уверенности.
    """
    rows = []
    for _, r in queries.iterrows():
        q = r["query_norm"]
        cands = ranked_fn(q)[:5]
        refs_q = refs.get(q, [])
        hits = [is_correct(c, refs_q) for c in cands]
        rows.append(
            {
                "query_norm": q,
                "seen_2022": bool(r["seen_2022"]),
                "top1": bool(hits[0]) if hits else False,
                "recall5": bool(any(hits)),
                "recall3": bool(any(hits[:3])),
                "rr": (1 / (hits.index(True) + 1)) if any(hits) else 0.0,
                "rr3": (1 / (hits[:3].index(True) + 1)) if any(hits[:3]) else 0.0,
                "candidate": cands[0] if cands else "",
                "reference": refs_q[0] if refs_q else "",
            }
        )
    det = pd.DataFrame(rows)
    summary = {
        "n": len(det),
        "top1": float(det["top1"].mean() * 100),
        "recall5": float(det["recall5"].mean() * 100),
        "recall3": float(det["recall3"].mean() * 100),
        "mrr5": float(det["rr"].mean()),
        "mrr3": float(det["rr3"].mean()),
    }
    for flag, name in ((True, "seen"), (False, "unseen")):
        g = det[det["seen_2022"] == flag]
        summary[f"top1_{name}"] = float(g["top1"].mean() * 100) if len(g) else float("nan")
        summary[f"recall5_{name}"] = float(g["recall5"].mean() * 100) if len(g) else float("nan")
        summary[f"recall3_{name}"] = float(g["recall3"].mean() * 100) if len(g) else float("nan")
    return det, summary


def tfidf_baseline(train_pairs: pd.DataFrame, max_features: int = 60000):
    """База: ближайший запрос 2022 г. по TF-IDF символьных n-грамм."""
    hist = train_pairs.groupby("query_norm").agg(
        query=("query", "first"),
        replacement=("replacement", lambda s: list(dict.fromkeys(s))),
    ).reset_index()

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=max_features, sublinear_tf=True)
    X = vec.fit_transform(hist["query_norm"])
    cache: dict[str, list[str]] = {}

    def rank(query_norm: str) -> list[str]:
        if query_norm in cache:
            return cache[query_norm]
        sims = cosine_similarity(vec.transform([query_norm]), X).ravel()
        order = np.argsort(-sims)[:5]
        cands: list[str] = []
        for i in order:
            cands.extend(hist.iloc[i]["replacement"])
        cands = list(dict.fromkeys(cands))
        cache[query_norm] = cands
        return cands

    return rank


def fuzzy_rank(train_pairs: pd.DataFrame):
    """Похожесть по rapidfuzz — сравнение с эталоном перед улучшением."""
    hist = train_pairs.groupby("query_norm").agg(
        replacement=("replacement", lambda s: list(dict.fromkeys(s)))
    ).reset_index()
    cache: dict[str, list[str]] = {}

    def rank(query_norm: str) -> list[str]:
        if query_norm in cache:
            return cache[query_norm]
        scores = np.array([fuzz.token_set_ratio(query_norm, q) for q in hist["query_norm"]])
        order = np.argsort(-scores)[:5]
        cands: list[str] = []
        for i in order:
            cands.extend(hist.iloc[i]["replacement"])
        cands = list(dict.fromkeys(cands))
        cache[query_norm] = cands
        return cands

    return rank
