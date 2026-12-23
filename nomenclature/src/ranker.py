"""Ранжирование кандидатов замены градиентным бустингом.

Признаки пары «запрос, кандидат» — совпадение ключевых атрибутов, источник
кандидата, близость текста. Обучение — на запросах 2022 г. с разбиением по
запросам (5 фолдов), чтобы кандидат из того же запроса не попадал в обучение.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from rapidfuzz import fuzz
from sklearn.model_selection import GroupKFold

from nomenclature.src.baseline import tfidf_baseline
from nomenclature.src.data import extract_attrs, is_valid_query, normalize
from nomenclature.src.generate import CandidateGenerator, resolve_kind

FEATURES = [
    "same_kind",
    "same_diam",
    "same_wall",
    "same_klass",
    "same_group",
    "diam_diff",
    "wall_diff",
    "has_group",
    "has_standard",
    "kind_missing",
    "src_exact",
    "src_template",
    "src_attr",
    "src_tfidf",
    "cand_pos",
    "std_prior",
    "fuzzy",
    "len_ratio",
    "wall_is_modal",
    "group4_variant",
]


def _std_prior(gen: CandidateGenerator) -> Counter:
    c = Counter()
    for r in gen.history["replacement"]:
        a = extract_attrs(r)
        if a["standard"]:
            c[a["standard"].lower()] += 1
    return c


def features_for(
    query: str,
    sheet: str,
    cand: str,
    sources: set[str],
    pos: int,
    gen: CandidateGenerator,
    std_counter: Counter,
    n_hist: int,
) -> dict:
    qa = extract_attrs(query)
    ca = extract_attrs(cand)
    target = resolve_kind(sheet, qa)
    modal = gen.wall_map.best(target, qa["diam"], qa["wall"]) if qa["diam"] else None

    def eq(a, b):
        return int(a is not None and b is not None and a == b)

    std_key = (ca["standard"] or "").lower()
    return {
        "same_kind": eq(ca["kind"], target),
        "same_diam": eq(ca["diam"], qa["diam"]),
        "same_wall": eq(ca["wall"], qa["wall"]),
        "same_klass": eq(ca["klass"], qa["klass"]),
        "same_group": eq(ca["group"], qa["group"]),
        "diam_diff": abs((ca["diam"] or 0) - (qa["diam"] or 0)),
        "wall_diff": abs((ca["wall"] or 0) - (qa["wall"] or 0)),
        "has_group": int(ca["group"] is not None),
        "has_standard": int(ca["standard"] is not None),
        "kind_missing": int(ca["kind"] is None),
        "src_exact": int("exact" in sources),
        "src_template": int("template" in sources),
        "src_attr": int("attr" in sources),
        "src_tfidf": int("tfidf" in sources),
        "cand_pos": pos,
        "std_prior": std_counter.get(std_key, 0) / max(n_hist, 1),
        "fuzzy": fuzz.token_set_ratio(normalize(query), normalize(cand)) / 100,
        "len_ratio": len(cand) / max(len(query), 1),
        "wall_is_modal": int(modal is not None and ca["wall"] == modal),
        "group4_variant": int(ca["group"] == "4"),
    }


def build_training_frame(pairs22: pd.DataFrame, n_folds: int = 5, seed: int = 42) -> pd.DataFrame:
    queries = pairs22[["query", "query_norm", "sheet"]].drop_duplicates("query_norm").reset_index(drop=True)
    refs = pairs22.groupby("query_norm")["replacement"].apply(lambda s: list(dict.fromkeys(s))).to_dict()

    rows: list[dict] = []
    gkf = GroupKFold(n_splits=n_folds)
    for fold, (tr_idx, te_idx) in enumerate(gkf.split(queries, groups=queries["query_norm"])):
        train_pairs = pairs22[~pairs22["query_norm"].isin(queries.iloc[te_idx]["query_norm"])]
        gen = CandidateGenerator(train_pairs)
        tf = tfidf_baseline(train_pairs)
        std_counter = _std_prior(gen)
        for _, r in queries.iloc[te_idx].iterrows():
            cands = gen.candidates_sources(r["sheet"], r["query"], tf)
            refs_q = refs[r["query_norm"]]
            from nomenclature.src.baseline import is_correct

            for pos, (cand, sources) in enumerate(cands.items()):
                feats = features_for(
                    r["query"], r["sheet"], cand, sources, pos, gen, std_counter, len(gen.history)
                )
                feats["label"] = int(is_correct(cand, refs_q))
                feats["query_norm"] = r["query_norm"]
                rows.append(feats)
        print(f"  фолд {fold + 1}/{n_folds}: запросов {len(te_idx)}, пар {len(rows)}")
    return pd.DataFrame(rows)


def train_ranker(frame: pd.DataFrame, seed: int = 42) -> LGBMClassifier:
    model = LGBMClassifier(
        objective="binary",
        n_estimators=400,
        learning_rate=0.04,
        num_leaves=15,
        min_child_samples=20,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=seed,
        verbosity=-1,
    )
    model.fit(frame[FEATURES], frame["label"])
    return model


def rank_candidates(
    query: str,
    sheet: str,
    gen: CandidateGenerator,
    model: LGBMClassifier,
    tf,
    *,
    std_counter: Counter | None = None,
    n_hist: int | None = None,
) -> list[tuple[str, float]]:
    cands = gen.candidates_sources(sheet, query, tf)
    if not cands:
        return []
    std_counter = std_counter or _std_prior(gen)
    n_hist = n_hist or len(gen.history)

    qn = normalize(query)
    exact = gen.by_query.get(qn, [])
    rows = []
    for pos, (cand, sources) in enumerate(cands.items()):
        rows.append(features_for(query, sheet, cand, sources, pos, gen, std_counter, n_hist))
    X = pd.DataFrame(rows)[FEATURES]
    proba = model.predict_proba(X)[:, 1]

    ranked = list(zip(cands.keys(), proba))
    # точное совпадение запроса в истории — приоритетный источник:
    # он верен в ~92 % случаев, а ранжировщик обучен без него
    if exact:
        top = [c for c in exact if c in cands]
        ranked = [(c, 1.0) for c in top] + [(c, p) for c, p in ranked if c not in top]
    else:
        ranked.sort(key=lambda x: -x[1])
    return ranked
