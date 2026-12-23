"""Обучение и оценка ранжировщика замен (проект «Поиск номенклатур»).

    python -m nomenclature.src.train

Валидация — 2022 г. по фолдам запросов; тест — уникальные запросы 2023 г.
Сравнение: TF-IDF-ориентир, шаблоны без ранжировщика, шаблоны + бустинг.
"""

from __future__ import annotations

import json

import joblib
import pandas as pd

from common.experiment import log_experiment
from common.paths import MODELS, REPORTS, ensure
from nomenclature.src.baseline import (
    evaluate_ranked,
    refs_by_query,
    tfidf_baseline,
)
from nomenclature.src.data import build_pairs, load_all
from nomenclature.src.generate import CandidateGenerator
from nomenclature.src.ranker import build_training_frame, rank_candidates, train_ranker

MODEL_PATH = MODELS / "nomenclature" / "ranker.joblib"


def main() -> int:
    ensure(MODELS / "nomenclature", REPORTS)
    pairs = build_pairs(load_all())
    tr = pairs[pairs["year"] == 2022].reset_index(drop=True)
    te = pairs[pairs["year"] == 2023].reset_index(drop=True)

    print("Сборка обучающих пар ранжировщика (5 фолдов по запросам)…")
    frame = build_training_frame(tr, n_folds=5)
    print(f"  пар: {len(frame)}, положительных: {frame['label'].mean() * 100:.1f} %")

    model = train_ranker(frame)
    joblib.dump(model, MODEL_PATH)

    # тест 2023
    refs = refs_by_query(te)
    seen = set(tr["query_norm"])
    queries = te[["query", "query_norm", "sheet"]].drop_duplicates("query_norm").copy()
    queries["seen_2022"] = queries["query_norm"].isin(seen)
    by_norm = queries.set_index("query_norm")

    gen = CandidateGenerator(tr)
    tf = tfidf_baseline(tr)

    def rank(q: str) -> list[str]:
        row = by_norm.loc[q]
        return [c for c, _ in rank_candidates(row["query"], row["sheet"], gen, model, tf)]

    def rank_tfidf(q: str) -> list[str]:
        return tf(q)

    def rank_templates(q: str) -> list[str]:
        row = by_norm.loc[q]
        return gen.candidates(row["sheet"], row["query"], tf)

    results = {}
    details = {}
    for name, fn, note in (
        ("tfidf_baseline", rank_tfidf, "ближайший запрос 2022 по TF-IDF"),
        ("templates_heuristic", rank_templates, "шаблоны + история без ранжировщика"),
        ("templates_ranker", rank, "шаблоны + история + бустинг"),
    ):
        det, summary = evaluate_ranked(queries, refs, fn)
        results[name] = summary
        details[name] = det
        print(name, {k: round(v, 2) for k, v in summary.items()})
        log_experiment(
            "nomenclature",
            name,
            params={"train_year": 2022, "test_year": 2023, "n_queries": len(queries)},
            metrics={k: round(v, 4) if isinstance(v, float) else v for k, v in summary.items()},
            notes=note,
        )

    # ошибки лучшей модели
    best_name = max(results, key=lambda k: results[k]["mrr5"])
    det = details[best_name]
    det.to_csv(REPORTS / "errors_nomenclature.csv", index=False, encoding="utf-8-sig")

    lines = [
        "# Поиск номенклатур: качество на 2023 г.\n",
        "| Метрика | " + " | ".join(results) + " |",
        "|---|" + "---|" * len(results),
    ]
    for key, label in (
        ("top1", "Top-1, %"),
        ("top1_seen", "Top-1 на встречавшихся запросах, %"),
        ("top1_unseen", "Top-1 на новых запросах, %"),
        ("recall5", "Recall@5, %"),
        ("recall3", "Recall@3, %"),
        ("mrr5", "MRR@5"),
        ("mrr3", "MRR@3"),
    ):
        lines.append(f"| {label} | " + " | ".join(f"{results[n][key]:.1f}" for n in results) + " |")
    lines += [
        "",
        f"Лучшая модель по MRR@5: **{best_name}**.",
        "",
        f"Размер теста: {len(queries)} уникальных запросов, из них встречались в 2022 г.: "
        f"{queries['seen_2022'].mean() * 100:.0f} %.",
        "",
        "## Ошибки",
        "",
        "Полный список — `reports/errors_nomenclature.csv`.",
        "",
    ]
    (REPORTS / "report_nomenclature.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    (REPORTS / "metrics_nomenclature.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Отчёт: {REPORTS / 'report_nomenclature.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
