"""Кросс-валидация ранжировщика замен (5 фолдов по запросам 2022 г.).

    python -m nomenclature.src.cv

Нужна для отчёта: даёт честные метрики на валидации (запросы, которых модель
не видела при обучении) и метрики на обучении (in-sample). Тест 2023 г.
считается в `nomenclature.src.train`.
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from common.paths import MODELS, REPORTS, ensure
from nomenclature.src.baseline import (
    evaluate_ranked,
    refs_by_query,
    tfidf_baseline,
)
from nomenclature.src.data import build_pairs, load_all
from nomenclature.src.generate import CandidateGenerator
from nomenclature.src.ranker import (
    FEATURES,
    _std_prior,
    build_training_frame,
    rank_candidates,
    train_ranker,
)


def main() -> int:
    ensure(REPORTS)
    pairs = build_pairs(load_all())
    tr = pairs[pairs["year"] == 2022].reset_index(drop=True)

    print("Сборка признаков (5 фолдов по запросам)…")
    frame = build_training_frame(tr, n_folds=5)
    print(f"  пар: {len(frame)}, положительных: {frame['label'].mean() * 100:.1f} %")

    queries = tr[["query", "query_norm", "sheet"]].drop_duplicates("query_norm").reset_index(drop=True)
    refs = refs_by_query(tr)
    by_norm = queries.set_index("query_norm")

    # ---- честная валидация: 5 фолдов, модель не видела запросы фолда ----
    gkf = GroupKFold(n_splits=5)
    oof_rows = []
    for fold, (fit_idx, hold_idx) in enumerate(gkf.split(queries, groups=queries["query_norm"]), 1):
        hold = queries.iloc[hold_idx]
        hold_norms = set(hold["query_norm"])
        train_pairs = tr[~tr["query_norm"].isin(hold_norms)]
        fit_frame = frame[~frame["query_norm"].isin(hold_norms)]
        model = train_ranker(fit_frame)

        gen = CandidateGenerator(train_pairs)
        tf = tfidf_baseline(train_pairs)
        std = _std_prior(gen)

        def rank(q: str) -> list[str]:
            row = by_norm.loc[q]
            return [
                c
                for c, _ in rank_candidates(
                    row["query"], row["sheet"], gen, model, tf,
                    std_counter=std, n_hist=len(gen.history),
                )
            ]

        q_eval = hold.copy()
        q_eval["seen_2022"] = False
        det, summary = evaluate_ranked(q_eval, refs, rank)
        det["fold"] = fold
        oof_rows.append(det)
        print(
            f"  фолд {fold}: запросов {len(q_eval)}, Top-1 {summary['top1']:.1f} %, "
            f"Recall@5 {summary['recall5']:.1f} %, MRR@5 {summary['mrr5']:.3f}"
        )

    oof = pd.concat(oof_rows, ignore_index=True)
    val_summary = {
        "n": len(oof),
        "top1": float(oof["top1"].mean() * 100),
        "recall5": float(oof["recall5"].mean() * 100),
        "mrr5": float(oof["rr"].mean()),
    }

    # ---- in-sample: финальная модель на всех запросах 2022 г. ----
    model = joblib.load(MODELS / "nomenclature" / "ranker.joblib")
    gen = CandidateGenerator(tr)
    tf = tfidf_baseline(tr)
    std = _std_prior(gen)

    def rank_all(q: str) -> list[str]:
        row = by_norm.loc[q]
        return [
            c
            for c, _ in rank_candidates(
                row["query"], row["sheet"], gen, model, tf,
                std_counter=std, n_hist=len(gen.history),
            )
        ]

    q_train = queries.copy()
    q_train["seen_2022"] = True
    det_tr, train_summary = evaluate_ranked(q_train, refs, rank_all)
    print(
        f"  in-sample: Top-1 {train_summary['top1']:.1f} %, "
        f"Recall@5 {train_summary['recall5']:.1f} %, MRR@5 {train_summary['mrr5']:.3f}"
    )

    out = {
        "train_in_sample": train_summary,
        "val_5fold": val_summary,
        "fold_details": {
            str(k): {
                "n": int(len(g)),
                "top1": float(g["top1"].mean() * 100),
                "recall5": float(g["recall5"].mean() * 100),
                "mrr5": float(g["rr"].mean()),
            }
            for k, g in oof.groupby("fold")
        },
    }
    def clean(obj):
        """Строгий JSON: NaN из evaluate_ranked (пустая подгруппа) -> null."""
        if isinstance(obj, float) and np.isnan(obj):
            return None
        if isinstance(obj, dict):
            return {k: clean(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [clean(v) for v in obj]
        return obj

    (REPORTS / "metrics_nomenclature_cv.json").write_text(
        json.dumps(clean(out), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    oof[["query_norm", "fold", "top1", "recall5", "rr", "candidate", "reference"]].to_csv(
        REPORTS / "nomenclature_cv_folds.csv", index=False, encoding="utf-8-sig"
    )

    lines = [
        "# Поиск номенклатур: обучение и кросс-валидация\n",
        "| Выборка | Запросов | Top-1, % | Recall@5, % | MRR@5 |",
        "|---|---|---|---|---|",
        f"| Обучение (2022, in-sample) | {train_summary['n']} | {train_summary['top1']:.1f} | "
        f"{train_summary['recall5']:.1f} | {train_summary['mrr5']:.3f} |",
        f"| Валидация (5 фолдов, out-of-fold) | {val_summary['n']} | {val_summary['top1']:.1f} | "
        f"{val_summary['recall5']:.1f} | {val_summary['mrr5']:.3f} |",
        "",
        "Тест 2023 г. — см. `reports/report_nomenclature.md` и `reports/metrics_nomenclature.json`.",
    ]
    test_metrics_path = REPORTS / "metrics_nomenclature.json"
    if test_metrics_path.is_file():
        t = json.loads(test_metrics_path.read_text(encoding="utf-8"))
        best = t.get("templates_ranker", {})
        lines.append(
            f"Лучшая модель на тесте ({int(best.get('n', 0))} запросов): "
            f"Top-1 {best.get('top1', float('nan')):.1f} %, "
            f"Recall@5 {best.get('recall5', float('nan')):.1f} %, "
            f"MRR@5 {best.get('mrr5', float('nan')):.3f}."
        )
    (REPORTS / "cv_nomenclature.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
