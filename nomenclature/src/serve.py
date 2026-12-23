"""Инференс поиска номенклатур для веб-интерфейса."""

from __future__ import annotations

import joblib
import pandas as pd

from common.paths import MODELS
from nomenclature.src.baseline import tfidf_baseline
from nomenclature.src.data import build_pairs, extract_attrs, load_all, looks_like_pipe
from nomenclature.src.generate import CandidateGenerator, resolve_kind
from nomenclature.src.ranker import _std_prior, rank_candidates
from nomenclature.src.rules import RULES

MODEL_PATH = MODELS / "nomenclature" / "ranker.joblib"


def _same_except_standard(a: dict, b: dict) -> bool:
    """Равноценная пара ТУ разных заводов (ТЗ ФТ-4)."""
    keys = ("kind", "diam", "wall", "klass", "group", "conn")
    if not a.get("standard") or not b.get("standard"):
        return False
    if a["standard"] == b["standard"]:
        return False
    return all(a.get(k) == b.get(k) for k in keys)


class NomenclatureService:
    def __init__(self) -> None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                "нет models/nomenclature/ranker.joblib — запустите python -m tools.bootstrap"
            )
        pairs = build_pairs(load_all())
        self.history = pairs[pairs["year"] == 2022].reset_index(drop=True)
        self.model = joblib.load(MODEL_PATH)
        self.gen = CandidateGenerator(self.history)
        self.tf = tfidf_baseline(self.history)
        self.std = _std_prior(self.gen)
        self.min_confidence = float(RULES["min_confidence"])

    def match(self, df: pd.DataFrame, top_k: int = 5) -> pd.DataFrame:
        rows = []
        for _, r in df.iterrows():
            raw = r.get("query", r.get("Запрос", ""))
            query = "" if pd.isna(raw) else str(raw).strip()
            if query.lower() in ("nan", "none"):
                query = ""
            sheet = str(r.get("sheet", r.get("Лист", "НГП"))).strip() or "НГП"
            if not query:
                rows.append(self._skipped("(пустая строка)", sheet, "пустая строка", top_k))
                continue
            if not looks_like_pipe(query):
                rows.append(self._skipped(query, sheet, "не наименование трубы или нет размера", top_k))
                continue

            ranked = rank_candidates(
                query, sheet, self.gen, self.model, self.tf, std_counter=self.std, n_hist=len(self.history)
            )[:top_k]
            qa = extract_attrs(query)
            target_kind = resolve_kind(sheet, qa)
            rule_applied = bool(qa.get("kind") and target_kind and qa["kind"] != target_kind)

            # ФТ-5: кандидаты, полученные по правилу замены
            by_rule = []
            if rule_applied:
                sources = self.gen.candidates_sources(sheet, query, self.tf)
                by_rule = [
                    c for c, src in sources.items()
                    if "template" in src and extract_attrs(c)["kind"] == target_kind
                ][:top_k]

            best = float(ranked[0][1]) if ranked else 0.0
            # ФТ-6: ниже порога уверенности позиция требует ручной обработки
            status = "ok" if best >= self.min_confidence else "needs_review"
            rec = {
                "query": query,
                "sheet": sheet,
                "top1": None,
                "top1_score": None,
                "status": status,
                "review_reason": None if status == "ok" else "низкая уверенность",
                "skip_reason": None,
                "rule_applied": rule_applied,
                "by_rule": "; ".join(by_rule) if by_rule else None,
                "equal_pair": False,
            }
            for i in range(top_k):
                rec[f"top{i + 1}"] = ranked[i][0] if i < len(ranked) else None
                rec[f"top{i + 1}_score"] = round(float(ranked[i][1]), 4) if i < len(ranked) else None
            # ФТ-4: равноценная пара по ТУ разных заводов
            if len(ranked) >= 2:
                rec["equal_pair"] = _same_except_standard(
                    extract_attrs(ranked[0][0]), extract_attrs(ranked[1][0])
                )
            rows.append(rec)
        return pd.DataFrame(rows)

    @staticmethod
    def _skipped(query: str, sheet: str, reason: str, top_k: int) -> dict:
        rec = {
            "query": query,
            "sheet": sheet,
            "status": "skipped",
            "skip_reason": reason,
            "review_reason": reason,
            "rule_applied": False,
            "by_rule": None,
            "equal_pair": False,
        }
        for i in range(1, top_k + 1):
            rec[f"top{i}"] = None
            rec[f"top{i}_score"] = None
        return rec
