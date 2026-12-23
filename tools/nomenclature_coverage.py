"""Покрытие эталонов пулом кандидатов на тесте 2023 (для отчёта)."""

from nomenclature.src.baseline import is_correct, refs_by_query, tfidf_baseline
from nomenclature.src.data import build_pairs, load_all
from nomenclature.src.generate import CandidateGenerator

pairs = build_pairs(load_all())
tr = pairs[pairs["year"] == 2022].reset_index(drop=True)
te = pairs[pairs["year"] == 2023].reset_index(drop=True)
gen = CandidateGenerator(tr)
tf = tfidf_baseline(tr)
refs = refs_by_query(te)
queries = te[["query", "query_norm", "sheet"]].drop_duplicates("query_norm")

covered = 0
sizes = []
for _, r in queries.iterrows():
    cands = list(gen.candidates_sources(r["sheet"], r["query"], tf).keys())
    sizes.append(len(cands))
    if any(is_correct(c, refs[r["query_norm"]]) for c in cands):
        covered += 1

print("queries", len(queries))
print("coverage_pct", round(covered / len(queries) * 100, 1))
print("mean_candidates", round(sum(sizes) / len(sizes), 1))
print("max_candidates", max(sizes))
