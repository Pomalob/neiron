"""CER по полю «плавка» для запущенного mobile-движка (ТЗ Ромы, п. 3.2).

    python -m tools.ocr_cer

Считается по полному тесту 410 кадров из кэша
``data/interim/ocr_preds/paddleocr_mobile_test_full.jsonl``.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from common.paths import DATA_INTERIM, REPORTS
from ocr.src.data import read_index, split_masks


def cer(a: str | None, b: str) -> float:
    a = a or ""
    if not b:
        return 0.0 if not a else 1.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / len(b)


def main() -> int:
    cache = DATA_INTERIM / "ocr_preds" / "paddleocr_mobile_test_full.jsonl"
    preds = {}
    for line in cache.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            preds[rec["file"]] = rec

    df = read_index()
    test = df[split_masks(df)["test"]]
    rows = []
    for _, r in test.iterrows():
        rec = preds.get(r["file"])
        if rec is None:
            continue
        gt = str(r["heat"])
        rows.append({"file": r["file"], "gt": gt, "pred": rec.get("heat"), "cer": cer(rec.get("heat"), gt)})
    out = pd.DataFrame(rows)
    mean_cer = float(out["cer"].mean())
    exact = float((out["pred"] == out["gt"]).mean())
    res = {"n": len(out), "heat_exact_acc": exact, "heat_cer": mean_cer, "threshold": 0.03}
    (REPORTS / "ocr_heat_cer.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"test frames: {len(out)}; exact heat: {exact*100:.1f} %; CER: {mean_cer*100:.2f} % (limit ≤ 3 %)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
