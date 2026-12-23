"""Проверка правила замены ТЗ КП-2: электросварная НГП < 530 мм → бесшовная.

    python -m nomenclature.src.rule_check

Считает долю пар 2023 г. (лист «НГП»), где эталонная замена действительно
бесшовная. Результат — reports/rule_nomenclature.json и .md.
"""

from __future__ import annotations

import json

import pandas as pd

from common.paths import REPORTS, ensure
from nomenclature.src.data import build_pairs, extract_attrs, load_all

THRESHOLD = 0.95


def main() -> int:
    ensure(REPORTS)
    pairs = build_pairs(load_all())
    test = pairs[(pairs["year"] == 2023) & (pairs["sheet"] == "НГП")]
    rows = []
    for _, r in test.iterrows():
        qa = extract_attrs(r["query"])
        if qa["kind"] != "электросварная" or qa["diam"] is None or qa["diam"] >= 530:
            continue
        ra = extract_attrs(r["replacement"])
        rows.append(
            {
                "query": r["query"],
                "replacement": r["replacement"],
                "diam": qa["diam"],
                "replacement_kind": ra["kind"],
                "ok": ra["kind"] == "бесшовная",
            }
        )

    df = pd.DataFrame(rows)
    n = len(df)
    ok = int(df["ok"].sum()) if n else 0
    share = ok / n * 100 if n else 0.0
    summary = {
        "year": 2023,
        "sheet": "НГП",
        "diam_limit_mm": 530,
        "n": n,
        "ok": ok,
        "share_pct": round(share, 2),
        "threshold_pct": THRESHOLD * 100,
        "passed": share >= THRESHOLD * 100,
        "non_bs_kinds": df.loc[~df["ok"], "replacement_kind"].value_counts(dropna=False).to_dict(),
    }
    (REPORTS / "rule_nomenclature.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# Проверка правила «электросварная НГП < 530 мм → бесшовная» (КП-2)",
        "",
        f"Пар 2023 г. (лист «НГП»), подпадающих под правило: **{n}**.",
        f"Эталонная замена бесшовная: **{ok}** ({share:.1f} %; порог ≥ 95 %).",
        f"Статус: **{'выполнен' if summary['passed'] else 'не выполнен'}**.",
        "",
        "| Эталонный тип замены | Пар |",
        "|---|---|",
    ]
    for kind, count in summary["non_bs_kinds"].items():
        lines.append(f"| {kind} | {count} |")
    lines += [
        "",
        "Исключения — случаи, где в истории замена оформлена обсадной трубой;",
        "в выборку КП-2 входят только листы НГП, поэтому они не учитываются.",
    ]
    (REPORTS / "rule_nomenclature.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"КП-2: {ok}/{n} = {share:.1f} % (порог 95 %) — {'OK' if summary['passed'] else 'FAIL'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
