"""EDA проекта «Поиск номенклатур»: отчёт nomenclature/reports/eda_nomenclature.md."""

from __future__ import annotations

import pandas as pd

from common.paths import REPORTS, ensure
from nomenclature.src.data import (
    SHEETS,
    YEARS,
    build_pairs,
    extract_attrs,
    load_all,
    load_sheet,
    split_variants,
)


def table(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False)


def main() -> int:
    ensure(REPORTS)
    raw = load_all()
    pairs = build_pairs(raw)

    lines = ["# EDA: поиск номенклатур\n", "## Файлы и листы\n"]
    rows = []
    for y in YEARS:
        for s in SHEETS:
            df = load_sheet(y, s)
            rows.append(
                {
                    "год": y,
                    "лист": s,
                    "строк": len(df),
                    "пустых замен": int(df["replacement"].isna().sum()),
                    "уникальных запросов": df["query"].nunique(),
                    "уникальных пар": df[["query", "replacement"]].drop_duplicates().shape[0],
                }
            )
    lines += [table(pd.DataFrame(rows)), ""]

    lines += ["## После разбора замен\n"]
    rows = []
    for y in YEARS:
        g = pairs[pairs["year"] == y]
        rows.append(
            {
                "год": y,
                "пар после разбора": len(g),
                "уникальных запросов": g["query_norm"].nunique(),
                "уникальных замен": g["replacement_norm"].nunique(),
                "вариантов на запрос (среднее)": round(len(g) / max(g["query_norm"].nunique(), 1), 2),
            }
        )
    lines += [table(pd.DataFrame(rows)), ""]

    # пересечение 2023 с 2022
    q22 = set(pairs[pairs["year"] == 2022]["query_norm"])
    q23 = set(pairs[pairs["year"] == 2023]["query_norm"])
    r22 = set(pairs[pairs["year"] == 2022]["replacement_norm"])
    p23 = pairs[pairs["year"] == 2023]
    unseen = p23[~p23["query_norm"].isin(q22)]
    lines += [
        "## Пересечение 2023 с 2022\n",
        f"- Уникальных запросов 2023: **{len(q23)}**, из них встречались в 2022: "
        f"**{len(q23 & q22)} ({len(q23 & q22) / len(q23) * 100:.0f} %)**.",
        f"- Пар 2023: **{len(p23)}**, из них замена уже встречалась в 2022: "
        f"**{p23['replacement_norm'].isin(r22).mean() * 100:.0f} %**; запрос не встречался: "
        f"**{len(unseen) / len(p23) * 100:.0f} %**.",
        "",
        "Вывод: подход «найти ближайший запрос в истории» упирается в потолок по новым "
        "запросам, нужен второй источник кандидатов — сборка по шаблонам ТУ.",
        "",
    ]

    # признаки
    lines += ["## Извлечение признаков\n"]
    attrs = pd.DataFrame([extract_attrs(q) for q in pairs["query"]])
    for col in attrs.columns:
        if attrs[col].dtype == bool:
            continue
        share = attrs[col].notna().mean() * 100
        lines.append(f"- `{col}`: заполнен у {share:.0f} % запросов")
    lines.append("")

    # примеры разбора
    lines += ["## Примеры разбора\n"]
    sample = pairs.sample(min(12, len(pairs)), random_state=1)
    rows = []
    for _, r in sample.iterrows():
        qa = extract_attrs(r["query"])
        ra = extract_attrs(r["replacement"])
        rows.append(
            {
                "запрос": r["query"][:70],
                "тип": qa["kind"],
                "D×S": f"{qa['diam']}×{qa['wall']}",
                "группа": qa["group"],
                "класс": qa["klass"],
                "ТУ/ГОСТ": qa["standard"],
                "замена": r["replacement"][:70],
            }
        )
    lines += [table(pd.DataFrame(rows)), ""]

    # сколько вариантов в ячейке
    counts = raw["replacement"].dropna().map(lambda x: len(split_variants(x))).value_counts().sort_index()
    lines += ["## Число вариантов в ячейке «Замены»\n", table(counts.rename_axis("вариантов").reset_index(name="ячеек")), ""]

    out = REPORTS / "eda_nomenclature.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Отчёт: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
