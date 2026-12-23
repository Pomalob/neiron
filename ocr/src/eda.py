"""EDA проекта «Считывание маркировки».

    python -m ocr.src.eda

Пишет reports/eda_ocr.md и сетку примеров в reports/figures/ocr_samples.png.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from common.paths import FIGURES, REPORTS, ensure
from ocr.src.data import HEAT_DIGITS, read_index, split_masks


def image_stats(path: str) -> dict:
    with Image.open(path) as im:
        gray = np.asarray(im.convert("L"), dtype=np.float32)
        w, h = im.size
    # резкость: дисперсия лапласиана (края пунктирной маркировки)
    lap = (
        -4 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return {
        "width": w,
        "height": h,
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "sharpness": float(lap.var()),
    }


def sample_grid(df: pd.DataFrame, out) -> None:
    picks = []
    # по одному примеру каждого формата плавки
    for series in ("В", "Z", "V"):
        part = df[df["series"] == series]
        if len(part):
            picks.append(part.iloc[len(part) // 2])
    rest = df.drop(index=[p.name for p in picks])
    if len(rest):
        picks += [rest.iloc[i] for i in np.linspace(0, len(rest) - 1, max(0, 6 - len(picks))).astype(int)]
    picks = picks[:6]

    tile_w, tile_h = 480, 270
    cols, rows = 2, 3
    canvas = Image.new("RGB", (cols * tile_w, rows * tile_h), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (_, r) in enumerate(zip(range(len(picks)), picks)):
        with Image.open(r["path"]) as im:
            im = im.convert("RGB").resize((tile_w, tile_h))
        x, y = (i % cols) * tile_w, (i // cols) * tile_h
        canvas.paste(im, (x, y))
        draw.rectangle([x, y + tile_h - 42, x + tile_w, y + tile_h], fill="black")
        draw.text((x + 6, y + tile_h - 36), f"{r['heat']}  лист {r['sheet']}", fill="white")
    canvas.save(out)


def main() -> int:
    ensure(REPORTS, FIGURES)
    df = read_index()
    if df.empty:
        print("нет изображений в data/raw/ocr")
        return 1

    stats = pd.DataFrame([image_stats(p) for p in df["path"]])
    df = pd.concat([df, stats], axis=1)
    masks = split_masks(df)

    lines = ["# EDA: считывание маркировки\n", "## Набор\n"]
    lines += [
        f"- Изображений: **{len(df)}**, уникальных плавок: **{df['group'].nunique()}**, "
        f"уникальных труб: **{df['pipe'].nunique()}**.",
        f"- Размер кадров: {df['width'].min()}×{df['height'].min()} … "
        f"{df['width'].max()}×{df['height'].max()} (камера ГД42, фиксированный ракурс).",
        f"- Форматы плавки: " + ", ".join(
            f"{k} — {v}" for k, v in df["series"].value_counts().items()
        ) + ".",
        f"- Год в номере плавки: " + ", ".join(
            f"{k} — {v}" for k, v in df["year"].value_counts().items()
        ) + ".",
        "",
    ]

    lines += ["## Форматы полей\n"]
    rows = []
    for series, part in df.groupby("series"):
        rows.append(
            {
                "серия": series,
                "длина номера плавки": f"{part['heat_len'].min()}–{part['heat_len'].max()}",
                "цифр после серии": f"{part['digits'].str.len().min()}–{part['digits'].str.len().max()}",
                "длина листа": f"{part['sheet_len'].min()}–{part['sheet_len'].max()}",
                "кадров": len(part),
            }
        )
    lines += [pd.DataFrame(rows).to_markdown(index=False), ""]
    lines += [
        "Ожидаемые длины цифровой части: "
        + ", ".join(f"{k} — {v}" for k, v in HEAT_DIGITS.items())
        + ". Лист — 1–2 цифры у серий Z/V и 9 цифр у серии В.",
        "",
    ]

    lines += ["## Распределение кадров по плавкам\n"]
    per_heat = df.groupby("group").size()
    lines += [
        pd.DataFrame(
            [
                {"показатель": "плавок", "значение": len(per_heat)},
                {"показатель": "кадров на плавку, медиана", "значение": int(per_heat.median())},
                {"показатель": "кадров на плавку, максимум", "значение": int(per_heat.max())},
                {"показатель": "плавок с 1 кадром", "значение": int((per_heat == 1).sum())},
            ]
        ).to_markdown(index=False),
        "",
        "Кадры одной плавки почти дублируют друг друга, поэтому разбиение — "
        "групповое по плавке. Иначе одна и та же плавка попадает и в train, и в test.",
        "",
    ]

    # групповое разбиение
    lines += ["## Разбиение по плавкам (5 фолдов, test = фолд 0)\n"]
    rows = []
    for split, m in masks.items():
        part = df[m]
        rows.append(
            {
                "выборка": split,
                "кадров": len(part),
                "плавок": part["group"].nunique(),
                "форматы": ", ".join(sorted(part["series"].unique())),
            }
        )
    lines += [pd.DataFrame(rows).to_markdown(index=False), ""]

    lines += ["## Качество съёмки\n"]
    lines += [
        pd.DataFrame(
            [
                {
                    "признак": name,
                    "мин": round(df[col].min(), 2),
                    "медиана": round(df[col].median(), 2),
                    "макс": round(df[col].max(), 2),
                }
                for name, col in (
                    ("яркость", "brightness"),
                    ("контраст (std)", "contrast"),
                    ("резкость (var Laplacian)", "sharpness"),
                )
            ]
        ).to_markdown(index=False),
        "",
        "Маркировка — пунктирная ударная, низкий контраст, текст повёрнут на 30–90°. "
        "Простой OCR «как есть» не сработает: нужна предобработка (кроп центра, "
        "повышение контраста, поворот) либо детектор текста.",
        "",
    ]

    out_fig = FIGURES / "ocr_samples.png"
    sample_grid(df, out_fig)
    lines += [f"Примеры кадров: `{out_fig.relative_to(REPORTS.parent)}`.", ""]

    out = REPORTS / "eda_ocr.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    (REPORTS / "ocr_index.csv").write_text(df.drop(columns=["path"]).to_csv(index=False), encoding="utf-8-sig")
    print(f"Отчёт: {out}")
    print(df[["series", "sheet_len"]].value_counts().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
