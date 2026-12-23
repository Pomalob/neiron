"""Синтетические кадры для проверки пайплайна OCR (не для оценки качества).

Рисует непрерывную (не точечную) маркировку на сером фоне и накладывает
сетку точек, имитирующую ударный шрифт. Нужен, чтобы проверить endpoint
веб-приложения и связку «предобработка → OCR → регулярные выражения».

Два примера:
    В-формат: 9-значный лист (PaddleOCR часто теряет ноль — корректный review);
    Z-формат: 2-значный лист (обычно читается полностью).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT = Path("data/interim/ocr_demo")
TEXTS = {
    "demo_2023-В108415.jpg": "Плавка №2023-В108415 Лист №190402000",
    "demo_2023-Z32255.jpg": "Плавка №2023-Z32255 Лист №15",
}


def render(text: str, path: Path) -> None:
    width, height = 1280, 720
    img = Image.new("L", (width, height), 86)
    draw = ImageDraw.Draw(img)

    font_path = Path(r"C:\Windows\Fonts\arialbd.ttf")
    if not font_path.exists():
        font_path = Path(r"C:\Windows\Fonts\arial.ttf")
    font = ImageFont.truetype(str(font_path), 64)

    box = draw.textbbox((0, 0), text, font=font)
    tw, th = box[2] - box[0], box[3] - box[1]
    x, y = (width - tw) // 2, (height - th) // 2
    draw.text((x, y), text, fill=225, font=font)

    arr = np.asarray(img).astype(np.float32)
    # сетка точек 3×3: оставляем яркость только в узлах
    yy, xx = np.mgrid[0:height, 0:width]
    dot = ((xx % 3 == 0) & (yy % 3 == 0)).astype(np.float32)
    arr = 86 + (arr - 86) * dot
    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(0.6)
    )
    out.save(path, quality=92)
    print(path)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in TEXTS.items():
        render(text, OUT / name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
