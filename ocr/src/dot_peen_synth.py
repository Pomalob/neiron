"""Синтетическая точечная ударная маркировка для дообучения OCR.

Генерирует строку вида ``2023-В107998 190300001``, превращает глифы в набор
точек (dot-peen) и накладывает на случайный фон из реальных кадров.

    python -m ocr.src.dot_peen_synth --count 10 --out data/interim/dot_peen_synth
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

from common.paths import RAW_OCR, ensure

FONT = r"C:\Windows\Fonts\arialbd.ttf"
HEATS = ["2023-В107998", "2023-Z32255", "2023-V30587"]
SHEETS = ["190300001", "190501001", "15", "16", "2", "777"]


def dot_text(text: str, size: int = 56) -> Image.Image:
    font = ImageFont.truetype(FONT, size)
    box = font.getbbox(text)
    w = max(1, box[2] - box[0] + 16)
    h = max(1, box[3] - box[1] + 16)
    mask = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(mask)
    d.text((8 - box[0], 8 - box[1]), text, font=font, fill=255)
    arr = np.array(mask)
    # каждые 3–4 пикселя превращаем в точку
    step = 3
    ys, xs = np.where(arr > 96)
    out = Image.new("L", (w, h), 0)
    od = ImageDraw.Draw(out)
    for y, x in zip(ys[::step], xs[::step]):
        if random.random() < 0.12:
            continue
        r = random.choice((1, 1, 2))
        v = random.randint(170, 255)
        od.ellipse((x - r, y - r, x + r, y + r), fill=v)
    return out.filter(ImageFilter.GaussianBlur(random.uniform(0.1, 0.7)))


_BACKGROUNDS: list[np.ndarray] | None = None


def _backgrounds() -> list[np.ndarray]:
    global _BACKGROUNDS
    if _BACKGROUNDS is None:
        from PIL import Image as PILImage

        loaded = []
        for p in RAW_OCR.glob("*.jpg"):
            try:
                loaded.append(np.array(PILImage.open(p).convert("L")))
            except Exception:
                continue
        _BACKGROUNDS = loaded
    return _BACKGROUNDS


def random_background() -> np.ndarray:
    img = random.choice(_backgrounds())
    h, w = img.shape
    y = random.randint(0, max(0, h - 360))
    x = random.randint(0, max(0, w - 640))
    crop = img[y:y + 360, x:x + 640]
    if crop.shape != (360, 640):
        crop = cv2.resize(crop, (640, 360))
    return crop


def render(text: str) -> tuple[np.ndarray, str]:
    bg = random_background()
    mark = dot_text(text)
    ang = random.uniform(-90, 90)
    mark = mark.rotate(ang, expand=True, resample=Image.BICUBIC)
    mw, mh = mark.size
    scale = random.uniform(0.45, 0.95)
    mw, mh = max(8, int(mw * scale)), max(8, int(mh * scale))
    fit = min(1.0, 620 / mw, 340 / mh)
    mw, mh = max(8, int(mw * fit)), max(8, int(mh * fit))
    mark = mark.resize((mw, mh))
    bw, bh = 640, 360
    x = random.randint(0, max(0, bw - mw))
    y = random.randint(0, max(0, bh - mh))
    ma = np.array(mark)
    alpha = ma.astype(np.float32) / 255.0 * random.uniform(0.45, 0.95)
    region = bg[y:y + mh, x:x + mw].astype(np.float32)
    region = region * (1 - alpha) + ma * alpha
    bg[y:y + mh, x:x + mw] = np.clip(region, 0, 255).astype(np.uint8)
    if random.random() < 0.3:
        bg = cv2.GaussianBlur(bg, (3, 3), 0)
    bg = cv2.convertScaleAbs(bg, alpha=random.uniform(0.7, 1.3), beta=random.randint(-25, 25))
    noise = np.random.normal(0, random.uniform(0, 8), bg.shape).astype(np.int16)
    bg = np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return cv2.resize(bg, (512, 128)), text


class DotPeenSynth:
    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)
        np.random.seed(seed)
        random.seed(seed)

    def sample(self) -> tuple[np.ndarray, str]:
        heat = self.rng.choice(HEATS)
        sheet = self.rng.choice(SHEETS)
        return render(f"{heat} {sheet}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--out", type=Path, default=Path("data/interim/dot_peen_synth"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    ensure(args.out)
    s = DotPeenSynth(args.seed)
    labels = []
    for i in range(args.count):
        img, text = s.sample()
        cv2.imwrite(str(args.out / f"{i:05d}.png"), img)
        labels.append(f"{i:05d}.png\t{text}")
    (args.out / "labels.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
    print(f"{args.count} images -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
