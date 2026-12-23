"""Инференс синтетического dot-peen-распознавателя и оценка на реальных кадрах.

    .venv-gpu\\Scripts\\python.exe -X utf8 -m ocr.src.dot_peen_infer --eval

Модель: `models/ocr/dot_peen_rec.pt` (создаётся `ocr.src.dot_peen_train`).
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from common.paths import MODELS, RAW_OCR, REPORTS
from ocr.src.dot_peen_train import CHARS, CRNN, decode

WEIGHTS = MODELS / "ocr" / "dot_peen_rec.pt"
HEAT_RE = re.compile(r"20\d\d[-–]?[A-ZА-Я]?\d+")
SHEET_RE = re.compile(r"\b\d{1,9}\b")


def load_model(device: torch.device) -> CRNN:
    ckpt = torch.load(WEIGHTS, map_location=device)
    model = CRNN(len(CHARS) + 1).to(device)
    model.load_state_dict(ckpt["state"])
    model.eval()
    print("model CER (synthetic val):", round(ckpt.get("cer", -1), 3))
    return model


def predict(model: CRNN, img: np.ndarray, device: torch.device) -> str:
    x = torch.tensor(img.astype(np.float32) / 255.0, device=device)[None, None]
    with torch.no_grad():
        ids = model(x).argmax(2)[:, 0].cpu().tolist()
    return decode(ids)


def fields(text: str) -> tuple[str | None, str | None]:
    compact = text.replace(" ", "")
    m = HEAT_RE.search(compact)
    heat = m.group(0) if m else None
    if heat:
        rest = compact.replace(heat, " ")
    else:
        rest = compact
    m2 = SHEET_RE.search(rest)
    return heat, (m2.group(0) if m2 else None)


def variants(path: Path):
    im = Image.open(path).convert("L")
    for ang in (0, 90, 180, 270):
        r = np.array(im.rotate(ang, expand=True))
        h, w = r.shape
        crops = [r[int(h * 0.45):h, :], r[:int(h * 0.55), :]]
        for c in crops:
            if c.size == 0:
                continue
            yield cv2.resize(c, (512, 128))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", action="store_true", help="оценить на 300 кадрах ручной разметки")
    ap.add_argument("--file", help="один кадр (имя из data/raw/ocr)")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not WEIGHTS.is_file():
        raise SystemExit(f"Нет весов: {WEIGHTS}; сначала python -m ocr.src.dot_peen_train")
    model = load_model(device)

    if args.file:
        text = max((predict(model, v, device) for v in variants(RAW_OCR / args.file)), key=len)
        print("text:", text, "fields:", fields(text))
        return 0

    if not args.eval:
        raise SystemExit("укажите --file или --eval")

    with (REPORTS / "ocr_manual_review_300.csv").open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    heat_ok = sheet_ok = pair_ok = 0
    for i, row in enumerate(rows, 1):
        path = RAW_OCR / row["file"]
        best = ""
        for v in variants(path):
            t = predict(model, v, device)
            if len(t) > len(best):
                best = t
        h, s = fields(best)
        gh, gs = row["heat_from_name"], row["sheet_from_name"]
        heat_ok += int(h == gh)
        sheet_ok += int(s == gs)
        pair_ok += int(h == gh and s == gs)
        if i % 50 == 0:
            print(f"{i}/{len(rows)} pred={best!r} gt={gh}/{gs}", flush=True)
    n = len(rows)
    print(f"real frames: {n}; heat {heat_ok/n:.1%}; sheet {sheet_ok/n:.1%}; pair {pair_ok/n:.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
