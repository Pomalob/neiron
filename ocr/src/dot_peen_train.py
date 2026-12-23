"""Дообучение/обучение компактного CRNN на синтетической dot-peen-маркировке.

    .venv-gpu\\Scripts\\python.exe -X utf8 -m ocr.src.dot_peen_train --epochs 10

Веса сохраняются в ``models/ocr/dot_peen_rec.pt`` (в git не входят).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from common.paths import MODELS, ensure
from ocr.src.dot_peen_synth import DotPeenSynth

CHARS = "0123456789ВZV- "
CHAR2IDX = {c: i + 1 for i, c in enumerate(CHARS)}  # 0 — blank CTC
IDA2CHAR = {i + 1: c for i, c in enumerate(CHARS)}


def encode(text: str) -> list[int]:
    return [CHAR2IDX[c] for c in text if c in CHAR2IDX]


def decode(ids: list[int]) -> str:
    out = []
    prev = 0
    for i in ids:
        if i != 0 and i != prev:
            out.append(IDA2CHAR.get(i, ""))
        prev = i
    return "".join(out)


class CRNN(nn.Module):
    def __init__(self, n_classes: int):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 64)),
        )
        self.rnn = nn.LSTM(256, 128, 2, bidirectional=True, batch_first=False)
        self.head = nn.Linear(256, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.cnn(x).squeeze(2).permute(2, 0, 1)  # (T, B, C)
        r, _ = self.rnn(f)
        return self.head(r).log_softmax(2)


def batch(synth: DotPeenSynth, n: int, device: torch.device):
    xs, ys, lens = [], [], []
    for _ in range(n):
        img, text = synth.sample()
        xs.append(img.astype(np.float32) / 255.0)
        y = encode(text)
        ys.extend(y)
        lens.append(len(y))
    x = torch.tensor(np.stack(xs)[:, None], device=device)
    y = torch.tensor(ys, device=device, dtype=torch.long)
    return x, y, torch.tensor(lens, device=device)


def cer(a: str, b: str) -> float:
    if not b:
        return 0.0 if not a else 1.0
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            old = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
            prev = old
    return d[-1] / len(b)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")
    train = DotPeenSynth(seed=42)
    val = DotPeenSynth(seed=4242)
    model = CRNN(len(CHARS) + 1).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    best = 1.0
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for step in range(args.steps):
            x, y, lens = batch(train, args.batch, device)
            out = model(x)  # (T, B, C)
            t = torch.full((x.size(0),), out.size(0), dtype=torch.long, device=device)
            loss = ctc(out, y, t, lens)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            running += loss.item()

        model.eval()
        errs = []
        with torch.no_grad():
            for _ in range(40):
                x, y, lens = batch(val, 8, device)
                pred = model(x).argmax(2).permute(1, 0).cpu().numpy()
                flat = y.cpu().tolist()
                target = []
                pos = 0
                for n in lens.tolist():
                    target.append("".join(IDA2CHAR.get(i, "") for i in flat[pos:pos + n]))
                    pos += n
                for p, gt in zip(pred, target):
                    errs.append(cer(decode(list(p)), gt))
        mean_cer = float(np.mean(errs))
        print(f"epoch {epoch}/{args.epochs}: loss={running/args.steps:.3f} val_CER={mean_cer:.3f} {time.time()-t0:.0f}s", flush=True)
        if mean_cer < best:
            best = mean_cer
            ensure(MODELS / "ocr")
            torch.save({"state": model.state_dict(), "chars": CHARS, "cer": best}, MODELS / "ocr" / "dot_peen_rec.pt")

    print(f"best val CER: {best:.3f}; weights: {MODELS / 'ocr' / 'dot_peen_rec.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
