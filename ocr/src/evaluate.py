"""Оценка OCR на тестовой выборке (разбиение по плавкам).

    python -m ocr.src.evaluate --engine easyocr --limit 200
    python -m ocr.src.evaluate --engine paddleocr --limit 100

Порог уверенности подбирается на валидации так, чтобы доля ложных
результатов среди принятых автоматически не превышала 1 % (ТЗ, п. 1.3).
Затем порог применяется к тесту.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common.experiment import log_experiment
from common.paths import DATA_INTERIM, REPORTS, ensure
from ocr.src.data import read_index, split_masks
from ocr.src.fields import Fields, parse_fields

CACHE_DIR = DATA_INTERIM / "ocr_preds"


def load_engine(name: str):
    if name == "easyocr":
        from ocr.src.engine import EasyOcrEngine

        return EasyOcrEngine()
    if name == "paddleocr":
        from ocr.src.engine import PaddleOcrEngine

        return PaddleOcrEngine()
    if name == "paddleocr_mobile":
        from ocr.src.engine import PaddleOcrEngine

        return PaddleOcrEngine(mobile=True)
    raise ValueError(name)


def predict(engine, df: pd.DataFrame, tag: str, limit: int | None = None, flip: bool = False) -> pd.DataFrame:
    """Прогнать OCR по кадрам с кэшем: повторный запуск не пересчитывает."""
    ensure(CACHE_DIR)
    cache = CACHE_DIR / f"{tag}.jsonl"
    done: dict[str, dict] = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["file"]] = rec
    todo = df[~df["file"].isin(done)]
    if limit is not None:
        # limit — желаемое ИТОГОВОЕ число кадров в кэше, а не число новых прогонов
        todo = todo.head(max(0, limit - len(done)))
    if len(todo):
        from ocr.src.engine import read_image

        with cache.open("a", encoding="utf-8") as f:
            for i, (_, row) in enumerate(todo.iterrows(), 1):
                t0 = time.time()
                try:
                    items, angle = read_image(engine, row["path"], try_flip=flip)
                    fields = parse_fields(items, image_w=1280)
                    rec = {
                        "file": row["file"],
                        "heat": fields.heat,
                        "sheet": fields.sheet,
                        "fmt": fields.fmt,
                        "confidence": fields.confidence,
                        "status": fields.status,
                        "reason": fields.reason,
                        "angle": angle,
                        "seconds": time.time() - t0,
                        "raw": [{"text": it.text, "conf": it.conf, "box": it.box} for it in items],
                    }
                except Exception as exc:  # ошибка кадра не должна ронять прогон
                    rec = {
                        "file": row["file"],
                        "heat": None,
                        "sheet": None,
                        "fmt": None,
                        "confidence": 0.0,
                        "status": "error",
                        "reason": f"{type(exc).__name__}: {exc}",
                        "angle": None,
                        "seconds": time.time() - t0,
                        "raw": [],
                    }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                if i % 20 == 0:
                    print(f"  {i}/{len(todo)}…", flush=True)
    rows = []
    for line in cache.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return pd.DataFrame(rows)


def metrics(g: pd.DataFrame, threshold: float) -> dict:
    g = g.copy()
    g["accepted"] = (g["status"] == "ok") & (g["confidence"] >= threshold)
    g["heat_ok"] = g["heat"] == g["heat_gt"]
    g["sheet_ok"] = g["sheet"] == g["sheet_gt"]
    g["pair_ok"] = g["heat_ok"] & g["sheet_ok"]
    acc = g["accepted"]
    n_acc = int(acc.sum())
    false = int((acc & ~g["pair_ok"]).sum())
    return {
        "n": len(g),
        "heat_acc": float(g["heat_ok"].mean()),
        "sheet_acc": float(g["sheet_ok"].mean()),
        "pair_acc": float(g["pair_ok"].mean()),
        "review_share": float(1 - acc.mean()),
        "accepted": n_acc,
        "false_rate": float(false / n_acc) if n_acc else None,
        "mean_seconds": float(g["seconds"].mean()),
    }


def pick_threshold(g: pd.DataFrame) -> float:
    """Порог: ложных ≤ 1 %, затем минимальная доля ручной проверки.

    ТЗ п. 1.3: если ни один порог не обеспечивает ≤ 1 % ложных, система
    обязана отправить на ручную проверку все кадры. Возвращаем 1.0 — порог
    не снижается и «неудобные» результаты не удаляются.
    """
    best = None
    for t in np.arange(0.0, 1.001, 0.01):
        m = metrics(g, float(t))
        if m["accepted"] == 0:
            continue
        if m["false_rate"] <= 0.01:
            key = (m["review_share"], -m["accepted"])
            if best is None or key < best[0]:
                best = (key, float(t), m)
    if best is None:
        return 1.0
    return best[1]


def stratified_sample(df: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    """Подвыборка с сохранением пропорций форматов (В / Z / V).

    Порядок файлов в каталоге не случаен, поэтому `head(n)` даёт смещённую
    выборку (например, без формата Z). Здесь формат — страта, внутри страты
    кадры выбираются равномерно по плавкам.
    """
    if n >= len(df):
        return df
    rng = np.random.default_rng(seed)
    counts = df["series"].value_counts()
    alloc = {s: max(1, int(round(n * counts[s] / len(df)))) for s in counts.index}
    while sum(alloc.values()) > n:
        s = max(alloc, key=alloc.get)
        alloc[s] -= 1
    while sum(alloc.values()) < n:
        s = max(counts.index, key=lambda k: counts[k] / alloc[k])
        alloc[s] += 1

    parts = []
    for s, k in alloc.items():
        g = df[df["series"] == s]
        heats = g["heat"].drop_duplicates().to_numpy()
        rng.shuffle(heats)
        picked = []
        for h in heats:
            if len(picked) >= k:
                break
            part = g[g["heat"] == h]
            picked.append(part.iloc[[int(rng.integers(len(part)))]])
        if picked:
            parts.append(pd.concat(picked))
    return pd.concat(parts).drop_duplicates("file").head(n)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="easyocr", choices=["easyocr", "paddleocr", "paddleocr_mobile"])
    ap.add_argument("--limit", type=int, default=None, help="сколько кадров теста обработать (по умолчанию — весь тест)")
    ap.add_argument("--val-limit", type=int, default=None, help="сколько кадров валидации (по умолчанию — вся валидация)")
    ap.add_argument("--flip", action="store_true", help="пробовать и перевёрнутый кадр (ФТ-3)")
    ap.add_argument("--stratified", action="store_true", help="стратифицировать тест по форматам при --limit")
    ap.add_argument(
        "--device",
        default=None,
        help="устройство инференса: cpu (по умолчанию) или gpu/gpu:0 (CUDA); "
             "для GPU результаты пишутся с суффиксом _gpu",
    )
    args = ap.parse_args()

    device = (args.device or os.environ.get("NEIRON_OCR_DEVICE") or "cpu").strip().lower()
    if device not in ("cpu", "gpu", "gpu:0"):
        raise SystemExit(f"Неизвестное устройство {device!r}: допустимы cpu, gpu, gpu:0")
    os.environ["NEIRON_OCR_DEVICE"] = device
    is_gpu = device.startswith("gpu")
    suffix = "_gpu" if is_gpu else ""

    ensure(REPORTS)
    df = read_index()
    masks = split_masks(df)
    df["split"] = np.select(
        [masks["train"], masks["val"], masks["test"]], ["train", "val", "test"], default=""
    )
    engine = load_engine(args.engine)

    val = predict(
        engine,
        df[df["split"] == "val"],
        f"{args.engine}_val{suffix}" if args.val_limit is not None else f"{args.engine}_val_full{suffix}",
        args.val_limit,
        args.flip,
    )
    test_df = df[df["split"] == "test"]
    if args.limit is None:
        # КП-1: метрики на всей тестовой выборке (15 % плавок)
        tag = f"{args.engine}_test_full{suffix}"
    elif args.stratified:
        test_df = stratified_sample(test_df, args.limit)
        tag = f"{args.engine}_test_strat{suffix}"
    else:
        tag = f"{args.engine}_test{suffix}"
    test = predict(engine, test_df, tag, args.limit, args.flip)

    def add_gt(part: pd.DataFrame, src: pd.DataFrame) -> pd.DataFrame:
        gt = src.set_index("file")[["heat", "sheet", "series"]].rename(
            columns={"heat": "heat_gt", "sheet": "sheet_gt"}
        )
        return part.join(gt, on="file")

    val, test = add_gt(val, df), add_gt(test, df)
    thr = pick_threshold(val)
    mv, mt = metrics(val, thr), metrics(test, thr)

    # по форматам
    by_fmt = []
    for fmt, g in test.groupby("series"):
        m = metrics(g, thr)
        by_fmt.append({"format": fmt, **{k: m[k] for k in ("n", "heat_acc", "sheet_acc", "pair_acc", "review_share", "false_rate")}})

    test = test.copy()
    test["accepted"] = (test["status"] == "ok") & (test["confidence"] >= thr)
    test["pair_ok"] = (test["heat"] == test["heat_gt"]) & (test["sheet"] == test["sheet_gt"])
    errors = test[(~test["pair_ok"]) & test["accepted"]].copy()
    errors[["file", "heat_gt", "sheet_gt", "heat", "sheet", "confidence", "reason"]].to_csv(
        REPORTS / f"errors_ocr_{args.engine}{suffix}.csv", index=False, encoding="utf-8-sig"
    )

    summary = {
        "engine": args.engine,
        "device": device,
        "threshold": thr,
        "val": mv,
        "test": mt,
        "by_format": by_fmt,
    }
    def fmt_fr(value) -> str:
        return "—" if value is None else f"{value * 100:.2f} %"

    (REPORTS / f"metrics_ocr_{args.engine}{suffix}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    log_experiment(
        "ocr",
        f"test/{args.engine}{suffix}",
        params={"threshold": thr, "limit": args.limit, "flip": args.flip, "device": device},
        metrics={k: round(v, 4) for k, v in mt.items() if isinstance(v, float)},
        notes="тест по плавкам; порог выбран на валидации по доле ложных ≤ 1 %",
    )

    lines = [
        f"# OCR: {args.engine} ({device}), тест по плавкам\n",
        f"Порог уверенности (по валидации): **{thr:.2f}**.\n",
        "| Выборка | Кадров | Плавка | Лист | Пара | Ручная проверка | Ложных среди принятых | Время, с |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, m in (("val", mv), ("test", mt)):
        lines.append(
            f"| {name} | {m['n']} | {m['heat_acc'] * 100:.1f} % | {m['sheet_acc'] * 100:.1f} % | "
            f"{m['pair_acc'] * 100:.1f} % | {m['review_share'] * 100:.1f} % | "
            f"{fmt_fr(m['false_rate'])} | {m['mean_seconds']:.2f} |"
        )
    lines += ["", "## По форматам (тест)\n", "| Формат | Кадров | Плавка | Лист | Пара | Проверка | Ложных |", "|---|---|---|---|---|---|---|"]
    for r in by_fmt:
        lines.append(
            f"| {r['format']} | {r['n']} | {r['heat_acc'] * 100:.1f} % | {r['sheet_acc'] * 100:.1f} % | "
            f"{r['pair_acc'] * 100:.1f} % | {r['review_share'] * 100:.1f} % | {fmt_fr(r['false_rate'])} |"
        )
    lines += [
        "",
        "Цели ТЗ: плавка ≥ 90 %, лист ≥ 85 %, пара ≥ 80 %, проверка ≤ 30 %, ложных ≤ 1 %.",
        "",
        f"Ошибки принятых автоматически: `reports/errors_ocr_{args.engine}{suffix}.csv`.",
    ]
    (REPORTS / f"test_ocr_{args.engine}{suffix}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
