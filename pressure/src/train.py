"""Обучение моделей прогноза давления и выбор лучшей по валидации.

    python -m pressure.src.train
    python -m pressure.src.train --rebuild --kinds hgb mlp

Результат: модели в models/pressure, selection.json, отчёт
pressure/reports/training.md, записи в журнале экспериментов.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common.experiment import log_experiment
from common.logging_setup import setup_warning_log
from common.paths import DATA_INTERIM, MODELS, REPORTS, ensure
from pressure.src.data import STATIONS, TARGETS
from pressure.src.features import build_all, feature_names, mvp_feature_names, split_masks
from pressure.src.models import make_model, save_model, score, usable_features

CACHE = DATA_INTERIM / "pressure_samples.pkl"
MODEL_DIR = MODELS / "pressure"
SELECTION = MODEL_DIR / "selection.json"


def load_samples(rebuild: bool = False) -> pd.DataFrame:
    if CACHE.exists() and not rebuild:
        return pd.read_pickle(CACHE)
    print("Сборка выборки из сырых данных…")
    df = build_all(use_aux=True)
    ensure(DATA_INTERIM)
    df.to_pickle(CACHE)
    print(f"  строк: {len(df)}, плановых суток: {df['t0'].nunique()}")
    return df


def fit_one(df: pd.DataFrame, station: str, target: str, kind: str, feats: list[str], seed: int):
    masks = split_masks(df)
    base = df["station"] == station
    tr = df[base & masks["train"] & df[f"measured_{target}"] & df[f"y_{target}"].notna() & df[f"{target}_last"].notna()]
    va = df[base & masks["val"] & df[f"measured_{target}"] & df[f"y_{target}"].notna() & df[f"{target}_last"].notna()]
    if len(tr) < 100 or len(va) < 20:
        return None, None, None

    used = usable_features(tr, feats)
    model = make_model(kind, seed=seed)
    y_delta = tr[f"y_{target}"].to_numpy(float) - tr[f"{target}_last"].to_numpy(float)
    model.fit(tr[used].to_numpy(float), y_delta)

    pred_delta = model.predict(va[used].to_numpy(float))
    last = va[f"{target}_last"].to_numpy(float)

    # коэффициент сжатия прогноза к «последнему значению» подбирается на
    # валидации: для стабильных станций шум модели только вредит
    best_alpha, best_mae = 1.0, np.inf
    for alpha in np.arange(0.0, 1.31, 0.05):
        cand = last + alpha * pred_delta
        m = float(np.mean(np.abs(va[f"y_{target}"].to_numpy(float) - cand)))
        if m < best_mae:
            best_alpha, best_mae = float(alpha), m

    va = va.copy()
    va["pred"] = last + best_alpha * pred_delta
    metrics = score(va, target, "pred")
    return model, metrics, va, used, best_alpha


def main() -> int:
    setup_warning_log()
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true", help="пересобрать выборку из сырых файлов")
    ap.add_argument("--kinds", nargs="+", default=["hgb", "hgb_mae", "lgbm", "mlp", "linear"])
    ap.add_argument("--stations", nargs="+", default=list(STATIONS))
    ap.add_argument("--targets", nargs="+", default=list(TARGETS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--feature-set",
        choices=["mvp", "extended"],
        default="mvp",
        help="mvp — только P_in/P_out и календарь (ТЗ п. 3.2); extended — с дополнительными признаками",
    )
    args = ap.parse_args()

    df = load_samples(args.rebuild)
    if args.feature_set == "mvp":
        feats = [f for f in mvp_feature_names() if f in df.columns]
    else:
        feats = [f for f in feature_names(use_aux=True) if f in df.columns]
    print(f"Набор признаков: {args.feature_set} ({len(feats)})")

    ensure(MODEL_DIR, REPORTS)
    selection: dict = {}
    all_rows = []

    for station in args.stations:
        selection[station] = {}
        for target in args.targets:
            scores: dict[str, dict] = {}
            alphas: dict[str, float] = {}
            for kind in args.kinds:
                model, metrics, va, used, alpha = fit_one(df, station, target, kind, feats, args.seed)
                if model is None:
                    print(f"{station} {target}: мало данных для {kind}")
                    continue
                save_model(model, station, target, kind, used)
                scores[kind] = metrics
                alphas[kind] = alpha
                all_rows.append({"station": station, "target": target, "model": kind, **metrics})
                log_experiment(
                    "pressure",
                    f"{station}/{target}/{kind}",
                    params={
                        "features": len(feats),
                        "feature_set": args.feature_set,
                        "seed": args.seed,
                        "train_rows": int((split_masks(df)["train"] & (df["station"] == station) & df[f"measured_{target}"]).sum()),
                    },
                    metrics={k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()},
                    notes=f"валидация 01–08.2023; цель — отклонение от последнего значения",
                )

            # наивные ориентиры на тех же строках валидации
            masks = split_masks(df)
            va = df[
                (df["station"] == station)
                & masks["val"]
                & df[f"measured_{target}"]
                & df[f"y_{target}"].notna()
                & df[f"{target}_last"].notna()
            ].copy()
            if len(va):
                va["pred"] = va[f"{target}_last"]
                scores["naive"] = score(va, target, "pred")
                va["pred"] = va[f"{target}_lag_1d"]
                va2 = va[va[f"{target}_lag_1d"].notna()]
                if len(va2):
                    scores["seasonal"] = score(va2, target, "pred")

            candidates = {k: v for k, v in scores.items() if k in ("hgb", "hgb_mae", "lgbm", "mlp") and not np.isnan(v.get("mae", np.nan))}
            if candidates:
                best_kind = min(candidates, key=lambda k: candidates[k]["mae"])
            else:
                best_kind = min((k for k in scores if k in args.kinds), key=lambda k: scores[k]["mae"])
            selection[station][target] = {
                "kind": best_kind,
                "alpha": alphas.get(best_kind, 1.0),
                "val": scores[best_kind],
                "all_val": scores,
            }
            print(
                f"{station} {target}: выбрано {best_kind} (alpha={alphas.get(best_kind, 1.0):.2f}), "
                f"MAE={scores[best_kind]['mae']:.3f}, MAPE={scores[best_kind]['mape']:.2f}%"
            )

    SELECTION.write_text(json.dumps(selection, ensure_ascii=False, indent=2), encoding="utf-8")
    (MODEL_DIR / "feature_set.txt").write_text(args.feature_set + "\n", encoding="utf-8")

    table = pd.DataFrame(all_rows)
    (REPORTS / "train_metrics.json").write_text(
        json.dumps(selection, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = ["# Обучение моделей давления (валидация 01–08.2023)\n"]
    if len(table):
        pivot = table.pivot_table(index=["station", "target"], columns="model", values=["mae", "mape"])
        lines.append(pivot.round(3).to_markdown())
        lines.append("")
    lines.append("## Выбор модели\n")
    for station, per_target in selection.items():
        for target, info in per_target.items():
            v = info["val"]
            lines.append(
                f"- {station} / {target}: **{info['kind']}**, MAE {v['mae']:.3f}, "
                f"MAPE {v['mape']:.2f} %, суток с MAPE ≤ 5 %: {v['daily_mape_le5_share']:.0f} %"
            )
    (REPORTS / "training.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nОтчёт: {REPORTS / 'training.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
