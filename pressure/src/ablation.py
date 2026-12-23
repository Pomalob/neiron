"""Абляция «MVP по ТЗ» для прогноза давления.

ТЗ (п. 3.2) для MVP разрешает только входное/выходное давление и календарь:
    h, hour, dow, month,
    P_in/P_out: last, mean_1d, std_1d, lag_1d, lag_7d.
В основной модели используются ещё T_in, T_out, Tnv, E, 6p, GPAinwork,
Schema1/2 (47 признаков). Этот скрипт обучает те же семейства на MVP-наборе,
чтобы честно показать вклад дополнительных признаков.

    python -m pressure.src.ablation
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from common.paths import DATA_INTERIM, REPORTS, ensure
from pressure.src.data import STATIONS, TARGETS
from pressure.src.features import split_masks
from pressure.src.models import make_model, score

CACHE = DATA_INTERIM / "pressure_samples.pkl"
OUT_MD = REPORTS / "mvp_pressure.md"
OUT_JSON = REPORTS / "metrics_pressure_mvp.json"

CAL_MVP = ["h", "hour", "dow", "month"]
TARGET_MVP = ["last", "mean_1d", "std_1d", "lag_1d", "lag_7d"]
KINDS = ("hgb_mae", "lgbm")


def mvp_features(targets=TARGETS) -> list[str]:
    return CAL_MVP + [f"{t}_{f}" for t in targets for f in TARGET_MVP]


def fit_metrics(df: pd.DataFrame, station: str, target: str, kind: str, feats: list[str]) -> dict:
    masks = split_masks(df)
    measured = df[f"measured_{target}"] & df[f"y_{target}"].notna() & df[f"{target}_last"].notna()
    base = (df["station"] == station) & measured
    tr = df[base & masks["train"]]
    va = df[base & masks["val"]]
    te = df[base & masks["test"]]
    if len(tr) < 100 or len(va) < 20:
        return {}

    model = make_model(kind, seed=42)
    y_delta = tr[f"y_{target}"].to_numpy(float) - tr[f"{target}_last"].to_numpy(float)
    model.fit(tr[feats].to_numpy(float), y_delta)

    last = va[f"{target}_last"].to_numpy(float)
    pred_delta = model.predict(va[feats].to_numpy(float))
    best_alpha, best_mae = 1.0, np.inf
    for alpha in np.arange(0.0, 1.31, 0.05):
        cand = last + alpha * pred_delta
        m = float(np.mean(np.abs(va[f"y_{target}"].to_numpy(float) - cand)))
        if m < best_mae:
            best_alpha, best_mae = float(alpha), m

    result = {"alpha": best_alpha}
    for split, part in (("train", tr), ("val", va), ("test", te)):
        if len(part) == 0:
            continue
        p = part.copy()
        p["pred"] = p[f"{target}_last"].to_numpy(float) + best_alpha * model.predict(
            p[feats].to_numpy(float)
        )
        result[split] = score(p, target, "pred")

    naive = te.copy()
    naive["pred"] = naive[f"{target}_last"]
    result["naive"] = score(naive, target, "pred")
    result["gain_pct"] = (
        (result["naive"]["mae"] - result["test"]["mae"]) / result["naive"]["mae"] * 100
    )
    return result


def main() -> int:
    ensure(REPORTS)
    df = pd.read_pickle(CACHE)
    feats = [f for f in mvp_features() if f in df.columns]

    rows = []
    for station in STATIONS:
        for target in TARGETS:
            best = None
            for kind in KINDS:
                r = fit_metrics(df, station, target, kind, feats)
                if not r:
                    continue
                row = {"station": station, "target": target, "model": kind, **r}
                rows.append(row)
                if best is None or r["val"]["mae"] < best["val"]["mae"]:
                    best = row
            if best:
                print(
                    f"{station} {target}: {best['model']}, alpha={best['alpha']:.2f}, "
                    f"val MAE={best['val']['mae']:.3f}, test MAPE={best['test']['mape']:.2f} %, "
                    f"gain={best['gain_pct']:.1f} %"
                )

    all_rows = pd.DataFrame(rows)
    all_rows.to_csv(REPORTS / "metrics_pressure_mvp.csv", index=False, encoding="utf-8-sig")

    chosen = []
    for (station, target), g in all_rows.groupby(["station", "target"]):
        idx = g["val"].apply(lambda d: d["mae"]).idxmin()
        chosen.append(g.loc[idx])
    res = pd.DataFrame(chosen)

    summary = {
        "feature_set": "mvp",
        "features": feats,
        "n_features": len(feats),
        "test_mean_mape": float(res["test"].apply(lambda d: d["mape"]).mean()),
        "test_mean_mae_gain_pct": float(res["gain_pct"].mean()),
        "test_min_daily_share": float(res["test"].apply(lambda d: d["daily_mape_le5_share"]).min()),
        "val_mean_mape": float(res["val"].apply(lambda d: d["mape"]).mean()),
        "train_mean_mape": float(res["train"].apply(lambda d: d["mape"]).mean()),
    }
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Давление: абляция MVP-набора признаков (ТЗ п. 3.2)",
        "",
        f"Признаки ({len(feats)}): " + ", ".join(f"`{f}`" for f in feats) + ".",
        "",
        "| КС | Цель | Модель | α | MAPE train, % | MAPE val, % | MAPE test, % | Выигрыш MAE, % | Суток ≤5 %, % |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in res.iterrows():
        lines.append(
            f"| {r.station} | {r.target} | {r.model} | {r['alpha']:.2f} | "
            f"{r['train']['mape']:.2f} | {r['val']['mape']:.2f} | {r['test']['mape']:.2f} | "
            f"{r['gain_pct']:.1f} | {r['test']['daily_mape_le5_share']:.1f} |"
        )
    lines += [
        "",
        f"Средний MAPE на тесте: **{summary['test_mean_mape']:.2f} %** (цель ≤ 1,7 %).",
        f"Средний выигрыш MAE: **{summary['test_mean_mae_gain_pct']:.1f} %** (цель ≥ 10 %).",
        f"Минимальная доля суток с MAPE ≤ 5 %: **{summary['test_min_daily_share']:.1f} %** (цель ≥ 95 %).",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nMVP: MAPE {summary['test_mean_mape']:.2f} %, выигрыш {summary['test_mean_mae_gain_pct']:.1f} %, "
          f"суток мин {summary['test_min_daily_share']:.1f} %")
    print(f"Отчёт: {OUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
