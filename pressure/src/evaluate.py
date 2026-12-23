"""Оценка на обучающей, валидационной и тестовой выборках.

    python -m pressure.src.evaluate

Тест — 10–12.2023, валидация — 01–08.2023, обучение — 2021–2022.
Сравнение с наивным прогнозом, сезонным ориентиром и ручным планом.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common.experiment import log_experiment
from common.paths import DATA_INTERIM, MODELS, REPORTS, ensure
from pressure.src.data import load_plan
from pressure.src.features import split_masks
from pressure.src.models import load_model, score

CACHE = DATA_INTERIM / "pressure_samples.pkl"
SELECTION = MODELS / "pressure" / "selection.json"


def add_predictions(df: pd.DataFrame, selection: dict) -> pd.DataFrame:
    df = df.copy()
    for station, per_target in selection.items():
        for target, info in per_target.items():
            bundle = load_model(station, target, info["kind"])
            m = df["station"] == station
            X = df.loc[m, bundle["features"]].to_numpy(float)
            alpha = info.get("alpha", 1.0)
            df.loc[m, f"pred_model_{target}"] = (
                df.loc[m, f"{target}_last"].to_numpy(float) + alpha * bundle["model"].predict(X)
            )
    return df


def main() -> int:
    ensure(REPORTS)
    df = pd.read_pickle(CACHE)
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    df = add_predictions(df, selection)
    masks = split_masks(df)

    rows = []
    daily_rows = []
    for station, per_target in selection.items():
        for target, info in per_target.items():
            base = (
                (df["station"] == station)
                & df[f"measured_{target}"]
                & df[f"y_{target}"].notna()
                & df[f"{target}_last"].notna()
            )
            sc = {}
            for split in ("train", "val", "test"):
                g = df[base & masks[split]].copy()
                g["target"] = target
                g["pred_model"] = g[f"pred_model_{target}"]
                sc[split] = score(g, target, "pred_model")

            val = df[base & masks["val"]]
            resid = (val[f"y_{target}"] - val[f"pred_model_{target}"]).dropna()
            lo = float(np.quantile(resid, 0.10))
            hi = float(np.quantile(resid, 0.90))
            gtest = df[base & masks["test"]]
            cov_lo = gtest[f"pred_model_{target}"] + lo
            cov_hi = gtest[f"pred_model_{target}"] + hi
            interval_coverage = float(
                ((gtest[f"y_{target}"] >= cov_lo) & (gtest[f"y_{target}"] <= cov_hi)).mean()
            )

            g = df[base & masks["test"]].copy()
            g["target"] = target
            g["pred_model"] = g[f"pred_model_{target}"]
            g["pred_naive"] = g[f"{target}_last"]
            naive = score(g, target, "pred_naive")
            gs = g[g[f"{target}_lag_1d"].notna()]
            seasonal = score(gs, target, f"{target}_lag_1d")

            plan = load_plan("P_in" if target == "P_in" else "P_out")
            plan = plan[
                (plan["station"] == station)
                & (plan["dt"] >= "2023-10-01")
                & (plan["dt"] <= "2023-12-31 23:59")
            ]
            gp = g.merge(plan[["dt", "plan"]], left_on="target_time", right_on="dt", how="left")
            gp_ok = gp.dropna(subset=["plan"])
            plan_mape = (
                float(np.mean(np.abs((gp_ok["y_" + target] - gp_ok["plan"]) / gp_ok["y_" + target]) * 100))
                if len(gp_ok)
                else float("nan")
            )

            rows.append(
                {
                    "station": station,
                    "target": target,
                    "model": info["kind"],
                    "alpha": info.get("alpha", 1.0),
                    "train_mae": sc["train"]["mae"],
                    "train_mape": sc["train"]["mape"],
                    "val_mae": sc["val"]["mae"],
                    "val_mape": sc["val"]["mape"],
                    "test_n": sc["test"]["n"],
                    "test_mae": sc["test"]["mae"],
                    "test_mape": sc["test"]["mape"],
                    "test_r2": sc["test"]["r2"],
                    "test_daily_share": sc["test"]["daily_mape_le5_share"],
                    "naive_mae": naive["mae"],
                    "naive_mape": naive["mape"],
                    "seasonal_mape": seasonal["mape"],
                    "mae_gain_pct": (naive["mae"] - sc["test"]["mae"]) / naive["mae"] * 100,
                    "plan_mape": plan_mape,
                    "interval_coverage": interval_coverage,
                }
            )

            g["pe"] = np.abs((g[f"y_{target}"] - g["pred_model"]) / g[f"y_{target}"]) * 100
            g["daily_mape"] = g.groupby("date")["pe"].transform("mean")
            daily_rows.append(g[["station", "target", "date", "daily_mape", "pred_model", "y_" + target]])

    res = pd.DataFrame(rows)
    res.to_csv(REPORTS / "metrics_pressure_test.csv", index=False, encoding="utf-8-sig")
    pd.concat(daily_rows).to_csv(REPORTS / "pressure_daily_mape.csv", index=False, encoding="utf-8-sig")

    summary = {
        "test_mean_mape": float(res["test_mape"].mean()),
        "test_mean_mae_gain_pct": float(res["mae_gain_pct"].mean()),
        "test_mae_gain_pct_P_in": float(res.loc[res["target"] == "P_in", "mae_gain_pct"].mean()),
        "test_mae_gain_pct_P_out": float(res.loc[res["target"] == "P_out", "mae_gain_pct"].mean()),
        "test_min_daily_share": float(res["test_daily_share"].min()),
        "test_mean_naive_mape": float(res["naive_mape"].mean()),
        "train_mean_mape": float(res["train_mape"].mean()),
        "val_mean_mape": float(res["val_mape"].mean()),
        "test_interval_coverage": float(res["interval_coverage"].mean()),
    }
    log_experiment(
        "pressure",
        "test_2023Q4",
        params={"period": "2023-10..2023-12", "models": res["model"].unique().tolist()},
        metrics={k: round(v, 4) for k, v in summary.items()},
        notes="отложенный тест; сравнение с наивным прогнозом и ручным планом",
    )

    lines = [
        "# Прогноз давления: метрики на train / val / test\n",
        "| КС | Цель | Модель | alpha | MAPE train, % | MAPE val, % | MAPE test, % | MAE test | R² test | Суток ≤5 %, % | MAE наивного | Выигрыш MAE, % | MAPE плана, % |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in res.iterrows():
        plan = "" if np.isnan(r.plan_mape) else f"{r.plan_mape:.2f}"
        lines.append(
            f"| {r.station} | {r.target} | {r.model} | {r.alpha:.2f} | {r.train_mape:.2f} | {r.val_mape:.2f} | "
            f"{r.test_mape:.2f} | {r.test_mae:.3f} | {r.test_r2:.3f} | {r.test_daily_share:.1f} | "
            f"{r.naive_mae:.3f} | {r.mae_gain_pct:.1f} | {plan} |"
        )
    lines += [
        "",
        f"Средний MAPE на тесте: **{summary['test_mean_mape']:.2f} %** (цель ≤ 1,7 %).",
        f"Средний выигрыш MAE относительно наивного прогноза: **{summary['test_mean_mae_gain_pct']:.1f} %** (цель ≥ 10 %); "
        f"по целям: P_in — {summary['test_mae_gain_pct_P_in']:.1f} %, P_out — {summary['test_mae_gain_pct_P_out']:.1f} %.",
        f"Минимальная доля суток с MAPE ≤ 5 %: **{summary['test_min_daily_share']:.1f} %** (цель ≥ 95 %).",
        f"Покрытие 80 %-го интервала на тесте: **{summary['test_interval_coverage'] * 100:.1f} %** (цель 75–85 %); границы интервала рассчитаны по остаткам валидации (10-й и 90-й перцентили).",
        "",
        "Ручной план сравнивается только там, где он заполнен: на КС-17 в IV квартале план отсутствует, "
        "на КС-15 и КС-16 заполнен у 14–16 % часов.",
    ]
    (REPORTS / "test_pressure.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (REPORTS / "metrics_pressure_test.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(res.round(3).to_string(index=False))
    print(
        f"\nMAPE train/val/test: {summary['train_mean_mape']:.2f} / {summary['val_mean_mape']:.2f} / "
        f"{summary['test_mean_mape']:.2f} %; выигрыш MAE {summary['test_mean_mae_gain_pct']:.1f} %; "
        f"суток ≤5 % мин {summary['test_min_daily_share']:.1f} %"
    )
    print(f"Отчёт: {REPORTS / 'test_pressure.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
