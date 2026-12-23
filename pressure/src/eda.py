"""Разведочный анализ данных КС: отчёт pressure/reports/eda_pressure.md.

    python -m pressure.src.eda
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from common.metrics import mae, mape
from common.paths import FIGURES, REPORTS, ensure
from pressure.src.data import (
    STATIONS,
    TARGETS,
    coverage,
    describe_raw,
    load_all_stations,
    load_plan,
    load_station_raw,
)


def fmt_table(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except Exception:
        return df.to_string(index=False)


def main() -> int:
    ensure(REPORTS, FIGURES)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lines = ["# EDA: прогноз давления КС\n"]

    raw = describe_raw()
    lines += ["## Сырые файлы\n", fmt_table(raw.round(3)), ""]

    stations = load_all_stations()

    lines += ["## Пропуски и покрытие столбцов\n"]
    for s, df in stations.items():
        cov = coverage(df)
        cov = cov[cov["share"] < 0.999]
        lines.append(f"### {s}\n")
        lines.append(fmt_table(cov) if len(cov) else "все столбцы заполнены")
        lines.append("")
        zero = {t: int((df[t] == 0).sum()) for t in TARGETS}
        lines.append(f"Нулевых значений: {zero}\n")

    # такт и пропуски по времени
    lines += ["## Такт и пропуски времени\n"]
    rows = []
    for s in STATIONS:
        df = load_station_raw(s)
        diffs = pd.Series(np.diff(df.index.values)).dt.total_seconds() / 3600
        rows.append(
            {
                "station": s,
                "записей": len(df),
                "такт, ч (медиана)": float(np.median(diffs)),
                "макс. разрыв, ч": float(diffs.max()),
                "пропущено меток (ожидалось 12/сут)": int(
                    (df.index.max() - df.index.min()).total_seconds() / 3600 / 2 + 1 - len(df)
                ),
            }
        )
    lines += [fmt_table(pd.DataFrame(rows)), ""]

    # сезонность и суточный профиль
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    for ax, s in zip(axes, STATIONS):
        df = stations[s].loc["2023-06-01":"2023-06-15"]
        ax.plot(df.index, df["P_in"], label="P_in", lw=1)
        ax.plot(df.index, df["P_out"], label="P_out", lw=1)
        ax.set_title(s)
        ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "pressure_timeseries_2023-06.png", dpi=140)
    plt.close(fig)

    hourly = (
        pd.concat([stations[s][["P_in", "P_out"]].assign(station=s) for s in STATIONS])
        .assign(hour=lambda d: d.index.hour)
        .groupby(["hour", "station"])[["P_in", "P_out"]]
        .mean()
        .reset_index()
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, t in zip(axes, TARGETS):
        for s in STATIONS:
            g = hourly[hourly["station"] == s]
            ax.plot(g["hour"], g[t], label=s)
        ax.set_title(f"Средний суточный профиль {t}")
        ax.set_xlabel("час")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "pressure_daily_profile.png", dpi=140)
    plt.close(fig)

    # ручной план
    lines += ["## Ручной план и факт\n"]
    for kind, target in (("P_in", "P_in"), ("P_out", "P_out")):
        plan = load_plan(kind)
        q4 = plan[(plan["dt"] >= "2023-10-01") & (plan["dt"] <= "2023-12-31 23:59")]
        rows = []
        for s in STATIONS:
            g = q4[q4["station"] == s]
            filled = g["plan"].notna().mean() * 100
            ok = g.dropna(subset=["plan", "fact"])
            rows.append(
                {
                    "station": s,
                    "строк Q4": len(g),
                    "план заполнен, %": round(filled, 1),
                    "MAPE плана, %": round(mape(ok["fact"], ok["plan"]), 3) if len(ok) else np.nan,
                }
            )
        lines += [f"### {target}\n", fmt_table(pd.DataFrame(rows)), ""]

    # наивные ориентиры на Q4.2023
    lines += [
        "## Наивные ориентиры на Q4.2023\n",
        "Два разных ориентира, чтобы не смешивать определения:\n",
        "- **1 шаг (2 ч)** — значение предыдущего замера, инерция на один такт;",
        "- **сутки (ТЗ п. 1.3)** — «давление в течение суток равно последнему "
        "замеру перед 00:00», именно с ним сравнивается модель в КП-1.\n",
    ]
    rows = []
    for s in STATIONS:
        df = stations[s]
        q4 = df[(df.index >= "2023-10-01") & (df.index <= "2023-12-31 23:59")]
        for t in TARGETS:
            s_ = q4[t]
            mask = q4[f"measured_{t}"] & s_.notna()
            pred_step = s_.ffill().shift(1)
            g = pd.DataFrame({"y": s_[mask], "p": pred_step[mask]}).dropna()
            rows.append(
                {
                    "station": s,
                    "target": t,
                    "ориентир": "1 шаг (2 ч)",
                    "n": len(g),
                    "MAPE, %": round(mape(g["y"], g["p"]), 3),
                    "MAE": round(mae(g["y"], g["p"]), 3),
                }
            )
            pairs = []
            for day, grp in s_.groupby(s_.index.normalize()):
                prev = s_[s_.index < day].dropna()
                if prev.empty:
                    continue
                last = prev.iloc[-1]
                m = q4.loc[grp.index, f"measured_{t}"] & grp.notna()
                pairs.extend((float(y), float(last)) for y in grp[m].to_numpy())
            if pairs:
                y, p = map(np.array, zip(*pairs))
                rows.append(
                    {
                        "station": s,
                        "target": t,
                        "ориентир": "сутки (ТЗ п. 1.3)",
                        "n": len(pairs),
                        "MAPE, %": round(mape(y, p), 3),
                        "MAE": round(mae(y, p), 3),
                    }
                )
    lines += [fmt_table(pd.DataFrame(rows)), ""]

    out = REPORTS / "eda_pressure.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Отчёт: {out}")
    print(f"Графики: {FIGURES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
