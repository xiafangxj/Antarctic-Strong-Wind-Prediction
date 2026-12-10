# -*- coding: utf-8 -*-
"""
Replot the five-panel strong-wind figure from the standardized station datasets.

- Monthly / seasonal / annual strong-wind occurrence.
- Annual proportion = annual strong-wind observations / annual valid wind-speed
  observations (missing records are excluded; denominator is NOT a fixed theoretical
  annual number). Each station keeps its own observation start year.
- All labels are English; colors, fonts, line widths, legend and axis formatting
  are shared across panels.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------------- paths ----------------
DATA = {
    "Zhongshan Station": r"D:\Users\lenovo-mr\PycharmProjects\pythonProject\机器大作业\data\中山站_标准化数据集_20261101_200414.csv",
    "Great Wall Station": r"D:\Users\lenovo-mr\PycharmProjects\pythonProject\机器大作业\data\长城站_标准化数据集_20261101_200434.csv",
}
OUT_DIR = Path(r"C:\Users\lenovo-mr\Doubao\chats\2026-11-11\new-chat")
OUT_DIR.mkdir(parents=True, exist_ok=True)

COLORS = {"Zhongshan Station": "#d62728", "Great Wall Station": "#1f77b4"}
SEASONS = ["Spring\n(Sep–Nov)", "Summer\n(Dec–Feb)", "Autumn\n(Mar–May)", "Winter\n(Jun–Aug)"]
SEASON_KEY = {
    "Spring\n(Sep–Nov)": [9, 10, 11],
    "Summer\n(Dec–Feb)": [12, 1, 2],
    "Autumn\n(Mar–May)": [3, 4, 5],
    "Winter\n(Jun–Aug)": [6, 7, 8],
}

# ---------------- global style ----------------
plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "figure.dpi": 200,
})

LINE_LW = 2.0
MARKER = "o"
MARKER_SIZE = 5
BAR_W = 0.38


def load(path):
    df = pd.read_csv(path)
    tcol = next(c for c in df.columns if "时间" in c)
    wcol = next(c for c in df.columns if "处理_风速" in c)
    lcol = next(c for c in df.columns if "标签" in c)
    df[tcol] = pd.to_datetime(df[tcol], errors="coerce")
    df = df.dropna(subset=[tcol]).copy()
    # drop the single boundary record on 2023-01-01 00:00
    df = df[df[tcol] < pd.Timestamp("2023-01-01")].copy()
    df["year"] = df[tcol].dt.year
    df["month"] = df[tcol].dt.month
    df["valid"] = df[wcol].notna()
    df["strong"] = pd.to_numeric(df[lcol], errors="coerce").fillna(0).astype(int)
    return df[["year", "month", "valid", "strong"]]


def monthly(df):
    g = df.groupby("month").agg(strong=("strong", "sum"), valid=("valid", "sum"))
    g["prop"] = 100 * g["strong"] / g["valid"]
    return g.reindex(range(1, 13))


def seasonal(df):
    rows = {}
    for label, months in SEASON_KEY.items():
        sub = df[df["month"].isin(months)]
        rows[label] = {"strong": int(sub["strong"].sum()), "valid": int(sub["valid"].sum())}
        rows[label]["prop"] = 100 * rows[label]["strong"] / rows[label]["valid"]
    return pd.DataFrame(rows).T.reindex(SEASONS).rename_axis("season")


def annual(df):
    g = df.groupby("year").agg(strong=("strong", "sum"), valid=("valid", "sum"), rows=("valid", "size"))
    g["prop"] = 100 * g["strong"] / g["valid"]
    return g


data = {name: load(path) for name, path in DATA.items()}
mon = {k: monthly(v) for k, v in data.items()}
sea = {k: seasonal(v) for k, v in data.items()}
yr = {k: annual(v) for k, v in data.items()}

# audit CSVs
pd.concat({k: v for k, v in yr.items()}, names=["station"]).reset_index().to_csv(
    OUT_DIR / "strong_wind_annual_counts_and_proportion.csv", index=False, encoding="utf-8-sig")
pd.concat({k: v for k, v in sea.items()}, names=["station"]).reset_index().to_csv(
    OUT_DIR / "strong_wind_seasonal.csv", index=False, encoding="utf-8-sig")
pd.concat({k: v for k, v in mon.items()}, names=["station"]).reset_index().to_csv(
    OUT_DIR / "strong_wind_monthly.csv", index=False, encoding="utf-8-sig")

print("Annual summary:")
for k, g in yr.items():
    print(k, "start", g.index[0], "end", g.index[-1], "strong", int(g["strong"].sum()))
    print(g.round(3).to_string())

# ---------------- figure ----------------
fig = plt.figure(figsize=(13, 15))
gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 1.55], width_ratios=[1, 1],
                      hspace=0.32, wspace=0.22, left=0.08, right=0.96, top=0.95, bottom=0.06)

ax_a = fig.add_subplot(gs[0, :])
ax_b = fig.add_subplot(gs[1, 0])
ax_c = fig.add_subplot(gs[1, 1])
ax_d = fig.add_subplot(gs[2, 0])
ax_e = fig.add_subplot(gs[2, 1])

stations = list(DATA.keys())

# (a) monthly proportion
for name in stations:
    ax_a.plot(mon[name].index, mon[name]["prop"], color=COLORS[name], lw=LINE_LW,
              marker=MARKER, ms=MARKER_SIZE, label=name)
ax_a.set_title("(a) Monthly occurrence proportion", loc="left", fontweight="bold")
ax_a.set_xlabel("Month")
ax_a.set_ylabel("Occurrence proportion (%)")
ax_a.set_xticks(range(1, 13))
ax_a.set_ylim(0, 10)
ax_a.legend(loc="upper right", frameon=False)

# (b) seasonal counts
x = np.arange(len(SEASONS))
for i, name in enumerate(stations):
    ax_b.bar(x + (i - 0.5) * BAR_W, sea[name]["strong"], BAR_W,
             color=COLORS[name], label=name)
ax_b.set_title("(b) Seasonal number of strong-wind observations", loc="left", fontweight="bold")
ax_b.set_ylabel("Strong-wind observations (count)")
ax_b.set_xticks(x)
ax_b.set_xticklabels(SEASONS)
ax_b.set_ylim(0, 1250)
ax_b.legend(loc="upper left", frameon=False)

# (c) seasonal proportion
for i, name in enumerate(stations):
    ax_c.bar(x + (i - 0.5) * BAR_W, sea[name]["prop"], BAR_W,
             color=COLORS[name], label=name)
ax_c.set_title("(c) Seasonal strong-wind occurrence proportion", loc="left", fontweight="bold")
ax_c.set_ylabel("Strong-wind occurrence proportion (%)")
ax_c.set_xticks(x)
ax_c.set_xticklabels(SEASONS)
ax_c.set_ylim(0, 10)
ax_c.legend(loc="upper left", frameon=False)

# (d) annual counts
all_years = np.arange(1985, 2023)
for name in stations:
    s = yr[name].reindex(all_years)["strong"]
    ax_d.plot(all_years, s, color=COLORS[name], lw=LINE_LW, marker=MARKER,
              ms=MARKER_SIZE, label=name)
ax_d.set_title("(d) Annual number of strong-wind observations", loc="left", fontweight="bold")
ax_d.set_xlabel("Year")
ax_d.set_ylabel("Strong-wind observations (count)")
ax_d.set_xticks(np.arange(1985, 2023, 5))
ax_d.set_xlim(1984.5, 2022.5)
ax_d.set_ylim(0, 185)
ax_d.legend(loc="upper right", frameon=False)

# (e) annual proportion
for name in stations:
    s = yr[name].reindex(all_years)["prop"]
    ax_e.plot(all_years, s, color=COLORS[name], lw=LINE_LW, marker=MARKER,
              ms=MARKER_SIZE, label=name)
ax_e.set_title("(e) Annual strong-wind occurrence proportion", loc="left", fontweight="bold")
ax_e.set_xlabel("Year")
ax_e.set_ylabel("Occurrence proportion (%)")
ax_e.set_xticks(np.arange(1985, 2023, 5))
ax_e.set_xlim(1984.5, 2022.5)
ax_e.set_ylim(0, 13)
ax_e.legend(loc="upper right", frameon=False)

out_png = OUT_DIR / "Strong_Wind_Spatiotemporal_Figure.png"
fig.savefig(out_png, dpi=200, bbox_inches="tight")
print("\nsaved:", out_png)
