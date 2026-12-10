# -*- coding: utf-8 -*-
"""Figure 2: overall research workflow (English only)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(r"C:\Users\lenovo-mr\Doubao\chats\2026-11-11\new-chat\Figure2_research_workflow.png")

plt.rcParams["font.family"] = "DejaVu Sans"

fig, ax = plt.subplots(figsize=(10.2, 12.6), dpi=200)
ax.set_xlim(0, 100)
ax.set_ylim(0, 126)
ax.axis("off")

C_DATA = "#DCE9F7"
C_QC = "#E8F1E5"
C_FEAT = "#FFF2D9"
C_SPLIT = "#EDEDED"
C_MODEL = "#D9E6F2"
C_ENSEMBLE = "#FBE6E6"
C_EVAL = "#E6F2EC"
EDGE = "#333333"

def box(x, y, w, h, text, fc, fs=10.5, bold=False, ec=EDGE, lw=1.2, round=1.6):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.6,rounding_size={round}",
                       fc=fc, ec=ec, lw=lw, mutation_aspect=1)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, fontweight="bold" if bold else "normal", color="#111111",
            linespacing=1.45)

def arrow(x1, y1, x2, y2, lw=1.5):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16,
                        lw=lw, color=EDGE, shrinkA=2, shrinkB=2)
    ax.add_patch(a)

# Row 1: raw observations
box(14, 114, 72, 9,
    "Six-hourly meteorological observations\n"
    "Zhongshan Station (1989–2022)   ·   Great Wall Station (1985–2022)",
    C_DATA, fs=11, bold=True)

# Row 2: quality control
box(10, 95, 80, 12,
    "Data quality control\n"
    "chronological sorting, duplicate-timestamp removal, invalid-timestamp exclusion;\n"
    "sentinel and out-of-range values flagged and set to missing; no resampling or artificial interpolation",
    C_QC, fs=10)

# Row 3: feature construction
box(10, 73, 80, 15,
    "Feature construction and sliding-window samples\n"
    "Six predictors: air temperature, relative humidity, atmospheric pressure, wind speed,\n"
    "wind direction (sine and cosine components); four-step (24 h) input window predicting the next 6 h;\n"
    "binary label: wind speed ≥ 15.0 m s⁻¹",
    C_FEAT, fs=10)

# Row 4: temporal split
box(16, 56, 68, 10,
    "Chronological temporal split\n"
    "64% training  ·  16% validation  ·  20% testing;\n"
    "samples crossing subset boundaries excluded",
    C_SPLIT, fs=10.5)

# Row 5: six models
models = ["Logistic\nRegression", "Random\nForest", "Extra\nTrees",
          "XGBoost", "LightGBM", "LSTM"]
mw, mh, gap = 13.6, 11, 2.2
x0 = 3.2
ym = 37
for i, m in enumerate(models):
    x = x0 + i * (mw + gap)
    box(x, ym, mw, mh, m, C_MODEL, fs=10, bold=True)
ax.text(50, 33.6, "Median imputation fitted on training folds; scaling fitted on training data only",
        ha="center", va="center", fontsize=9, style="italic", color="#444444",
        bbox=dict(facecolor="white", edgecolor="none", pad=2.5))

# Row 6: ensemble
box(18, 18, 64, 10,
    "F1-score-weighted probability fusion\n"
    "classification threshold selected on validation subset\n"
    "(recall ≥ 0.20, maximize F1-score)",
    C_ENSEMBLE, fs=10.5)

# Row 7: evaluation branches
ew, eh = 28, 10
ex = [4, 36, 68]
evals = ["Temporal test-set\nperformance evaluation",
         "Bidirectional\ncross-station transfer",
         "SHAP-based\ninterpretability"]
for x, t in zip(ex, evals):
    box(x, 2, ew, eh, t, C_EVAL, fs=10.5)

# Vertical arrows
arrow(50, 114, 50, 107)
arrow(50, 95, 50, 88)
arrow(50, 73, 50, 66)
arrow(50, 56, 50, 48)

# Split from split box to six models
for i in range(6):
    xc = x0 + i * (mw + gap) + mw / 2
    arrow(50, 45.5, xc, ym + mh, lw=1.1)

# Models to ensemble
arrow(50, 37, 50, 28)

# Ensemble to three evaluation boxes
for x in ex:
    arrow(50, 18, x + ew / 2, 12)

fig.tight_layout(pad=0.4)
fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
print("saved", OUT, OUT.stat().st_size)
