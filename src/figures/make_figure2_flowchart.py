# -*- coding: utf-8 -*-
"""Figure 2: overall research workflow (English only).

The figure separates the two modelling pathways explicitly:
  * Pathway A (solid, fused): five conventional classifiers (LR, RF, ET, XGBoost,
    LightGBM) are combined by F1-score-weighted soft voting; the fused cut is
    fixed at 0.5 within a station and selected on the source-station
    validation segment for cross-station transfer.
  * Pathway B (dashed, independent): the LSTM is a separately trained
    deep-learning benchmark, trained once on the pooled records of both
    stations; its probability never enters the fused score and its metrics are
    reported as standalone results.

The panel is drawn at the shared figure specification of the manuscript: 4.90 in
printed width (the width of the text block) with 10.2 pt lettering, the same size
as the figure lettering of every other figure, so no rescaling is applied in the
manuscript. Box heights follow the number of text lines, and every text line is
measured against its box width before the file is written, so nothing overflows
silently.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "figures" / "Fig2_workflow.png"
OUT.parent.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "DejaVu Sans"

FS = 10.2            # shared lettering size of every manuscript figure
LINE = 0.205         # height of one 10.2 pt line at 1.4 line spacing, in inches
PADV = 0.075         # vertical padding inside a box, in inches
PADH = 0.12          # horizontal padding inside a box, in inches
W, H = 4.90, 5.85

C_DATA = "#DCE9F7"
C_PREP = "#E8F1E5"
C_MODEL = "#D9E6F2"
C_ENSEMBLE = "#FBE6E6"
C_LSTM = "#E7E2F2"
C_EVAL = "#E6F2EC"
C_BASELINE = "#F2F2F2"
EDGE = "#333333"
MUTED = "#666666"
DASH = (0, (4, 2.5))
DOT = (0, (2, 2))

fig = plt.figure(figsize=(W, H), dpi=300)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")

CHECKS = []


def box_h(lines):
    return len(lines) * LINE + 2 * PADV


def box(x, y_top, w, lines, fc, bold_first=False, lw=1.2, ls="solid",
        ec=EDGE, zorder=3):
    """Draw a rounded box whose top edge is at y_top; returns its bottom edge."""
    h = box_h(lines)
    p = FancyBboxPatch((x, y_top - h), w, h,
                       boxstyle="round,pad=0.02,rounding_size=0.07",
                       fc=fc, ec=ec, lw=lw, ls=ls, mutation_aspect=1,
                       zorder=zorder)
    ax.add_patch(p)
    for i, line in enumerate(lines):
        t = ax.text(x + w / 2, y_top - PADV - LINE / 2 - i * LINE, line,
                    ha="center", va="center", fontsize=FS, color="#111111",
                    fontweight="bold" if (bold_first and i == 0) else "normal",
                    zorder=zorder + 1)
        CHECKS.append((t, w - 2 * PADH, line))
    return y_top - h


def frame(x, y_top, w, h, color, ls):
    p = FancyBboxPatch((x, y_top - h), w, h,
                       boxstyle="round,pad=0.02,rounding_size=0.10",
                       fc="none", ec=color, lw=1.3, ls=ls, zorder=1)
    ax.add_patch(p)


def varrow(x, y_from, y_to, ls="solid", color=EDGE, ms=12, lw=1.2):
    a = FancyArrowPatch((x, y_from), (x, y_to), arrowstyle="-|>",
                        mutation_scale=ms, lw=lw, color=color, linestyle=ls,
                        shrinkA=0.5, shrinkB=0.5, zorder=2)
    ax.add_patch(a)


def hline(y, x1, x2, ls="solid", color=EDGE, lw=1.1):
    ax.plot([x1, x2], [y, y], color=color, lw=lw, ls=ls, zorder=2,
            solid_capstyle="butt")


# ---------------------------------------------------------------- data chain
M = 0.10                     # outer margin
CW = W - 2 * M               # content width
A_W = 2.46                   # pathway A frame width
GAP = 0.08
B_W = CW - A_W - GAP         # pathway B frame width
A_X = M
B_X = M + A_W + GAP

y = H - 0.10

y = box(M, y, CW,
        ["Six-hourly meteorological observations",
         "Zhongshan 1989-2022  |  Great Wall 1985-2022"],
        C_DATA, bold_first=True) - 0.16

y = box(M, y, CW,
        ["Quality control and sample construction",
         "sorting | duplicate and invalid timestamps removed",
         "sentinel and out-of-range values set to missing",
         "six predictors; 24 h input window to next 6 h",
         "chronological split 64/16/20 %; strong wind >= 15.0 m/s"],
        C_PREP) - 0.22

# ------------------------------------------------------------ pathway frames
FR_H = 2.10
FR_TOP = y
frame(A_X, FR_TOP, A_W, FR_H, "#8C3B3B", "solid")
frame(B_X, FR_TOP, B_W, FR_H, "#5B4B8A", DASH)

ax.text(A_X + 0.08, FR_TOP - 0.14, "Pathway A: fused ensemble",
        ha="left", va="center", fontsize=FS, fontweight="bold",
        color="#8C3B3B", zorder=6)
ax.text(B_X + 0.07, FR_TOP - 0.14, "Pathway B: standalone",
        ha="left", va="center", fontsize=FS, fontweight="bold",
        color="#5B4B8A", zorder=6)

# members of the fused pathway
inner_a = A_W - 0.18
y_a = FR_TOP - 0.30
y_a = box(A_X + 0.09, y_a, inner_a,
          ["LR | RF | ET", "XGBoost | LightGBM"], C_MODEL) - 0.14
y_a = box(A_X + 0.09, y_a, inner_a,
          ["F1-weighted soft voting",
           "weights: validation F1-score",
           "cut 0.5 within station",
           "transfer: source validation"],
          C_ENSEMBLE, lw=1.4)

# independent pathway
inner_b = B_W - 0.16
y_b = FR_TOP - 0.30
y_b = box(B_X + 0.08, y_b, inner_b,
          ["LSTM model",
           "48 units | dropout 0.2",
           "batch 256 | 20 epochs",
           "pooled training records"],
          C_LSTM, lw=1.4, ls=DASH) - 0.14
y_b = box(B_X + 0.08, y_b, inner_b,
          ["Standalone benchmark",
           "Tables 2, 3; not fused"],
          C_LSTM, lw=1.4, ls=DASH)

FR_BOT = FR_TOP - FR_H

# ------------------------------------------------ split connector to pathways
bus_y = FR_TOP + 0.09
hline(bus_y, A_X + A_W / 2, B_X + B_W / 2)
varrow(A_X + A_W / 2, bus_y, FR_TOP - 0.02)
varrow(B_X + B_W / 2, bus_y, FR_TOP - 0.02, ls=DASH)

# ---------------------------------------------------------------- evaluation
y_e = FR_BOT - 0.24
hline(y_e + 0.12, A_X + A_W / 2, B_X + B_W / 2)
varrow(A_X + A_W / 2, y_e + 0.12, y_e - 0.01)
varrow(B_X + B_W / 2, y_e + 0.12, y_e - 0.01, ls=DOT, color=MUTED)

y_ev = box(A_X, y_e, A_W,
           ["Evaluation",
            "within-station and pooled",
            "bidirectional transfer, SHAP"],
           C_EVAL)
y_pb = box(B_X, y_e, B_W,
           ["Persistence benchmark",
            "carry last wind forward",
            "15.0 m/s; same samples"],
           C_BASELINE)

y_low = min(y_ev, y_pb)

# ------------------------------------------------------------------- legend
ly = y_low - 0.24
ax.plot([M + 0.02, M + 0.46], [ly, ly], color=EDGE, lw=1.6)
ax.text(M + 0.56, ly, "solid: fused pathway", ha="left", va="center",
        fontsize=FS, color="#222222")
ax.plot([M + 2.62, M + 3.06], [ly, ly], color=EDGE, lw=1.6, ls=DASH)
ax.text(M + 3.16, ly, "dashed: standalone", ha="left", va="center",
        fontsize=FS, color="#222222")

fig.savefig(OUT, dpi=300, facecolor="white")

# ------------------------------------------------------------------ overflow
renderer = fig.canvas.get_renderer()
bad = []
for t, limit, line in CHECKS:
    w_in = t.get_window_extent(renderer=renderer).width / fig.dpi
    if w_in > limit:
        bad.append((round(w_in, 2), round(limit, 2), line))
if bad:
    print("OVERFLOW:")
    for item in bad:
        print("  width %.2f > %.2f in : %s" % (item[0], item[1], item[2]))
else:
    print("no text overflow")
print("saved", OUT, OUT.stat().st_size)
