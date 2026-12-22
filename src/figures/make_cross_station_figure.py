# -*- coding: utf-8 -*-
"""
Figure: cross-station performance comparison of the five non-degenerate models.
Panels: (a) trained at Zhongshan, tested at Great Wall; (b) reverse direction.
Metrics: Precision, Recall, F1-score, ROC-AUC. Background grid removed.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
OUT = RES / "figures" / "Fig5_cross_station.png"
OUT.parent.mkdir(parents=True, exist_ok=True)

# One shared figure specification for the whole manuscript: 4.90 in printed
# width and 10.2 pt lettering, inserted 1:1 so no rescaling occurs.
FIG_W = 4.90
FS = 10.2
plt.rcParams.update({
    "font.family": "Arial",
    "font.size": FS,
    "axes.titlesize": FS,
    "axes.labelsize": FS,
    "xtick.labelsize": FS,
    "ytick.labelsize": FS,
    "legend.fontsize": FS,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "figure.dpi": 300,
})

METRICS = ["precision", "recall", "F1", "ROC_AUC"]
METRIC_LABELS = {"precision": "Precision", "recall": "Recall", "F1": "F1-score", "ROC_AUC": "ROC-AUC"}
METRIC_COLORS = {"precision": "#3B6EA5", "recall": "#8FB8DC", "F1": "#C0504D", "ROC_AUC": "#4F7D3A"}

MODEL_ORDER = [
    ("LogisticRegression", "LR"),
    ("RandomForest", "RF"),
    ("ExtraTrees", "ET"),
    ("XGBoost", "XGBoost"),
    ("LightGBM", "LightGBM"),
]

cross = pd.read_csv(RES / "cross_station_metrics.csv")
# The transfer labels below are the literal values written by cross_station_validation.py
# (source station -> target station, using the station keys of the source data).
panels = {
    "ZS to GW": "(a) Trained at ZS, tested at GW",
    "GW to ZS": "(b) Trained at GW, tested at ZS",
}

fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(FIG_W, 2.95), sharey=True)
fig.subplots_adjust(left=0.105, right=0.985, top=0.90, bottom=0.375, wspace=0.10)
axes = {"ZS to GW": ax_a, "GW to ZS": ax_b}
x = np.arange(len(MODEL_ORDER))
bar_w = 0.2

for transfer, ax in axes.items():
    sub = cross[cross["transfer"] == transfer].set_index("model")
    for j, metric in enumerate(METRICS):
        vals = [sub.loc[full, metric] for full, _ in MODEL_ORDER]
        offset = (j - 1.5) * bar_w
        ax.bar(x + offset, vals, bar_w, color=METRIC_COLORS[metric],
               label=METRIC_LABELS[metric], edgecolor="white", linewidth=0.4)
    ax.set_title(panels[transfer], loc="left", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([short for _, short in MODEL_ORDER],
                       rotation=28, ha="right", rotation_mode="anchor")
    ax.set_ylim(0, 1.0)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.tick_params(axis="x", length=0, pad=2)

ax_a.set_ylabel("Score")
handles, labels = ax_a.get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
           bbox_to_anchor=(0.5, 0.015))
fig.savefig(OUT, dpi=300)
print("saved:", OUT)

