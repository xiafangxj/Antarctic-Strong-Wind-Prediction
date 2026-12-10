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

ROOT = Path(r"C:\Users\lenovo-mr\Doubao\chats\2026-11-11\new-chat")
RES = Path(r"D:\Users\lenovo-mr\PycharmProjects\pythonProject\机器大作业\运行\results_标准化")
OUT = ROOT / "Cross_Station_Performance_Figure.png"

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
panels = {
    "中山站->长城站": "(a) Trained at ZS, tested at GW",
    "长城站->中山站": "(b) Trained at GW, tested at ZS",
}

fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13, 7.0), sharey=True)
axes = {"中山站->长城站": ax_a, "长城站->中山站": ax_b}
x = np.arange(len(MODEL_ORDER))
bar_w = 0.2

for transfer, ax in axes.items():
    sub = cross[cross["transfer"] == transfer].set_index("model")
    for j, metric in enumerate(METRICS):
        vals = [sub.loc[full, metric] for full, _ in MODEL_ORDER]
        offset = (j - 1.5) * bar_w
        ax.bar(x + offset, vals, bar_w, color=METRIC_COLORS[metric],
               label=METRIC_LABELS[metric], edgecolor="white", linewidth=0.4)
    ax.set_title(panels[transfer], loc="center")
    ax.set_xticks(x)
    ax.set_xticklabels([short for _, short in MODEL_ORDER])
    ax.set_ylim(0, 1.0)
    ax.set_yticks(np.arange(0, 1.01, 0.2))

ax_a.set_ylabel("Score")
handles, labels = ax_a.get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(OUT, dpi=200, bbox_inches="tight")
print("saved:", OUT)
