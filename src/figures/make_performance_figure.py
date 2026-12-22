# -*- coding: utf-8 -*-
"""
Figure: performance comparison between the weighted ensemble, the five
conventional classifiers and the standalone LSTM benchmark at Zhongshan and
Great Wall stations.

Panels: (a) Zhongshan Station, (b) Great Wall Station.
Metrics: Recall, F1-score, ROC-AUC. The LSTM is retained as a benchmark; it is
not a member of the weighted ensemble.

Source of all plotted values: results/article_tables/table2_station_models.csv
(the five individual models and the F1-weighted soft-voting rows, station level;
per-sample predictions are not redistributed). LSTM is excluded by design.
All labels English; style matches the other manuscript figures.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import recall_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
OUT = RES / "figures" / "Fig4_model_performance.png"
OUT.parent.mkdir(parents=True, exist_ok=True)

# ---------------- style ----------------
# All manuscript figures share one specification: drawn at the printed width
# (4.90 in) with 10.2 pt type and inserted at 1:1, so every figure has the same
# width and the same lettering size throughout the paper.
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

METRICS = ["Recall", "F1-score", "ROC-AUC"]
METRIC_COLORS = {"Recall": "#4C78A8", "F1-score": "#F58518", "ROC-AUC": "#54A24B"}

MODEL_ORDER = [
    ("Logistic Regression", "LR"),
    ("Random Forest", "RF"),
    ("Extra Trees", "ET"),
    ("XGBoost", "XGBoost"),
    ("LightGBM", "LightGBM"),
    ("LSTM", "LSTM"),
]

# ---------------- load individual models and ensemble ----------------
# Single source of truth: the archived manuscript table. Both the five individual
# models and the F1-weighted ensemble are read from this one file, so the figure
# cannot drift from the manuscript numbers.
STATION_NAME_MAP = {"Zhongshan": "Zhongshan Station", "Great Wall": "Great Wall Station"}
t2 = pd.read_csv(RES / "article_tables" / "table2_station_models.csv")
t2["station"] = t2["Station"].map(STATION_NAME_MAP)

ind = t2[t2["Model"].isin([m for m, _ in MODEL_ORDER])].copy()
ens_df = t2[t2["Model"].str.contains("Soft Voting", case=False, na=False)][
    ["station", "Recall", "F1-score", "ROC-AUC"]]

# assemble panel data
panels = {}
for station in ["Zhongshan Station", "Great Wall Station"]:
    rows = []
    sub = ind[ind["station"] == station].set_index("Model")
    for full, short in MODEL_ORDER:
        rows.append({
            "label": short,
            "Recall": sub.loc[full, "Recall"],
            "F1-score": sub.loc[full, "F1-score"],
            "ROC-AUC": sub.loc[full, "ROC-AUC"],
        })
    e = ens_df[ens_df["station"] == station].iloc[0]
    rows.append({
        "label": "Ensemble",
        "Recall": e["Recall"],
        "F1-score": e["F1-score"],
        "ROC-AUC": e["ROC-AUC"],
    })
    panels[station] = pd.DataFrame(rows).set_index("label")
    print(station)
    print(panels[station].round(4).to_string())
    print()

# ---------------- figure ----------------
fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(FIG_W, 2.80), sharey=True)
fig.subplots_adjust(left=0.105, right=0.985, top=0.90, bottom=0.345, wspace=0.10)
axes = {"Zhongshan Station": ax_a, "Great Wall Station": ax_b}
panel_titles = {"Zhongshan Station": "(a) Zhongshan Station",
                "Great Wall Station": "(b) Great Wall Station"}

x = np.arange(len(MODEL_ORDER) + 1)
bar_w = 0.26

for station, ax in axes.items():
    df = panels[station]
    for j, metric in enumerate(METRICS):
        offset = (j - 1) * bar_w
        is_ens = [label == "Ensemble" for label in df.index]
        edge = np.where(is_ens, "#222222", "white")
        lw = np.where(is_ens, 1.1, 0.4)
        bars = ax.bar(x + offset, df[metric], bar_w, color=METRIC_COLORS[metric],
                      label=metric, edgecolor=edge, linewidth=lw)
    ax.set_title(panel_titles[station], loc="left", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(df.index, rotation=28, ha="right", rotation_mode="anchor")
    ax.set_ylim(0, 1.05)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.tick_params(axis="x", length=0, pad=2)
    # bold ensemble tick label
    for tick in ax.get_xticklabels():
        if tick.get_text() == "Ensemble":
            tick.set_fontweight("bold")

ax_a.set_ylabel("Score")
handles, labels = ax_a.get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", frameon=False, ncol=3,
           bbox_to_anchor=(0.5, 0.015))
fig.savefig(OUT, dpi=300)
print("saved:", OUT)
