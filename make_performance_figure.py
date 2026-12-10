# -*- coding: utf-8 -*-
"""
Figure: performance comparison between the weighted ensemble and the five
non-degenerate individual models at Zhongshan and Great Wall stations.

Panels: (a) Zhongshan Station, (b) Great Wall Station.
Metrics: Recall, F1-score, ROC-AUC. LSTM (degenerate) is excluded.

Individual-model metrics: results_standardized/Table2_individual_models.csv
Ensemble metrics: recomputed per station from ensemble_test_predictions_both_stations.csv
All labels English; style matches the other manuscript figures.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import recall_score, f1_score, roc_auc_score

ROOT = Path(r"C:\Users\lenovo-mr\Doubao\chats\2026-11-11\new-chat")
RES = Path(r"D:\Users\lenovo-mr\PycharmProjects\pythonProject\机器大作业\运行\results_标准化")
OUT = ROOT / "Model_Performance_Comparison_Figure.png"

# ---------------- style ----------------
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

METRICS = ["Recall", "F1-score", "ROC-AUC"]
METRIC_COLORS = {"Recall": "#4C78A8", "F1-score": "#F58518", "ROC-AUC": "#54A24B"}

MODEL_ORDER = [
    ("Logistic Regression", "LR"),
    ("Random Forest", "RF"),
    ("Extra Trees", "ET"),
    ("XGBoost", "XGBoost"),
    ("LightGBM", "LightGBM"),
]
STATION_MAP = {"中山站": "Zhongshan Station", "长城站": "Great Wall Station"}

# ---------------- load individual models ----------------
ind = pd.read_csv(RES / "Table2_individual_models.csv")
ind = ind[ind["Model"] != "LSTM"].copy()
ind["station"] = ind["Station"].map(STATION_MAP)

# ---------------- recompute ensemble per station ----------------
ens = pd.read_csv(ROOT / "ensemble_test_predictions_both_stations.csv")
ens["station"] = ens["站点"].map(STATION_MAP)
ens_rows = []
for station, g in ens.groupby("station"):
    ens_rows.append({
        "station": station,
        "Model": "Ensemble",
        "Recall": recall_score(g["y_true"], g["ens_pred"]),
        "F1-score": f1_score(g["y_true"], g["ens_pred"]),
        "ROC-AUC": roc_auc_score(g["y_true"], g["ens_prob"]),
    })
ens_df = pd.DataFrame(ens_rows)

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
fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
axes = {"Zhongshan Station": ax_a, "Great Wall Station": ax_b}
panel_titles = {"Zhongshan Station": "(a) Zhongshan Station",
                "Great Wall Station": "(b) Great Wall Station"}

x = np.arange(6)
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
    ax.set_xticklabels(df.index)
    ax.set_ylim(0, 1.05)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    # bold ensemble tick label
    for tick in ax.get_xticklabels():
        if tick.get_text() == "Ensemble":
            tick.set_fontweight("bold")

ax_a.set_ylabel("Score")
ax_b.legend(loc="upper right", frameon=False, ncol=1)
fig.tight_layout()
fig.savefig(OUT, dpi=200, bbox_inches="tight")
print("saved:", OUT)
