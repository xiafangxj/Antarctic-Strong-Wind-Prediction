# -*- coding: utf-8 -*-
"""
Regenerate Fig.6 (per-station mean |SHAP| ranking) and Fig.9 (SHAP summary)
from the current 3.py training pipeline. Only the six predictors actually
used by the model are shown; cloud cover / daily Tmax-Tmin / daily max wind
are NOT fed to the model and must not appear.

Inputs : 中山站_标准化数据集*.csv, 长城站_标准化数据集*.csv (data dir)
Outputs: figures/Fig6_shap_ranking.png, figures/Fig9_shap_summary.png
"""
import sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

RUN_DIR = Path(r"D:\Users\lenovo-mr\PycharmProjects\pythonProject\机器大作业\运行")
sys.path.insert(0, str(RUN_DIR))
import importlib.util
spec = importlib.util.spec_from_file_location("model3", RUN_DIR / "3.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)

OUT_DIR = RUN_DIR / "results_标准化" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_EN = ["Air temperature (°C)", "Relative humidity (%)", "Atmospheric pressure (hPa)",
              "Wind speed (m/s)", "Wind direction (sin)", "Wind direction (cos)"]
# sin/cos merged into one physical predictor for ranking/summary
GROUP = [0, 1, 2, 3, 4, 4]
GROUP_NAMES = ["Air temperature (°C)", "Relative humidity (%)", "Atmospheric pressure (hPa)",
               "Wind speed (m/s)", "Wind direction (sin/cos)"]
ZS, GW = "中山站", "长城站"
COLOR = {ZS: "#1f77b4", GW: "#d62728"}

df, feature_cols = M.load_data()
X, y, meta = M.build_all_samples(df, feature_cols)
split = M.chronological_split(meta)
Xf = M.flatten(X)

def fit_lgbm(tr):
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15,
                                 max_depth=4, class_weight="balanced", verbosity=-1,
                                 random_state=M.RANDOM_STATE))])
    pipe.fit(Xf[tr], y[tr])
    return pipe

def station_ids(station, split_key):
    st = np.where(meta["站点"].to_numpy() == station)[0]
    return np.intersect1d(st, split[split_key], assume_unique=False)

shap_by_station, xval_by_station = {}, {}
for station in (ZS, GW):
    tr = station_ids(station, "train")
    te = station_ids(station, "test")
    pipe = fit_lgbm(tr)
    explainer = shap.TreeExplainer(pipe.named_steps["model"])
    sv = explainer.shap_values(Xf[te])
    sv = sv[1] if isinstance(sv, list) else sv
    shap_by_station[station] = sv.reshape(len(te), M.INPUT_STEPS, len(feature_cols))
    xval_by_station[station] = X[te]
    print(station, "train", len(tr), "test", len(te))

def aggregate(sv_block, x_block):
    # mean over the 4 lag steps; group sin/cos together
    n, steps, k = sv_block.shape
    g = np.max(GROUP) + 1
    shap_g, val_g = np.zeros((n, g)), np.zeros((n, g))
    for c in range(k):
        j = GROUP[c]
        shap_g[:, j] += sv_block[:, :, c].mean(axis=1) / (2 if j == 4 else 1)
        val_g[:, j] += np.nanmean(x_block[:, :, c], axis=1) / (2 if j == 4 else 1)
    # residual NaN (all-missing window column) -> column mean, then 0
    col_mean = np.nanmean(val_g, axis=0)
    inds = np.where(np.isnan(val_g))
    val_g[inds] = np.take(col_mean, inds[1])
    val_g = np.nan_to_num(val_g, nan=0.0)
    return shap_g, val_g

# ---- Fig.6: two-panel horizontal bar ranking ----
def draw_panel(ax, station, title):
    sv_g, _ = aggregate(shap_by_station[station], xval_by_station[station])
    imp = np.abs(sv_g).mean(axis=0)
    order = np.argsort(imp)
    ax.barh([GROUP_NAMES[i] for i in order], imp[order], color=COLOR[station], edgecolor="black", linewidth=0.6)
    ax.set_xlabel("Mean absolute SHAP value", fontsize=10)
    ax.set_title(title, fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)

fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.0), sharey=False)
for ax, station, title in zip(axes, (GW, ZS), ("(a) Great Wall Station", "(b) Zhongshan Station")):
    draw_panel(ax, station, title)
fig.tight_layout()
fig.savefig(OUT_DIR / "Fig6_shap_ranking.png", dpi=300, bbox_inches="tight")
plt.close(fig)

for station, fname, title in ((GW, "Fig6_panel_a.png", "(a) Great Wall Station"),
                              (ZS, "Fig6_panel_b.png", "(b) Zhongshan Station")):
    fig, ax = plt.subplots(figsize=(5.3, 3.0))
    draw_panel(ax, station, title)
    fig.tight_layout()
    fig.savefig(OUT_DIR / fname, dpi=300, bbox_inches="tight")
    plt.close(fig)

# ---- Fig.9: pooled SHAP beeswarm over the two station test sets ----
sv_all, val_all = [], []
for station in (ZS, GW):
    a, b = aggregate(shap_by_station[station], xval_by_station[station])
    sv_all.append(a); val_all.append(b)
sv_all = np.concatenate(sv_all); val_all = np.concatenate(val_all)
order = np.argsort(np.abs(sv_all).mean(axis=0))[::-1]
rng = np.random.default_rng(42)
if len(sv_all) > 5000:
    keep = rng.choice(len(sv_all), 5000, replace=False)
else:
    keep = np.arange(len(sv_all))
plt.figure(figsize=(7.4, 4.0))
for rank, j in enumerate(order):
    v = val_all[keep, j]
    lo, hi = np.nanmin(v), np.nanmax(v)
    v = (v - lo) / (hi - lo + 1e-12)
    v = np.nan_to_num(v, nan=0.5)
    jitter = rng.normal(0, 0.05, len(keep))
    plt.scatter(sv_all[keep, j], rank + jitter, c=v, cmap="coolwarm", s=10, alpha=0.75,
                edgecolors="none")
plt.yticks(range(len(order)), [GROUP_NAMES[i] for i in order], fontsize=10)
plt.xlabel("SHAP value (impact on model output)", fontsize=10)
plt.colorbar(label="Feature value (low → high)")
plt.tight_layout()
plt.savefig(OUT_DIR / "Fig9_shap_summary.png", dpi=300, bbox_inches="tight")
plt.close(plt.gcf())
print("saved:", OUT_DIR)
