# -*- coding: utf-8 -*-
"""用当前 3.py 管线（标准化数据 + 时序划分）重算 Fig.7 与 Fig.10 的 SHAP 依赖面板。
Fig.7 : Great Wall Station 站内 LightGBM，面板 (a) 相对湿度 (b) 气温 (c) 气压 (d) 预测概率分布
Fig.10: 双向跨站 LightGBM（(a)-(h) 风速/气温/气压/相对湿度 × ZS→GW、GW→ZS）
"""
import sys, warnings, importlib.util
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

RUN = Path(r"D:\Users\lenovo-mr\PycharmProjects\pythonProject\机器大作业\运行")
spec = importlib.util.spec_from_file_location("model3", RUN / "3.py")
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)

OUT = Path(r"C:\Users\lenovo-mr\Doubao\chats\2026-11-11\new-chat\referee_figures")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "Arial", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.linewidth": 0.8, "savefig.dpi": 300,
})

df, feats = M.load_data()
X, y, meta = M.build_all_samples(df, feats)
split = M.chronological_split(meta)
Xf = M.flatten(X)
FEAT = ["处理_气温（℃）", "处理_相对湿度（%）", "处理_气压（hPa）",
        "处理_风速（m/s）", "处理_风向_sin", "处理_风向_cos"]
ZS, GW = "中山站", "长城站"

def ids(station, key):
    st = np.where(meta["站点"].to_numpy() == station)[0]
    return np.intersect1d(st, split[key])

def fit(tr):
    p = Pipeline([("imputer", SimpleImputer(strategy="median")),
                  ("model", LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15,
                                           max_depth=4, class_weight="balanced", verbosity=-1,
                                           random_state=M.RANDOM_STATE))])
    p.fit(Xf[tr], y[tr]); return p

def last_step_shap(pipe, te):
    ex = shap.TreeExplainer(pipe.named_steps["model"])
    sv = ex.shap_values(Xf[te]); sv = sv[1] if isinstance(sv, list) else sv
    return sv.reshape(len(te), M.INPUT_STEPS, len(FEAT))[:, -1, :], X[te][:, -1, :]

def style(ax):
    ax.spines[["top", "right"]].set_visible(False)

def dep(ax, xv, sv, idx, title, xlabel):
    ok = np.isfinite(xv[:, idx]) & np.isfinite(sv[:, idx])
    ax.scatter(xv[ok, idx], sv[ok, idx], s=4, c="#1f77b4", alpha=.45, edgecolors="none")
    ax.set_xlabel(xlabel); ax.set_title(title, pad=4); style(ax)

# ---------------- Fig.7 : GW 站内 ----------------
tr, te = ids(GW, "train"), ids(GW, "test")
gw = fit(tr); sv, xv = last_step_shap(gw, te)
pr = gw.predict_proba(Xf[te])[:, 1]
print("GW test n=", len(te), "pos=", int(y[te].sum()))

fig, axs = plt.subplots(2, 2, figsize=(6.3, 4.4))
dep(axs[0, 0], xv, sv, 1, "(a) Relative humidity (%)", "Relative humidity (%)")
dep(axs[0, 1], xv, sv, 0, "(b) Air temperature (C)", "Air temperature (C)")
dep(axs[1, 0], xv, sv, 2, "(c) Atmospheric pressure (hPa)", "Atmospheric pressure (hPa)")
ax = axs[1, 1]
ax.hist(pr[y[te] == 0], bins=np.linspace(0, 1, 51), color="#4c78a8", alpha=.75, label="Non-strong wind")
ax.hist(pr[y[te] == 1], bins=np.linspace(0, 1, 51), color="#d64545", alpha=.75, label="Strong wind")
ax.set_yscale("log"); ax.set_xlabel("Predicted probability of a strong-wind event")
ax.set_ylabel("Number of samples"); ax.set_title("(d) Probability distribution at Great Wall Station", pad=4)
ax.legend(frameon=False); style(ax)
for a in axs.ravel(): a.tick_params(direction="out", length=3)
fig.tight_layout(pad=.4)
fig.savefig(OUT / "Fig7_shap_dependence.png", bbox_inches="tight")
plt.close(fig)

for nm, key in [("Fig7_panel_a", 1), ("Fig7_panel_b", 0), ("Fig7_panel_c", 2)]:
    f, a = plt.subplots(figsize=(3.15, 2.3))
    labels = {1: ("(a) Relative humidity (%)", "Relative humidity (%)"),
              0: ("(b) Air temperature (C)", "Air temperature (C)"),
              2: ("(c) Atmospheric pressure (hPa)", "Atmospheric pressure (hPa)")}[key]
    dep(a, xv, sv, key, *labels); a.tick_params(direction="out", length=3)
    f.tight_layout(); f.savefig(OUT / f"{nm}.png", bbox_inches="tight"); plt.close(f)

# ---------------- Fig.10 : 双向跨站 ----------------
def transfer(src, tgt, name):
    m = fit(ids(src, "train")); s, x = last_step_shap(m, ids(tgt, "test"))
    return s, x

sv_zw, xv_zw = transfer(ZS, GW, "ZS2GW")
sv_wz, xv_wz = transfer(GW, ZS, "GW2ZS")

fig, axs = plt.subplots(4, 2, figsize=(6.3, 7.2))
rows = [("Wind speed (m/s)", 3, "Wind speed (m/s)"),
        ("Air temperature (C)", 0, "Air temperature (C)"),
        ("Atmospheric pressure (hPa)", 2, "Atmospheric pressure (hPa)"),
        ("Relative humidity (%)", 1, "Relative humidity (%)")]
letters = "abcdefgh"
k = 0
for r, (t, idx, xl) in enumerate(rows):
    for c, (s, x, tr_name) in enumerate([(sv_zw, xv_zw, "Zhongshan"), (sv_wz, xv_wz, "Great Wall")]):
        ax = axs[r, c]
        tar = "Great Wall" if tr_name == "Zhongshan" else "Zhongshan"
        dep(ax, x, s, idx, f"({letters[k]}) {t}", xl)
        ax.set_title(f"({letters[k]}) {t}\ntrained: {tr_name}; tested: {tar}", fontsize=7.5, pad=3)
        ax.tick_params(direction="out", length=3)
        k += 1
fig.tight_layout(pad=.4, h_pad=.8)
fig.savefig(OUT / "Fig10_transfer_dependence.png", bbox_inches="tight")
plt.close(fig)

print("saved to", OUT)
