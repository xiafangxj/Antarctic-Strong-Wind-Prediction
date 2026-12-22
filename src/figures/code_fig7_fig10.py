# -*- coding: utf-8 -*-
"""Recompute the SHAP dependence panels of Fig.7 and Fig.10 with the current pipeline
(standardized data + chronological split).
Fig.7 : LightGBM trained within Great Wall Station; panels (a) relative humidity,
        (b) air temperature, (c) atmospheric pressure, (d) predicted probability distribution.
Fig.10: exploratory, model-specific explanation of a diagnostic LightGBM trained on
        the source fit segment of the actual transfer protocol and evaluated on the
        complete target record; panels (a)-(h) show wind speed / air temperature /
        atmospheric pressure / relative humidity for ZS->GW and GW->ZS.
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

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("model_training", ROOT / "src" / "model_training.py")
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)

OUT = ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

FIG_W = 4.90
FS = 10.2
# The repository distributes the composite figures only; set this flag to True
# to additionally export the single-panel crops Fig7_panel_a-c.png.
EXPORT_PANELS = False
plt.rcParams.update({
    "font.family": "Arial", "font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS,
    "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS,
    "axes.linewidth": 0.8, "savefig.dpi": 300,
})

df, feats = M.load_data()
X, y, meta = M.build_all_samples(df, feats)
split = M.chronological_split(meta)
Xf = M.flatten(X)
FEAT = list(M.config.FEATURE_COLS)
ZS, GW = M.config.STATIONS

def ids(station, key):
    st = np.where(meta["station"].to_numpy() == station)[0]
    return np.intersect1d(st, split[key])

def fit(tr):
    p = Pipeline([("imputer", SimpleImputer(strategy="median")),
                  ("model", LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15,
                                           max_depth=4, class_weight="balanced", verbosity=-1,
                                           random_state=M.config.RANDOM_STATE))])
    p.fit(Xf[tr], y[tr]); return p

def last_step_shap(pipe, te):
    # Explain the median-imputed inputs actually seen by the fitted LGBM.
    xt = pipe.named_steps["imputer"].transform(Xf[te])
    ex = shap.TreeExplainer(pipe.named_steps["model"])
    sv = ex.shap_values(xt); sv = sv[1] if isinstance(sv, list) else sv
    return (sv.reshape(len(te), M.config.INPUT_STEPS, len(FEAT))[:, -1, :],
            xt.reshape(len(te), M.config.INPUT_STEPS, len(FEAT))[:, -1, :])

def style(ax):
    ax.spines[["top", "right"]].set_visible(False)

def dep(ax, xv, sv, idx, title, xlabel):
    ok = np.isfinite(xv[:, idx]) & np.isfinite(sv[:, idx])
    ax.scatter(xv[ok, idx], sv[ok, idx], s=4, c="#1f77b4", alpha=.45, edgecolors="none")
    ax.set_xlabel(xlabel); ax.set_title(title, pad=4); style(ax)

# ---------------- Fig.7 : within-station SHAP at Great Wall Station ----------------
tr, te = ids(GW, "train"), ids(GW, "test")
gw = fit(tr); sv, xv = last_step_shap(gw, te)
pr = gw.predict_proba(Xf[te])[:, 1]
print("GW test n=", len(te), "pos=", int(y[te].sum()))

fig, axs = plt.subplots(2, 2, figsize=(FIG_W, 3.95))
fig.subplots_adjust(left=0.155, right=0.985, top=0.930, bottom=0.125,
                    wspace=0.40, hspace=0.52)
dep(axs[0, 0], xv, sv, 1, "(a) Relative humidity", "Relative humidity (%)")
dep(axs[0, 1], xv, sv, 0, "(b) Air temperature", "Air temperature (C)")
dep(axs[1, 0], xv, sv, 2, "(c) Atmospheric pressure", "Atmospheric pressure (hPa)")
ax = axs[1, 1]
ax.hist(pr[y[te] == 0], bins=np.linspace(0, 1, 51), color="#4c78a8", alpha=.75, label="Non-strong wind")
ax.hist(pr[y[te] == 1], bins=np.linspace(0, 1, 51), color="#d64545", alpha=.75, label="Strong wind")
ax.set_yscale("log"); ax.set_xlabel("Predicted probability")
ax.set_ylabel("Number of samples"); ax.set_title("(d) Probability distribution", pad=4)
ax.legend(frameon=False, loc="upper right", labelspacing=0.25, handlelength=1.4); style(ax)
for a in axs.ravel():
    a.tick_params(direction="out", length=3)
axs[0, 0].set_ylabel("SHAP value")
axs[1, 0].set_ylabel("SHAP value")

fig.savefig(OUT / "Fig7_shap_dependence.png")
plt.close(fig)

# The repository distributes the composite figures only; the single-panel crops
# below are presentation aids and are skipped unless EXPORT_PANELS is True.
if EXPORT_PANELS:
    for nm, key in [("Fig7_panel_a", 1), ("Fig7_panel_b", 0), ("Fig7_panel_c", 2)]:
        f, a = plt.subplots(figsize=(2.75, 2.15))
        labels = {1: ("(a) Relative humidity", "Relative humidity (%)"),
                  0: ("(b) Air temperature", "Air temperature (C)"),
                  2: ("(c) Atmospheric pressure", "Atmospheric pressure (hPa)")}[key]
        dep(a, xv, sv, key, *labels); a.tick_params(direction="out", length=3)
        f.savefig(OUT / f"{nm}.png"); plt.close(f)

# ---------------- Fig.10 : bidirectional cross-station transfer ----------------
# Use exactly the transfer split of cross_station_fusion.py: first 80% of the
# source record, split again 80/20 into fit/validation; explain the complete
# target record.  This remains a diagnostic LightGBM explanation, not an
# explanation of the five-member transferred ensemble.
import importlib.util
spec = importlib.util.spec_from_file_location("cross_station_fusion", ROOT / "src" / "cross_station_fusion.py")
CF = importlib.util.module_from_spec(spec); spec.loader.exec_module(CF)

def transfer(src, tgt):
    fit_ids, _, target_ids = CF.split_source(meta, y, src, tgt)
    m = fit(np.asarray(fit_ids))
    s, x = last_step_shap(m, np.asarray(target_ids))
    return s, x

sv_zw, xv_zw = transfer(ZS, GW)
sv_wz, xv_wz = transfer(GW, ZS)

fig, axs = plt.subplots(4, 2, figsize=(FIG_W, 6.20))
fig.subplots_adjust(left=0.165, right=0.968, top=0.905, bottom=0.062,
                    wspace=0.30, hspace=0.55)
rows = [("Wind speed", 3, "Wind speed (m/s)"),
        ("Temperature", 0, "Air temperature (C)"),
        ("Pressure", 2, "Atmospheric pressure (hPa)"),
        ("Humidity", 1, "Relative humidity (%)")]
ABBR = {"Zhongshan": "ZS", "Great Wall": "GW"}
letters = "abcdefgh"
k = 0
for r, (t, idx, xl) in enumerate(rows):
    for c, (s, x, tr_name) in enumerate([(sv_zw, xv_zw, "Zhongshan"), (sv_wz, xv_wz, "Great Wall")]):
        ax = axs[r, c]
        tar = "Great Wall" if tr_name == "Zhongshan" else "Zhongshan"
        dep(ax, x, s, idx, "", xl)
        ax.text(0.03, 0.90, f"({letters[k]})", transform=ax.transAxes,
                ha="left", va="center")
        ax.tick_params(direction="out", length=3)
        k += 1
for r in range(4):
    axs[r, 0].set_ylabel("SHAP value")
fig.text(0.295, 0.958, "Diagnostic LightGBM: ZS → GW\ncomplete target record", ha="center", va="center")
fig.text(0.775, 0.958, "Diagnostic LightGBM: GW → ZS\ncomplete target record", ha="center", va="center")

fig.savefig(OUT / "Fig10_transfer_dependence.png")
plt.close(fig)

print("saved to", OUT)
