# -*- coding: utf-8 -*-
"""
SHAP analysis for the standardized-pipeline LightGBM model.

Regenerates:
  * Fig.6  per-station mean |SHAP| ranking (two-panel + single panels);
  * Fig.9  pooled two-station SHAP beeswarm summary;
  * results/shap_importance.csv, the grouped mean |SHAP| table quoted in
    Section 3.5 (written by every run; use --importance-only to write the
    table without touching the figures).

Only the six predictors actually fed to the model are shown; cloud cover,
daily Tmax/Tmin and daily max wind are NOT model features and are excluded.

Usage:
    python src/shap_analysis.py
    python src/shap_analysis.py --importance-only
"""
import argparse
import csv
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

import config
import model_training as mt

warnings.filterwarnings("ignore")

# Figures 6 and 9 follow the shared manuscript figure specification: 4.90 in
# printed width (the width of the text block) with 10.2 pt lettering, inserted
# 1:1 so that the figure type matches the body text and the other figures.
# Set EXPORT_PANELS to True to additionally write the single-panel crops
# Fig6_panel_a/b.png, which are presentation aids and not part of the released
# figure set.
FIG6_W, FIG6_H = 4.90, 4.75
FIG9_W, FIG9_H = 4.90, 2.70
EXPORT_PANELS = False
plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 10.2,
    "axes.labelsize": 10.2,
    "axes.titlesize": 10.2,
    "xtick.labelsize": 10.2,
    "ytick.labelsize": 10.2,
    "legend.fontsize": 10.2,
    "axes.linewidth": 0.8,
    "savefig.dpi": 300,
})

OUT_DIR = config.FIGURES_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_EN = ["Air temperature (°C)", "Relative humidity (%)", "Atmospheric pressure (hPa)",
              "Wind speed (m/s)", "Wind direction (sin)", "Wind direction (cos)"]
# sin/cos are merged into one physical predictor for ranking/summary
GROUP = [0, 1, 2, 3, 4, 4]
GROUP_NAMES = ["Air temperature (°C)", "Relative humidity (%)", "Atmospheric pressure (hPa)",
               "Wind speed (m/s)", "Wind direction (sin/cos)"]
ZS, GW = config.STATIONS
COLOR = {ZS: "#1f77b4", GW: "#d62728"}


def fit_lgbm(tr, Xf, y):
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15,
                                 max_depth=4, class_weight="balanced", verbosity=-1,
                                 random_state=config.RANDOM_STATE))])
    pipe.fit(Xf[tr], y[tr])
    return pipe


def station_ids(meta, station, split_key, split):
    st = np.where(meta["station"].to_numpy() == station)[0]
    return np.intersect1d(st, split[split_key], assume_unique=False)


def mean_abs_importance(sv_block):
    """Grouped mean absolute SHAP over samples and lags.

    Sine and cosine are two encodings of one physical variable.  Their signed
    SHAP contributions are therefore added *within the same sample and lag*
    before taking the absolute value.  Adding mean|SHAP_sin| and
    mean|SHAP_cos| would double-count opposing angular effects.
    """
    raw_importance = np.abs(sv_block).mean(axis=(0, 1))
    grouped = np.zeros(np.max(GROUP) + 1)
    grouped[:4] = raw_importance[:4]
    direction = sv_block[:, :, 4] + sv_block[:, :, 5]
    grouped[4] = float(np.abs(direction).mean())
    return grouped


def main():
    ap = argparse.ArgumentParser(description="SHAP importance ranking, beeswarm summary and the grouped importance table")
    ap.add_argument("--importance-only", action="store_true",
                    help="write results/shap_importance.csv and skip the figures")
    args = ap.parse_args()

    df, feature_cols = mt.load_data()
    X, y, meta = mt.build_all_samples(df, feature_cols)
    split = mt.chronological_split(meta)
    Xf = mt.flatten(X)

    shap_by_station, xval_by_station = {}, {}
    for station in (ZS, GW):
        tr = station_ids(meta, station, "train", split)
        te = station_ids(meta, station, "test", split)
        pipe = fit_lgbm(tr, Xf, y)
        # The classifier was fitted on median-imputed features.  Explain
        # exactly those imputed inputs, not the raw matrix containing NaNs.
        xte = pipe.named_steps["imputer"].transform(Xf[te])
        explainer = shap.TreeExplainer(pipe.named_steps["model"])
        sv = explainer.shap_values(xte)
        sv = sv[1] if isinstance(sv, list) else sv
        shap_by_station[station] = sv.reshape(len(te), config.INPUT_STEPS, len(feature_cols))
        xval_by_station[station] = xte.reshape(len(te), config.INPUT_STEPS, len(feature_cols))
        print(station, "train", len(tr), "test", len(te))

    # Grouped mean |SHAP| table of Section 3.5 (written by every run).
    imp_rows = []
    for station in (GW, ZS):
        imp = mean_abs_importance(shap_by_station[station])
        for name, value in zip(GROUP_NAMES, imp):
            imp_rows.append({"station": station, "predictor": name,
                             "mean_abs_shap": round(float(value), 4)})
        ranked = sorted(zip(GROUP_NAMES, imp), key=lambda kv: -kv[1])
        print(station, [(n, round(float(v), 4)) for n, v in ranked])
    imp_path = config.RESULTS_DIR / "shap_importance.csv"
    with open(imp_path, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=["station", "predictor", "mean_abs_shap"])
        writer.writeheader()
        writer.writerows(imp_rows)
    print("written", imp_path)
    if args.importance_only:
        return

    def draw_panel(ax, station, title):
        imp = mean_abs_importance(shap_by_station[station])
        order = np.argsort(imp)
        ax.barh([GROUP_NAMES[i] for i in order], imp[order], color=COLOR[station],
                edgecolor="black", linewidth=0.6)
        ax.set_xlabel("Mean absolute SHAP value")
        ax.set_title(title, pad=3)
        ax.spines[["top", "right"]].set_visible(False)

    # The published figure stacks the two stations vertically.
    fig, axes = plt.subplots(2, 1, figsize=(FIG6_W, FIG6_H), sharex=True)
    for ax, station, title in zip(axes, (GW, ZS), ("(a) Great Wall Station", "(b) Zhongshan Station")):
        draw_panel(ax, station, title)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT_DIR / "Fig6_shap_ranking.png", dpi=300)
    plt.close(fig)

    if EXPORT_PANELS:
        for station, fname, title in ((GW, "Fig6_panel_a.png", "(a) Great Wall Station"),
                                      (ZS, "Fig6_panel_b.png", "(b) Zhongshan Station")):
            fig, ax = plt.subplots(figsize=(FIG6_W, 2.4))
            draw_panel(ax, station, title)
            fig.tight_layout(pad=0.3)
            fig.savefig(OUT_DIR / fname, dpi=300)
            plt.close(fig)

    # Fig.9: pooled display over the two station test sets.  Keep all six
    # encoded inputs separate: sin and cos have different units/interpretation,
    # so an averaged "direction value" would not be a physically meaningful
    # colour scale.
    sv_all = np.concatenate([shap_by_station[s].mean(axis=1) for s in (ZS, GW)])
    val_all = np.concatenate([xval_by_station[s].mean(axis=1) for s in (ZS, GW)])
    order = np.argsort(np.abs(sv_all).mean(axis=0))[::-1]
    rng = np.random.default_rng(42)
    keep = rng.choice(len(sv_all), 5000, replace=False) if len(sv_all) > 5000 else np.arange(len(sv_all))
    plt.figure(figsize=(FIG9_W, FIG9_H))
    for rank, j in enumerate(order):
        v = val_all[keep, j]
        lo, hi = np.nanmin(v), np.nanmax(v)
        v = (v - lo) / (hi - lo + 1e-12)
        v = np.nan_to_num(v, nan=0.5)
        jitter = rng.normal(0, 0.05, len(keep))
        plt.scatter(sv_all[keep, j], rank + jitter, c=v, cmap="coolwarm", s=4, alpha=0.75,
                    edgecolors="none")
    plt.yticks(range(len(order)), [FEATURE_EN[i] for i in order])
    plt.xlabel("SHAP value (impact on model output)")
    # The caption defines the within-feature min-max colour scale; omitting
    # the outside vertical label keeps every artist inside the 4.9-in canvas.
    plt.colorbar()
    plt.tight_layout(pad=0.3)
    plt.savefig(OUT_DIR / "Fig9_shap_summary.png", dpi=300)
    plt.close(plt.gcf())
    print("saved:", OUT_DIR)


if __name__ == "__main__":
    main()
