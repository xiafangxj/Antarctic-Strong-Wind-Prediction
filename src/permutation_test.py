# -*- coding: utf-8 -*-
"""
Permutation check of the surface-pressure dependence reported in Section 3.5.

For each station a diagnostic LightGBM with the manuscript hyperparameters is
fitted on the station training split and the station test split is scored.  The
four-step pressure trajectory is then permuted as a whole across samples (one
shared random permutation for all lags, seed 42).  This keeps each pressure
trajectory intact while breaking its association with the label.  A drop in
ROC-AUC / AP indicates reliance on pressure-related information; it does not by
itself establish the sign or monotonicity of a SHAP dependence curve.  Results
are written to
``results/permutation_pressure.csv``.

Usage
-----
    python src/permutation_test.py [--repeats 20]
"""
import argparse
import json

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline

import config
import model_training as mt

PRESSURE = "pressure"


def fit_lgbm(x_train, y_train):
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15,
                                 max_depth=4, class_weight="balanced", verbosity=-1,
                                 random_state=config.RANDOM_STATE))])
    pipe.fit(x_train, y_train)
    return pipe


def main():
    ap = argparse.ArgumentParser(description="Pressure-permutation check of the SHAP dependence analysis")
    ap.add_argument("--repeats", type=int, default=20, help="number of shuffles per station")
    args = ap.parse_args()

    df, feature_cols = mt.load_data()
    X, y, meta = mt.build_all_samples(df, feature_cols)
    split = mt.chronological_split(meta)
    n_steps, n_feat = X.shape[1], X.shape[2]
    p_idx = feature_cols.index(PRESSURE)

    rows = []
    rng = np.random.default_rng(config.RANDOM_STATE)
    for station in config.STATIONS:
        st = np.where(meta["station"].to_numpy() == station)[0]
        tr = np.intersect1d(st, split["train"])
        te = np.intersect1d(st, split["test"])

        pipe = fit_lgbm(X[tr].reshape(len(tr), -1), y[tr])
        prob = pipe.predict_proba(X[te].reshape(len(te), -1))[:, 1]
        base_auc = roc_auc_score(y[te], prob)
        base_ap = average_precision_score(y[te], prob)

        aucs, aps = [], []
        for _ in range(args.repeats):
            x_perm = X[te].copy()
            perm = rng.permutation(len(te))
            # Permute whole four-step pressure trajectories, not each lag
            # independently, so the within-window temporal shape is preserved.
            x_perm[:, :, p_idx] = X[te][perm, :, p_idx]
            p2 = pipe.predict_proba(x_perm.reshape(len(te), -1))[:, 1]
            aucs.append(roc_auc_score(y[te], p2))
            aps.append(average_precision_score(y[te], p2))

        rows.append({
            "station": station,
            "n_test": len(te),
            "roc_auc_base": round(base_auc, 4),
            "roc_auc_permuted_mean": round(float(np.mean(aucs)), 4),
            "roc_auc_permuted_sd": round(float(np.std(aucs, ddof=1)), 4),
            "ap_base": round(base_ap, 4),
            "ap_permuted_mean": round(float(np.mean(aps)), 4),
            "ap_permuted_sd": round(float(np.std(aps, ddof=1)), 4),
            "repeats": args.repeats,
            "seed": config.RANDOM_STATE,
            "window": f"{n_feat} features x {n_steps} steps",
            "permutation_unit": "four-step pressure trajectory (same permutation for all lags)",
        })
        print(station, rows[-1])

    out_csv = config.RESULTS_DIR / "permutation_pressure.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8-sig")
    out_json = config.RESULTS_DIR / "permutation_pressure.json"
    out_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("written", out_csv)


if __name__ == "__main__":
    main()
