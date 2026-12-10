# -*- coding: utf-8 -*-
"""
F1-score-weighted soft-voting ensemble (manuscript Section 2.6 / 3.3).

Fusion members are the five conventional classifiers only:
Logistic Regression, Random Forest, Extra Trees, XGBoost, LightGBM.
The LSTM is kept as an independent deep-learning benchmark and is NOT a
fusion member.

Weights
-------
For each station, each member's weight is proportional to its F1-score on
that station's validation subset; weights are normalized to sum to one.
The test subset is never used for weight estimation or threshold selection.
The fused probability is the weighted average of member probabilities; the
decision threshold is calibrated on the validation fused probability.

Usage:
    python src/ensemble.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import config
import model_training as mt

MEMBERS = ["LogisticRegression", "RandomForest", "ExtraTrees", "XGBoost", "LightGBM"]


def _f1_at_threshold(y, prob, threshold):
    from sklearn.metrics import f1_score
    return f1_score(y, (prob >= threshold).astype(int), zero_division=0)


def build_ensemble(y, meta, split, pred_store, out_dir=config.RESULTS_DIR):
    """Compute per-station F1-weighted fusion and evaluate on the test set.

    Parameters
    ----------
    y : ndarray
        Sample labels, aligned with ``meta``.
    meta : pd.DataFrame
        Sample metadata (站点, 预测时刻, ...).
    split : dict
        Chronological split indices from ``mt.chronological_split``.
    pred_store : dict
        ``{model: {"threshold":..., "val_prob":..., "test_prob":...}}``.

    Returns
    -------
    metrics_df : pd.DataFrame
        Per-station and pooled ensemble metrics.
    pred_df : pd.DataFrame
        Ensemble probability and label for every test sample.
    weights_df : pd.DataFrame
        Per-station normalized fusion weights.
    """
    stations = sorted(meta["站点"].unique())
    val_ids, test_ids = split["val"], split["test"]

    # Per-station validation F1 -> normalized weights
    weight_rows = []
    station_weights = {}
    for station in stations:
        s_mask = (meta["站点"].to_numpy() == station)
        s_val = np.intersect1d(val_ids, np.where(s_mask)[0], assume_unique=False)
        f1s = {}
        for m in MEMBERS:
            f1s[m] = _f1_at_threshold(y[s_val], pred_store[m]["val_prob"],
                                       pred_store[m]["threshold"])
        total = sum(f1s.values())
        w = {m: (f1s[m] / total if total > 0 else 1.0 / len(MEMBERS)) for m in MEMBERS}
        station_weights[station] = w
        for m in MEMBERS:
            weight_rows.append({"站点": station, "model": m, "val_f1": round(f1s[m], 4),
                                 "weight": round(w[m], 6)})

    # Fuse test probabilities per station; calibrate threshold on validation
    fused_test = np.zeros(len(y))
    fused_val = np.zeros(len(y))
    for station in stations:
        s_mask = (meta["站点"].to_numpy() == station)
        s_val = np.intersect1d(val_ids, np.where(s_mask)[0], assume_unique=False)
        s_test = np.intersect1d(test_ids, np.where(s_mask)[0], assume_unique=False)
        w = station_weights[station]
        fused_val[s_val] = sum(w[m] * pred_store[m]["val_prob"][s_val] for m in MEMBERS)
        fused_test[s_test] = sum(w[m] * pred_store[m]["test_prob"][s_test] for m in MEMBERS)

    thr = mt.choose_threshold(y[val_ids], fused_val[val_ids])

    metrics_rows = []
    test_meta = meta.iloc[test_ids].reset_index(drop=True).copy()
    test_meta["y_true"] = y[test_ids]
    test_meta["ens_prob"] = fused_test[test_ids]
    test_meta["ens_pred"] = (fused_test[test_ids] >= thr).astype(int)

    for station in stations:
        sub = test_meta[test_meta["站点"] == station]
        row = {"站点": station, "model": "F1-weighted Soft Voting",
               **mt.metrics(sub["y_true"].to_numpy(), sub["ens_prob"].to_numpy(), thr)}
        metrics_rows.append(row)
    pooled = {"站点": "Both stations (pooled)", "model": "F1-weighted Soft Voting",
              **mt.metrics(test_meta["y_true"].to_numpy(), test_meta["ens_prob"].to_numpy(), thr)}
    metrics_rows.append(pooled)

    out_dir.mkdir(parents=True, exist_ok=True)
    test_meta[["站点", "预测时刻", "y_true", "ens_prob", "ens_pred"]].to_csv(
        out_dir / "ensemble_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(metrics_rows).to_csv(out_dir / "ensemble_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(weight_rows).to_csv(out_dir / "ensemble_weights.csv", index=False, encoding="utf-8-sig")
    return pd.DataFrame(metrics_rows), test_meta, pd.DataFrame(weight_rows)


def main():
    """Re-run the temporal benchmark and build the ensemble on its outputs."""
    df, feature_cols = mt.load_data()
    X, y, meta = mt.build_all_samples(df, feature_cols)
    split = mt.chronological_split(meta)
    Xf = mt.flatten(X)

    pred_store = {}
    for name, model in mt.make_models().items():
        model.fit(Xf[split["train"]], y[split["train"]])
        pv = model.predict_proba(Xf[split["val"]])[:, 1]
        pt = model.predict_proba(Xf[split["test"]])[:, 1]
        thr = mt.choose_threshold(y[split["val"]], pv)
        pred_store[name] = {"threshold": thr, "val_prob": pv, "test_prob": pt}

    metrics_df, _, weights_df = build_ensemble(y, meta, split, pred_store)
    print(metrics_df.to_string(index=False))
    print("\nweights:")
    print(weights_df.to_string(index=False))


if __name__ == "__main__":
    main()
