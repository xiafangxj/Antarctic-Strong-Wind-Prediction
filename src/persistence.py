# -*- coding: utf-8 -*-
"""
Naive persistence benchmark (manuscript Section 2.5).

The persistence forecast carries the last wind speed of the input window
forward as the target-time forecast:

* binary decision: last-step wind speed >= 15.0 m/s -> strong wind event;
* ranking score for ROC-AUC / AP: the continuous last-step wind speed itself;
* samples whose last-step wind is missing are assigned score 0 and a negative
  forecast.

The benchmark has no fitted parameters and its decision rule is identical to
the event definition; it is evaluated on exactly the same samples as the
fitted models (held-out test subsets within stations; complete target-station
record under cross-station transfer).

Usage:
    python src/persistence.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score)

import config
import model_training as mt


def build_samples_with_lastwind(df, feature_cols):
    """Sliding-window samples retaining the last-step input wind speed."""
    parts = []
    for _, g in df.groupby("station", sort=False):
        g = g.sort_values(config.TIME_COL).reset_index(drop=True)
        wind = g[config.TARGET_COL].to_numpy(dtype=float)
        ts = g[config.TIME_COL]
        rows = []
        for i in range(0, len(g) - config.INPUT_STEPS - config.PRED_STEPS + 1):
            end_in = i + config.INPUT_STEPS - 1
            end_target = end_in + config.PRED_STEPS
            y_future = wind[end_in + 1:end_target + 1]
            if not np.isfinite(y_future).all():
                continue
            last_wind = wind[end_in]
            rows.append({
                "station": g["station"].iloc[0],
                "pred_time": ts.iloc[end_in],
                "target_end": ts.iloc[end_target],
                "y": int(np.max(y_future) >= config.THRESHOLD),
                "last_wind": last_wind,
            })
        parts.append(pd.DataFrame(rows))
    meta = pd.concat(parts, ignore_index=True)
    order = np.argsort(pd.to_datetime(meta["pred_time"]).astype("int64").to_numpy())
    return meta.iloc[order].reset_index(drop=True)


def persistence_metrics(y, last_wind):
    last_wind = np.asarray(last_wind, dtype=float)
    missing = ~np.isfinite(last_wind)
    score = np.where(missing, 0.0, last_wind)
    pred = (score >= config.THRESHOLD).astype(int)
    y = np.asarray(y)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    row = {
        "n": int(len(y)), "positive_rate": float(np.mean(y)),
        "threshold": float(config.THRESHOLD),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "F1": float(f1_score(y, pred, zero_division=0)),
        "ROC_AUC": float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else None,
        "PR_AUC_AP": float(average_precision_score(y, score)) if len(np.unique(y)) == 2 else None,
        "MCC": float(matthews_corrcoef(y, pred)),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }
    return row


def main(out_dir=config.RESULTS_DIR):
    df, feature_cols = mt.load_data()
    meta = build_samples_with_lastwind(df, feature_cols)
    y = meta["y"].to_numpy()
    split = mt.chronological_split(meta)

    rows = []
    # Within-station held-out test subsets
    present = set(meta["station"].unique())
    for station in [s for s in config.STATIONS if s in present]:
        s_mask = (meta["station"].to_numpy() == station)
        ids = np.intersect1d(split["test"], np.where(s_mask)[0], assume_unique=False)
        r = persistence_metrics(y[ids], meta["last_wind"].to_numpy()[ids])
        rows.append({"scenario": f"{station} (within station)", "transfer": "-", **r})

    # Cross-station: persistence evaluated on the complete target-station record
    for source, target in config.TRANSFER_PAIRS:
        tgt = np.where(meta["station"].to_numpy() == target)[0]
        r = persistence_metrics(y[tgt], meta["last_wind"].to_numpy()[tgt])
        rows.append({"scenario": f"{source} to {target} (transfer)",
                     "transfer": config.transfer_label(source, target), **r})

    out_dir.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "persistence_metrics.csv", index=False, encoding="utf-8-sig")
    print(out.to_string(index=False))
    print(f"\nWritten to: {(out_dir / 'persistence_metrics.csv').resolve()}")


if __name__ == "__main__":
    main()
