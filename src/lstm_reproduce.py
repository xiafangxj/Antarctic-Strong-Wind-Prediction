# -*- coding: utf-8 -*-
"""Reproduce the LSTM benchmark reported in Table 2 and Table 3.

The network is trained once on the pooled training subset of both stations and
then scored on the pooled test subset and on each station separately, exactly as
described in Section 2.4 of the manuscript.  Every training parameter, the
random seed and the number of epochs actually executed by the early-stopping
callback are written to ``results/lstm_reproduce.json`` so that the reported
numbers can be traced back to a run.

Usage:
    python src/lstm_reproduce.py [--epochs 20] [--batch-size 256] [--patience 4]

Reference values from the verified run (Table 2, Table 3):
    Zhongshan  F1 0.4608  ROC-AUC 0.9055  AP 0.4359
    Great Wall F1 0.4640  ROC-AUC 0.9026  AP 0.4643
    pooled     F1 0.4625  ROC-AUC 0.9034  AP 0.4427
    station mean F1 0.4624, ROC-AUC 0.9040
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.preprocessing import StandardScaler

import config
import model_training as mt


def fit_lstm_logged(X, y, split, feature_dim, epochs, batch_size, patience):
    """Same architecture as ``model_training._fit_lstm`` but returns the history."""
    import tensorflow as tf
    from tensorflow.keras import Model, layers

    tf.keras.utils.set_random_seed(config.RANDOM_STATE)

    train_block = X[split["train"]]
    position_median = np.nan_to_num(np.nanmedian(train_block, axis=0), nan=0.0)
    X_imp = np.where(np.isnan(X), position_median[None, :, :], X)
    scaler = StandardScaler().fit(X_imp[split["train"]].reshape(-1, feature_dim))

    def scale(a):
        return scaler.transform(a.reshape(-1, feature_dim)).reshape(a.shape).astype("float32")

    Xs = scale(X_imp)
    pos = max(int(y[split["train"]].sum()), 1)
    neg = max(int(len(split["train"]) - pos), 1)

    inp = layers.Input(shape=(config.INPUT_STEPS, feature_dim))
    z = layers.LSTM(48, dropout=0.2)(inp)
    z = layers.Dense(24, activation="relu")(z)
    z = layers.Dropout(0.2)(z)
    out = layers.Dense(1, activation="sigmoid")(z)
    net = Model(inp, out)
    net.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                loss="binary_crossentropy",
                metrics=[tf.keras.metrics.AUC(name="auc")])
    hist = net.fit(Xs[split["train"]], y[split["train"]],
                   validation_data=(Xs[split["val"]], y[split["val"]]),
                   epochs=epochs, batch_size=batch_size,
                   class_weight={0: 1.0, 1: neg / pos},
                   callbacks=[tf.keras.callbacks.EarlyStopping(
                       monitor="val_auc", mode="max", patience=patience,
                       restore_best_weights=True)],
                   verbose=2)
    # Keep the imputed/standardized array used for fitting; the raw X still
    # contains NaNs in cells that required training-median imputation.
    return net, scale, hist, neg / pos, Xs


def station_metrics(df, prob, threshold):
    out = {}
    for station, g in df.groupby("station"):
        y = g["label"].to_numpy()
        p = prob[g.index.to_numpy()]
        pred = (p >= threshold).astype(int)
        out[station] = {
            "n": int(len(g)), "positives": int(y.sum()),
            "accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "roc_auc": roc_auc_score(y, p),
            "ap": average_precision_score(y, p),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--out", default=str(config.RESULTS_DIR / "lstm_reproduce.json"))
    args = ap.parse_args()

    df, feature_cols = mt.load_data()
    X, y, meta = mt.build_all_samples(df, feature_cols)
    split = mt.chronological_split(meta)

    net, scale, hist, cls_weight, Xs = fit_lstm_logged(
        X, y, split, X.shape[-1], args.epochs, args.batch_size, args.patience)

    pv = net.predict(Xs[split["val"]], verbose=0).ravel()
    pt = net.predict(Xs[split["test"]], verbose=0).ravel()
    thr = mt.choose_threshold(y[split["val"]], pv)

    test = meta.iloc[split["test"]].reset_index(drop=True).copy()
    test["station"] = meta.iloc[split["test"]]["station"].to_numpy()
    test["label"] = y[split["test"]]

    rows = []
    per_station = station_metrics(test, pt, thr)
    for station in [st for st in config.STATIONS if st in per_station]:
        rows.append({"station": station, **per_station[station]})
    pred_all = (pt >= thr).astype(int)
    rows.append({"station": "Both stations (pooled)",
                 "n": int(len(test)), "positives": int(test["label"].sum()),
                 "accuracy": accuracy_score(test["label"], pred_all),
                 "precision": precision_score(test["label"], pred_all, zero_division=0),
                 "recall": recall_score(test["label"], pred_all, zero_division=0),
                 "f1": f1_score(test["label"], pred_all, zero_division=0),
                 "roc_auc": roc_auc_score(test["label"], pt),
                 "ap": average_precision_score(test["label"], pt)})

    epochs_run = len(hist.history["loss"])
    report = {
        "parameters": {
            "seed": config.RANDOM_STATE, "units": 48, "dropout": 0.2,
            "dense_units": 24, "learning_rate": 0.001, "loss": "binary_crossentropy",
            "batch_size": args.batch_size, "max_epochs": args.epochs,
            "early_stopping_monitor": "val_auc", "patience": args.patience,
            "restore_best_weights": True,
            "minority_class_weight": round(cls_weight, 4),
            "input_steps": config.INPUT_STEPS, "n_features": len(feature_cols),
            "train_n": int(len(split["train"]))},
        "epochs_run": epochs_run,
        "val_auc_by_epoch": [round(v, 4) for v in hist.history.get("val_auc", [])],
        "decision_threshold": round(float(thr), 4),
        "metrics": rows,
    }
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(Path(args.out).with_suffix(".csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame({"y_true": y[split["test"]], "lstm_prob": pt,
                  "station": test["station"]}).to_csv(
        config.RESULTS_DIR / "lstm_test_predictions.csv", index=False, encoding="utf-8-sig")

    print(json.dumps({"epochs_run": epochs_run, "threshold": round(float(thr), 4),
                      "metrics": rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
