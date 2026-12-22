# -*- coding: utf-8 -*-
"""
Temporal benchmark training for Antarctic strong-wind prediction.

Pipeline (mirrors the finalized modelling scripts of the original project):
  * read the two standardized CSVs produced by ``preprocessing``;
  * build sliding-window samples (past INPUT_STEPS steps -> future PRED_STEPS);
  * chronological 64% / 16% / 20% split per station;
  * fit member models, calibrate the decision threshold on the validation
    set under a recall >= 0.20 constraint, evaluate on the test set;
  * optional LSTM branch (skipped automatically when TensorFlow is absent);
  * persist the best-F1 model bundle to results/best_model.pkl.

Column and station names are English throughout and are defined in
``config``; the Chinese headers of the delivered workbooks are mapped once in
``src/preprocessing.py``. The sample metadata uses the keys station, pred_time,
target_start, target_end.

Usage:
    python -m src.model_training
"""
import json
import os
import pickle
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config

warnings.filterwarnings("ignore")

# -1 reproduces the archived multicore run.  Set WIND_MODEL_N_JOBS=1 in
# restricted sandboxes or on single-core machines where joblib's process pipes
# are unavailable; the estimators and their random seeds are unchanged.
N_JOBS = int(os.environ.get("WIND_MODEL_N_JOBS", "-1"))


def find_processed_file(station):
    candidates = [config.DATA_PROCESSED, config.DATA_RAW, Path(".")]
    pattern = f"{station.replace(' ', '')}_standardized*.csv"
    for d in candidates:
        files = sorted(d.glob(pattern)) if d.exists() else []
        if files:
            print(f"Using standardized data file: {files[-1]}")
            return files[-1]
    raise FileNotFoundError(
        f"No file matching {pattern} (searched: {[str(d) for d in candidates]})")


def read_station(path, station):
    df = pd.read_csv(path)
    need = list(dict.fromkeys([config.TIME_COL, config.TARGET_COL] + config.FEATURE_COLS))
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing the columns: {missing}")
    out = df[need].copy()
    out[config.STATION_KEY] = station
    out[config.TIME_COL] = pd.to_datetime(out[config.TIME_COL], errors="coerce")
    out = out.dropna(subset=[config.TIME_COL])
    for c in config.FEATURE_COLS:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.sort_values(config.TIME_COL).drop_duplicates(config.TIME_COL, keep="first").reset_index(drop=True)
    diffs = out[config.TIME_COL].diff().dropna().dt.total_seconds() / 3600
    bad = int((diffs != config.STEP_HOURS).sum())
    if bad > 0:
        raise ValueError(
            f"{station}: {bad} interval(s) differ from {config.STEP_HOURS} h; check the data first.")
    return out


def load_data():
    frames = [read_station(find_processed_file(s), s) for s in config.STATIONS]
    df = pd.concat(frames, ignore_index=True)
    return df, config.FEATURE_COLS


def build_samples_one_station(g, feature_cols):
    g = g.sort_values(config.TIME_COL).reset_index(drop=True)
    X, y, meta = [], [], []
    ts = g[config.TIME_COL]
    values = g[feature_cols].to_numpy(dtype=float)
    wind = g[config.TARGET_COL].to_numpy(dtype=float)
    n = len(g)
    skip_target_nan = ok_sample = 0
    for i in range(0, n - config.INPUT_STEPS - config.PRED_STEPS + 1):
        end_in = i + config.INPUT_STEPS - 1
        end_target = end_in + config.PRED_STEPS
        x_block = values[i:end_in + 1].copy()
        y_future = wind[end_in + 1:end_target + 1]
        if not np.isfinite(y_future).all():
            skip_target_nan += 1
            continue
        col_means = np.nanmean(x_block, axis=0)
        for c_idx in range(x_block.shape[1]):
            mask = np.isnan(x_block[:, c_idx])
            x_block[mask, c_idx] = col_means[c_idx]
        X.append(x_block)
        y.append(int(np.max(y_future) >= config.THRESHOLD))
        meta.append({config.STATION_KEY: g[config.STATION_KEY].iloc[0], "pred_time": ts.iloc[end_in],
                     "target_start": ts.iloc[end_in + 1], "target_end": ts.iloc[end_target]})
        ok_sample += 1
    print(f"[{g[config.STATION_KEY].iloc[0]}] dropped for missing target: {skip_target_nan}; "
          f"samples built: {ok_sample}")
    if not X:
        return np.empty((0, config.INPUT_STEPS, len(feature_cols))), np.array([], dtype=int), pd.DataFrame(meta)
    return np.stack(X), np.asarray(y, dtype=int), pd.DataFrame(meta)


def build_all_samples(df, feature_cols):
    parts = [build_samples_one_station(g, feature_cols)
             for _, g in df.groupby(config.STATION_KEY, sort=False)]
    X = np.concatenate([p[0] for p in parts], axis=0)
    y = np.concatenate([p[1] for p in parts], axis=0)
    meta = pd.concat([p[2] for p in parts], ignore_index=True)
    order = np.argsort(pd.to_datetime(meta["pred_time"]).astype("int64").to_numpy())
    return X[order], y[order], meta.iloc[order].reset_index(drop=True)


def chronological_split(meta, train_frac=config.TRAIN_FRAC, val_frac=config.VAL_FRAC):
    masks = {"train": [], "val": [], "test": []}
    for station, idx in meta.groupby(config.STATION_KEY).groups.items():
        m = meta.loc[idx].copy()
        t = pd.to_datetime(m["pred_time"])
        t0, t1 = t.min(), t.max()
        cut1 = t0 + (t1 - t0) * train_frac
        cut2 = t0 + (t1 - t0) * (train_frac + val_frac)
        input_start = t - pd.Timedelta(hours=config.STEP_HOURS * (config.INPUT_STEPS - 1))
        target_end = pd.to_datetime(m["target_end"])
        tr = target_end < cut1
        va = (input_start > cut1) & (target_end < cut2)
        te = input_start > cut2
        for name, mask in [("train", tr), ("val", va), ("test", te)]:
            masks[name].extend(m.index[mask].tolist())
    return {k: np.array(sorted(v), dtype=int) for k, v in masks.items()}


def choose_threshold(y, p, min_recall=0.20):
    if len(np.unique(y)) < 2:
        return 0.5
    precision, recall, thresholds = precision_recall_curve(y, p)
    if len(thresholds) == 0:
        return 0.5
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    eligible = np.where(recall[:-1] >= min_recall)[0]
    if len(eligible) == 0:
        return float(thresholds[int(np.argmax(recall[:-1]))])
    return float(thresholds[eligible[np.argmax(f1[eligible])]])


def metrics(y, p, threshold, pred=None):
    """Classification metrics at a decision threshold.

    ``pred`` can be supplied directly, which is needed when a pooled metric is
    assembled from several subsets that each use their own threshold.
    """
    if pred is None:
        pred = (p >= threshold).astype(int)
    else:
        pred = np.asarray(pred, dtype=int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)), "positive_rate": float(np.mean(y)), "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "F1": float(f1_score(y, pred, zero_division=0)),
        "ROC_AUC": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "PR_AUC_AP": float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else None,
        "MCC": float(matthews_corrcoef(y, pred)), "TN": int(tn), "FP": int(fp),
        "FN": int(fn), "TP": int(tp),
    }


def make_models():
    models = {
        "LogisticRegression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=3000, class_weight="balanced",
                                         random_state=config.RANDOM_STATE))]),
        "RandomForest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(n_estimators=400, min_samples_leaf=3,
                                             class_weight="balanced_subsample", n_jobs=N_JOBS,
                                             random_state=config.RANDOM_STATE))]),
        "ExtraTrees": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", ExtraTreesClassifier(n_estimators=400, min_samples_leaf=3,
                                           class_weight="balanced", n_jobs=N_JOBS,
                                           random_state=config.RANDOM_STATE))]),
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.03,
                                    subsample=0.8, colsample_bytree=0.8, reg_lambda=2,
                                    eval_metric="logloss", tree_method="hist", n_jobs=N_JOBS,
                                    random_state=config.RANDOM_STATE))])
    except Exception as e:
        print("Skipping XGBoost:", e)
    try:
        from lightgbm import LGBMClassifier
        models["LightGBM"] = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15,
                                     max_depth=4, class_weight="balanced", verbosity=-1,
                                     n_jobs=N_JOBS, random_state=config.RANDOM_STATE))])
    except Exception as e:
        print("Skipping LightGBM:", e)
    return models


def flatten(X):
    return X.reshape(len(X), -1)


def _fit_lstm(X, y, split, feature_dim):
    """LSTM benchmark, manuscript Section 2.4.

    * missing cells are imputed with the median of the corresponding window
      position and predictor, estimated on the training subset only;
    * feature standardization parameters are estimated on the training subset
      only;
    * LSTM(48, dropout 0.2) -> Dense(24, relu) -> Dropout(0.2) -> sigmoid;
    * Adam lr 0.001, binary cross-entropy, batch size 256, max 20 epochs;
    * minority-class weight = negative / positive ratio of the training subset;
    * early stopping patience 4, monitoring validation ROC-AUC.
    """
    import tensorflow as tf
    from tensorflow.keras import Model, layers
    tf.keras.utils.set_random_seed(config.RANDOM_STATE)

    train_block = X[split["train"]]
    position_median = np.nanmedian(train_block, axis=0)  # [steps, dim]
    position_median = np.nan_to_num(position_median, nan=0.0)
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
    net.fit(Xs[split["train"]], y[split["train"]],
            validation_data=(Xs[split["val"]], y[split["val"]]), epochs=20, batch_size=256,
            class_weight={0: 1.0, 1: neg / pos},
            callbacks=[tf.keras.callbacks.EarlyStopping(
                monitor="val_auc", mode="max", patience=4, restore_best_weights=True)],
            verbose=0)
    # Return the already imputed and standardized array.  Applying ``scale``
    # directly to the raw X later would reintroduce NaNs that the network never
    # saw during fitting.
    return net, scale, Xs


def run_temporal_benchmark(X, y, meta, feature_cols, out_dir=config.RESULTS_DIR,
                           run_lstm=True):
    split = chronological_split(meta)
    for k, ids in split.items():
        if len(ids) == 0:
            raise RuntimeError(f"The {k} split is empty.")
        print(f"{k}: n={len(ids)}, positive={y[ids].sum()}, prevalence={y[ids].mean():.4f}")
    Xf = flatten(X)
    results, pred_store = [], {}
    for name, model in make_models().items():
        model.fit(Xf[split["train"]], y[split["train"]])
        pv = model.predict_proba(Xf[split["val"]])[:, 1]
        thr = choose_threshold(y[split["val"]], pv)
        pt = model.predict_proba(Xf[split["test"]])[:, 1]
        row = {"model": name, **metrics(y[split["test"]], pt, thr)}
        results.append(row)
        pred_store[name] = {"threshold": thr, "val_prob": pv, "test_prob": pt}
        print(name, row)

    if run_lstm:
        try:
            net, scale, Xs = _fit_lstm(X, y, split, X.shape[-1])
            pv = net.predict(Xs[split["val"]], verbose=0).ravel()
            pt = net.predict(Xs[split["test"]], verbose=0).ravel()
            thr = choose_threshold(y[split["val"]], pv)
            row = {"model": "LSTM", **metrics(y[split["test"]], pt, thr)}
            results.append(row)
            pred_store["LSTM"] = {"threshold": thr, "val_prob": pv, "test_prob": pt}
            print("LSTM", row)
        except Exception as e:
            print("LSTM branch not run (TensorFlow missing or training failed):", repr(e))
    else:
        print("LSTM branch skipped (--no-lstm).")

    # Persist the deployable model for offline prediction. Only the five
    # conventional members are deployable: the LSTM is a benchmark that is fitted
    # on pooled records and kept outside the fusion (Section 2.4 / Figure 2), so it
    # never becomes the deployed bundle even when it has the highest F1.
    overall = max(results, key=lambda r: r["F1"])
    deployable = [r for r in results if r["model"] in make_models()]
    best_row = max(deployable, key=lambda r: r["F1"])
    best_name = best_row["model"]
    if overall["model"] != best_name:
        print(f"\nHighest-F1 member is {overall['model']} (F1={overall['F1']:.4f}); "
              f"it is a benchmark and is not deployed.")
    print(f"Best deployable member: {best_name}, F1={best_row['F1']:.4f}")
    best_model = make_models()[best_name]
    trainval_idx = np.concatenate([split["train"], split["val"]])
    best_model.fit(Xf[trainval_idx], y[trainval_idx])
    bundle = {
        "model": best_model,
        "member": best_name,
        "features": feature_cols,
        "input_steps": config.INPUT_STEPS,
        "wind_threshold": config.THRESHOLD,
        "decision_threshold": best_row["threshold"],
        "note": "best conventional (deployable) member; the LSTM benchmark is not deployed",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "best_model.pkl", "wb") as f:
        pickle.dump(bundle, f)
    print(f"Best model written to: {(out_dir / 'best_model.pkl').resolve()}")

    pd.DataFrame(results).to_csv(out_dir / "temporal_model_metrics.csv", index=False, encoding="utf-8-sig")
    test_meta = meta.iloc[split["test"]].reset_index(drop=True).copy()
    test_meta["y_true"] = y[split["test"]]
    for name, d in pred_store.items():
        test_meta[f"{name}_prob"] = d["test_prob"]
        test_meta[f"{name}_pred"] = (d["test_prob"] >= d["threshold"]).astype(int)
    test_meta.to_csv(out_dir / "test_predictions_with_timestamps0.csv", index=False, encoding="utf-8-sig")
    with open(out_dir / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump({"features": feature_cols, "input_steps": config.INPUT_STEPS,
                   "pred_steps": config.PRED_STEPS, "step_hours": config.STEP_HOURS,
                   "strong_wind_threshold_m_s": config.THRESHOLD,
                   "members": [r["model"] for r in results],
                   "deployed_member": best_name,
                   "deployed_decision_threshold": round(float(best_row["threshold"]), 6),
                   "split_counts": {k: int(len(v)) for k, v in split.items()}},
                  f, ensure_ascii=False, indent=2)
    return pd.DataFrame(results)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Temporal benchmark of the five members (+ optional LSTM).")
    ap.add_argument("--no-lstm", action="store_true",
                    help="skip the LSTM branch; the five conventional members and the "
                         "deployable bundle are still produced (no TensorFlow needed)")
    args = ap.parse_args(argv)

    df, feature_cols = load_data()
    print("Input features:", feature_cols)
    print("Records per station:", df.groupby(config.STATION_KEY).size().to_dict())
    X, y, meta = build_all_samples(df, feature_cols)
    if len(y) == 0:
        raise RuntimeError("No valid samples were built.")
    print(f"valid samples={len(y)}; positives={int(y.sum())}; positive rate={y.mean():.4f}")
    run_temporal_benchmark(X, y, meta, feature_cols, run_lstm=not args.no_lstm)
    print(f"Done. Results written to: {config.RESULTS_DIR.resolve()}")


if __name__ == "__main__":
    main()
