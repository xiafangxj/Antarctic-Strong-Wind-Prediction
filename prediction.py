# -*- coding: utf-8 -*-
"""
Offline prediction with the persisted best-F1 model.

The bundle written by ``model_training`` contains the fitted sklearn Pipeline,
feature order, window length, the strong-wind physical threshold and the
validation-calibrated decision threshold.

Usage:
    python -m src.prediction                          # predict on the latest window
    python -m src.prediction --bundle results/best_model.pkl
"""
import argparse
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import config
import model_training as mt


def load_bundle(path=config.RESULTS_DIR / "best_model.pkl"):
    with open(path, "rb") as f:
        bundle = pickle.load(f)
    return bundle


def predict_window(bundle, window):
    """Predict probability and label for one input window.

    Parameters
    ----------
    bundle : dict
        Output of model_training persistence.
    window : array-like, shape (INPUT_STEPS, n_features)
        Feature block in the same order as bundle["features"].

    Returns
    -------
    prob : float
        Predicted probability of a strong-wind event.
    label : int
        1 = strong wind (probability >= decision threshold), 0 otherwise.
    """
    window = np.asarray(window, dtype=float)
    if window.shape[0] != bundle["input_steps"]:
        raise ValueError(f"窗口长度应为 {bundle['input_steps']}，实际 {window.shape[0]}")
    x = window.reshape(1, -1)
    prob = float(bundle["model"].predict_proba(x)[0, 1])
    # 新版包带 decision_threshold；归档旧包仅有物理阈值 threshold，缺省按 0.5 判定
    decision_thr = bundle.get("decision_threshold", 0.5)
    label = int(prob >= decision_thr)
    return prob, label


def latest_window(station="中山站"):
    """Read the standardized CSV and return the last INPUT_STEPS rows as a window."""
    path = mt.find_processed_file(station)
    df = pd.read_csv(path)
    for c in config.FEATURE_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.sort_values(config.TIME_COL).reset_index(drop=True)
    block = df[config.FEATURE_COLS].tail(config.INPUT_STEPS).to_numpy(dtype=float)
    return block, df.iloc[-1][config.TIME_COL]


def main():
    parser = argparse.ArgumentParser(description="加载最佳模型进行强风预测")
    parser.add_argument("--bundle", default=str(config.RESULTS_DIR / "best_model.pkl"))
    parser.add_argument("--station", default="中山站", choices=["中山站", "长城站"])
    args = parser.parse_args()

    bundle = load_bundle(Path(args.bundle))
    window, last_time = latest_window(args.station)
    prob, label = predict_window(bundle, window)
    decision_thr = bundle.get("decision_threshold", 0.5)
    print(f"站点: {args.station}  末次观测时刻: {last_time}")
    print(f"强风概率: {prob:.4f}  决策阈值: {decision_thr:.4f}  "
          f"预测标签: {'强风' if label == 1 else '非强风'}")


if __name__ == "__main__":
    main()
