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
    path = Path(path)
    if not path.exists():
        raise SystemExit(
            f"No model bundle at {path}. Run `python src/model_training.py` first: it "
            f"writes results/best_model.pkl (the best deployable conventional member).")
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
        raise ValueError(
            f"Expecting a window of {bundle['input_steps']} steps, got {window.shape[0]}")
    x = window.reshape(1, -1)
    prob = float(bundle["model"].predict_proba(x)[0, 1])
    # New bundles store decision_threshold; the archived older bundle only has the
    # physical threshold, in which case the decision falls back to 0.5.
    decision_thr = bundle.get("decision_threshold", 0.5)
    label = int(prob >= decision_thr)
    return prob, label


def latest_window(station=config.STATIONS[0]):
    """Read the standardized CSV and return the last INPUT_STEPS rows as a window."""
    path = mt.find_processed_file(station)
    df = pd.read_csv(path)
    for c in config.FEATURE_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.sort_values(config.TIME_COL).reset_index(drop=True)
    block = df[config.FEATURE_COLS].tail(config.INPUT_STEPS).to_numpy(dtype=float)
    return block, df.iloc[-1][config.TIME_COL]


def main():
    parser = argparse.ArgumentParser(description="Strong-wind prediction with the persisted best model")
    parser.add_argument("--bundle", default=str(config.RESULTS_DIR / "best_model.pkl"))
    parser.add_argument("--station", default=config.STATIONS[0], choices=config.STATIONS)
    args = parser.parse_args()

    bundle = load_bundle(Path(args.bundle))
    window, last_time = latest_window(args.station)
    prob, label = predict_window(bundle, window)
    decision_thr = bundle.get("decision_threshold", 0.5)
    print(f"Station: {args.station}  last observation: {last_time}")
    print(f"Strong-wind probability: {prob:.4f}  decision threshold: {decision_thr:.4f}  "
          f"predicted label: {'strong wind' if label == 1 else 'no strong wind'}")


if __name__ == "__main__":
    main()
