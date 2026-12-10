
# -*- coding: utf-8 -*-
"""
Quick test for Antarctic Strong-Wind Prediction.
Run from the repository root:
    python quick_test.py
"""

import numpy as np
import pandas as pd

from src import config
from src import model_training as mt


def main():
    print("Starting Antarctic strong-wind prediction quick test...")

    # 1. Check project configuration
    assert config.THRESHOLD == 15.0
    assert config.INPUT_STEPS == 4
    assert config.PRED_STEPS == 1
    assert len(config.FEATURE_COLS) == 6
    print("[PASS] Project configuration")

    # 2. Create a small synthetic dataset (no original data required)
    n = 12
    timestamps = pd.date_range(
        "2020-01-01", periods=n, freq="6h"
    )

    data = {
        config.TIME_COL: timestamps,
        config.TARGET_COL: [
            10, 12, 16, 11, 18, 9,
            13, 17, 8, 11, 16, 10
        ],
        "站点": ["中山站"] * n,
    }

    for i, col in enumerate(config.FEATURE_COLS):
        data[col] = np.linspace(1 + i, 12 + i, n)

    df = pd.DataFrame(data)

    # 3. Test sliding-window sample construction
    X, y, meta = mt.build_samples_one_station(
        df, config.FEATURE_COLS
    )

    assert X.shape == (8, config.INPUT_STEPS, len(config.FEATURE_COLS))
    assert len(y) == 8
    assert len(meta) == 8
    assert set(np.unique(y)).issubset({0, 1})
    print("[PASS] Sliding-window sample construction")
    print("[PASS] Strong-wind label generation")

    # 4. Test prediction threshold selection and evaluation metrics
    y_true = np.array([0, 1, 0, 1])
    probabilities = np.array([0.1, 0.8, 0.3, 0.9])

    threshold = mt.choose_threshold(y_true, probabilities)
    scores = mt.metrics(y_true, probabilities, threshold)

    assert 0 <= threshold <= 1
    assert "F1" in scores
    assert "ROC_AUC" in scores
    assert scores["F1"] >= 0

    print("[PASS] Decision threshold selection")
    print("[PASS] Model evaluation metrics")

    print("\nAll quick tests passed successfully.")


if __name__ == "__main__":
    main()

