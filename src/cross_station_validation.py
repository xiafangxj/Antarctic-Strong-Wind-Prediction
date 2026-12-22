# -*- coding: utf-8 -*-
"""
Cross-station transfer validation of the individual member models.

Model fitting, weighting and prediction of the *fusion* under transfer are
implemented in ``src/cross_station_fusion.py``; this module deliberately keeps
only the single-model benchmark, so that there is exactly one implementation of
the transferred ensemble.

For each bidirectional transfer (Zhongshan Station -> Great Wall Station and the
reverse direction; in the code the two stations are addressed by their data keys):
  * sort source-station samples by time;
  * first 80% of the source split 80/20 into fit / validation; the validation
    segment calibrates the decision threshold;
  * the whole target station is used only for final evaluation.

Mirrors the cross-station routine of the finalized modelling scripts.

Usage:
    python -m src.cross_station_validation
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import config
import model_training as mt


def run_cross_station(X, y, meta, out_dir=config.RESULTS_DIR):
    rows = []
    Xf = mt.flatten(X)
    for source, target in config.TRANSFER_PAIRS:
        src = np.where(meta["station"].to_numpy() == source)[0]
        tgt = np.where(meta["station"].to_numpy() == target)[0]
        src = src[np.argsort(pd.to_datetime(meta.iloc[src]["pred_time"]).astype("int64").to_numpy())]
        tgt = tgt[np.argsort(pd.to_datetime(meta.iloc[tgt]["pred_time"]).astype("int64").to_numpy())]
        n = len(src)
        a = int(n * 0.8)
        tr, va = src[:int(a * 0.8)], src[int(a * 0.8):a]
        if min(len(tr), len(va), len(tgt)) == 0:
            print(f"Skipping transfer {config.transfer_label(source, target)}: not enough samples")
            continue
        for name, model in mt.make_models().items():
            model.fit(Xf[tr], y[tr])
            pv = model.predict_proba(Xf[va])[:, 1]
            thr = mt.choose_threshold(y[va], pv)
            pt = model.predict_proba(Xf[tgt])[:, 1]
            row = {"transfer": config.transfer_label(source, target), "model": name,
                   **mt.metrics(y[tgt], pt, thr)}
            rows.append(row)
            print(row)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "cross_station_metrics.csv", index=False, encoding="utf-8-sig")
    return pd.DataFrame(rows)


def main():
    df, feature_cols = mt.load_data()
    X, y, meta = mt.build_all_samples(df, feature_cols)
    if len(y) == 0:
        raise RuntimeError("No valid samples were built.")
    run_cross_station(X, y, meta)
    print(f"Cross-station results written to: "
          f"{(config.RESULTS_DIR / 'cross_station_metrics.csv').resolve()}")


if __name__ == "__main__":
    main()
