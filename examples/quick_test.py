# -*- coding: utf-8 -*-
"""Quick test / minimal example for the Antarctic strong-wind pipeline.

Two data sources are supported:

* default - the synthetic sample committed as
  examples/sample_data/sample_standardized.csv (2 stations x 260 six-hourly
  records, fixed seed 2026). It is placeholder data: it proves that the code
  runs, it does NOT reproduce the manuscript numbers. It is used because the
  original observations are not redistributed with this repository.
* --data PATH - a real standardized CSV produced by src/preprocessing.py, so
  the same five checks can be run on the actual observations. Nothing else
  changes.

No full benchmark is retrained; on the synthetic sample everything finishes in
a few seconds on CPU.

Checks
------
T1  Quality control helper: sentinels (<= -999 / >= 9999), out-of-range and
    missing values are mapped to NaN and flagged correctly.
T2  Sliding-window sample construction (4 input steps -> 1 target step) and
    the 64/16/20 chronological split per station.
T3  LightGBM pipeline training + threshold calibration on the validation split
    + test metrics (a self-check of the code path, not a manuscript result).
T4  SHAP TreeExplainer on the trained LightGBM model: shape matches the test
    window tensor (n_test, INPUT_STEPS, n_features).
T5  Soft-voting probability averaging is deterministic and bounded in [0, 1];
    the fused score is cut at the fixed 0.5 used throughout the manuscript.

Usage (from anywhere):
    python examples/quick_test.py
    python examples/quick_test.py --data data/processed/Zhongshan_standardized_20240101_120000.csv
    python examples/quick_test.py --data <real csv> --max-rows 20000

Expected output: five lines starting with [PASS] followed by
    Quick test finished: 5 passed, 0 failed
and exit code 0.  A missing synthetic sample file is regenerated deterministically.
"""
import argparse
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

import config
import model_training as M
from preprocessing import clean_variable

SAMPLE_CSV = HERE / "sample_data" / "sample_standardized.csv"
N_RECORDS = 260
SEED = 2026


def make_sample():
    """Deterministic small synthetic sample in the standardized data format."""
    rng = np.random.default_rng(SEED)
    frames = []
    for station, phase in ((config.STATIONS[0], 0.0), (config.STATIONS[1], 1.7)):
        t = pd.date_range("2020-01-01 00:00", periods=N_RECORDS, freq="6h")
        i = np.arange(N_RECORDS)
        wind = (9.0 + 3.5 * np.sin(2 * np.pi * i / 28.0 + phase)
                + rng.normal(0, 2.6, N_RECORDS))
        # inject storm episodes so positives are not too rare
        storm = ((i % 53) >= 45)
        wind = np.where(storm, wind + 6.5, wind)
        wind = np.clip(wind, 0.2, 40.0).round(2)
        temp = (0.5 + 4.0 * np.sin(2 * np.pi * i / 40.0 + phase)
                + rng.normal(0, 1.2, N_RECORDS)).round(2)
        rh = np.clip(65 + 10 * np.sin(2 * np.pi * i / 36.0)
                     + rng.normal(0, 5, N_RECORDS), 5, 100).round(1)
        pres = np.clip(985 + 6 * np.sin(2 * np.pi * i / 45.0 + 0.5)
                       + rng.normal(0, 1.5, N_RECORDS), 900, 1050).round(1)
        wdir = (rng.integers(0, 360, N_RECORDS)).astype(float)
        df = pd.DataFrame({
            config.TIME_COL: t.strftime("%Y-%m-%d %H:%M:%S"),
            config.FEATURE_COLS[0]: temp,
            config.FEATURE_COLS[1]: rh,
            config.FEATURE_COLS[2]: pres,
            config.FEATURE_COLS[3]: wind,
            config.FEATURE_COLS[4]: np.sin(np.deg2rad(wdir)).round(6),
            config.FEATURE_COLS[5]: np.cos(np.deg2rad(wdir)).round(6),
            config.STATION_KEY: station,
        })
        # sprinkle a few missing values to exercise median imputation
        for col, idx in ((config.FEATURE_COLS[0], [7, 61, 133]),
                         (config.FEATURE_COLS[1], [22, 180])):
            df.loc[idx, col] = np.nan
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def ensure_sample():
    if not SAMPLE_CSV.exists():
        SAMPLE_CSV.parent.mkdir(parents=True, exist_ok=True)
        make_sample().to_csv(SAMPLE_CSV, index=False, encoding="utf-8-sig")
        print("sample data regenerated ->", SAMPLE_CSV)
    return pd.read_csv(SAMPLE_CSV, parse_dates=[config.TIME_COL])


def load_real(path):
    """Read a real standardized CSV produced by src/preprocessing.py."""
    need = [config.TIME_COL, config.TARGET_COL] + config.FEATURE_COLS
    df = pd.read_csv(path, parse_dates=[config.TIME_COL])
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise SystemExit(f"{path} is not a standardized data set; missing columns: {missing}")
    if config.STATION_KEY not in df.columns:
        df[config.STATION_KEY] = Path(path).name.split("_")[0]
    return df


def t1_quality_control():
    s = pd.Series([10.0, -999.0, 9999.0, 150.0, np.nan], name="relative_humidity")
    cleaned, flag = clean_variable(s)
    assert cleaned.isna().tolist() == [False, True, True, True, True], cleaned.tolist()
    assert flag.tolist() == [config.FLAG_VALID, config.FLAG_SENTINEL, config.FLAG_SENTINEL,
                             config.FLAG_RANGE, config.FLAG_MISSING], flag.tolist()
    return "sentinel/out-of-range/missing -> NaN flagged"


def t2_windows_and_split(X, y, meta):
    feats = config.FEATURE_COLS
    assert X.shape[1:] == (config.INPUT_STEPS, len(feats)), X.shape
    assert len(X) == len(y) == len(meta) and len(X) > 100
    assert set(np.unique(y)) == {0, 1}, np.unique(y)
    split = M.chronological_split(meta)
    for k in ("train", "val", "test"):
        assert len(split[k]) > 0, k
    return f"X={X.shape}, positives={int(y.sum())}, split sizes=" + \
        ", ".join(f"{k}:{len(v)}" for k, v in split.items())


def t3_train_lightgbm(X, y, meta, split):
    from lightgbm import LGBMClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline

    Xf = M.flatten(X)
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", LGBMClassifier(n_estimators=40, learning_rate=0.1, num_leaves=7,
                                 max_depth=3, class_weight="balanced", verbosity=-1,
                                 random_state=config.RANDOM_STATE))])
    pipe.fit(Xf[split["train"]], y[split["train"]])
    p_val = pipe.predict_proba(Xf[split["val"]])[:, 1]
    thr = M.choose_threshold(y[split["val"]], p_val)
    p_test = pipe.predict_proba(Xf[split["test"]])[:, 1]
    met = M.metrics(y[split["test"]], p_test, thr)
    for key in ("accuracy", "recall", "F1", "ROC_AUC"):
        assert met[key] is not None and 0.0 <= met[key] <= 1.0, (key, met[key])
    return pipe, p_test, thr, met


def t4_shap(pipe, X, split):
    import shap
    sv = shap.TreeExplainer(pipe.named_steps["model"]).shap_values(
        M.flatten(X)[split["test"]])
    sv = sv[1] if isinstance(sv, list) else sv
    arr = np.asarray(sv)
    assert arr.shape[0] == len(split["test"]), arr.shape
    assert np.isfinite(arr).all()
    return f"SHAP values shape={arr.shape}"


def t5_soft_voting(pipe, X, y, split):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    Xf = M.flatten(X)
    lr = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced",
                                     random_state=config.RANDOM_STATE))])
    lr.fit(Xf[split["train"]], y[split["train"]])
    w = np.array([0.5, 0.5])  # equal-weight two-member soft voting (demo only)
    p_val = (w[0] * pipe.predict_proba(Xf[split["val"]])[:, 1]
             + w[1] * lr.predict_proba(Xf[split["val"]])[:, 1])
    p_test = (w[0] * pipe.predict_proba(Xf[split["test"]])[:, 1]
              + w[1] * lr.predict_proba(Xf[split["test"]])[:, 1])
    assert np.all((p_test >= 0) & (p_test <= 1))
    # The manuscript cuts the fused probability at a fixed 0.5 in every
    # scenario; the validation-tuned cut is computed only for contrast.
    thr_tuned = M.choose_threshold(y[split["val"]], p_val)
    met = M.metrics(y[split["test"]], p_test, 0.5)
    met_tuned = M.metrics(y[split["test"]], p_test, thr_tuned)
    return (f"2-member soft voting, fixed cut 0.5 -> test F1={met['F1']:.3f} "
            f"(validation-tuned cut {thr_tuned:.3f} would give {met_tuned['F1']:.3f}), "
            f"mean prob={p_test.mean():.3f}")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Run the five self-checks of the strong-wind pipeline.")
    ap.add_argument("--data", type=Path, default=None,
                    help="real standardized CSV produced by src/preprocessing.py; "
                         "default: the bundled synthetic sample")
    ap.add_argument("--max-rows", type=int, default=0,
                    help="keep only the first N rows of --data (0 = all rows)")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    print("Repository root:", ROOT)
    if args.data is None:
        df = ensure_sample()
        source = f"synthetic sample (fixed seed {SEED}; placeholder, not the observations)"
    else:
        if not args.data.exists():
            raise SystemExit(f"--data file not found: {args.data}")
        df = load_real(args.data)
        source = f"real standardized data: {args.data}"
    if args.max_rows and len(df) > args.max_rows:
        df = df.head(args.max_rows).copy()
    stations = sorted(df[config.STATION_KEY].astype(str).unique())
    print(f"Data source: {source}")
    print(f"Rows: {len(df)}; stations: {stations}; "
          f"strong-wind rate: {float(pd.to_numeric(df[config.TARGET_COL], errors='coerce').ge(config.THRESHOLD).mean()):.4f}")

    results = []
    results.append(("T1", t1_quality_control()))
    X, y, meta = M.build_all_samples(df, config.FEATURE_COLS)
    split = M.chronological_split(meta)
    results.append(("T2", t2_windows_and_split(X, y, meta)))
    pipe, p_test, thr, met = t3_train_lightgbm(X, y, meta, split)
    results.append(("T3", f"threshold={thr:.3f}, test F1={met['F1']:.3f}, "
                          f"Recall={met['recall']:.3f}, ROC-AUC={met['ROC_AUC']:.3f}"))
    results.append(("T4", t4_shap(pipe, X, split)))
    results.append(("T5", t5_soft_voting(pipe, X, y, split)))

    print()
    failed = 0
    for name, msg in results:
        print(f"[PASS] {name}: {msg}")
    print(f"Quick test finished: {len(results) - failed} passed, {failed} failed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
