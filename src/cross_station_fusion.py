# -*- coding: utf-8 -*-
"""
Cross-station fusion model: training, weighting, prediction and evaluation.

This script is the dedicated implementation of the cross-station weighted
soft-voting model reported in Section 2.6 and Table 5 of the manuscript. It is
deliberately separate from ``ensemble.py`` (within-station fusion) because the
transfer protocol differs: here nothing of the target station may enter model
fitting, weighting or threshold selection.

Pipeline of one transfer direction (source -> target)
-----------------------------------------------------
1. Sort the source-station samples by time and keep the first 80 % of them; that
   block is split again 80/20 into a *fit* segment and a *validation* segment.
   The complete target-station record is held out and used for evaluation only.
2. Fit the five base learners (LogisticRegression, RandomForest, ExtraTrees,
   XGBoost, LightGBM) on the fit segment. Class imbalance is handled inside the
   learners exactly as in ``model_training.py``.
3. On the source validation segment, calibrate one decision threshold per member
   (``model_training.choose_threshold``, recall >= 0.20 constraint) and derive
   the member weights from the corresponding member F1-scores, normalised to
   sum to one.
4. Build the fused validation probability as the weighted mean of the member
   validation probabilities and select the fusion threshold on that segment
   (the value that maximises the fused validation F1). Because the source
   validation segment is the only labelled data that is independent of the fit
   segment, this is also the only place where a threshold can legitimately be
   chosen: the target station never takes part in it.
5. Apply the fitted members to the target station, form the fused probability,
   cut it at the fusion threshold from step 4, and compute the full metric set.
6. Report the fused model next to (a) each single-member transfer at its own
   source-calibrated threshold and (b) the persistence benchmark evaluated on
   the same target samples, so all three families are directly comparable.
7. Persist every intermediate quantity needed to audit the numbers: member
   weights, member thresholds, fusion threshold, per-sample probabilities and
   predictions, metric tables and a protocol record.

Threshold policy
----------------
``--fusion-threshold tuned`` (default) selects the cut on the source validation
segment as described above, which is the protocol of the archived results.
``--fusion-threshold fixed`` uses 0.5 instead, which is the rule used inside a
single station. Both variants are always written out, so the sensitivity of the
reported F1 to this choice is visible rather than hidden.

Usage
-----
    python src/cross_station_fusion.py                    # both directions
    python src/cross_station_fusion.py --direction "Great Wall" Zhongshan
    python src/cross_station_fusion.py --data-dir path/to/standardized_csv
    python src/cross_station_fusion.py --fusion-threshold fixed

The standardized CSV files are produced by ``src/preprocessing.py``; they are
not distributed with this repository (see README, Data availability).
"""
import argparse
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import config
import model_training as mt
import persistence as ps


MEMBERS = ["LogisticRegression", "RandomForest", "ExtraTrees", "XGBoost", "LightGBM"]
DIRECTIONS = config.TRANSFER_PAIRS
SOURCE_FIT_SHARE = 0.8      # first 80 % of the source station ...
FIT_VAL_SHARE = 0.8         # ... split 80/20 into fit / validation


def select_fusion_threshold(y_val, fused_val, min_recall=0.0):
    """Fusion cut that maximises F1 on the source validation segment.

    Candidate cuts are the thresholds returned by the precision-recall curve of
    the fused validation probability, so no arbitrary grid is introduced.
    ``min_recall`` defaults to 0, i.e. plain F1 maximisation, because the fused
    score is already the output of members whose own thresholds carry the
    recall constraint.
    """
    from sklearn.metrics import precision_recall_curve
    if len(np.unique(y_val)) < 2:
        return 0.5, None
    precision, recall, thresholds = precision_recall_curve(y_val, fused_val)
    if len(thresholds) == 0:
        return 0.5, None
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    eligible = np.where(recall[:-1] >= min_recall)[0]
    if len(eligible) == 0:
        return 0.5, None
    best = eligible[int(np.argmax(f1[eligible]))]
    return float(thresholds[best]), float(f1[best])


def split_source(meta, y, source, target):
    """Chronological source split (fit / validation) and the target block."""
    st = meta["station"].to_numpy()
    src = np.where(st == source)[0]
    tgt = np.where(st == target)[0]
    order = np.argsort(pd.to_datetime(meta.iloc[src]["pred_time"]).astype("int64").to_numpy())
    src = src[order]
    order = np.argsort(pd.to_datetime(meta.iloc[tgt]["pred_time"]).astype("int64").to_numpy())
    tgt = tgt[order]
    n80 = int(len(src) * SOURCE_FIT_SHARE)
    head = src[:n80]
    cut = int(len(head) * FIT_VAL_SHARE)
    fit, val = head[:cut], head[cut:]
    if min(len(fit), len(val), len(tgt)) == 0:
        raise RuntimeError(f"{source}->{target}: empty segment "
                           f"(fit={len(fit)}, val={len(val)}, target={len(tgt)})")
    return fit, val, tgt


def run_direction(X, y, meta, last_wind, source, target, fusion_policy="tuned",
                  out_dir=config.RESULTS_DIR, write_predictions=True):
    """Full train -> weight -> threshold -> transfer -> evaluate chain."""
    Xf = mt.flatten(X)
    fit, val, tgt = split_source(meta, y, source, target)
    print(f"\n=== {config.transfer_label(source, target)} ===")
    print(f"fit n={len(fit)} (pos={int(y[fit].sum())}), "
          f"val n={len(val)} (pos={int(y[val].sum())}), "
          f"target n={len(tgt)} (pos={int(y[tgt].sum())})")

    val_prob, test_prob, member_rows = {}, {}, []
    for name, model in mt.make_models().items():
        model.fit(Xf[fit], y[fit])
        p_val = model.predict_proba(Xf[val])[:, 1]
        thr = mt.choose_threshold(y[val], p_val)
        p_tgt = model.predict_proba(Xf[tgt])[:, 1]
        val_prob[name], test_prob[name] = p_val, p_tgt
        m = mt.metrics(y[tgt], p_tgt, thr)
        member_rows.append({"transfer": config.transfer_label(source, target), "model": name,
                            "role": "single member (source-calibrated threshold)",
                            "threshold": round(thr, 6), **m})
        print(f"  {name:<18} thr={thr:.4f} F1={m['F1']:.4f} AUC={m['ROC_AUC']:.4f}")

    # --- member thresholds and F1-based weights on the source validation segment
    member_thr, member_f1 = {}, {}
    for name in MEMBERS:
        member_thr[name] = mt.choose_threshold(y[val], val_prob[name])
        member_f1[name] = f1_score(y[val], (val_prob[name] >= member_thr[name]).astype(int),
                                   zero_division=0)
    total = sum(member_f1.values()) or 1.0
    weights = {m: member_f1[m] / total for m in MEMBERS}

    fused_val = sum(weights[m] * val_prob[m] for m in MEMBERS)
    fused_tgt = sum(weights[m] * test_prob[m] for m in MEMBERS)

    thr_tuned, val_f1_at_tuned = select_fusion_threshold(y[val], fused_val)
    thr_fixed = 0.5
    thr_used = thr_tuned if fusion_policy == "tuned" else thr_fixed
    fused_metrics = mt.metrics(y[tgt], fused_tgt, thr_used)
    fused_metrics_fixed = mt.metrics(y[tgt], fused_tgt, thr_fixed)
    fused_metrics_tuned = mt.metrics(y[tgt], fused_tgt, thr_tuned)
    print(f"  fused thr({fusion_policy})={thr_used:.4f} F1={fused_metrics['F1']:.4f} "
          f"[tuned {thr_tuned:.4f} -> F1 {fused_metrics_tuned['F1']:.4f}; "
          f"fixed 0.5 -> F1 {fused_metrics_fixed['F1']:.4f}]")

    fused_rows = [
        {"transfer": config.transfer_label(source, target), "model": "F1-weighted Soft Voting",
         "role": f"fusion, {fusion_policy} fusion cut",
         "fusion_policy": fusion_policy,
         "fusion_threshold": round(thr_used, 6),
         "fusion_threshold_source_validation": round(thr_tuned, 6),
         "val_fused_F1_at_threshold": None if val_f1_at_tuned is None else round(val_f1_at_tuned, 6),
         **fused_metrics},
        {"transfer": config.transfer_label(source, target),
         "model": "F1-weighted Soft Voting (fixed 0.5)",
         "role": "fusion, sensitivity variant", "fusion_policy": "fixed",
         "fusion_threshold": 0.5, "fusion_threshold_source_validation": round(thr_tuned, 6),
         "val_fused_F1_at_threshold": None, **fused_metrics_fixed},
    ]

    # --- persistence on exactly the same target samples
    pers = ps.persistence_metrics(y[tgt], last_wind[tgt])
    pers_row = {"transfer": config.transfer_label(source, target), "model": "Persistence",
                "role": "no-fit benchmark", "threshold": float(config.THRESHOLD), **pers}
    print(f"  Persistence        F1={pers['F1']:.4f} AUC={pers['ROC_AUC']:.4f}")

    weight_rows = [{"transfer": config.transfer_label(source, target), "model": m,
                    "val_f1": round(member_f1[m], 6),
                    "weight": round(weights[m], 6),
                    "member_threshold": round(member_thr[m], 6),
                    "fusion_threshold": round(thr_used, 6),
                    "fusion_threshold_source_validation": round(thr_tuned, 6)}
                   for m in MEMBERS]

    if write_predictions:
        out = pd.DataFrame({
            "station": target,
            "pred_time": pd.to_datetime(meta.iloc[tgt]["pred_time"]).to_numpy(),
            "target_end": pd.to_datetime(meta.iloc[tgt]["target_end"]).to_numpy(),
            "y_true": y[tgt],
        })
        for m in MEMBERS:
            out[f"{m}_prob"] = test_prob[m]
            out[f"{m}_pred"] = (test_prob[m] >= member_thr[m]).astype(int)
        out["fused_prob"] = fused_tgt
        out["fused_pred"] = (fused_tgt >= thr_used).astype(int)
        out.to_csv(out_dir / f"cross_station_fusion_predictions_{source}_{target}.csv",
                   index=False, encoding="utf-8-sig")

    return member_rows, fused_rows, weight_rows, pers_row, {
        "transfer": config.transfer_label(source, target),
        "n_fit": int(len(fit)), "n_val": int(len(val)),
        "n_target": int(len(tgt)), "pos_fit": int(y[fit].sum()), "pos_val": int(y[val].sum()),
        "pos_target": int(y[tgt].sum()),
        "member_thresholds": {m: round(member_thr[m], 6) for m in MEMBERS},
        "weights": {m: round(weights[m], 6) for m in MEMBERS},
        "fusion_threshold_used": round(thr_used, 6),
        "fusion_threshold_from_source_validation": round(thr_tuned, 6),
        "fusion_val_f1_at_that_threshold": None if val_f1_at_tuned is None else round(val_f1_at_tuned, 6),
        "target_f1_tuned": round(fused_metrics_tuned["F1"], 6),
        "target_f1_fixed_0.5": round(fused_metrics_fixed["F1"], 6),
        "persistence_f1": round(pers["F1"], 6),
    }


def align_last_wind(meta, y, df, feature_cols):
    """Last input-step wind speed, aligned row by row with the model samples.

    The persistence table is built independently of the modelling table, so the
    two are joined on (station, prediction time) instead of relying on a shared
    row order; the join must be total and the event labels must agree, otherwise
    the script stops rather than evaluating persistence on mismatched rows.
    """
    pers = ps.build_samples_with_lastwind(df, feature_cols)
    keys = pd.DataFrame({
        "station": meta["station"].to_numpy(),
        "pred_time": pd.to_datetime(meta["pred_time"]).to_numpy(),
        "row": np.arange(len(meta)),
    })
    merged = keys.merge(
        pers[["station", "pred_time", "last_wind", "y"]],
        on=["station", "pred_time"], how="left", validate="one_to_one")
    if merged["last_wind"].isna().all() or len(merged) != len(meta):
        raise RuntimeError("Persistence samples could not be aligned with the model samples.")
    merged = merged.sort_values("row")
    if not np.array_equal(merged["y"].to_numpy(), np.asarray(y)):
        raise RuntimeError("Event labels of the persistence and modelling samples disagree.")
    return merged["last_wind"].to_numpy()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Cross-station fusion model (train/weight/transfer/evaluate).")
    ap.add_argument("--data-dir", type=Path, default=None,
                    help="folder holding the standardized CSVs (default: data/processed)")
    ap.add_argument("--out-dir", type=Path, default=config.RESULTS_DIR)
    ap.add_argument("--direction", nargs=2, metavar=("SOURCE", "TARGET"), default=None,
                    help="run a single transfer direction")
    ap.add_argument("--fusion-threshold", choices=["tuned", "fixed"], default="tuned",
                    help="tuned: select the fusion cut on the source validation segment (archived "
                         "protocol); fixed: cut the fused probability at 0.5")
    ap.add_argument("--no-predictions", action="store_true",
                    help="do not write per-sample prediction files")
    args = ap.parse_args(argv)

    if args.data_dir is not None:
        config.DATA_PROCESSED = Path(args.data_dir)

    df, feature_cols = mt.load_data()
    X, y, meta = mt.build_all_samples(df, feature_cols)
    last_wind = align_last_wind(meta, y, df, feature_cols)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    directions = [tuple(args.direction)] if args.direction else DIRECTIONS
    member_rows, fused_rows, weight_rows, pers_rows, protocol = [], [], [], [], []
    for source, target in directions:
        mr, fr, wr, pr, meta_rec = run_direction(
            X, y, meta, last_wind, source, target, args.fusion_threshold, out_dir,
            write_predictions=not args.no_predictions)
        member_rows += mr
        fused_rows += fr
        weight_rows += wr
        pers_rows.append(pr)
        protocol.append(meta_rec)

    # --- comparison table: fusion vs single members vs persistence
    all_rows = fused_rows + member_rows + pers_rows
    table = pd.DataFrame(all_rows)
    cols = ["transfer", "model", "role", "threshold", "accuracy", "balanced_accuracy",
            "precision", "recall", "F1", "ROC_AUC", "PR_AUC_AP", "MCC", "TN", "FP", "FN", "TP"]
    for c in cols:
        if c not in table.columns:
            table[c] = np.nan
    table[cols].to_csv(out_dir / "cross_station_fusion_metrics.csv", index=False,
                       encoding="utf-8-sig")
    pd.DataFrame(weight_rows).to_csv(out_dir / "cross_station_fusion_weights.csv",
                                     index=False, encoding="utf-8-sig")

    import sklearn
    try:
        import xgboost
        xgb_ver = xgboost.__version__
    except Exception:
        xgb_ver = "not installed"
    try:
        import lightgbm
        lgb_ver = lightgbm.__version__
    except Exception:
        lgb_ver = "not installed"
    with open(out_dir / "cross_station_fusion_protocol.json", "w", encoding="utf-8") as f:
        json.dump({
            "generated": datetime.now().isoformat(timespec="seconds"),
            "fusion_policy": args.fusion_threshold,
            "fusion_policy_meaning": {
                "tuned": "fusion cut maximises F1 on the source validation segment",
                "fixed": "fusion cut is 0.5 for every transfer direction",
            },
            "source_fit_share": SOURCE_FIT_SHARE,
            "fit_val_share": FIT_VAL_SHARE,
            "weights": "member F1 on the source validation segment, normalised to sum to 1",
            "member_thresholds": "chosen on the source validation segment (recall >= 0.20 constraint)",
            "target_usage": "evaluation only; never used for fitting, weighting or thresholding",
            "members": MEMBERS,
            "directions": protocol,
            "random_state": config.RANDOM_STATE,
            "input_steps": config.INPUT_STEPS,
            "pred_steps": config.PRED_STEPS,
            "step_hours": config.STEP_HOURS,
            "strong_wind_threshold_m_s": config.THRESHOLD,
            "versions": {"python": platform.python_version(), "pandas": pd.__version__,
                         "numpy": np.__version__, "scikit-learn": sklearn.__version__,
                         "xgboost": xgb_ver, "lightgbm": lgb_ver},
        }, f, ensure_ascii=False, indent=2)

    print("\n--- comparison on the target station ---")
    show = table[["transfer", "model", "threshold", "precision", "recall", "F1", "ROC_AUC", "PR_AUC_AP"]]
    print(show.to_string(index=False))
    print(f"\nWritten to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
