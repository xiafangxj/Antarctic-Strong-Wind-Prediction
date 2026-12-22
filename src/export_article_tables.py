# -*- coding: utf-8 -*-
"""Rebuild manuscript Tables 1-6 from the archived modelling outputs.

Run after preprocessing, model_training, ensemble, persistence,
cross_station_validation, cross_station_fusion and lstm_reproduce.  The script
only reads existing outputs; it does not refit models or alter predictions.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
import model_training as mt

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = RES / "article_tables"
OUT.mkdir(parents=True, exist_ok=True)


def fmt4(x):
    return round(float(x), 4)


def make_table1():
    df, feats = mt.load_data()
    _, y, meta = mt.build_all_samples(df, feats)
    split = mt.chronological_split(meta)
    rows = []
    for station, short in [("Zhongshan", "Zhongshan"), ("Great Wall", "Great Wall")]:
        st = meta["station"].eq(station).to_numpy()
        for key, label in [("train", "Training"), ("val", "Validation"), ("test", "Testing")]:
            ids = np.intersect1d(np.where(st)[0], split[key])
            t = pd.to_datetime(meta.iloc[ids]["target_end"])
            rows.append({"Station": short, "Subset": label,
                         "Period (target time, UTC)": f"{t.min():%Y-%m-%d} to {t.max():%Y-%m-%d}",
                         "Samples (n)": len(ids), "Strong-wind events (n)": int(y[ids].sum()),
                         "Event rate (%)": round(100 * float(y[ids].mean()), 2)})
        ids = np.where(st)[0]
        t = pd.to_datetime(meta.iloc[ids]["target_end"])
        rows.append({"Station": short, "Subset": "All valid",
                     "Period (target time, UTC)": f"{t.min():%Y-%m-%d} to {t.max():%Y-%m-%d}",
                     "Samples (n)": len(ids), "Strong-wind events (n)": int(y[ids].sum()),
                     "Event rate (%)": round(100 * float(y[ids].mean()), 2)})
    return pd.DataFrame(rows)


def make_table2():
    pred = pd.read_csv(RES / "test_predictions_with_timestamps0.csv")
    thresholds = pd.read_csv(RES / "temporal_model_metrics.csv").set_index("model")
    lstm = pd.read_csv(RES / "lstm_reproduce.csv").set_index("station")
    names = {"LogisticRegression": "Logistic Regression", "RandomForest": "Random Forest",
             "ExtraTrees": "Extra Trees", "XGBoost": "XGBoost", "LightGBM": "LightGBM"}
    rows = []
    for station, short in [("Zhongshan", "Zhongshan"), ("Great Wall", "Great Wall")]:
        sub = pred[pred["station"] == station]
        for key, label in names.items():
            p = sub[key + "_prob"].to_numpy()
            m = mt.metrics(sub["y_true"].to_numpy(), p, float(thresholds.loc[key, "threshold"]))
            rows.append({"Station": short, "Model": label, "Accuracy": float(m["accuracy"]),
                         "Precision": float(m["precision"]), "Recall": float(m["recall"]),
                         "F1-score": float(m["F1"]), "ROC-AUC": float(m["ROC_AUC"]), "AP": float(m["PR_AUC_AP"])})
        # The LSTM was fitted once on pooled records and uses one pooled
        # threshold; its authoritative per-station metrics are written to
        # lstm_reproduce.csv by src/lstm_reproduce.py.
        m = lstm.loc[station]
        rows.append({"Station": short, "Model": "LSTM", "Accuracy": float(m["accuracy"]),
                     "Precision": float(m["precision"]), "Recall": float(m["recall"]),
                     "F1-score": float(m["f1"]), "ROC-AUC": float(m["roc_auc"]), "AP": float(m["ap"])})
    ens = pd.read_csv(RES / "ensemble_metrics.csv")
    for station, short in [("Zhongshan", "Zhongshan"), ("Great Wall", "Great Wall"),
                           ("Both stations (pooled)", "Both stations (pooled)")]:
        e = ens[ens["station"] == station].iloc[0]
        rows.append({"Station": short, "Model": "F1-weighted Soft Voting", "Accuracy": float(e.accuracy),
                     "Precision": float(e.precision), "Recall": float(e.recall), "F1-score": float(e.F1),
                     "ROC-AUC": float(e.ROC_AUC), "AP": float(e.PR_AUC_AP)})
    return pd.DataFrame(rows)


def make_table3(t2):
    rows = []
    name_map = {"Logistic Regression": "Logistic Regression", "Random Forest": "Random Forest",
                "Extra Trees": "Extra Trees", "XGBoost": "XGBoost", "LightGBM": "LightGBM",
                "LSTM": "LSTM", "F1-weighted Soft Voting": "Ensemble Model"}
    for model, newname in name_map.items():
        g = t2[(t2["Model"] == model) & (t2["Station"] != "Both stations (pooled)")]
        rows.append({"Model": newname, "Average Accuracy": fmt4(g["Accuracy"].mean()),
                     "Average Recall": fmt4(g["Recall"].mean()), "Average Precision": fmt4(g["Precision"].mean()),
                     "Average F1 Score": fmt4(g["F1-score"].mean()), "Average AUC": fmt4(g["ROC-AUC"].mean())})
    t3 = pd.DataFrame(rows).sort_values("Average F1 Score", ascending=False).reset_index(drop=True)
    t3["Comprehensive Ranking"] = range(1, len(t3) + 1)
    return t3


def make_table4():
    d = pd.read_csv(RES / "cross_station_metrics.csv")
    display = {"LogisticRegression": "Logistic Regression", "RandomForest": "Random Forest",
               "ExtraTrees": "Extra Trees", "XGBoost": "XGBoost", "LightGBM": "LightGBM"}
    rows = []
    for transfer in ["ZS to GW", "GW to ZS"]:
        sub = d[d["transfer"] == transfer].copy()
        shown = transfer.replace(" to ", " → ")
        for _, r in sub.iterrows():
            rows.append({"Training -> Testing": shown, "Model": display[r["model"]], "Accuracy": fmt4(r.accuracy),
                         "Precision": fmt4(r.precision), "Recall": fmt4(r.recall), "F1-score": fmt4(r.F1),
                         "ROC-AUC": fmt4(r.ROC_AUC)})
        rows.append({"Training -> Testing": shown, "Model": "Mean (five models)",
                     "Accuracy": fmt4(sub.accuracy.mean()), "Precision": fmt4(sub.precision.mean()),
                     "Recall": fmt4(sub.recall.mean()), "F1-score": fmt4(sub.F1.mean()),
                     "ROC-AUC": fmt4(sub.ROC_AUC.mean())})
    return pd.DataFrame(rows)


def make_table5():
    pers = pd.read_csv(RES / "persistence_metrics.csv")
    ens = pd.read_csv(RES / "ensemble_metrics.csv")
    fus = pd.read_csv(RES / "cross_station_fusion_metrics.csv")
    cols = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "AP"]

    def row(scenario, method, src, mapping):
        return {"Scenario": scenario, "Method": method,
                **{new: fmt4(src[mapping.get(new, new.lower())]) for new in cols}}

    out = []
    for station, short in [("Zhongshan", "ZS"), ("Great Wall", "GW")]:
        p = pers[pers.scenario == f"{station} (within station)"].iloc[0]
        out.append(row(f"{short} (within station)", "Persistence", p,
                       {"F1-score": "F1", "ROC-AUC": "ROC_AUC", "AP": "PR_AUC_AP"}))
        e = ens[ens.station == station].iloc[0]
        out.append(row(f"{short} (within station)", "Weighted ensemble", e,
                       {"F1-score": "F1", "ROC-AUC": "ROC_AUC", "AP": "PR_AUC_AP"}))
    for transfer, label, best in [("ZS to GW", "ZS to GW (transfer)", "XGBoost"),
                                   ("GW to ZS", "GW to ZS (transfer)", "LightGBM")]:
        p = pers[pers.transfer == transfer].iloc[0]
        out.append(row(label, "Persistence", p, {"F1-score": "F1", "ROC-AUC": "ROC_AUC", "AP": "PR_AUC_AP"}))
        m = fus[(fus.transfer == transfer) & (fus.model == best)].iloc[0]
        out.append(row(label, best, m, {"F1-score": "F1", "ROC-AUC": "ROC_AUC", "AP": "PR_AUC_AP"}))
        m = fus[(fus.transfer == transfer) & (fus.model == "F1-weighted Soft Voting")].iloc[0]
        out.append(row(label, "Weighted ensemble", m, {"F1-score": "F1", "ROC-AUC": "ROC_AUC", "AP": "PR_AUC_AP"}))
    return pd.DataFrame(out)


def make_table6(t3):
    e = t3[t3["Model"] == "Ensemble Model"].iloc[0]
    x = t3[t3["Model"] == "XGBoost"].iloc[0]
    out = []
    for metric, col, fmt in [("Recall", "Average Recall", "{:.4f}"), ("F1-score", "Average F1 Score", "{:.4f}"),
                              ("ROC-AUC", "Average AUC", "{:.4f}")]:
        a, b = float(e[col]), float(x[col])
        diff = round(a - b, 4)
        rel = round(100 * diff / b, 2)
        out.append({"Metric": metric, "Soft-voting ensemble": fmt.format(a), "XGBoost": fmt.format(b),
                    "Absolute improvement": f"+{diff:.4f}", "Relative improvement": f"+{rel:.2f}%"})
    return pd.DataFrame(out)


if __name__ == "__main__":
    t1 = make_table1(); t1.to_csv(OUT / "table1_split.csv", index=False, encoding="utf-8-sig")
    t2 = make_table2(); t2.to_csv(OUT / "table2_station_models.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    t3 = make_table3(t2); t3.to_csv(OUT / "table3_station_average.csv", index=False, encoding="utf-8-sig")
    t4 = make_table4(); t4.to_csv(OUT / "table4_cross_station.csv", index=False, encoding="utf-8-sig")
    t5 = make_table5(); t5.to_csv(OUT / "table5_persistence_comparison.csv", index=False, encoding="utf-8-sig")
    t6 = make_table6(t3); t6.to_csv(OUT / "table6_ensemble_vs_xgboost.csv", index=False, encoding="utf-8-sig")
    print("Tables 1-6 rebuilt in", OUT)
