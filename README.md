# Antarctic Strong-Wind Prediction

Reference code, data and frozen outputs for **Temporal Prediction and Cross-Station Transferability of Antarctic Strong-Wind Events Using Machine Learning** (Computers & Geosciences).

This is **release 1.1.0 (consistency-corrected)**. It supersedes the earlier archive: tables, text and figures now refer to one frozen analysis, and the reporting errors listed in `CHANGELOG.md` have been corrected. The original ZIP and manuscript were not overwritten.

**Public repository:** https://github.com/xiafangxj/Antarctic-Strong-Wind-Prediction

## Quick test: how to run it

The quick test checks the software on a small **synthetic** sample included in the repository. It needs no original meteorological observations and does not retrain the full benchmark. Run these four commands from the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Windows cmd:        .venv\Scripts\activate.bat
# macOS / Linux:      source .venv/bin/activate
python -m pip install -r requirements.txt
python examples/quick_test.py
```

If the environment is already installed, only `python examples/quick_test.py` is needed (from any directory, because the script locates the repository root itself). The expected final line is:

```text
Quick test finished: 5 passed, 0 failed
```

The process should exit with code 0 and prints five `[PASS]` checks: sentinel/out-of-range QC; sliding-window shapes and chronological split; LightGBM fitting, threshold selection and metrics; SHAP values; and soft-voting fusion. The command takes only a few seconds on a CPU. TensorFlow is not required for the synthetic quick test. `python examples/quick_test.py --help` lists the optional real-data arguments; the default is the synthetic sample.

## 1. What the study does

- Six-hourly surface observations at Zhongshan Station (1989–2022) and Great Wall Station (1985–2022).
- Input: four consecutive steps (24 h) of air temperature, relative humidity, pressure, wind speed, and sine/cosine of wind direction. Target: wind speed at the next step (6 h) is at least 15.0 m s^-1 (binary).
- Temporal split per station: earliest 64% training, next 16% validation, final 20% testing; windows crossing a boundary are removed before fitting.
- Five conventional classifiers (logistic regression, random forest, extra trees, XGBoost, LightGBM), an F1-score-weighted soft-voting ensemble of those five, and a standalone pooled LSTM benchmark.
- A no-fit persistence benchmark and bidirectional cross-station transfer. The held-out test has n = 9,873 (Zhongshan) and n = 11,076 (Great Wall), pooled n = 20,949.

## 2. Frozen headline results

Within-station test, four-decimal display:

| Result | Zhongshan | Great Wall | Pooled |
|---|---|---|---|
| Weighted ensemble F1 | 0.4764 | 0.4622 | 0.4690 |
| Weighted ensemble ROC-AUC | 0.9110 | 0.9003 | 0.9054 |
| Persistence F1 | 0.4618 | 0.4308 | — |
| LSTM F1 | 0.4608 | 0.4640 | 0.4625 |
| LSTM ROC-AUC | 0.9056 | 0.9026 | 0.9034 |

The LSTM values are from the rerun recorded in `results/lstm_reproduce.json` on 2026-12-22. The tiny last-digit difference from the superseded archive (AUC 0.9056 vs 0.9055 at Zhongshan; AP 0.4360 vs 0.4359) is within expected CPU/numerical variation; every manuscript table is generated from this release's outputs. The two station means in the updated Table 3 are calculated from unrounded station metrics: LSTM mean ROC-AUC is 0.9041.

Under transfer, persistence F1 is 0.4445 (ZS to GW) and 0.4498 (GW to ZS); transferred ensemble F1 is 0.3496 and 0.4442. The ensemble's own ROC-AUC is 0.8723 and 0.8696, versus persistence 0.8777 and 0.8611. Thus **persistence wins F1 in both directions**, although GW to ZS ensemble ROC-AUC is slightly higher while AP is lower. Do not describe the transferred ensemble AUC using the five-single-model means 0.8572/0.8619.

## 3. Interpretability: corrected definitions

- SHAP uses a **separate diagnostic LightGBM fitted on each station's training split** and explained on its test split. It is not the pooled LightGBM benchmark row in Table 2.
- Explanations use the median-imputed inputs actually scored by the diagnostic model, not the raw matrix containing NaNs.
- Mean absolute SHAP is grouped over four lags. For wind direction, the signed sine and cosine SHAP values are added **within the same sample and lag**, then the absolute value is averaged. The corrected grouped values are: Great Wall wind speed 0.3610, pressure 0.2200, direction 0.1648, temperature 0.1100, relative humidity 0.0317; Zhongshan temperature 0.3475, wind speed 0.3339, pressure 0.1476, direction 0.0539, relative humidity 0.0477. Adding mean(|SHAP_sin|)+mean(|SHAP_cos|) would overcount opposing angular effects and is no longer done.
- Figure 9 shows all six encoded inputs separately. Colour is each imputed input's within-feature min-max scale; the caption defines this. The plot pools the two separately fitted station diagnostics and displays a deterministic 5,000-point subsample of the 20,949 test samples.
- Figure 10 is explicitly exploratory and model-specific. Its diagnostic LightGBM follows the **same source fit/validation split as the transfer experiment** (`cross_station_fusion.split_source`: first 80% of source, split 80/20) and is explained on the **complete target record**. It is not the five-member transferred ensemble. Its title says `Diagnostic LightGBM` and the caption states this limitation.
- Pressure permutation now shuffles each test sample's **whole four-step pressure trajectory** across samples (same permutation for all lags), preserving temporal shape. Twenty permutations per station, seed 42: Great Wall AUC 0.9004 to 0.8748 +/- 0.0030, AP 0.4664 to 0.4128 +/- 0.0056; Zhongshan AUC 0.9036 to 0.8937 +/- 0.0014, AP 0.4408 to 0.4279 +/- 0.0044. This quantifies reliance on pressure-related predictive information. It does **not** prove monotonicity or causality.

## 4. Model settings and reproducibility fixes

- LR: `class_weight='balanced'`, standardization, `max_iter=3000`.
- RF: 400 trees, `min_samples_leaf=3`, `class_weight='balanced_subsample'`.
- ET: 400 trees, `min_samples_leaf=3`, `class_weight='balanced'`.
- XGBoost: 400 estimators, max depth 4, learning rate 0.03, subsample/colsample 0.8, L2=2, **no positive-class reweighting**. The manuscript no longer calls XGBoost imbalance-weighted.
- LightGBM: 400 estimators, max depth 4, num_leaves 15, learning rate 0.03, `class_weight='balanced'`.
- LSTM: LSTM(48, dropout 0.2) -> Dense(24, ReLU) -> Dropout(0.2) -> Dense(1, sigmoid); Adam 0.001; BCELoss; batch 256; max 20 epochs, patience 4 on validation AUC, restore best weights. In the rerun training stopped at epoch 12 and best weights were from epoch 8; minority-class weight 17.5552; pooled threshold 0.7075. **Bug fixed:** prediction now uses the same imputed, standardized arrays `Xs` as fitting. Calling `scale(X_raw)` reintroduced NaNs and crashed threshold selection; the archived JSON predates that diagnostic path.
- `WIND_MODEL_N_JOBS` controls tree-model parallelism (default -1). Set `WIND_MODEL_N_JOBS=1` in restricted sandboxes where joblib process pipes are unavailable.
- `src/export_article_tables.py` now rebuilds Tables 1–6 from frozen outputs. `src/figures/regen_shap.py` is a compatibility wrapper for the single SHAP implementation in `src/shap_analysis.py`.

## 5. What is included

This complete archive contains:

- `data/raw/*.xlsx` — the two source workbooks as used for this audit;
- `data/processed/*standardized*.csv`, per-variable QC summaries and processing logs;
- `results/` — all final metrics, weights, thresholds, protocol records, per-sample test probabilities/predictions, `best_model.pkl`, revised tables and figures;
- `src/`, `examples/`, `documentation/`, `requirements.txt`, `CITATION.cff`, `LICENSE`;
- `manuscript/` and `submission/` when packaged in the top-level release ZIP.

**Data-rights warning.** The raw observations are third-party data. Their public-redistribution authorization has not been confirmed. This complete archive is intended for the authors, the journal and confidential reviewers. Do **not** push `data/raw/`, processed row-level derivatives or per-sample predictions to a public GitHub repository until the data holder gives permission. The `.gitignore` excludes these. A public release may contain code, documentation, aggregate metrics/tables, figures, QC summaries and the synthetic quick-test; the manuscript Data Availability statement explains the restriction and the confidential review package. Obtain the data holder's written decision and add a repository DOI/release tag before submission if possible.

## 6. Re-running

Tested with CPython 3.9.10 on Windows 11 and the pinned versions in `requirements.txt` (numpy 2.0.2, pandas 2.3.3, scikit-learn 1.6.1, xgboost 2.1.4, lightgbm 4.6.0, shap 0.49.1, matplotlib 3.9.4). TensorFlow 2.20.0/Keras 3.10.0 is optional for the LSTM branch.

```bash
python -m pip install -r requirements.txt
python -m src.preprocessing
python -m src.model_training --no-lstm
python -m src.ensemble
python -m src.persistence
python -m src.cross_station_validation
python -m src.cross_station_fusion
python -m src.lstm_reproduce          # requires tensorflow==2.20.0
python -m src.shap_analysis
python -m src.permutation_test
python -m src.export_article_tables
python src/figures/make_performance_figure.py
python src/figures/make_roc_pr_figure.py
python src/figures/code_fig7_fig10.py
```

`python src/figures/make_figure2_flowchart.py`, `python src/figures/make_cross_station_figure.py` and `python src/figures/replot_strong_wind_figure.py` regenerate the remaining figures. For the pure synthetic smoke test, follow the four-command **Quick test: how to run it** instructions at the top of this README.

Exact run notes for this release:

- Preprocessing wrote 49,438 Zhongshan rows and 55,515 Great Wall rows. No duplicate or unparsable timestamps and no six-hour spacing violations. Unusable wind speed (missing or sentinel): 50 Zhongshan (0.10%), 442 Great Wall (0.80%). Predictor missing counts are in the QC summaries under `results/qc/`.
- Sliding-window construction: Zhongshan 49,384 samples (2,750 events, 5.57%); Great Wall 55,073 (2,740, 4.98%).
- Chronological split sizes: train 66,743 / validation 16,749 / test 20,949.
- The final member probabilities in this release reproduce the frozen aggregate metrics exactly (the original final per-sample probability tables were recovered from the project's earlier reference archive and verified against every Table 2/3 row). The slow full conventional retrain was stopped in this constrained audit environment; LR was re-trained and matched bit-for-bit, and all aggregate metrics, counts, weights and ensemble predictions were re-derived from the saved final probabilities. `best_model.pkl` is the saved deployable XGBoost pipeline from that final conventional run; `src/prediction.py` handles its bundle fields. LSTM, SHAP and permutation outputs were recomputed in this audit from the raw workbooks.
- Figures 2–10 are the final 300-dpi PNGs embedded in the revised manuscript. Figure 1 is supplied only as a 865x665 raster; it was upsampled 3x with Lanczos for a 450-dpi placement. Replace it with the original vector/high-resolution artwork if available. No content was altered.

## 7. Manuscript-to-output map

| Manuscript | Generated from |
|---|---|
| Tables 1–6 | `src/export_article_tables.py` -> `results/article_tables/` |
| Fig. 2 workflow | `src/figures/make_figure2_flowchart.py` |
| Fig. 3 temporal statistics | `src/figures/replot_strong_wind_figure.py` + `results/statistics/` |
| Fig. 4 within-station model comparison | `src/figures/make_performance_figure.py` + Table 2 |
| Fig. 5 cross-station single models | `src/figures/make_cross_station_figure.py` + `results/cross_station_metrics.csv` |
| Fig. 6 SHAP ranking | `src/shap_analysis.py` + `results/shap_importance.csv` |
| Fig. 7 Great Wall SHAP dependence/probability | `src/figures/code_fig7_fig10.py` |
| Fig. 8 ROC/PR | `src/figures/make_roc_pr_figure.py` + final prediction CSVs |
| Fig. 9 six-feature SHAP summary | `src/shap_analysis.py` |
| Fig. 10 exploratory transferred-LightGBM SHAP | `src/figures/code_fig7_fig10.py` |

## 8. Citation and license

Code: MIT License, Copyright (c) 2026 Xia Fang, Rong Zhang, Sha Zhuo, Qirong Zhu, Xulin Guo. Cite the accompanying article and this release; machine-readable metadata is in `CITATION.cff`. The article is under review; no volume or DOI is asserted.

Correspondence: Qirong Zhu, QirongZhuSD@163.com.

## 9. Citation and repository reference

The machine-readable citation metadata in `CITATION.cff` uses the same public repository and version as this README: **v1.1.0**, `https://github.com/xiafangxj/Antarctic-Strong-Wind-Prediction`.

Please cite the accompanying article and, when using the code or derived aggregate outputs, this software release:

```bibtex
@article{Fang2026AntarcticStrongWind,
  title   = {Temporal Prediction and Cross-Station Transferability of Antarctic
             Strong-Wind Events Using Machine Learning},
  author  = {Fang, Xia and Zhang, Rong and Zhuo, Sha and Zhu, Qirong and Guo, Xulin},
  journal = {Computers \& Geosciences},
  year    = {2026},
  note    = {Manuscript under review}
}

@software{Fang2026AntarcticStrongWindCode,
  title   = {Antarctic-Strong-Wind-Prediction: reference code for six-hourly
             Antarctic strong-wind prediction and cross-station transfer},
  author  = {Fang, Xia and Zhang, Rong and Zhuo, Sha and Zhu, Qirong and Guo, Xulin},
  year    = {2026},
  version = {1.1.0},
  license = {MIT},
  url     = {https://github.com/xiafangxj/Antarctic-Strong-Wind-Prediction}
}
```

The article volume, article number and DOI will be added after acceptance. No data-repository DOI is asserted here: this GitHub repository is the public code and aggregate-results location; restricted raw observations are handled as described in Section 5 and in the manuscript Data Availability statement.
