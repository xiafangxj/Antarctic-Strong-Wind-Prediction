# Antarctic Strong-Wind Prediction

## Project Overview

This repository provides the source code and documentation for the study of Antarctic strong-wind event prediction and cross-station transferability using machine learning.

The study focuses on Zhongshan Station and Great Wall Station.

Key components include:

- Meteorological data preprocessing and quality control
- Time-window sample construction
- Machine learning model training and evaluation
- Cross-station transfer validation
- Persistence baseline comparison
- SHAP-based model interpretability

**Strong-wind threshold:** 15.0 m/s

**Prediction horizon:** One observation interval (6 hours)

## Data Availability

The repository provides data descriptions and information on data sources. The original meteorological observation datasets are not included in this repository. Please refer to the data documentation for information on data access.

## Code and Documentation

The source code, software dependencies, documentation, and research results are provided in this repository. Please refer to the corresponding files for environment setup and instructions on reproducing the analysis.

---

## 项目简介

基于中山站、长城站地面气象观测资料的南极强风二分类预测项目。项目复现论文中的数据质控、滑窗样本构建、时序基准训练、跨站点迁移验证与 SHAP 可解释性分析全流程。


## 1. 研究介绍

- **研究站点与资料**
  - 中山站：`Zhongshan-MeteorologicalObservation-1989-2022.xlsx`（1989–2022）
  - 长城站：`Greatwall-MeteorologicalObservation-1985-2022.xlsx`（1985–2022）
- **预测任务**：未来 1 个观测时次（6 h）是否出现强风；强风定义为瞬时风速 ≥ **15.0 m/s**（二分类）。
- **输入特征**（6 个）：气温、相对湿度、气压、风速、风向 sin、风向 cos；滑窗取过去 4 步（24 h）作为输入。
- **对比模型**：逻辑回归（Logistic Regression）、随机森林（Random Forest）、极端随机树（Extra Trees）、XGBoost、LightGBM；LSTM 为可选深度序列模型分支（未安装 TensorFlow 时自动跳过）。
- **集成**：仅融合上述 5 个传统模型，按各站验证集 F1 归一化加权平均概率（软投票）；LSTM 不作为融合成员。
- **基准对照**：持续性基准（persistence）直接把输入窗末步风速作为预报值，用于和所有拟合模型对照。
- **验证方式**：站点内按时间顺序 64% 训练 / 16% 验证 / 20% 测试；双向跨站点迁移（中山站→长城站、长城站→中山站）。
- **可解释性**：LightGBM 模型的 SHAP 特征重要性排序与 beeswarm 摘要。

### 归档参考结果（测试集 n=20,949：中山站 9,873 / 长城站 11,076）

**站点内成员模型**（`results/Table2_individual_models.csv` / `temporal_model_metrics.csv`）：

| 模型 | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.3938 | 0.5189 | 0.4478 | 0.8940 |
| Random Forest | 0.4244 | 0.4977 | 0.4581 | 0.9047 |
| Extra Trees | 0.4182 | 0.4912 | 0.4518 | 0.9006 |
| XGBoost | 0.4303 | 0.4986 | 0.4619 | 0.9034 |
| LightGBM | 0.4792 | 0.4367 | 0.4570 | 0.9017 |

**论文定稿对齐归档**（逐条预测与指标，与手稿 Table 2/3/4/5 一致）：

| 产物 | 文件 | 关键指标 |
|---|---|---|
| F1 加权软投票集成 | `results/ensemble_predictions_reference.csv` | 中山 F1 0.4776 / AUC 0.9110；长城 F1 0.4622 / AUC 0.9003；合并 F1 0.4696 / AUC 0.9054 |
| 修正版 LSTM | `results/lstm_test_predictions_reference.csv` | 合并 F1 0.4607 / AUC 0.9014；中山 0.4576 / 0.9036；长城 0.4633 / 0.9020 |
| 跨站迁移 + 持续性基准 | `results/cross_station_with_persistence_reference.csv` | 持续性 F1 0.4442（中山→长城）、0.4496（长城→中山） |
| 合并口径核对 | `results/pooled_metrics_comparison.csv` | 论文值 / 算术均值 / 合并重算值差值 |
| 强风时序统计 | `results/statistics/` | 年、月、季节次数与占比 |

> 说明：各模型 F1 处于同一量级，集成相对最佳单模型为有限提升（Recall +0.0302、F1 +0.0077、AUC +0.0023，站均口径），论文结论未使用“显著提升 / 大幅提高”一类表述。`temporal_model_metrics.csv` 内的 LSTM 为早期缺失值未修正的退化运行（AUC≈0.5），仅作出处留存；定稿采用的修正版 LSTM 预测见 `lstm_test_predictions_reference.csv`。

## 2. 仓库结构

```
Antarctic-Strong-Wind-Prediction/
├── README.md                     研究介绍、运行步骤、复现方法
├── requirements.txt              Python 依赖及版本
├── .gitignore
├── data/
│   ├── raw/                      原始两站 Excel（随包提供）
│   ├── processed/               预处理生成的标准化 CSV（运行后产生）
│   └── DATA_DESCRIPTION.md       数据来源、字段含义、格式、获取方式
├── results/                      归档参考产物（定稿流水线一次运行的留存）
│   ├── run_summary.json
│   ├── temporal_model_metrics.csv
│   ├── cross_station_metrics.csv
│   ├── Table2_individual_models.csv / .xlsx
│   ├── test_predictions_with_timestamps0.csv   逐条样本概率与标签（20,949 行）
│   ├── ensemble_predictions_reference.csv     集成逐条概率与标签（定稿对齐）
│   ├── lstm_test_predictions_reference.csv     修正版 LSTM 逐条概率与标签
│   ├── cross_station_with_persistence_reference.csv
│   ├── pooled_metrics_comparison.csv
│   ├── statistics/                            年/月/季节强风次数与占比
│   ├── article_tables/                         手稿 Table 1–6 对齐表（CSV）
│   ├── best_model.pkl                          归档最佳模型（XGBoost Pipeline）
│   └── figures/                                手稿 Fig.2–Fig.10 图件定稿留存
├── documentation/
│   └── user_guide.md             代码功能、参数说明、使用指南
└── src/
    ├── config.py                路径与实验常量（阈值、窗口、划分比例、随机种子）
    ├── preprocessing.py          数据质控与标准化（两站参数化合并）
    ├── model_training.py        成员模型训练、时序划分、阈值寻优、最佳模型持久化
    ├── ensemble.py              F1 加权软投票集成（5 个传统模型）
    ├── persistence.py          持续性基准（站内含跨站迁移对照）
    ├── prediction.py             加载 best_model.pkl 做离线推理
    ├── cross_station_validation.py
    ├── shap_analysis.py          SHAP 重要性排序与摘要图
    └── figures/                 手稿各图的绘图脚本（溯源归档）
```

## 手稿表 / 图对应关系

### 表格（`results/article_tables/`）

| 手稿表 | 文件 | 说明 |
|---|---|---|
| Table 1 数据划分统计 | `table1_split.csv` | 两站训练/验证/测试样本数、强风事件数与事件率 |
| Table 2 站内模型指标 | `table2_station_models.csv` | 两站分站 + 合并集成；树模型/集成/LSTM |
| Table 3 站均排序 | `table3_station_average.csv` | 7 模型站均 Accuracy / Recall / Precision / F1 / AUC 与排名 |
| Table 4 跨站迁移 | `table4_cross_station.csv` | 双向迁移 × 5 模型 + 五模型均值 |
| Table 5 持续性对照 | `table5_persistence_comparison.csv` | 站内与跨站持续性 vs 拟合模型/集成 |
| Table 6 集成 vs XGBoost | `table6_ensemble_vs_xgboost.csv` | Recall / F1 / AUC 绝对与相对改进量 |

### 图件（`results/figures/`，生成脚本在 `src/figures/`）

| 手稿图 | 文件 | 绘图脚本 |
|---|---|---|
| Fig.1 研究站点位置图 | 外部地图素材，仓库不含生成代码 | — |
| Fig.2 研究流程图 | `Fig2_workflow.png` | `make_figure2_flowchart.py` |
| Fig.3 强风时空特征 | `Fig3_strong_wind.png` | `replot_strong_wind_figure.py` |
| Fig.4 站内模型性能对比 | `Fig4_model_performance.png` | `make_performance_figure.py` |
| Fig.5 跨站性能对比 | `Fig5_cross_station.png` | `make_cross_station_figure.py` |
| Fig.6 SHAP 重要性排序 | `Fig6_shap_ranking.png`、`Fig6_panel_a/b.png` | `regen_shap.py` |
| Fig.7 长城站 SHAP 依赖与概率分布 | `Fig7_shap_dependence.png`、`Fig7_panel_a–d.png` | `code_fig7_fig10.py` |
| Fig.8 ROC / PR 曲线 | `Fig8_roc_pr.png` | 定稿运行留存（曲线归档） |
| Fig.9 SHAP beeswarm 摘要 | `Fig9_shap_summary.png` | `regen_shap.py` |
| Fig.10 跨站 SHAP 依赖 | `Fig10_transfer_dependence.png` | `code_fig7_fig10.py` |

> `src/figures/` 下脚本为定稿绘图脚本的溯源归档，路径为原始本机绝对路径；复现图件时按 `src/config.py` 口径调整输入输出目录即可。

## 3. 环境准备

建议 Python 3.10–3.12，虚拟环境安装依赖：

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

核心树模型流水线不依赖 TensorFlow；如需运行可选 LSTM 分支，再安装 `requirements.txt` 中的 TensorFlow。

## 4. 复现步骤

在仓库根目录下依次执行：

### 4.1 数据预处理

原始 Excel 已放在 `data/raw/`。运行后在 `data/processed/` 生成两站标准化数据集、质控统计表与处理步骤日志：

```bash
python src/preprocessing.py
# 仅处理单站
python src/preprocessing.py --station 中山站
```

### 4.2 站点内时序基准训练

```bash
python src/model_training.py
```

产物（写入 `results/`）：

- `temporal_model_metrics.csv`：各成员模型测试集指标；
- `test_predictions_with_timestamps0.csv`：逐条样本概率与预测标签；
- `best_model.pkl`：F1 最高成员的 Pipeline（含特征顺序、窗口长度；新版包另存决策阈值，归档旧包缺省时按 0.5 判定）；
- `run_summary.json`：特征、窗口、划分数量等运行元信息。

### 4.3 F1 加权软投票集成

```bash
python src/ensemble.py
```

仅融合 LR / RF / ET / XGBoost / LightGBM 五个传统模型；各站权重由该站验证集 F1 归一化得到，测试集不参与权重与阈值确定。产物：`ensemble_predictions.csv`、`ensemble_metrics.csv`、`ensemble_weights.csv`。定稿对齐的逐条预测归档于 `results/ensemble_predictions_reference.csv`。

### 4.4 持续性基准对照

```bash
python src/persistence.py
```

以输入窗末步风速作为预报：≥15.0 m/s 判为强风事件，连续末步风速作为排序分数；末步风速缺失记 0 分并判负。产物：`results/persistence_metrics.csv`（站内含双向跨站迁移对照）。定稿对齐归档见 `cross_station_with_persistence_reference.csv`。

### 4.5 跨站点迁移验证

```bash
python src/cross_station_validation.py
```

产物：`results/cross_station_metrics.csv`（双向迁移 × 各模型的 Accuracy / Precision / Recall / F1 / AUC / PR-AUC / MCC / 混淆矩阵计数）。

### 4.6 离线推理

```bash
python src/prediction.py --station 中山站
python src/prediction.py --station 长城站
```

读取 `results/best_model.pkl`，对标准化 CSV 末尾一个输入窗口输出强风概率与预测标签。

### 4.7 SHAP 分析

```bash
python src/shap_analysis.py
```

产物（写入 `results/figures/`）：`Fig6_shap_ranking.png`、`Fig6_panel_a.png`、`Fig6_panel_b.png`、`Fig9_shap_summary.png`；Fig.2–Fig.10 其余定稿图件随包归档于 `results/figures/`，对应绘图脚本见 `src/figures/`。

## 5. 数据获取方式

原始观测 Excel 随仓库置于 `data/raw/`；若需重新获取，来源为中国南极考察站地面气象观测记录（中山站 1989–2022、长城站 1985–2022）。字段口径见 `data/DATA_DESCRIPTION.md`。


## Quick Test

A quick test script is provided to verify the basic functionality of the project without requiring the original meteorological datasets.

### Requirements

Install the required Python packages:

```bash
pip install -r requirements.txt
```

### Run the test

From the repository root directory, execute:

```bash
python quick_test.py
```

The test checks the project configuration, sliding-window sample construction, strong-wind label generation, decision threshold selection, and evaluation metrics.

If all checks pass, the script prints:

```text
All quick tests passed successfully.
```

