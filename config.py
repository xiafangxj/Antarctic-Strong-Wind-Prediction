# -*- coding: utf-8 -*-
"""Shared paths and experiment constants.

Values below mirror the finalized modeling scripts (运行/系统.py, 运行/3.py)
and the two standardized preprocessing scripts. Do not change experiment
constants casually unless you also re-run the whole pipeline.
"""
from pathlib import Path

# -------------------- paths --------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

RAW_FILES = {
    "中山站": "Zhongshan-MeteorologicalObservation-1989-2022.xlsx",
    "长城站": "Greatwall-MeteorologicalObservation-1985-2022.xlsx",
}

# -------------------- data / label --------------------
TIME_COL = "时间（世界时）"
TARGET_COL = "处理_风速（m/s）"
FEATURE_COLS = [
    "处理_气温（℃）",
    "处理_相对湿度（%）",
    "处理_气压（hPa）",
    "处理_风速（m/s）",
    "处理_风向_sin",
    "处理_风向_cos",
]
THRESHOLD = 15.0  # strong-wind threshold, m/s

# -------------------- sliding window --------------------
INPUT_STEPS = 4   # past 4 steps = 24 h
PRED_STEPS = 1    # future 1 step  = 6 h
STEP_HOURS = 6

# -------------------- split / seed --------------------
TRAIN_FRAC = 0.64
VAL_FRAC = 0.16
RANDOM_STATE = 42

# Physical validity ranges used during quality control (preprocessing)
RANGES = {
    "气温（℃）": (-100, 35),
    "日最高气温（℃）": (-100, 35),
    "日最低气温（℃）": (-100, 35),
    "相对湿度（%）": (0, 100),
    "气压（hPa）": (880, 1080),
    "风速（m/s）": (0, 100),
    "风向（°）": (0, 360),
    "日最大风速（m/s）": (0, 100),
    "日最大风速风向（°）": (0, 360),
    "总云量（成）": (0, 10),
    "低云量（成）": (0, 10),
}
