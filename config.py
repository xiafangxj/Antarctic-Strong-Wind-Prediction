# -*- coding: utf-8 -*-
"""Shared paths, column names and experiment constants.

Every identifier that this package writes to disk is English: station names
(``Zhongshan``, ``Great Wall``), analytic column names (``time``,
``air_temperature``, ``wind_speed``, ...), quality-control flags (``valid``,
``missing``, ``sentinel``, ``out_of_range``) and product file names. The only
non-English provider headers required to read the original Excel workbooks.
They are stored as ASCII Unicode escapes in ``SOURCE_COLUMNS`` (decoding them
yields the exact workbook headers) and mapped once, at read time, by
``src/preprocessing.py``; the source file itself is pure ASCII.

Experiment constants mirror the finalized modelling scripts; do not change them
unless the whole pipeline is re-run.
"""
from pathlib import Path

# -------------------- paths --------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

# -------------------- stations --------------------
# Canonical station names used in every output file and figure.
STATIONS = ["Zhongshan", "Great Wall"]
SHORT_NAME = {"Zhongshan": "ZS", "Great Wall": "GW"}
RAW_FILES = {
    "Zhongshan": "Zhongshan-MeteorologicalObservation-1989-2022.xlsx",
    "Great Wall": "Greatwall-MeteorologicalObservation-1985-2022.xlsx",
}
# Bidirectional transfer pairs, in the order used by the manuscript tables.
TRANSFER_PAIRS = [("Zhongshan", "Great Wall"), ("Great Wall", "Zhongshan")]


def transfer_label(source, target):
    """Transfer name used in tables, e.g. ``ZS to GW``."""
    return f"{SHORT_NAME[source]} to {SHORT_NAME[target]}"


# -------------------- source workbook headers -> analytic names --------------------
# Left-hand side: exact header of the delivered Excel workbooks, written as
# ASCII Unicode escapes so this source file contains no non-ASCII bytes; the
# decoded strings are the provider-language headers. Right-hand side: the
# English name used everywhere downstream.
SOURCE_COLUMNS = {
    "\u65f6\u95f4\uff08\u4e16\u754c\u65f6\uff09": "time",
    "\u6c14\u6e29\uff08\u2103\uff09": "air_temperature",
    "\u65e5\u6700\u9ad8\u6c14\u6e29\uff08\u2103\uff09": "daily_max_air_temperature",
    "\u65e5\u6700\u4f4e\u6c14\u6e29\uff08\u2103\uff09": "daily_min_air_temperature",
    "\u76f8\u5bf9\u6e7f\u5ea6\uff08%\uff09": "relative_humidity",
    "\u6c14\u538b\uff08hPa\uff09": "pressure",
    "\u98ce\u901f\uff08m/s\uff09": "wind_speed",
    "\u65e5\u6700\u5927\u98ce\u901f\uff08m/s\uff09": "daily_max_wind_speed",
    "\u98ce\u5411\uff08\u00b0\uff09": "wind_direction",
    "\u65e5\u6700\u5927\u98ce\u901f\u98ce\u5411\uff08\u00b0\uff09": "daily_max_wind_direction",
    "\u603b\u4e91\u91cf\uff08\u6210\uff09": "total_cloud_cover",
    "\u4f4e\u4e91\u91cf\uff08\u6210\uff09": "low_cloud_cover",
}

# -------------------- analytic schema --------------------
TIME_COL = "time"
TARGET_COL = "wind_speed"
LABEL_COL = "label_strong_wind"
FEATURE_COLS = [
    "air_temperature",
    "relative_humidity",
    "pressure",
    "wind_speed",
    "wind_direction_sin",
    "wind_direction_cos",
]
THRESHOLD = 15.0  # strong-wind threshold, m/s

# Station-label column of the modelling tables (English values only).
STATION_KEY = "station"

# Prefixes of the derived blocks of the standardized CSV.
QC_PREFIX = "qc_"
RAW_PREFIX = "raw_"

# Quality-control flag values.
FLAG_VALID = "valid"
FLAG_MISSING = "missing"
FLAG_SENTINEL = "sentinel"
FLAG_RANGE = "out_of_range"

# -------------------- sliding window --------------------
INPUT_STEPS = 4   # past 4 steps = 24 h
PRED_STEPS = 1    # future 1 step  = 6 h
STEP_HOURS = 6

# -------------------- split / seed --------------------
TRAIN_FRAC = 0.64
VAL_FRAC = 0.16
RANDOM_STATE = 42

# Physical validity ranges used during quality control (preprocessing).
RANGES = {
    "air_temperature": (-100, 35),
    "daily_max_air_temperature": (-100, 35),
    "daily_min_air_temperature": (-100, 35),
    "relative_humidity": (0, 100),
    "pressure": (880, 1080),
    "wind_speed": (0, 100),
    "wind_direction": (0, 360),
    "daily_max_wind_speed": (0, 100),
    "daily_max_wind_direction": (0, 360),
    "total_cloud_cover": (0, 10),
    "low_cloud_cover": (0, 10),
}
