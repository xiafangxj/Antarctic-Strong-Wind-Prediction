# -*- coding: utf-8 -*-
"""
Meteorological data standardization for Zhongshan and Great Wall stations.

This module is the single parameterized entry point for the two-station
standardized preprocessing pipeline.

Quality-control rules (identical to the finalized preprocessing scripts):
  * no record is dropped; no interpolation / back-fill is applied;
  * sentinel values (<= -999 or >= 9999) and out-of-physical-range values are
    turned into NaN and tagged with a QC flag;
  * wind direction is decomposed into sin/cos components;
  * the strong-wind label is assigned from the same observation's instant wind
    speed (>= THRESHOLD m/s);
  * record counts and QC reasons are written to side tables and a step log.

Identifiers
-----------
The delivered workbooks carry Chinese headers. They are mapped once, at read
time, through ``config.SOURCE_COLUMNS``; everything written by this module uses
English names (``time``, ``air_temperature``, ``label_strong_wind``,
``qc_air_temperature``, ``raw_air_temperature``, ...), English station names and
English product file names:
``{station}_standardized_{timestamp}.csv``,
``{station}_qc_summary_{timestamp}.csv`` and
``{station}_processing_log_{timestamp}.csv``.

Usage:
    python -m src.preprocessing                 # process both stations
    python -m src.preprocessing --station Zhongshan
"""
import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import config

# Instantaneous variables kept from the source file (analytic names).
INSTANT = ["air_temperature", "relative_humidity", "pressure", "wind_speed",
           "wind_direction", "total_cloud_cover", "low_cloud_cover"]
# Daily variables kept from the source file (analytic names).
DAILY = ["daily_max_air_temperature", "daily_min_air_temperature",
         "daily_max_wind_speed", "daily_max_wind_direction"]

FLAG_VALID = config.FLAG_VALID        # valid observation
FLAG_MISSING = config.FLAG_MISSING    # missing in the source file
FLAG_SENTINEL = config.FLAG_SENTINEL  # sentinel code used for missing data
FLAG_RANGE = config.FLAG_RANGE        # outside the physical range


def clean_variable(s):
    """Sentinel / out-of-range values -> NaN. Returns (clean series, QC flag)."""
    s = pd.to_numeric(s, errors="coerce")
    flag = pd.Series(FLAG_VALID, index=s.index, dtype=object)
    flag[s.isna()] = FLAG_MISSING
    sentinel = s.notna() & ((s <= -999) | (s >= 9999))
    flag[sentinel] = FLAG_SENTINEL
    lo, hi = config.RANGES[s.name]
    out = s.notna() & ~sentinel & ((s < lo) | (s > hi))
    flag[out] = FLAG_RANGE
    return s.where(flag == FLAG_VALID), flag


def process_station(station, input_path, output_dir):
    """Run the standardized QC pipeline for one station.

    Returns
    -------
    out : pd.DataFrame
        Standardized dataset (English schema).
    qc : list[dict]
        Per-variable quality-control summary.
    logs : list[dict]
        Processing-step log with record counts.
    """
    logs, qc = [], []

    def log(step, desc, n, note=""):
        logs.append({"step": step, "action": desc, "records": n, "variable_level_change": note})

    df = pd.read_excel(input_path)
    df.columns = [str(c).strip() for c in df.columns]

    unknown = [c for c in df.columns if c not in config.SOURCE_COLUMNS]
    if unknown:
        print(f"[{station}] columns kept unchanged (not modelled): {unknown}")
    df = df.rename(columns=config.SOURCE_COLUMNS)
    need = [config.TIME_COL] + INSTANT + DAILY
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"{Path(input_path).name} is missing the source columns: {missing}")

    n0 = len(df)
    log("0_read_source_file", os.path.basename(input_path), n0)

    df[config.TIME_COL] = pd.to_datetime(df[config.TIME_COL], errors="coerce")
    bad_t = int(df[config.TIME_COL].isna().sum())
    log("1_time_format_check", "Keep original timestamps, flag unparsable ones", n0,
        f"invalid timestamps: {bad_t}")

    n_dup = int(df[config.TIME_COL].duplicated().sum())
    log("2_duplicate_time_check", "Check for duplicated timestamps", n0,
        f"duplicates: {n_dup} (not removed)")

    df = df.sort_values(config.TIME_COL).reset_index(drop=True)
    log("3_time_sorting", "Sort ascending by time", len(df), "record count unchanged")

    cleaned, flags = {}, {}
    for col in INSTANT + DAILY:
        s = df[col].copy()
        s.name = col
        cleaned[col], flags[col] = clean_variable(s)
        f = flags[col]
        n_ok, n_miss = int((f == FLAG_VALID).sum()), int((f == FLAG_MISSING).sum())
        n_sent, n_out = int((f == FLAG_SENTINEL).sum()), int((f == FLAG_RANGE).sum())
        qc.append({
            "variable": col, "records": len(df), "valid": n_ok,
            "valid_pct": round(n_ok / len(df) * 100, 2),
            "missing": n_miss, "sentinel": n_sent, "out_of_range": n_out,
            "strategy": "set to NaN and flag; no interpolation, no filling, no row removal",
        })
    log("4_variable_quality_control",
        "sentinel (<=-999 or >=9999) / out-of-physical-range -> NaN and flag", len(df),
        f"valid wind speed: {int((flags[config.TARGET_COL] == FLAG_VALID).sum())}")

    d_rad = np.deg2rad(cleaned["wind_direction"])
    dir_sin, dir_cos = np.sin(d_rad).round(6), np.cos(d_rad).round(6)
    n_dir = int(cleaned["wind_direction"].notna().sum())
    log("5_wind_direction_transform", "Build wind_direction_sin/cos without numeric interpolation",
        len(df), f"valid wind direction: {n_dir}")

    ws = cleaned[config.TARGET_COL]
    label = pd.Series(
        np.where(ws.isna(), np.nan, (ws >= config.THRESHOLD).astype(float)),
        index=df.index,
    )
    n1, n0v, nna = int((label == 1).sum()), int((label == 0).sum()), int(label.isna().sum())
    log("6_build_label", f"label = instant wind speed of the same observation >= {config.THRESHOLD} m/s",
        len(df), f"strong wind {n1}, non-event {n0v}, unlabelled (wind speed missing) {nna}")

    out = pd.DataFrame({config.TIME_COL: df[config.TIME_COL].dt.strftime("%Y-%m-%d %H:%M:%S")})
    out[config.LABEL_COL] = label
    for col in INSTANT:
        out[col] = cleaned[col]
    out["wind_direction_sin"], out["wind_direction_cos"] = dir_sin, dir_cos
    for col in INSTANT:
        out[f"{config.QC_PREFIX}{col}"] = flags[col]
    for col in DAILY:
        out[col] = cleaned[col]
    for col in DAILY:
        out[f"{config.QC_PREFIX}{col}"] = flags[col]
    for col in INSTANT + DAILY:
        out[f"{config.RAW_PREFIX}{col}"] = df[col]
    log("7_assemble_output",
        "structure: time / label_strong_wind / analytic columns / qc_ / raw_; no record removed",
        len(out),
        f"all valid wind-speed records kept; {nna} records with invalid wind speed kept and flagged")

    tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(output_dir, exist_ok=True)
    station_slug = station.replace(" ", "")
    f1 = f"{station_slug}_standardized_{tag}.csv"
    f2 = f"{station_slug}_qc_summary_{tag}.csv"
    f3 = f"{station_slug}_processing_log_{tag}.csv"
    out.to_csv(os.path.join(output_dir, f1), index=False, encoding="utf-8-sig")
    pd.DataFrame(qc).to_csv(os.path.join(output_dir, f2), index=False, encoding="utf-8-sig")
    pd.DataFrame(logs).to_csv(os.path.join(output_dir, f3), index=False, encoding="utf-8-sig")
    print(f"[{station}] wrote {len(out)} rows x {out.shape[1]} columns -> {os.path.join(output_dir, f1)}")
    return out, qc, logs


def main():
    parser = argparse.ArgumentParser(description="Standardized preprocessing of the two station records")
    parser.add_argument("--station", choices=config.STATIONS,
                        help="process this station only; default: both stations")
    args = parser.parse_args()

    stations = [args.station] if args.station else config.STATIONS
    for station in stations:
        input_path = config.DATA_RAW / config.RAW_FILES[station]
        if not input_path.exists():
            print(f"Input not found: {input_path}. Put the original Excel file into data/raw/.")
            continue
        process_station(station, input_path, config.DATA_PROCESSED)


if __name__ == "__main__":
    main()
