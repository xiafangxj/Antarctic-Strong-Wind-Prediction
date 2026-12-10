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

Usage:
    python -m src.preprocessing            # process both stations
    python -m src.preprocessing --station 中山站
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

INSTANT = ["气温（℃）", "相对湿度（%）", "气压（hPa）", "风速（m/s）",
           "风向（°）", "总云量（成）", "低云量（成）"]
DAILY = ["日最高气温（℃）", "日最低气温（℃）", "日最大风速（m/s）", "日最大风速风向（°）"]
DAILY_RENAME = {
    "日最高气温（℃）": "日值_最高气温（℃）",
    "日最低气温（℃）": "日值_最低气温（℃）",
    "日最大风速（m/s）": "日值_最大风速（m/s）",
    "日最大风速风向（°）": "日值_最大风速风向（°）",
}


def clean_variable(s):
    """Sentinel / out-of-range values -> NaN. Returns (clean series, QC flag)."""
    s = pd.to_numeric(s, errors="coerce")
    flag = pd.Series("有效", index=s.index, dtype=object)
    flag[s.isna()] = "原始缺失"
    sentinel = s.notna() & ((s <= -999) | (s >= 9999))
    flag[sentinel] = "哨兵缺失值"
    lo, hi = config.RANGES[s.name]
    out = s.notna() & ~sentinel & ((s < lo) | (s > hi))
    flag[out] = "超出合理范围"
    return s.where(flag == "有效"), flag


def process_station(station, input_path, output_dir):
    """Run the standardized QC pipeline for one station.

    Returns
    -------
    out : pd.DataFrame
        Standardized dataset.
    qc : list[dict]
        Per-variable quality-control summary.
    logs : list[dict]
        Processing-step log with record counts.
    """
    logs, qc = [], []

    def log(step, desc, n, note=""):
        logs.append({"步骤": step, "处理内容": desc, "记录数": n, "变量级数量变化": note})

    df = pd.read_excel(input_path)
    df.columns = [str(c).strip() for c in df.columns]
    n0 = len(df)
    log("0_读取原始文件", os.path.basename(input_path), n0)

    df[config.TIME_COL] = pd.to_datetime(df[config.TIME_COL], errors="coerce")
    bad_t = int(df[config.TIME_COL].isna().sum())
    log("1_时间格式核查", "保留原始时间戳，识别无效时间", n0, f"无效时间 {bad_t} 条")

    n_dup = int(df[config.TIME_COL].duplicated().sum())
    log("2_重复时间核查", "检查重复时间戳", n0, f"重复 {n_dup} 条（未删除）")

    df = df.sort_values(config.TIME_COL).reset_index(drop=True)
    log("3_时间排序", "按时间升序", len(df), "记录数不变")

    cleaned, flags = {}, {}
    for col in INSTANT + DAILY:
        s = df[col].copy()
        s.name = col
        cleaned[col], flags[col] = clean_variable(s)
        f = flags[col]
        n_ok, n_miss = int((f == "有效").sum()), int((f == "原始缺失").sum())
        n_sent, n_out = int((f == "哨兵缺失值").sum()), int((f == "超出合理范围").sum())
        qc.append({
            "变量": col, "总记录数": len(df), "有效数": n_ok,
            "有效比例(%)": round(n_ok / len(df) * 100, 2),
            "原始缺失数": n_miss, "哨兵缺失值数": n_sent, "超出合理范围数": n_out,
            "处理策略": "置NaN并打标记，不插值不填充不删行",
        })
    log("4_变量质控", "哨兵(≤-999或≥9999)/超物理范围→NaN并打标记", len(df),
        f"风速有效 {int((flags['风速（m/s）'] == '有效').sum())} 条")

    d_rad = np.deg2rad(cleaned["风向（°）"])
    dir_sin, dir_cos = np.sin(d_rad).round(6), np.cos(d_rad).round(6)
    n_dir = int(cleaned["风向（°）"].notna().sum())
    log("5_风向转换", "生成处理_风向_sin/cos，不做数值插值", len(df), f"有效风向 {n_dir} 条")

    ws = cleaned["风速（m/s）"]
    label = pd.Series(
        np.where(ws.isna(), np.nan, (ws >= config.THRESHOLD).astype(float)),
        index=df.index,
    )
    n1, n0v, nna = int((label == 1).sum()), int((label == 0).sum()), int(label.isna().sum())
    log("6_生成标签", f"标签_强风=同次观测瞬时风速≥{config.THRESHOLD}m/s", len(df),
        f"强风{n1} 非强风{n0v} 风速缺失无标签{nna}")

    out = pd.DataFrame({config.TIME_COL: df[config.TIME_COL].dt.strftime("%Y-%m-%d %H:%M:%S")})
    out["标签_强风(≥15m/s)"] = label
    for col in INSTANT:
        out[f"处理_{col}"] = cleaned[col]
    out["处理_风向_sin"], out["处理_风向_cos"] = dir_sin, dir_cos
    for col in INSTANT:
        out[f"质控_{col}"] = flags[col]
    for col in DAILY:
        out[DAILY_RENAME[col]] = cleaned[col]
    for col in DAILY:
        out[f"质控_{col}"] = flags[col]
    for col in INSTANT + DAILY:
        out[f"原始_{col}"] = df[col]
    log("7_组装输出", "时间/标签/处理_/日值_/质控_/原始_ 结构，不删除任何记录", len(out),
        f"风速有效记录全部保留；{nna} 条风速无效记录保留并打标记")

    tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(output_dir, exist_ok=True)
    f1 = f"{station}_标准化数据集_{tag}.csv"
    f2 = f"{station}_数据质量核查统计表_{tag}.csv"
    f3 = f"{station}_处理步骤日志_{tag}.csv"
    out.to_csv(os.path.join(output_dir, f1), index=False, encoding="utf-8-sig")
    pd.DataFrame(qc).to_csv(os.path.join(output_dir, f2), index=False, encoding="utf-8-sig")
    pd.DataFrame(logs).to_csv(os.path.join(output_dir, f3), index=False, encoding="utf-8-sig")
    print(f"[{station}] 输出 {len(out)} 行 × {out.shape[1]} 列 -> {os.path.join(output_dir, f1)}")
    return out, qc, logs


def main():
    parser = argparse.ArgumentParser(description="两站气象数据标准化处理")
    parser.add_argument("--station", choices=list(config.RAW_FILES.keys()),
                        help="仅处理指定站点；缺省处理两站")
    args = parser.parse_args()

    stations = [args.station] if args.station else list(config.RAW_FILES.keys())
    for station in stations:
        input_path = config.DATA_RAW / config.RAW_FILES[station]
        if not input_path.exists():
            print(f"找不到 {input_path}，请将原始 Excel 放入 data/raw/")
            continue
        process_station(station, input_path, config.DATA_PROCESSED)


if __name__ == "__main__":
    main()
