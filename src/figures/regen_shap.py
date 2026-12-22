# -*- coding: utf-8 -*-
"""Compatibility entry point for the SHAP figure regeneration.

The single implementation now lives in ``src/shap_analysis.py`` to prevent two
plotting scripts from silently drifting apart.  It explains the median-imputed
inputs actually seen by each station-specific diagnostic LightGBM, groups the
signed sine/cosine contributions before taking absolute values, and keeps all
six encoded inputs separate in the pooled summary display.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from shap_analysis import main  # noqa: E402

if __name__ == "__main__":
    main()
