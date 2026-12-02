# -*- coding: utf-8 -*-
"""整理版的数据和输出路径；求解参数保留在原算法模块中。"""

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
DATA_DIR = BASE_DIR / "data" / "example"
DATA_PATH = DATA_DIR / "ssg_input_data_fixed.npz"

EXPERIMENT_NAME = "exp_001"
EXPERIMENT_DIR = BASE_DIR / "outputs" / EXPERIMENT_NAME
SSG_OUTPUT_DIR = EXPERIMENT_DIR / "ssg"
ALNS_OUTPUT_DIR = EXPERIMENT_DIR / "alnsfile"
FIG_OUTPUT_DIR = EXPERIMENT_DIR / "figures"
IIS_OUTPUT_DIR = EXPERIMENT_DIR / "iisfile"
