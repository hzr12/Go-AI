#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""SGF 目录 → sgf_19x19 npz 数据集（逐列布局与 SupervisedDataset 对齐）（实现已迁至 ``src.data_pipeline.dataset_build``，本壳仅保留 CLI 入口——issue #1 P4-4）。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_pipeline.dataset_build import *  # noqa: F401,F403
from src.data_pipeline.dataset_build import (  # noqa: F401
    main,
)

if __name__ == "__main__":
    main()
