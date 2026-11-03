#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""SGF 语料 → KataGo 分析标签（pos_hash/policy/value 落盘）（实现已迁至 ``src.data_pipeline.label_core``，本壳仅保留 CLI 入口——issue #1 P4-4）。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_pipeline.label_core import *  # noqa: F401,F403
from src.data_pipeline.label_core import (  # noqa: F401
    main,
    _DEP_HINT,
    _fp_path,
    _skip_path_for,
)

if __name__ == "__main__":
    main()
