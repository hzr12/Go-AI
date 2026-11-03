#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""下载 yenw/computer-go-dataset 的高质量棋谱（去重 + 过滤）。（实现已迁至 ``src.data_pipeline.fetch_core``，本壳仅保留 CLI 入口——issue #1 P4-4）。"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.data_pipeline.fetch_core import *  # noqa: F401,F403
from src.data_pipeline.fetch_core import main  # noqa: F401

if __name__ == "__main__":
    sys.exit(main())
