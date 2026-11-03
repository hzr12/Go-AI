#!/usr/bin/env python3
"""处理 Leela Zero SGF 数据，提取最近 5 万局 19x19 棋谱。（实现已迁至 ``src.data_pipeline.leela_core``，本壳仅保留 CLI 入口——issue #1 P4-4）。"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.data_pipeline.leela_core import *  # noqa: F401,F403
from src.data_pipeline.leela_core import main  # noqa: F401

if __name__ == "__main__":
    sys.exit(main())
