#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""npz 数据集 → 局级 sidecar（锚点对齐 + 软标签重划）（实现已迁至 ``src.data_pipeline.sidecar_core``，本壳仅保留 CLI 入口——issue #1 P4-4）。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_pipeline.sidecar_core import *  # noqa: F401,F403
from src.data_pipeline.sidecar_core import (  # noqa: F401
    main,
    _load_scan_cache,
    _save_scan_cache,
)

if __name__ == "__main__":
    raise SystemExit(main())
