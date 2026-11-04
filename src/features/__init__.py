# -*- coding: utf-8 -*-
"""V7 特征层包（issue #1 Phase 1 / P1-3）。

实现住在这里：

- ``src.features.v7``          ← 原 ``src/data/feature_v7.py``（纯函数特征装配层）
- ``src.features.v7_ladders``  ← 原 ``src/data/feature_v7_ladders.py``（iterLadders 移植）

旧路径 ``src.data.feature_v7`` / ``src.data.feature_v7_ladders`` 保留为逐名
re-export 的兼容 facade，现有消费方零改动；新代码请从本包导入。
"""

from src.features.v7_ladders import (  # noqa: F401
    BOARD_SIZE,
    ladder_channels,
)
from src.features.v7 import (  # noqa: F401
    calculate_area,
    DEFAULT_RULES_FLAGS,
    FLAG_SCORING_TERRITORY,
    FLAG_HAS_BUTTON,
    resolve_ladder_boards,
    spatial_channels_v7,
    global_features_v7,
)

# 包级 `import *` 语义：v7 的 __all__ 并上 ladders 的公开名（ BOARD_SIZE /
# ladder_channels 两处同源同名，set 去重；np/annotations 是 import 副产物，
# 不作为包 API）。
import src.features.v7 as v7  # noqa: F401
import src.features.v7_ladders as v7_ladders  # noqa: F401

__all__ = sorted(set(v7.__all__) | {
    n for n in vars(v7_ladders)
    if not n.startswith('_') and n not in ('annotations', 'np')})
