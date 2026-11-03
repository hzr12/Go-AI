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
    CH_LADDER,
    CH_LADDER_PREV,
    CH_LADDER_PREV2,
    CH_LADDER_WORKING,
    LADDER_DTYPE,
    C_EMPTY,
    BLACK,
    WHITE,
    WALL,
    MAX_LADDER_SEARCH_NODE_BUDGET,
    assert_consistent,
    search_is_ladder_captured,
    search_is_ladder_captured_attacker_first_2_libs,
    ladder_channels,
)
from src.features.v7 import (  # noqa: F401
    LADDER_CH_BASE,
    SCORING_AREA,
    SCORING_TERRITORY,
    TAX_NONE,
    TAX_SEKI,
    TAX_ALL,
    HISTORY_MOVES,
    history_five,
    liberties_123,
    history_gated,
    area_ownership_map,
    calculate_area,
    SPATIAL_CHANNELS,
    GLOBAL_CHANNELS,
    SPATIAL_DTYPE,
    GLOBAL_DTYPE,
    KOMI_SCALE,
    KOMI_CLIP_MARGIN,
    DEFAULT_RULES_FLAGS,
    FLAG_SCORING_TERRITORY,
    FLAG_TAX_MASK,
    FLAG_KO_MASK,
    FLAG_MULTISTONE_SUICIDE,
    FLAG_HAS_BUTTON,
    KO_SIMPLE,
    KO_POSITIONAL,
    KO_SITUATIONAL,
    rules_flags_from,
    rules_flags_from_sidecar,
    LadderBoards,
    resolve_ladder_boards,
    spatial_channels_v7,
    GameRow,
    self_komi,
    komi_parity_wave,
    pass_would_end_phase,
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
