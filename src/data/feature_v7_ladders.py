# -*- coding: utf-8 -*-
"""P1-3 兼容 facade：``src.data.feature_v7_ladders`` 现在**就是**
``src.features.v7_ladders``。

实现已迁入 ``src/features/v7_ladders.py``（issue #1 Phase 1）。与
``src/data/feature_v7.py`` 同理：整体 ``sys.modules`` 重定向而非逐名 re-export，
保证旧路径拿到同一模块对象，patch 模块全局名、``import *``、跨路径对象身份与
搬家前完全一致。现有消费方零改动。请勿在此新增逻辑 —— 改实现请去
``src/features/v7_ladders.py``。
"""

import sys as _sys

from src.features import v7_ladders as _impl

_sys.modules[__name__] = _impl

# 不同 CPython 版本的 import 机制在 exec 之后是否重设父包属性不一致，这里兜底。
_pkg = _sys.modules.get('src.data')
if _pkg is not None and getattr(_pkg, 'feature_v7_ladders', None) is not _impl:
    _pkg.feature_v7_ladders = _impl
