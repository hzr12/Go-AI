# -*- coding: utf-8 -*-
"""P1-3 兼容 facade：``src.data.feature_v7`` 现在**就是** ``src.features.v7``。

实现已迁入 ``src/features/v7.py``（issue #1 Phase 1）。这里不做逐名 re-export，
而是把本模块整体替换为新模块对象（``sys.modules`` 指针重定向）：逐名 re-export
的 facade 拦不住测试对**模块全局名**的 monkeypatch —— 例如
``tests/test_v7_planes.py`` 里 ``monkeypatch.setattr(fv, '_distinct_liberty_counts',
counting)``，patch 的名字搬家后住在 ``src.features.v7`` 的全局命名空间里，函数
也从那里查找；重定向后 ``import src.data.feature_v7`` 拿到的就是同一个模块对象，
读属性、patch 全局名、``import *``、跨路径对象身份与搬家前完全一致。现有消费方
零改动。请勿在此新增逻辑 —— 改实现请去 ``src/features/v7.py``。
"""

import sys as _sys

from src.features import v7 as _impl

_sys.modules[__name__] = _impl

# 不同 CPython 版本的 import 机制在 exec 之后是否重设父包属性不一致，这里兜底：
# 若 ``src.data.feature_v7`` 属性仍指向本 stub，重指向实现模块。
_pkg = _sys.modules.get('src.data')
if _pkg is not None and getattr(_pkg, 'feature_v7', None) is not _impl:
    _pkg.feature_v7 = _impl
