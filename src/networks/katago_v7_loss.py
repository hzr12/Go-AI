# -*- coding: utf-8 -*-
"""P2-3 兼容 facade：``src.networks.katago_v7_loss`` 现在**就是**
``src.training.loss``。

实现已迁入 ``src/training/loss.py``（issue #1 Phase 2，字节级搬家、零逻辑改动）。
这里不做逐名 re-export，而是把本模块整体替换为新模块对象（``sys.modules`` 指针
重定向），理由有二：

1. 全仓唯一的模块别名导入是 **patch 型用法** —— ``tests/test_katago_v7_loss.py``
   :409 ``import src.networks.katago_v7_loss as m`` 就是为了 :423
   ``monkeypatch.setattr(m.F, 'softmax', _spy)``。今天它 patch 的是共享的
   ``torch.nn.functional`` 对象，但「经旧路径拿到模块对象再 patch 全局名」这种
   语义只有整体重定向能从构造上保证：patch 落点 = 实现查找点，与搬家前一致。
2. 本模块 20 个顶层名（13 常量 + 6 函数 + 1 类，含 ``_weighted_mean`` /
   ``_resolve_probe`` 两个私有）且无 ``__all__``，逐名 re-export 清单存在静默
   漏名风险（task-9 的教训）。

重定向后 ``import src.networks.katago_v7_loss`` 拿到的就是实现模块对象，读属性、
patch 全局名、``import *``、``inspect.getsource``、跨路径对象身份与搬家前完全
一致。现有消费方（scripts/train_sft.py、smoke_train_v7.py、全部 loss 相关测试）
零改动。请勿在此新增逻辑 —— 改实现请去 ``src/training/loss.py``。
"""

import sys as _sys

from src.training import loss as _impl

_sys.modules[__name__] = _impl

# 不同 CPython 版本的 import 机制在 exec 之后是否重设父包属性不一致，这里兜底。
_pkg = _sys.modules.get('src.networks')
if _pkg is not None and getattr(_pkg, 'katago_v7_loss', None) is not _impl:
    _pkg.katago_v7_loss = _impl
