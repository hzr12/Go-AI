"""KataGo V7 网络的兼容 facade —— 实现已按内聚拆分至 `src/networks/katago/` 包。

为什么是 `sys.modules` 整体重定向而不是逐名 re-export（task-9 同款教训，
已实测确认 patch 路径）：`tests/test_katago_v7_budget.py::_swapped_beta`
（L533-552）与 `tests/test_train_sft_v7.py:1035,1048` 会**直接给模块属性赋值**
来临时替换 `SCORE_STDEV_SOFTPLUS_BETA`，而读点 `ValueHead.forward`（原单体
L677-678）是「每次调用现读**定义模块**的全局」——逐名 re-export 只能转发读、
拦不住写，patch 落在 facade 上、读点在实现模块里，两者分家后 patch 静默失效。
重定向后 `src.networks.katago_v7` **就是** `src.networks.katago.heads` 模块：
patch 落点与读点同命名空间，与拆分前单体语义一致。

重定向目标选 heads.py 的原因：读点 `ValueHead.forward` 物理定义在 heads.py；
core/blocks 全部历史名字在 heads 模块级再导出（无环）；`NbtTfNet` /
`build_katago_v7_net` 因 net→heads 依赖不能被 heads 模块级导入，由 heads 的
模块级 `__getattr__`（PEP 562）惰性提供。原 1031 行实现零逻辑改动，仅导入/
文档按目标模块重排；全部消费方（katago_export / train_sft / inference /
katago_conv / 测试）零改动。
"""
import sys as _sys

from src.networks.katago import heads as _impl

_sys.modules[__name__] = _impl
