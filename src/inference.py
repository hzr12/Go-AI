"""
围棋 AI 推理引擎（监督学习 / SFT 模型）

兼容 V7（`NbtTfNet`）输出的 dict：
    - policy_logits: 棋盘上每点 + 虚着(pass) 的概率分布（取本方 `[:, 0]`）
    - outcome_logits: 三分类胜负，映射成当前执子方视角的标量 [-1, 1]

22 通道的 V7 特征由 `src.search.v7_features.v7_leaf_features` 生成（另带 19 维
全局输入）；13..17 通道仍由 `GoBoard.feature_planes` 供给。通道数由
`_infer_in_channels` 从权重形状推断，与训练侧使用同一套特征工程。
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ----------------------------------------------------------------------------
# P2-2 拆分说明：本文件是 src/infer/ 包的**兼容 facade**（逐名显式 re-export）。
# 包内分层：builders(通道数→网络构建器注册表) / core(GoAI 主类 + main CLI)。
#
# 为什么用逐名 re-export 而不是 task-9 的 sys.modules 整体重定向（P2-2 调查记录）：
#   - 全仓 monkeypatch/属性赋值场景核查：tests/test_rl_close_loop.py、
#     tests/test_rl_selfplay_params.py 的 ``monkeypatch.setattr(st, 'GoAI', ...)``
#     打在 scripts.selfplay_train 模块自身命名空间（``from src.inference import
#     GoAI`` 的绑定），与 facade 无关；
#   - tests/test_v7_search_integration.py::v7_ai 经 ``inf._IN_CHANNEL_BUILDERS``
#     做**原地** dict 变异（clear/update）并调用 ``inf.register_in_channels_builder``
#     —— re-export 绑定的是同一 dict 对象 / 同一函数对象，语义不变；
#   - 全仓无 ``monkeypatch.setattr(src.inference, ...)``、无对 src.inference
#     模块属性的**重赋值**（``inf.X = ...``）场景。
#   若未来出现对 src.inference 模块全局的重赋值 patch，需升级为 sys.modules
#   整体重定向（参考 task-9 方案），并保留本段记录。
#
# ``py -m src.inference`` / ``py src/inference.py`` 的 CLI 行为由文件尾
# ``__main__`` 守卫保留；``main()`` 实现在 src/infer/core.py。
# 不要在本文件新增逻辑；新逻辑进 src/infer/ 对应分层模块。
# ----------------------------------------------------------------------------

from src.infer.builders import (
    _IN_CHANNEL_BUILDERS,
    _STEM_WEIGHT_KEYS,
    _SUPPORTED_IN_CHANNELS,
    _build_for_in_channels,
    _katago_v7_net,
    _state_key_sample,
    _stem_in_channels,
    register_in_channels_builder,
)
from src.infer.core import GoAI, main

if __name__ == "__main__":
    main()
