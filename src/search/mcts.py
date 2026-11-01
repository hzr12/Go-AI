"""
MCTS 搜索（AlphaGoZero 风格 PUCT），基于 SFT 主线的 GoAI 网络。

与已删除的旧 minimax/MuZero 代码无关：本模块只用 src.game.go_rules.GoBoard
的 feature_planes（**通道数 = 所挂模型的 `in_channels`**，见 `_in_channels`）
与合法着法接口，配合 GoAI.predict_batch 批量评估
叶子节点，是推理提速（GPU 上 N=400~800 仅 1-2s/步）的核心。

加速手段：
  - 批量叶子评估：主线程把跨线程选出的待展开叶子拼成 batch，一次 predict_batch
  - 虚拟损失（virtual loss）：多线程只负责「选路径」（纯 CPU 估算，极廉价），
    昂贵的特征构造 + 网络前向集中在主线程统一做，避免每个 worker 重复 deepcopy
    与 feature_planes 计算
  - LightPLS：叶子价值融合网络 value 与轻量 rollout（Tromp-Taylor 快数子），
    低价提升搜索深度与棋力（见 search/light_rollout.py）
"""

import math
import time
import threading
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from src.game.go_rules import GoBoard
from src.search.light_rollout import FastPolicy, light_rollout
from src.search import lookahead as lookahead_mod



# ------------------------------------------------------------------ #
# P4-3 内部分拆（2026-11）：按内聚拆成三个内部子模块，本文件保留旧路径 facade。
#   _mcts_tree.py  : MCTSNode + 树操作（选路径/展开/备份/树复用）
#   _mcts_eval.py  : 频道数契约 + 特征装配 + 批量叶子评估
#   _mcts_sched.py : search / lookahead 调度
# `MCTS` 仍在本文件定义（构造 __init__ + 对外 API best_move），方法体逐行
# verbatim 搬自原文件，只有类头由 `class MCTS:` 换成三个 mixin 的组合；
# `MCTSNode` 仍可从本路径导入. 消费方零改动.
#
# 不做 sys.modules 重定向：全仓没有任何 monkeypatch.setattr(<mcts 模块>, NAME)
# 落点（grep 已核实），消费方只 `from src.search.mcts import MCTS/MCTSNode` 取
# 类对象；且无子类化、无名字改写（self.__x）、无 super()、无类级常量，
# 所以「方法搬进 mixin、类在本文件组合」即可，patch 落点 == 读点。
# ------------------------------------------------------------------ #
from ._mcts_tree import MCTSNode, MCTSTreeMixin
from ._mcts_eval import MCTSEvalMixin
from ._mcts_sched import MCTSSchedMixin



class MCTS(MCTSTreeMixin, MCTSEvalMixin, MCTSSchedMixin):
    def __init__(self, ai, board_size, c_puct=1.4, virtual_loss=4.0,
                 num_threads=4, temperature=1.0, temperature_decay=0.0,
                 use_rollout=False, rollout_lambda=0.25, rollout_steps=None,
                 rollout_threads=None, expand_topk=32, expand_chunk=0,
                 solver_thresh=0.9, spec_prefetch=True,
                 leaf_ab_depth=0, leaf_ab_width=4, leaf_ab_weight=0.5,
                 leaf_ab_uncertain=0.85, priors_leaf=False,
                 dirichlet_alpha=0.0, dirichlet_eps=0.0,
                 dynamic_topk=True, dynamic_virtual_loss=True,
                  policy_pruning_thresh=0.01, vector_backup=True,
                  komi=7.5, rules_flags=None):
        """
        Args:
            ai:            GoAI 实例（需支持 predict_batch）
            c_puct:        PUCT 探索系数
            virtual_loss:  虚拟损失系数，配合多线程并行模拟
            num_threads:   并行选路径线程数（CPU 多核）
            temperature:   最终选点温度（>0 采样，0=贪心按访问）
            use_rollout:   是否启用 LightPLS 轻量 rollout 价值融合
            rollout_lambda: rollout 价值在叶子价值中的权重 (0=只用网络, 1=只用 rollout)
            rollout_steps: 单次 rollout 最大步数（默认 2*N*N）
            rollout_threads: rollout 线程数（默认与 num_threads 同）
            expand_topk:   展开候选截断（0=全部 ~N²+1 个）。>0 时先前向叶子本身，
                按 policy 取 top-K 合法候选再评估子节点——每次模拟批量从 ~N²+1
                降到 K+1，CPU 推理提速一个数量级；低 prior 点几乎不影响棋力。
            expand_chunk:  展开期 α-β 界截断的评估块大小（0=一块评完，GPU 推荐 0）。
                >0 时按 prior 降序分块评估子节点，一旦发现叶子视角 ≥ solver_thresh
                的必胜着立即停止评估剩余块（省前向）。
            solver_thresh: MCTS-Solver 必胜判定阈值；叶子下全部候选 ≤ -该值时判必败。
                proven 结果作为 ±1 绝对值回传并在选路径时优先/回避。
            spec_prefetch: worker 选路径占位后推测性预评估叶子（与主线程 batch 前向
                重叠），_expand 直接复用，省掉每模拟 1 次叶子前向。
            leaf_ab_depth: 叶子内浅层 α-β 深度（0=关闭）。>0 且叶子净价值不确定
                （|v| < leaf_ab_uncertain）时，在叶子下用 value 头静态评估、policy
                排序走 depth 层 negamax α-β（speculative 深化，棋力换时间）。
            leaf_ab_width: 叶内 α-β 每节点最多扩展的着法数（policy 排序）。
            leaf_ab_weight: AB 结果与净价值的融合权重（0=只用净价值）。
            leaf_ab_uncertain: 净价值绝对值低于该值才触发叶内 α-β。
            priors_leaf: 子节点先验改用叶子自身 policy 在该着法上的值（标准
                AlphaZero 方案）。默认 False=沿用旧方案（子局面自身 policy 在
                同一着法上的值，非标准、少模拟时偏离策略网络）；True 时少量
                 模拟的 visits 分布更贴近策略网络（策略+少量MCTS 的基础）。
            vector_backup: _backup 的 visit/value_sum 批量更新（numpy）路径。
                True=向量化（默认，数值与原逐层循环等价）；False=原逐层循环。
        """
        self.ai = ai
        self.bs = board_size
        self.n_actions = board_size * board_size + 1
        # ---- 局级标量：V7 的 19 维全局输入要用（12..17 通道完全不用）----
        # 贴目/规则不是盘面状态，是「这局按什么规则下、贴多少目」。它们只喂给
        # `v7_leaf_features`，与训练口径必须一致 —— 不一致时 ch5（selfKomi/20）
        # 与 ch18（贴目奇偶波）全错，而**不会报任何错**。
        self.komi = float(komi)
        if rules_flags is None:
            from src.data.feature_v7 import DEFAULT_RULES_FLAGS
            rules_flags = DEFAULT_RULES_FLAGS
        self.rules_flags = int(rules_flags)
        #: 特征是否走 V7 路径（22 通道 + 第二路全局输入）。向模型问，不看通道数。
        self._v7 = bool(getattr(ai, "needs_global_features", False))
        if self._v7 and leaf_ab_depth > 0:
            # leaf α-β 走 `lookahead.forward_level`，那条路用
            # `feature_planes_batched` + 5 元组，造不出 22 通道、也带不了
            # 19 维全局输入。接通它要改 `lookahead.py`（与 RL 共用的模块），
            # 属于另一件事。这里**响亮拒绝**而不是静默按 12 通道跑 ——
            # 后者会算出看着正常的着法，只是全错。
            raise ValueError(
                f"V7（22 通道 + 19 维全局输入）暂不支持 leaf α-β："
                f"leaf_ab_depth={leaf_ab_depth}。请设 --leaf-ab-depth 0。"
                f"原因：leaf α-β 经 lookahead.forward_level 造特征，那条路只走"
                f"feature_planes 的 12..17 通道。")
        self.c_puct = c_puct
        self.virtual_loss = virtual_loss
        self.num_threads = max(1, num_threads)
        self.temperature = temperature
        self.temperature_decay = temperature_decay
        self.use_rollout = use_rollout
        self.rollout_lambda = float(rollout_lambda)
        self.rollout_steps = rollout_steps
        self.rollout_threads = rollout_threads or num_threads
        self.expand_topk = max(0, int(expand_topk))
        self.expand_chunk = max(0, int(expand_chunk))
        self.solver_thresh = float(solver_thresh)
        # 推测性预评估只在多 worker 且有显式开关时启用：
        # worker 做 predict_batch 会抢 GIL，与主线程争核；NPU 上前向不占 GIL 但
        # worker 的 deepcopy/特征构造仍是 CPU 开销。故默认关闭，仅 CPU 多核且
        # 显式 --spec-prefetch 时才启用。
        self.spec_prefetch = bool(spec_prefetch) and self.num_threads >= 4
        self.leaf_ab_depth = max(0, int(leaf_ab_depth))
        self.leaf_ab_width = max(1, int(leaf_ab_width))
        self.leaf_ab_weight = float(leaf_ab_weight)
        self.leaf_ab_uncertain = float(leaf_ab_uncertain)
        self.priors_leaf = bool(priors_leaf)
        # 自对弈探索：根展开时先验混入 Dirichlet 噪声（0=关闭，对弈不受影响）。
        # 注意：树复用复用根不重新展开，故仅每局首手有噪声——训练管线每局新建树即可。
        self.dir_alpha = float(dirichlet_alpha)
        self.dir_eps = float(dirichlet_eps)
        # LightPLS 的特征通道数与所挂模型一致（MCTS 侧全部建特征的位置都按它
        # 造，见 `_in_channels`）。use_rollout=False 时不向模型要通道数——那
        # 样连 rollout 也不会用到它，没必要提前把「模型缺 in_channels」变成
        # 构造期错误；真正要用特征时（`_planes1` 等）仍会照常报错。
        self._fast_policy = (FastPolicy(board_size, n_channels=self._in_channels())
                             if use_rollout else None)
        self._rng = np.random.default_rng(1234)
        # 特征缓存：避免相同局面重复计算 feature_planes_batched
        # 19路状态空间大，缓存 16384 条；9路 4096 条。
        self._plane_cache = {}
        self._plane_cache_max = 16384 if board_size == 19 else 4096
        self._plane_cache_ts = {}  # key -> timestamp
        self._plane_cache_ttl = 30.0  # 秒
        # Phase 1 优化：动态参数
        self.dynamic_topk = dynamic_topk
        self.dynamic_virtual_loss = dynamic_virtual_loss
        self.policy_pruning_thresh = policy_pruning_thresh
        self.vector_backup = bool(vector_backup)
        self._current_sim = 0  # 当前模拟计数（用于动态调整）

    def best_move(self, root_board, my_hist, op_hist, to_play, simulations=400,
                  temperature=None, return_value=False, path_moves=None):
        """返回最优着法 (move_int, is_pass)，可选返回根价值估计。

        path_moves: 从上次 best_move 根局面到当前的着法序列（GoBoard 编码，
            pass=-1），用于搜索树复用；不传则每次从零建树。
        """
        old_temp = self.temperature
        if temperature is not None:
            self.temperature = temperature
        visits, probs, root_value = self.search(
            root_board, my_hist, op_hist, to_play, simulations=simulations,
            path_moves=path_moves)
        if temperature is not None:
            self.temperature = old_temp
        move_int = int(np.argmax(visits)) if visits.sum() > 0 else self.n_actions - 1
        # 确保 move_int 在合法范围内 [0, n_actions-1]
        move_int = min(move_int, self.n_actions - 1)
        # 安全检查：确保不超过 legal mask 范围
        if move_int >= self.n_actions - 1:
            move_int = self.n_actions - 1  # pass
        is_pass = (move_int == self.n_actions - 1)
        
        # 额外保障：如果 move_int 指向 pass，但实际有合法着法，优先选择最高 visit 的合法着法
        if is_pass and visits.sum() > 0:
            # 找第一个有 visit 的合法着法
            for mv in range(self.n_actions - 1):  # 排除 pass
                if visits[mv] > 0:
                    move_int = mv
                    is_pass = False
                    break
        if return_value:
            return move_int, is_pass, float(root_value)
        return move_int, is_pass
