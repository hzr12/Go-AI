# -*- coding: utf-8 -*-
"""MCTS 树结构层：节点定义与树操作（P4-3 内部分拆）。

本文件的**代码逐行 verbatim 搬自 `src/search/mcts.py`**（拆分前 HEAD），
只新增本文件头、mixin 类头与空行。提供：

  - ``MCTSNode``：搜索树节点（dataclass，含 ``q`` / ``u``）
  - ``MCTSTreeMixin``：选路径 / 展开 / 备份 / 树复用对应的内部方法

对外唯一入口仍是旧路径 facade：``from src.search.mcts import MCTS, MCTSNode``。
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

@dataclass
class MCTSNode:
    board: Optional[GoBoard]        # 节点局面。仅根/待展开叶子临时持有（展开后置 None 释放）
    my_hist: list                   # 当前执子方最近 3 手（clone）
    op_hist: list                   # 对手最近 3 手（clone）
    to_play: int                    # 1=黑 -1=白（与 GoBoard.current_player 一致）
    move_int: int                   # 到达此节点的着法（-1=根）
    parent: Optional["MCTSNode"] = None
    children: dict = field(default_factory=dict)   # move_int -> child
    prior: float = 0.0              # 父节点给出的先验 P(a)
    visit: int = 0
    value_sum: float = 0.0          # 累加（对手视角）价值，取负即我方
    virtual_loss: float = 0.0         # 并行模拟占位的虚拟损失
    expanded: bool = False
    proved: int = 0                 # MCTS-Solver：+1=to_play 必胜, -1=to_play 必败, 0=未知
    prefetch: Optional[tuple] = None  # worker 推测性预评估缓存 (policy_np, value_float)
    #: 走到本节点那一步**之前**的盘面（`(n,n) int8`），以及再前一步的。
    #:
    #: 只有 V7（22 通道）用得上：ch15/ch16 要在**前手盘 / 前二手盘**上重算梯子。
    #: 12..17 通道的 `feature_planes` 不看这两张盘面，在那边恒为 None。
    #:
    #: ⚠ 这两张盘面是**特征的一部分**，不是可选优化：少了它们 `ladder_channels`
    #: 会回退到「在当前盘上算」，形状照样 22 通道、**不报任何错**，只是 ch15/ch16
    #: 变成了当前盘的梯子。所以凡是算特征的地方都必须把它们算进缓存 key。
    #:
    #: 存**数组**而不是 GoBoard：每步都产生新盘面，持有 board 对象会把它的
    #: undo 栈一起钉住，内存无界增长。两张 19×19 int8 各 361 字节，可忽略。
    prev_board: Optional[np.ndarray] = None
    prev_prev_board: Optional[np.ndarray] = None

    def q(self):
        """我方（to_play）视角的平均价值估计。"""
        if self.visit + self.virtual_loss == 0:
            return 0.0
        return -self.value_sum / (self.visit + self.virtual_loss)

    def u(self, c_puct):
        """PUCT 探索项。"""
        if self.parent is None:
            return 0.0
        pa = self.parent.visit + self.parent.virtual_loss
        if pa == 0:
            pa = 1
        return c_puct * self.prior * math.sqrt(pa) / (1 + self.visit + self.virtual_loss)

class MCTSTreeMixin:
    """树结构层 mixin：由旧路径 facade 里的 ``MCTS`` 组合使用。"""


    # ------------------------------------------------------------------ #
    def _dynamic_topk(self, sim_count, total_sims):
        """根据模拟进度动态调整 topk。

        早期快速探索 (topk=8) → 中期平衡 (topk=16) → 后期精细 (topk=32)。
        """
        if not self.dynamic_topk or self.expand_topk == 0:
            return self.expand_topk
        progress = sim_count / max(total_sims, 1)
        if progress < 0.3:
            return min(8, self.expand_topk)
        elif progress < 0.7:
            return min(16, self.expand_topk)
        else:
            return min(32, self.expand_topk)

    def _dynamic_virtual_loss(self, sim_count, total_sims):
        """根据搜索进度动态调整 virtual_loss。

        早期少占位 (vl=2) → 中期平衡 (vl=6) → 后期多占位 (vl=12)。
        """
        if not self.dynamic_virtual_loss:
            return self.virtual_loss
        progress = sim_count / max(total_sims, 1)
        return 2.0 + 10.0 * progress

    def _prune_low_prior(self, masked, candidates, thresh=None):
        """策略剪枝：跳过 policy 概率 < thresh 的候选。"""
        if thresh is None:
            thresh = self.policy_pruning_thresh
        if thresh <= 0:
            return candidates
        # 只保留 prior > thresh 的候选
        pruned = [m for m in candidates if masked[m] > thresh]
        return pruned if pruned else candidates[:1]  # 至少保留 1 个

    # ------------------------------------------------------------------ #
    def _clone_hist(self, h):
        return list(h)

    def _child_states(self, board, moves, my_hist, op_hist, to_play):
        """给定局面与候选着法，返回各子局面的 (GoBoard, my_h, op_h, to_play)。

        薄转发：规范实现是 `src/search/lookahead.py::child_states`（2026-09-30
        从这里搬出去）。搬出去是因为 **RL 采集要用同一套推演逻辑但不该构造
        MCTS**；留在这里的方法名是为了不动搜索侧的调用点与既有测试。
        """
        return lookahead_mod.child_states(board, moves, my_hist, op_hist, to_play)

    def _select(self, node):
        """从根递归选到叶子（PUCT + 虚拟损失 + proven 剪枝）。返回路径。

        MCTS-Solver 选择规则：存在 proven loss 子节点（其 to_play 必败）→
        立即选它（我方必胜着，无需再探）；proven win 子节点（其 to_play 必胜）
        优先跳过，仅当全部子节点均 proven win 时才回退选择。

         关键（num_threads=1 卡死的根因）：必须跳过「已占位(exanded)但仍无
        children」的子节点。这类节点已被某个 worker 选中送去主线程展开、或是
        上一轮遗留的死节点。旧实现只看 `while cur.children` 下降、不认 expanded
        标记，于是单 worker 产出后立刻又选回同一个待展开叶子 → 判定 expanded
        → 空转，产出与展开彻底串行（实测 num_threads=1 极慢/卡死）。跳过它才能
        让 worker 超前产出多条路径，与主线程的前向重叠。
        """
        path = [node]
        cur = node
        while cur.children:
            best, best_score = None, -1e9
            fallback, fallback_score = None, -1e9  # 全部子节点都在途时的退路
            proven_loss = None
            proven_win = []
            for child in cur.children.values():
                score = child.q() + child.u(self.c_puct)
                if score > fallback_score:
                    fallback_score, fallback = score, child
                if child.expanded and not child.children:
                    continue  # 在途/死节点：跳过，改选其他分支
                if child.proved == -1:
                    proven_loss = child
                    break
                if child.proved == 1:
                    proven_win.append(child)
                    continue
                if score > best_score:
                    best_score, best = score, child
            if proven_loss is not None:
                cur = proven_loss
            elif best is not None:
                cur = best
            elif fallback is not None:
                cur = fallback  # 全在途：退回最佳占位节点（worker 自旋等主线程）
            elif proven_win:
                cur = proven_win[0]
            else:
                break
            path.append(cur)
        return path

    def _expand(self, leaf):
        """扩展叶子：评估合法着法的先验 P 与局面价值 v。

        2026-09 二期（Speculative MCTS+Alpha-Beta，目标 CPU 提速）：
          - expand_topk：先前向叶子本身（优先复用 worker 的推测性预评估
            prefetch，与主线程 batch 前向重叠），按叶子 policy 截断 top-K 候选；
          - expand_chunk：按 prior 降序分块评估子节点并维护 α 界，出现叶子视角
            ≥ solver_thresh 的必胜着立即截断（MCTS-Solver，Winands 2008 风格），
            剩余低 prior 候选不再评估/建节点；全部候选 ≤ -solver_thresh 判必败；
          - leaf_ab_depth>0：叶子净价值不确定时在叶子下做浅层 negamax α-β
            （value 头静态评估 + policy 排序），结果按 leaf_ab_weight 融合；
          - proven 结果（±1）经 _backup 逐层回传，_select 优先必胜着/回避必败着。
        """
        board = leaf.board
        to_play = leaf.to_play
        legal = board.get_legal_moves()
        # 2026-09 修复根因级 bug：legal 是 bool 掩码，旧写法 [int(m) for m in legal]
        #   迭代出 True/False → int 后只有 0/1，candidates 退化为 {(0,0),(0,1),pass}
        #   三个着法（children dict key 反复覆盖）——MCTS 自项目创建起从未真正
        #   搜索过其他位置。改用 np.where 取真实合法坐标。
        candidates = [int(m) for m in np.where(legal)[0]] + [self.n_actions - 1]  # 末位为 pass

        leaf_v = None  # leaf.to_play 视角
        if self.expand_topk and self.expand_topk < len(candidates):
            # 动态 topk：根据模拟进度调整
            eff_topk = self._dynamic_topk(self._current_sim, getattr(self, '_sims', 64))
            
            # 叶子前向：优先复用 worker 推测性预评估（已与主线程 batch 重叠）
            if leaf.prefetch is not None:
                lp, leaf_v = leaf.prefetch
                leaf.prefetch = None
            else:
                # V7：planes 与 19 维全局输入必须**一起**交给 predict_batch
                # （7 元组），少给一路就等于拿没见过的输入硬跑。
                if self._v7:
                    lsp, lg = self._feature_inputs(
                        board, leaf.my_hist, leaf.op_hist, to_play,
                        prev_board=leaf.prev_board,
                        prev_prev_board=leaf.prev_prev_board)
                    lp, lv = self.ai.predict_batch(
                        [(None, list(leaf.my_hist), list(leaf.op_hist), to_play,
                          lsp, lg)])
                else:
                    leaf_planes = self._planes1(board, leaf.my_hist, leaf.op_hist,
                                                to_play)
                    lp, lv = self.ai.predict_batch(
                        [(None, list(leaf.my_hist), list(leaf.op_hist), to_play,
                          leaf_planes)])
                leaf_v = float(np.asarray(lv[0]).reshape(-1)[0])

            masked = np.zeros(self.n_actions, dtype=np.float64)
            masked[candidates] = np.asarray(lp).reshape(-1)[candidates]
            
            # 策略剪枝：跳过 low-prior 候选
            order_raw = [int(m) for m in np.argsort(-masked)]
            order = self._prune_low_prior(masked, order_raw[:eff_topk])
            
            # priors_leaf：叶子自身 policy 作子节点先验（标准 AlphaZero 方案）
            priors = ({int(m): float(masked[m]) for m in order}
                      if self.priors_leaf else None)

            # speculative 叶内 α-β（可选）：净价值不确定时深化
            # 低 sims 时自动降级 leaf_ab_depth，节省开销
            _eff_lab_depth = self.leaf_ab_depth
            if _eff_lab_depth > 0 and getattr(self, '_sims', 0) < 64:
                _eff_lab_depth = min(1, self.leaf_ab_depth)
            if _eff_lab_depth > 0 and abs(leaf_v) < self.leaf_ab_uncertain:
                ab_v = self._leaf_ab(board, to_play, leaf.my_hist, leaf.op_hist,
                                     _eff_lab_depth, self.leaf_ab_width)
                leaf_v = (1.0 - self.leaf_ab_weight) * leaf_v + self.leaf_ab_weight * ab_v
                if ab_v >= self.solver_thresh:
                    leaf.proved = 1
                elif ab_v <= -self.solver_thresh:
                    leaf.proved = -1

            if self.expand_chunk > 0 and len(order) > self.expand_chunk:
                all_vals = self._expand_chunked(board, to_play, leaf, order, priors)
            else:
                all_vals = self._eval_children(board, to_play, leaf, order, priors)
            if leaf.proved == 0 and all_vals and \
                    max(all_vals) <= -self.solver_thresh:
                leaf.proved = -1  # 全部候选都输 → to_play 必败
            leaf.value_sum = (-1.0 if leaf.proved == 1 else
                              1.0 if leaf.proved == -1 else -leaf_v)
        else:
            # 全量路径（GPU）：保持原行为，一批评完
            self._eval_children(board, to_play, leaf, candidates)
            # 叶子价值用“子节点平均 q”反推（对手视角取负）
            leaf.value_sum = -sum(c.q() for c in leaf.children.values()) / max(len(leaf.children), 1)
        self._apply_root_noise(leaf)
        leaf.visit = 1
        leaf.expanded = True

    def _apply_root_noise(self, leaf):
        """根展开后混入 Dirichlet 噪声（自对弈探索）。"""
        if self.dir_eps > 0 and self.dir_alpha > 0 and leaf.parent is None and leaf.children:
            noise = np.random.default_rng(self._rng.integers(2**31)).dirichlet(
                [self.dir_alpha] * len(leaf.children))
            for c, en in zip(leaf.children.values(), noise):
                c.prior = (1.0 - self.dir_eps) * c.prior + self.dir_eps * en


    def _replay_path(self, path):
        """从根局面沿 path 重放着法，返回 leaf 局面的独立棋盘副本。

        重放只做 play（不 undo），历史/劫等由叶子节点自身保存的字段提供，
        这里只需要正确的盘面。单叶子成本 = 1 次轻量 clone + 路径深度次 play，
        相比旧实现每叶子 ~250 次 deepcopy 降低两个数量级。
        """
        board = self._cur_root_board.clone()
        for node in path[1:]:
            mv = node.move_int
            if not board.apply_action(mv):
                break  # 理论不应发生（着法来自展开时的合法集）
        return board

    def _backup(self, path, v_leaf=None):
        """沿路径回传：祖先节点 visit+=1、value_sum 累加（对手视角），并回收虚拟损失。

        v_leaf: leaf.to_play 我方视角价值。旧实现只清虚拟损失、从不更新
            visit/value_sum——搜索统计不随模拟演化，PUCT 的 Q 项恒为 expand
            初值，visits 分布退化为 prior 贪心。补标准回传。
        2026-09 注意：path[-1]（叶子）的 visit/value_sum 已由 _expand 的首次
            网络评估设置（visit=1），此处只更新祖先并逐层清虚拟损失。
        """
        v = v_leaf if v_leaf is not None else 0.0
        if self.vector_backup and len(path) > 1:
            # G2: visit / value_sum 批量更新——数值与下方逐层循环完全等价
            # （符号按深度交替翻转），proven 传播与 virtual_loss 回收仍走 Python。
            n_upd = len(path) - 1  # 叶子 visit 已由 _expand 设置，不在此更新
            # 原循环自最深向根推进，每层 v 先取反再 `value_sum += -v`，故自根向
            # 叶（path[0..n_upd-1]）的增量符号为 -v, +v, -v, +v … 即按 (n_upd-1-i)
            # 奇偶决定：n_upd-1-i 为偶 → +v。
            signs = np.where((n_upd - 1 - np.arange(n_upd)) % 2 == 0,
                             1.0, -1.0).astype(np.float64)
            deltas = signs * v
            base_v = np.asarray([path[i].value_sum for i in range(n_upd)],
                                dtype=np.float64)
            np.add(base_v, deltas, out=base_v)
            for i in range(n_upd):
                path[i].value_sum = float(base_v[i])
                path[i].visit += 1
        else:
            for idx in range(len(path) - 1, -1, -1):
                node = path[idx]
                if idx != len(path) - 1:
                    v = -v                    # 逐层翻转视角（父节点=对手）
                    node.visit += 1
                    node.value_sum += -v      # value_sum 存对手视角，q() 取负即我方
                    # MCTS-Solver 证明回传：
                    #   子节点 proven loss（其 to_play 必败）→ 本方有必胜着 → 本节点 proven win
                    #   本节点全部子节点均 proven win（对手到哪都赢）→ 本节点 proven loss
                    if node.proved == 0:
                        if path[idx + 1].proved == -1:
                            node.proved = 1
                        elif node.children and all(
                                c.proved == 1 for c in node.children.values()):
                            node.proved = -1
                node.virtual_loss = 0
            return
        for idx in range(len(path) - 1, -1, -1):
            node = path[idx]
            if idx != len(path) - 1:
                if node.proved == 0:
                    if path[idx + 1].proved == -1:
                        node.proved = 1
                    elif node.children and all(
                            c.proved == 1 for c in node.children.values()):
                        node.proved = -1
            node.virtual_loss = 0


    def _reuse_root(self, path_moves):
        """沿 path_moves 从上次搜索根下潜，返回可复用的子树根（或 None）。

        中间节点必须有子树才能继续下潜；**末节点允许未展开**（children 为空
        也可复用——其 visit/value 统计仍然继承，search 会按需展开它）。
        """
        prev = getattr(self, '_prev_root', None)
        if not path_moves or prev is None:
            return None
        cur = prev
        for i, mv in enumerate(path_moves):
            if cur is None:
                return None
            key = self.n_actions - 1 if mv == -1 else mv  # 对局编码 -1=pass -> 树内编码
            if i < len(path_moves) - 1 and not cur.children:
                return None  # 还需继续下潜但无子树
            cur = cur.children.get(key)
            if cur is None:
                return None
        cur.parent = None
        cur.move_int = -1
        return cur

