# -*- coding: utf-8 -*-
"""MCTS 批量评估层：特征装配与叶子批量评估（P4-3 内部分拆）。

本文件的**代码逐行 verbatim 搬自 `src/search/mcts.py`**（拆分前 HEAD），
只新增本文件头、mixin 类头、``MCTSNode`` 导入与空行。提供：

  - 通道数契约：``_in_channels`` / ``n_channels``（只读 property）
  - 特征装配：``_feature_inputs`` / ``_planes1`` / ``_prev_board_arrays`` ...
  - 批量叶子评估：``_eval_children`` / ``_leaf_ab`` / ``_batch_leaf_ab`` ...

对外唯一入口仍是旧路径 facade：``from src.search.mcts import MCTS``。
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

from ._mcts_tree import MCTSNode

class MCTSEvalMixin:
    """批量评估层 mixin：由旧路径 facade 里的 ``MCTS`` 组合使用。"""


    def _in_channels(self):
        """特征平面通道数 = 所挂模型的 `in_channels`（P4.8 起由 stem 形状推断）。

        搜索侧所有建特征的位置都调它，故「12 通道」不再出现在本模块的任何
        调用点上：12 通道 checkpoint 得到 12，声明别的通道数的模型拿到的就是
        它声明的那个值（v21 退役后现役构建器只剩 12，但本契约不钉死 12）。

         缺失时**报错，绝不回退 12**（P4.13b）：回退等于把 MCTS 重新钉回旧
          布局，并且会对通道数未知的模型**静默**喂 12 格特征——那正是这次要拆
          掉的东西。真错配仍要响亮：这里报的是「问不到」，`GoAI.predict_batch`
          的 F5 守卫报的是「问到了但对不上」，两层都不能被架空。
        """
        n = getattr(self.ai, "in_channels", None)
        if n is None:
            raise RuntimeError(
                f"MCTS 构造特征平面需要所挂模型暴露 in_channels，但 "
                f"{type(self.ai).__name__} 上没有该属性。通道数必须向模型要，"
                f"不得回退写死的 12：请改用 GoAI（其 in_channels 从 checkpoint "
                f"的 stem 形状推断），或给这个对象补上同契约的 in_channels 属性。")
        return int(n)

    @property
    def n_channels(self) -> int:
        """特征平面通道数的**只读**外部视图 = `_in_channels()`（P4.8b）。

        给「不在本模块内、但要按同一契约造特征」的调用方用——目前只有
        `scripts/webui.py`：它在 `Session` 建好之后才打开 `use_rollout`，
        那时 `MCTS.__init__` 已经过去了（`use_rollout=False` 时构造期刻意
        不向模型要通道数，见上面 `_fast_policy` 那行注释），于是只能来问
        这个属性。

        之所以不给个**缓存的实例属性**：那会把「构造期就要问模型」变成硬性
        要求，正是上面那条注释刻意避免的（不开 rollout 的用户不该因为模型
        没暴露 `in_channels` 而连 MCTS 都建不出来）。

        之所以让外部读它、而不是让 webui 自己去 `getattr(ai, "in_channels", 12)`：
        抄一份就多一个可能悄悄退回 12 的地方，且丢掉「问不到就报错」的契约
        （webui 侧只会得到一个含糊的 AttributeError）。单源 + 响亮，只有让
        契约的主人（MCTS）回答才做得到。
        """
        return self._in_channels()

    def _feature_inputs(self, board, my_hist, op_hist, to_play,
                        prev_board=None, prev_prev_board=None):
        """单局面特征 + （V7）全局特征，带 LRU + TTL 缓存。

        返回 ``(planes, globals)``；12..17 通道下 `globals` 恒为 ``None``。

        P4.13b 起通道数由 `_in_channels()` 向所挂模型要，不再钉死 12：
        模型声明几通道就拿几通道（现役构建器只有 V7 的 22 档）。
        通道数与模型对不上的话，`GoAI.predict_batch` 的 F5 守卫会响亮地抛，
        不再靠这里「显式钉 12」去绕开形状错误。

        ---- 缓存 key 必须含前两张盘面（V7）----
        ch15/ch16 是**前手盘 / 前二手盘**上的梯子，所以同一个 `board.board` 配
        不同的历史会得到**不同**的特征。key 里漏掉这两张盘面 ⇒ 两个节点撞上同
        一条缓存 ⇒ 拿到别人的梯子通道，而形状完全正常、不报任何错。这类错比
        崩溃难查得多，所以 key 的构造与 `MCTSNode` 上那两个字段是同一件事，
        少改一处就出静默错配。
        """
        # 缓存 key: 棋盘 hash + to_play（前手盘面一并纳入，见上）
        h_key = tuple(my_hist) if not my_hist or isinstance(my_hist[0], int) else tuple(tuple(h) for h in my_hist)
        oh_key = tuple(op_hist) if not op_hist or isinstance(op_hist[0], int) else tuple(tuple(h) for h in op_hist)
        pb_key = None if prev_board is None else prev_board.tobytes()
        ppb_key = None if prev_prev_board is None else prev_prev_board.tobytes()
        cache_key = (board.board.tobytes(), int(to_play), h_key, oh_key,
                     board.ko_point, pb_key, ppb_key,
                     self.komi, self.rules_flags)
        now = time.time()
        # 检查缓存（含 TTL）
        if cache_key in self._plane_cache:
            cached, ts = self._plane_cache[cache_key], self._plane_cache_ts.get(cache_key, 0)
            if now - ts < self._plane_cache_ttl:
                self._plane_cache_ts[cache_key] = now
                return cached
            else:
                self._plane_cache.pop(cache_key, None)
                self._plane_cache_ts.pop(cache_key, None)
        if self._v7:
            from src.search.v7_features import v7_leaf_features
            planes, gfeat = v7_leaf_features(
                board, my_hist, op_hist, to_play,
                prev_board=prev_board, prev_prev_board=prev_prev_board,
                komi=self.komi, rules_flags=self.rules_flags)
        else:
            planes = board.feature_planes_batched(
                board.board[None], [list(my_hist)], [list(op_hist)],
                [to_play], [board.ko_point], n_channels=self._in_channels())[0]
            gfeat = None
        payload = (planes, gfeat)
        # LRU: 超过上限时淘汰一半
        if len(self._plane_cache) >= self._plane_cache_max:
            keys = list(self._plane_cache.keys())
            for k in keys[:len(self._plane_cache) // 2]:
                self._plane_cache.pop(k, None)
                self._plane_cache_ts.pop(k, None)
        self._plane_cache[cache_key] = payload
        self._plane_cache_ts[cache_key] = now
        return payload

    def _planes1(self, board, my_hist, op_hist, to_play,
                 prev_board=None, prev_prev_board=None):
        """只要空间 planes 的薄封装（`lookahead` 等旧调用点用）。

        通道数 = 模型 `in_channels`；V7 下走 `v7_leaf_features`。
        """
        return self._feature_inputs(board, my_hist, op_hist, to_play,
                                     prev_board=prev_board,
                                     prev_prev_board=prev_prev_board)[0]



    def _forward_level(self, nodes):
        """对一批节点批量前向，返回 (policies(B,A), values(B,))。

        薄转发（见 `_child_states` 的说明）：规范实现在
        `src/search/lookahead.py::forward_level`。通道数向所挂模型要
        （`_in_channels`，P4.13b 起不再钉死 12）。
        """
        return lookahead_mod.forward_level(self.ai, nodes, self._in_channels(),
                                          self.n_actions)



    def _eval_children(self, board, to_play, leaf, moves, priors=None):
        """评估一批候选着法并创建子节点。返回各子节点叶子视角价值列表。

        在叶子的棋盘上「play → 快照 → (rollout) → undo」串行推进；子节点不持有棋盘。
        所有子局面的特征（通道数 = 模型 `in_channels`）用 feature_planes_batched
        一次性向量化构造（替代逐子 Python flood-fill），CPU 特征侧提速数倍。
        priors: 可选 {mv: prior}，提供时用叶子 policy 先验（priors_leaf），
        否则用子局面自身 policy（旧方案）。
        """
        child_boards, my_hs, op_hs, to_plays, kos, child_meta = [], [], [], [], [], []
        for mv in moves:
            # 前一手盘 = **本步之前**的盘面。必须在下子之前快照：apply_action 会
            # 就地改 board，等改完再存就存成了子局面，ch15/ch16 会静默变成
            # 「子局面自己的梯子」。
            prev_snap = board.board.copy() if self._v7 else None
            if not board.apply_action(mv):
                continue  # 理论不应发生（候选来自合法掩码）
            child_to = -to_play
            my_h = leaf.op_hist
            op_h = leaf.my_hist
            child_boards.append(board.board.copy())
            my_hs.append(list(my_h))
            op_hs.append(list(op_h))
            to_plays.append(child_to)
            kos.append(board.ko_point)
            rv = None
            if self.use_rollout and self.rollout_lambda > 0.0:
                # LightPLS 在 play 后、undo 前的子局面推演（内部自带只读拷贝）
                rv = light_rollout(board, self._fast_policy,
                                   max_steps=self.rollout_steps, rng=self._rng)
            child_meta.append((mv, child_to, my_h, op_h, rv, prev_snap))
            # 必须把这一手撤回：循环下一个候选要在**同一个**父局面上试。
            # 少了它，board 会带着上一手的落子继续往下走，第 2 个候选之后的
            # 子局面全部从错误盘面算出来 —— 而 `child_boards` 是每轮单独
            # snapshot 的，所以连形状都正常，只是内容全错。
            board.undo()
        if not child_meta:
            return []
        if self._v7:
            # V7：特征与 19 维全局输入**必须成对**算出来，所以这里逐子调
            # `v7_leaf_features`（它一次给两份），不走下面那条
            # `feature_planes_batched` 向量化路 —— 那条造不出 22 通道。
            from src.search.v7_features import BoardView, v7_leaf_features
            states = []
            for i, (mv, child_to, my_h, op_h, _rv, prev_snap) in enumerate(child_meta):
                view = BoardView(child_boards[i], self.bs, kos[i])
                pl, gf = v7_leaf_features(
                    view, list(my_h), list(op_h), child_to,
                    prev_board=prev_snap, prev_prev_board=leaf.prev_board,
                    komi=self.komi, rules_flags=self.rules_flags)
                states.append((None, list(my_h), list(op_h), child_to, pl, gf))
        else:
            # 向量化一次性构造整批子节点特征（通道数 = 所挂模型，见 _in_channels）
            planes_batch = board.feature_planes_batched(
                np.stack(child_boards), my_hs, op_hs, to_plays, kos,
                n_channels=self._in_channels())
            states = [(None, list(mh), list(oh), ct, planes_batch[i])
                      for i, (mv, ct, mh, oh, rv, _ps) in enumerate(child_meta)]
        policies, values = self.ai.predict_batch(states)
        leaf_view_vals = []
        for i, (mv, child_to, my_h, op_h, rv, prev_snap) in enumerate(child_meta):
            prior = (priors[mv] if priors is not None
                     else float(np.asarray(policies[i, mv]).reshape(-1)[0]))
            # value 是 child.to_play 视角，取负即叶子（child 对手）视角
            net_v = -float(np.asarray(values[i]).reshape(-1)[0])
            if rv is not None:
                roll_v = -rv  # child 视角 -> leaf 对手视角取负
                net_v = (1.0 - self.rollout_lambda) * net_v + self.rollout_lambda * roll_v
            child = MCTSNode(
                board=None,
                my_hist=list(my_h),
                op_hist=list(op_h),
                to_play=child_to,
                move_int=mv,
                parent=leaf,
                prior=prior,
                # 本节点的前一手盘 = 下这一步之前的盘面；前二手盘 = 叶子的
                # 前一手盘。V7 的 ch15/ch16 靠这两张算，缺了就静默退化成
                # 「在当前盘上算梯子」。
                prev_board=prev_snap,
                prev_prev_board=leaf.prev_board,
            )
            child.value_sum = net_v
            child.visit = 1
            leaf.children[mv] = child
            leaf_view_vals.append(net_v)
        return leaf_view_vals

    def _expand_chunked(self, board, to_play, leaf, order, priors=None):
        """α-β 界截断：按 prior 降序分块评估子节点。

        每评完一块检查「叶子视角最优值」：一旦 ≥ solver_thresh（必胜着）立即
        截断并标记 proven win，剩余候选不再评估/建节点——被截掉的候选多为
        低 prior 尾部，对搜索几乎无影响，前向量显著下降。
        """
        kept_vals = []
        chunk = max(1, self.expand_chunk)
        for i in range(0, len(order), chunk):
            part = order[i:i + chunk]
            vals = self._eval_children(board, to_play, leaf, part, priors)
            kept_vals.extend(vals)
            if vals and max(kept_vals) >= self.solver_thresh:
                leaf.proved = 1
                break
        return kept_vals

    def _leaf_ab(self, board, to_play, my_hist, op_hist, depth, width,
                 alpha=-1.0, beta=1.0):
        """叶子内浅层 negamax（speculative 深化），改为「逐层批量 minimax」。

        原实现在每节点同步 1 次单图前向、递归 depth 层 → 共 1+width+width²+…
        次碎片化 ort.run，CPU/ONNX 下极慢（depth2/width4 即 21 次单图）。

        现把同层所有节点拼成一个 batch：特征与推理都一次性批量完成，总前向
        次数降到 depth+1 次（depth2/width4：21→3），且单 batch 更大、吞吐更高。
        返回 to_play 视角价值。省略跨层 α-β 剪枝（叶内启发式足够，且全展开
        minimax 比剪枝更稳）。调用方棋盘状态不被破坏（子节点用深拷贝）。
        """
        # depth<=0：静态评估（单节点批量前向）
        if depth <= 0:
            pol, val = self._forward_level(
                [(board, list(my_hist), list(op_hist), to_play)])
            return float(np.asarray(val[0]).reshape(-1)[0])

        # 根前向取 policy，对直接子节点排序（1 次前向）
        rpol, _ = self._forward_level(
            [(board, list(my_hist), list(op_hist), to_play)])
        p = np.asarray(rpol[0]).reshape(-1)
        legal = [int(m) for m in np.where(board.get_legal_moves())[0]] + [self.n_actions - 1]
        order = sorted(legal, key=lambda m: -p[m])[:width]

        # 逐层生成子树（每层节点 = 上层节点按 policy 选出的 width 个孩子）。
        # 修复重复前向：旧实现在生成下一层时对本层 forward 一次取 policy，
        #   下面又对本层 forward 一次取静态价值——同一批节点白白多算一次。
        #   现改为生成过程中每层只 forward 一次，policy 与价值一次同时拿到，
        #   _leaf_ab 总前向次数从 depth+2 降到 depth+1（depth2/width4：4→3）。
        levels = [self._child_states(board, order, my_hist, op_hist, to_play)]
        if not levels[0]:
            return 0.0
        child_ranges = []  # levels[L] 中每个节点的子节点在 levels[L+1] 的 [s,e)
        pols, vals = self._forward_level(levels[0])
        all_vals = [[float(v) for v in vals]]
        for _ in range(1, depth):
            prev = levels[-1]
            nxt, ranges = [], []
            for i, nd in enumerate(prev):
                cb, cmy, cop, cto = nd
                pp = np.asarray(pols[i]).reshape(-1)
                lleg = [int(m) for m in np.where(cb.get_legal_moves())[0]] + [self.n_actions - 1]
                porder = sorted(lleg, key=lambda m: -pp[m])[:width]
                s = len(nxt)
                nxt.extend(self._child_states(cb, porder, cmy, cop, cto))
                ranges.append((s, len(nxt)))
            levels.append(nxt)
            child_ranges.append(ranges)
            if not nxt:
                break
            pols, vnext = self._forward_level(nxt)
            all_vals.append([float(v) for v in vnext])

        # 自底向上传播 minimax：父值 = max_j(-child_j 值)
        node_val = [list(v) for v in all_vals]
        for L in reversed(range(len(levels) - 1)):
            ranges = child_ranges[L]
            for i in range(len(levels[L])):
                s, e = ranges[i]
                ch = node_val[L + 1][s:e]
                node_val[L][i] = max((-cv for cv in ch), default=0.0)

        # 根价值 = max over 根的直接子节点 of -child 值
        return max((-cv for cv in node_val[0]), default=0.0)

    def _batch_leaf_ab(self, leaf_data):
        """跨叶子批量 leaf_ab：N 叶子只用 depth+1 次 predict（而非 N×(depth+1) 次）。

        leaf_data: [(board, to_play, my_hist, op_hist), ...]  长度 N
        Returns: [ab_v1, ab_v2, ...]（to_play 视角）
        """
        depth = self.leaf_ab_depth
        width = self.leaf_ab_width
        N = len(leaf_data)
        if N == 0:
            return []

        # ---- Level 0：所有叶子根状态一次前向 ----
        level0 = [(d[0], list(d[2]), list(d[3]), d[1]) for d in leaf_data]
        rpol, _ = self._forward_level(level0)

        # 为每个叶子取 top-width 候选，生成 level-1 子局面（play/undo，无前向）
        # leaf_l1[i] = [(board_copy, child_to_play, my_hist, op_hist), ...]
        leaf_l1 = []
        for i, (board, to_play, my_hist, op_hist) in enumerate(leaf_data):
            p = np.asarray(rpol[i]).reshape(-1)
            legal = [int(m) for m in np.where(board.get_legal_moves())[0]] + [self.n_actions - 1]
            order = sorted(legal, key=lambda m: -p[m])[:width]
            leaf_l1.append(self._child_states(board, order, my_hist, op_hist, to_play))

        # Level-1 一次前向
        all_l1 = []
        l1_map = []  # (leaf_idx, child_idx_in_leaf)
        for i, children in enumerate(leaf_l1):
            for j, cs in enumerate(children):
                all_l1.append(cs)
                l1_map.append((i, j))
        if not all_l1:
            return [0.0] * N
        l1_pols, l1_vals = self._forward_level(all_l1)

        # Level 2（depth>1）：为每个 level-1 节点生成子局面，一次前向
        if depth > 1:
            all_l2 = []
            l2_parent = []  # index into all_l1
            for idx, (cb, cmy, cop, cto) in enumerate(all_l1):
                pp = np.asarray(l1_pols[idx]).reshape(-1)
                lleg = [int(m) for m in np.where(cb.get_legal_moves())[0]] + [self.n_actions - 1]
                porder = sorted(lleg, key=lambda m: -pp[m])[:width]
                l2_children = self._child_states(cb, porder, cmy, cop, cto)
                for gc in l2_children:
                    all_l2.append(gc)
                    l2_parent.append(idx)
            if all_l2:
                _, l2_vals = self._forward_level(all_l2)
            else:
                l2_vals = np.zeros(0)
        else:
            all_l2 = []
            l2_parent = []
            l2_vals = np.zeros(0)

        # ---- 自底向上传播 minimax ----
        # l2 → l1：每个 l1 节点取 max(-child_value)
        l1_merged = np.array([float(l1_vals[k]) for k in range(len(all_l1))])
        if len(all_l2) > 0:
            from collections import defaultdict
            l2_groups = defaultdict(list)
            for gi, pi in enumerate(l2_parent):
                l2_groups[pi].append(-float(l2_vals[gi]))
            for pi, cvs in l2_groups.items():
                l1_merged[pi] = max(cvs)

        # l1 → root（每个叶子取 max(-l1_value)）
        results = []
        offset = 0
        for i in range(N):
            n_children = len(leaf_l1[i])
            if n_children == 0:
                results.append(0.0)
            else:
                leaf_vals = [-float(l1_merged[offset + j]) for j in range(n_children)]
                results.append(max(leaf_vals))
            offset += n_children
        return results


    def _prev_board_arrays(self, board):
        """当前局面往前 1 手 / 2 手的盘面快照 ``(n,n) int8``，历史不足处为 None。

        为什么需要：V7 的 ch15/ch16 要在**前手盘**上重算梯子。搜索树里只有
        `MCTSNode.prev_board`（相对根的路径），而 lookahead 是纯函数、不走树，
        所以根局面这一层的"前手盘"得从 `move_history` 重放取。

        ⚠ **只能用重放，不能用 `clone()+undo()`**：`GoBoard.clone()` **不带 undo
        栈**（实测 clone 后连着 `undo()` 四次全返回 `False`，盘面纹丝不动）。
        这里从空盘逐手重放 `move_history` 到倒数第 2 / 第 3 手为止并取快照。
        历史很长时是 O(手数)，但 lookahead 每局只调一次（展开里每次只多 2 手），
        相比一次前向可以忽略。
        """
        hist = list(getattr(board, "move_history", []) or [])
        n = len(hist)
        if n < 2:
            return None, None            # 连一手历史都没有 ⇒ 两格都缺
        # 需要的两个目标：倒数第 1 手之后（= 前一手）、倒数第 2 手之后（= 前二手）
        size = int(board.board_size)
        try:
            replay = GoBoard(size)
            prev = prev_prev = None
            for idx, mv in enumerate(hist):
                # 先取快照再落子：idx 时刻的盘面 = 落 hist[idx] 之前的局面
                if idx == n - 1:
                    prev = np.asarray(replay.board, dtype=np.int8).copy()
                elif idx == n - 2:
                    prev_prev = np.asarray(replay.board, dtype=np.int8).copy()
                replay.play(int(mv), record=True)
            return prev, prev_prev
        except Exception:  # noqa: BLE001 —— 取不到就退化成「整批缺失」，绝不冒充
            return None, None

    def _v7_batch_features(self, nodes, prev_board=None, prev_prev_board=None):
        """V7 的批量特征装配（给 `lookahead_mod` 的 `feature_fn` 用）。

        根局面（`nodes` 里唯一不带 prev 的那个）用 `_prev_board_arrays` 补上；
        其余子局面由 `child_states(with_prev=True)` 自己带着前手盘。
        """
        from src.search.v7_features import v7_batch_features
        # 根节点的 prev：lookahead 传进来的根是 4 元组，统一在这里补
        nodes2 = list(nodes)
        if nodes2 and len(nodes2[0]) == 4:
            b = nodes2[0][0]
            nodes2[0] = (b, nodes2[0][1], nodes2[0][2], nodes2[0][3],
                         prev_board, prev_prev_board)
        return v7_batch_features(nodes2, komi=self.komi,
                                 rules_flags=self.rules_flags)
