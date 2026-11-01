# -*- coding: utf-8 -*-
"""MCTS 调度层：``search`` / ``lookahead`` 主循环（P4-3 内部分拆）。

本文件的**代码逐行 verbatim 搬自 `src/search/mcts.py`**（拆分前 HEAD），
只新增本文件头、mixin 类头、``MCTSNode`` 导入与空行。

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

class MCTSSchedMixin:
    """调度层 mixin：由旧路径 facade 里的 ``MCTS`` 组合使用。"""


    def lookahead(self, board, my_hist, op_hist, to_play,
                  topk=12, width=4,
                  depth=2):
        """策略 N 步批量推演（minimax 展开 top-K/width 着法树，价值回传）。

        **薄转发**（2026-09-30）：规范实现搬到 `src/search/lookahead.py`，因为
        RL 采集路径要用同一套推演逻辑、但不该为此构造一个 MCTS（RL 已去掉搜索，
        而引擎要留给 webui / cli_play / evaluate / eval_elo）。搬而不是复制，是为了
        单一真相源 —— 两份实现一旦分叉，就会出现「webui 看到的推演与 RL 采到的动作
        不是同一套逻辑」这种极难查的矛盾。

        与搬迁前的行为差异**只有一处**：根特征由本方法用自己的 `_planes1`
        （LRU + TTL 缓存）提供，纯函数侧则接受调用方传入的 `planes`（RL 侧本来
        就要把 planes 写进 buffer，能只算一次）。搜索侧的缓存语义因此**逐字保留**。

        返回 ({mv: 根玩家视角价值}, 根 masked policy, 最佳 mv, 最佳价值) ——
        仍是 4 元组（纯函数侧多返回一个 `root_value`，webui 用不到，这里丢掉）。

        ---- V7（22 通道 + 19 维全局输入）现已支持 ----
        2026-10-06：此前「不支持」的原因是 `lookahead_mod.lookahead` 造特征走
        `feature_planes_batched` + 5 元组，给不出 22 通道、也带不了 19 维全局输入。
        现已由 `v7_batch_features`（批量装配）+ `child_states(with_prev=True)`
        （携带前两手盘面）+ `feature_fn` 参数（6 元组入 `predict_batch`）解决。

        根局面的前两手盘面由 `lookahead()` 自己从 `move_history` 重放取回
        （`_prev_board_arrays`）：它们不进 MCTS 树（树里只存 prev_board 引用，
        见 `MCTSNode.prev_board`），所以只有这一层需要补。取不到就退化成
        「整批缺失」（None），**不拿空盘冒充**。
        """
        prev_b, prev_pb = self._prev_board_arrays(board)
        feature_fn = (lambda nodes: self._v7_batch_features(nodes, prev_b, prev_pb)
                      if self._v7 else None)
        res = lookahead_mod.lookahead(
            self.ai, board, my_hist, op_hist, to_play,
            n_actions=self.n_actions, n_channels=self._in_channels(),
            topk=topk, width=width, depth=depth,
            planes=self._planes1(board, my_hist, op_hist, to_play),
            feature_fn=feature_fn)
        return res.values, res.policy, res.best_move, res.best_value


    def search(self, root_board, my_hist, op_hist, to_play, simulations=400,
               verbose=False, path_moves=None, progress_cb=None):
        """执行 MCTS，返回按访问次数分布（已 softmax/temperature）的 action 概率。

        path_moves: 可选，从**上一次 search 的根局面**到当前局面的着法序列
            （GoBoard 编码，pass 为 -1）。提供且上一次的树仍在时，沿已有子树
            下潜复用（访问/价值统计继承），否则从零建树。

        progress_cb: 可选，progress_cb(sims_done, root)，每完成一次模拟调用一次
            （sims_done 为已完成模拟数，root 为当前根节点）。用于 UI 实时渲染；
            回调异常会被吞掉，不影响搜索。

        Returns:
            visits: np.ndarray (n_actions,) 各着法访问次数
            probs : np.ndarray (n_actions,) 温度缩放后的选点分布
            root_value: float 根节点我方视角价值估计
        """
        self._cur_root_board = root_board.clone()
        self._sims = simulations  # 用于 leaf_ab_depth 智能降级
        self._current_sim = 0  # 重置模拟计数

        # ---- 树复用：沿 path_moves 下潜到上次搜索的子树 ----
        root = self._reuse_root(path_moves)
        if root is None:
            root = MCTSNode(
                board=self._cur_root_board,
                my_hist=self._clone_hist(my_hist),
                op_hist=self._clone_hist(op_hist),
                to_play=to_play,
                move_int=-1,
            )
        else:
            # 复用子树：盘面用当前真实局面刷新（path_moves 已把它推进到同一局面）
            root.board = self._cur_root_board
            root.my_hist = self._clone_hist(my_hist)
            root.op_hist = self._clone_hist(op_hist)
            root.to_play = to_play
        self._prev_root = root

        # 根先展开一次，建立子节点（树复用时根已展开，跳过以免重置统计）
        if not root.expanded:
            self._expand(root)
            self._backup([root], v_leaf=-root.value_sum)  # root 我方视角 = 对手视角取负
        root.board = None  # 根展开完即释放盘面（重放源在 _cur_root_board）

        # 生产者-消费者式并行：
        #   - num_threads 个 worker 线程只负责「选路径」（纯 CPU 估算 PUCT，极廉价），
        #     选好后给路径加虚拟损失占位，并把整条路径推入队列；
        #   - 主线程从队列批量取出路径，按路径重放叶子盘面（1 次 deepcopy + 深度次
        #     play，替代旧实现每叶子 ~250 次 deepcopy），再统一 planes + predict_batch，
        #     最后回收虚拟损失。
        import queue as _queue
        leaf_q: _queue.Queue = _queue.Queue()
        finished = threading.Event()
        produced = 0
        self._plane_cache.clear()  # 每次搜索开始时清空特征缓存
        pending = 0   # 已入队、主线程尚未展开完成的路径数
        expanded_count = 0
        total = simulations
        lock = threading.Lock()

        def worker():
            nonlocal produced, pending
            while not finished.is_set():
                prefetch_leaf = None
                did_work = False
                with lock:
                    if produced >= total:
                        return
                    path = self._select(root)
                    leaf = path[-1]
                    if leaf.expanded:
                        # 已被其他线程抢先展开/尚在途：本线程无事可做，
                        # sleep 释放 GIL，避免自旋挤占主线程的 torch 推理。
                        # 若已无任何在途工作，说明可选叶子全是「已展开但无
                        # children」的死节点，再等也不会有进展 → 退出，避免
                        # 主线程永远等不到产出（死锁）。
                        if pending <= 0 and leaf_q.empty():
                            return
                    else:
                        # 动态 virtual loss
                        eff_vl = self._dynamic_virtual_loss(self._current_sim, total)
                        for node in path:
                            node.virtual_loss += eff_vl
                        leaf.expanded = True  # 逻辑占位，真正展开在主线程
                        produced += 1
                        pending += 1
                        leaf_q.put(path)
                        did_work = True
                        # 推测性预评估：占位后由本线程前向叶子（torch 前向释放
                        # GIL，与主线程 batch 评估重叠），主线程 _expand 命中即
                        # 复用，省掉每模拟 1 次叶子前向。
                        # 必须在锁外执行：deepcopy/特征/前向都很贵，若持锁跑
                        #   会卡住其它 worker 的选路径，多线程并行度退回串行。
                        # 竞态安全：_expand 消费时置 None，未命中则主线程自行前向。
                        if self.spec_prefetch and leaf.board is None \
                                and leaf.prefetch is None:
                            prefetch_leaf = leaf
                if prefetch_leaf is not None:
                    try:
                        pb = self._cur_root_board.clone()
                        for nd in path[1:]:
                            if not pb.apply_action(nd.move_int):
                                break
                        if self._v7:
                            from src.search.v7_features import v7_leaf_features
                            pl, gf = v7_leaf_features(
                                pb, list(prefetch_leaf.my_hist),
                                list(prefetch_leaf.op_hist), prefetch_leaf.to_play,
                                prev_board=prefetch_leaf.prev_board,
                                prev_prev_board=prefetch_leaf.prev_prev_board,
                                komi=self.komi, rules_flags=self.rules_flags)
                            pol, val = self.ai.predict_batch(
                                [(None, list(prefetch_leaf.my_hist),
                                  list(prefetch_leaf.op_hist),
                                  prefetch_leaf.to_play, pl, gf)])
                        else:
                            planes = pb.feature_planes_batched(
                                pb.board[None], [list(prefetch_leaf.my_hist)],
                                [list(prefetch_leaf.op_hist)], [prefetch_leaf.to_play],
                                [pb.ko_point], n_channels=self._in_channels())[0]
                            pol, val = self.ai.predict_batch(
                                [(None, list(prefetch_leaf.my_hist),
                                  list(prefetch_leaf.op_hist),
                                  prefetch_leaf.to_play, planes)])
                        prefetch_leaf.prefetch = (
                            np.asarray(pol[0]).reshape(-1),
                            float(np.asarray(val[0]).reshape(-1)[0]))
                    except Exception:  # noqa: BLE001
                        prefetch_leaf.prefetch = None
                    continue
                if did_work:
                    continue
                time.sleep(0.001)

        threads = []
        for _ in range(self.num_threads):
            t = threading.Thread(target=worker, daemon=True)
            t.start()
            threads.append(t)

        # 主线程：消费队列，批量展开
        batch: List[list] = []
        # 攒批上限与 num_threads 解耦：num_threads=1 时也要能一次吞下 worker
        # 超前产出的多条路径，否则退化成「产出1→展开1」的完全串行（卡死根因）。
        batch_cap = max(self.num_threads * 4, 32)  # 保持原有值避免回归
        while expanded_count < total:
            try:
                path = leaf_q.get(timeout=0.2)
            except _queue.Empty:
                if all(not t.is_alive() for t in threads) and leaf_q.empty():
                    break
                continue
            batch.append(path)
            # 把队列里已就绪的一并取走，凑大 batch 提高前向利用率
            while len(batch) < batch_cap:
                try:
                    batch.append(leaf_q.get_nowait())
                except _queue.Empty:
                    break
            # 批量叶子前向：预先计算所有 leaf 的 feature + predict，避免逐条 batch=1
            if self.expand_topk:
                leaf_batch = []
                for pth in batch:
                    leaf = pth[-1]
                    if leaf.prefetch is None and not leaf.expanded:
                        leaf_batch.append((pth, leaf))
                if leaf_batch:
                    # 批量计算 feature planes（V7：planes + 19 维全局输入成对）
                    plane_list = []
                    for pth, leaf in leaf_batch:
                        replay_board = self._replay_path(pth)
                        leaf.board = replay_board
                        if self._v7:
                            lsp, lg = self._feature_inputs(
                                replay_board, leaf.my_hist, leaf.op_hist,
                                leaf.to_play,
                                prev_board=leaf.prev_board,
                                prev_prev_board=leaf.prev_prev_board)
                            plane_list.append(
                                (None, list(leaf.my_hist), list(leaf.op_hist),
                                 leaf.to_play, lsp, lg))
                        else:
                            planes = self._planes1(replay_board, leaf.my_hist,
                                                   leaf.op_hist, leaf.to_play)
                            plane_list.append((None, list(leaf.my_hist),
                                               list(leaf.op_hist), leaf.to_play,
                                               planes))
                    # 一次 predict_batch 处理所有 leaf
                    all_pols, all_vals = self.ai.predict_batch(plane_list)
                    for i, (pth, leaf) in enumerate(leaf_batch):
                        leaf.prefetch = (np.asarray(all_pols[i]).reshape(-1),
                                         float(np.asarray(all_vals[i]).reshape(-1)[0]))
            for pth in batch:
                leaf = pth[-1]
                if leaf.board is None:
                    leaf.board = self._replay_path(pth)
            # ---- 批量 leaf_ab：所有叶子的 _leaf_ab 合并为 depth+1 次 predict ----
            _eff_lab = self.leaf_ab_depth
            if _eff_lab > 0 and getattr(self, '_sims', 0) < 64:
                _eff_lab = min(1, self.leaf_ab_depth)
            if _eff_lab > 0:
                ab_data = []
                ab_indices = []
                for bi, pth in enumerate(batch):
                    leaf = pth[-1]
                    if leaf.prefetch is not None and abs(leaf.prefetch[1]) < self.leaf_ab_uncertain:
                        board = leaf.board
                        ab_data.append((board, leaf.to_play,
                                        list(leaf.my_hist), list(leaf.op_hist)))
                        ab_indices.append(bi)
                if ab_data:
                    ab_vs = self._batch_leaf_ab(ab_data)
                    for j, bi in enumerate(ab_indices):
                        leaf = batch[bi][-1]
                        lp, leaf_v = leaf.prefetch
                        ab_v = ab_vs[j]
                        new_v = (1.0 - self.leaf_ab_weight) * leaf_v + self.leaf_ab_weight * ab_v
                        leaf.prefetch = (lp, new_v)
                        if ab_v >= self.solver_thresh:
                            leaf.proved = 1
                        elif ab_v <= -self.solver_thresh:
                            leaf.proved = -1
            # ---- 展开所有叶子（leaf_ab 已完成，临时关闭避免重复） ----
            saved_lab = self.leaf_ab_depth
            self.leaf_ab_depth = 0
            for pth in batch:
                leaf = pth[-1]
                self._expand(leaf)
                leaf.board = None
                self._backup(pth, v_leaf=-leaf.value_sum)
                expanded_count += 1
                pending -= 1
                self._current_sim = expanded_count  # 更新模拟计数
                if progress_cb is not None:
                    try:
                        progress_cb(expanded_count, root)
                    except Exception:  # noqa: BLE001
                        pass
            self.leaf_ab_depth = saved_lab
            batch = []
        finished.set()
        for t in threads:
            t.join(timeout=1.0)
        # 收尾：队列中未处理的路径，其叶子被占位(expanded=True)却未真正展开，
        # 路径上的虚拟损失也没回收。若不复位，下一轮树复用时这些节点既无
        # children 又被判 expanded → worker 永远无法产出（死锁）；残留虚拟损失
        # 还会让它们的 PUCT 分数长期偏低，搜索统计被污染。
        while True:
            try:
                pth = leaf_q.get_nowait()
            except _queue.Empty:
                break
            if not pth:
                continue
            for nd in pth:
                nd.virtual_loss = 0
            pth[-1].expanded = False

        visits = np.zeros(self.n_actions, dtype=np.int64)
        for mv, child in root.children.items():
            if 0 <= mv < self.n_actions:  # 防止越界
                visits[mv] = child.visit

        root_value = 0.0
        if root.children:
            root_value = -sum(c.q() for c in root.children.values()) / len(root.children)

        temp = self.temperature
        if temp <= 0:
            probs = np.zeros(self.n_actions)
            # 确保 visits.sum() > 0 再取 argmax，避免全零时的意外行为
            if visits.sum() > 0:
                best_mv = int(np.argmax(visits))
            else:
                best_mv = self.n_actions - 1  # fallback to pass
            # 确保 best_mv 在合法范围内
            best_mv = min(max(best_mv, 0), self.n_actions - 1)
            probs[best_mv] = 1.0
        else:
            vis = visits.astype(np.float64) ** (1.0 / temp)
            probs = vis / vis.sum()
        return visits, probs, root_value
