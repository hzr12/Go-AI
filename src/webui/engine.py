# -*- coding: utf-8 -*-
"""WebUI 对弈状态引擎：单局 Session（原生 MCTS / hybrid / policy / KataGo 引擎后端）。

从 ``scripts/webui.py`` 拆出（issue #1 P4-2）：CLI 装配层（build_parser / main）
留在壳文件里（测试以源码 AST 钉住 main() 的装配结构），本模块只承载对弈状态机。
"""
import threading
import time

import numpy as np

from src.engine.gtp_client import GTPError
from src.game.go_rules import GoBoard
from src.search.mcts import MCTS

PASS = -1


class Session:
    """服务端单局对弈状态（人执黑 / AI 执白）。"""

    def __init__(self, ai, board_size=19, num_threads=1, default_mode="mcts",
                 expand_topk=32, expand_chunk=8, solver_thresh=0.9,
                 spec_prefetch=True, leaf_ab_depth=0, leaf_ab_width=4,
                 priors_leaf=False, hybrid_sims=32, hybrid_blend=0.5,
                 policy_depth=1, policy_width=4, policy_topk=12,
                 engine=None, komi=7.5):
        self.ai = ai
        #: 非 None 时 AI 走后端**KataGo 引擎**（GTP），原生 MCTS 不用。
        #:
        #: ⚠ 引擎后端**拿不到 visits / 胜率 / 候选着法**（普通 GTP 没有这些，
        #: `kata-analyze` 才有）。所以那三项一律留 `None` / 空，**不拿默认值冒充**
        #: —— 编一个 0.5 就是在 UI 上展示看似正常的假数字。
        #:
        #: ⚠ **历史注记（2026-10-06 已失效，留着以免重犯）**：本文件原先写着
        #: 「V7 跑不了原生 MCTS，因为 `go_rules.py::_check_n_channels` 只允许 12..17，
        #: 22 通道的 ch14–17 梯子与 ch18 贴目给不出来」。那条限制只卡
        #: `GoBoard.feature_planes` **这一条**造特征的路，而 V7 从 `cb1d2bf` 起走
        #: `src/search/v7_features.py`（22 平面 + 19 维全局 + 前两手盘面），
        #: 压根不经过它。原生 MCTS / hybrid / lookahead 现在**全部支持 V7**，
        #: 引擎后端只是**可选**（它的优势是能报 visits/胜率/候选，且跑在
        #: `.bin.gz` 上而不是 torch 权重上），不再是 V7 的唯一出路。
        self.engine = engine
        self.size = board_size
        self.lock = threading.Lock()
        # komi 必须透传给 MCTS：V7 的全局 ch5（currentSelfKomi/20）与 ch18
        # （贴目三角波）由它算出。此前这里**没传**，于是原生 MCTS 路径恒用
        # `MCTS` 的默认 7.5，而 `--engine-komi` 只喂给 GTP —— 换规则下棋时
        # 模型拿到的是错误输入且不报错。12 通道不受影响（那 12..17 通道无此路）。
        self.mcts = MCTS(ai, board_size=board_size, num_threads=num_threads,
                         expand_topk=expand_topk, expand_chunk=expand_chunk,
                         solver_thresh=solver_thresh, spec_prefetch=spec_prefetch,
                         leaf_ab_depth=leaf_ab_depth, leaf_ab_width=leaf_ab_width,
                         priors_leaf=priors_leaf, komi=komi)
        self.default_mode = default_mode
        self.hybrid_sims = hybrid_sims
        self.hybrid_blend = hybrid_blend
        self.policy_depth = max(1, int(policy_depth))
        self.policy_width = max(1, int(policy_width))
        self.policy_topk = max(2, int(policy_topk))
        self._progress_lock = threading.Lock()  # 保护 search_progress（搜索线程写/轮询线程读）
        self.search_progress = None             # 最近一次搜索进度快照（实时渲染用）
        self.human_color = 1                    # 人类执子（1=黑先手, -1=白）
        self._last_prog_t = 0.0                 # 进度回调节流时间戳
        self.reset()

    def reset(self, human_color=None):
        if human_color is not None:
            self.human_color = human_color
        self.board = GoBoard(self.size)
        self.hist = [[-1, -1, -1], [-1, -1, -1]]  # [黑方最近3手, 白方最近3手]
        self.path_moves = []                       # MCTS 树复用：自上次搜索根的着法序列
        self.mcts._prev_root = None                # 丢弃旧局搜索树（防错误复用子树）
        self.move_count = 0
        self.last_move = None                      # (r, c) 或 ('pass',)
        self.candidates = []                       # AI 最近一次搜索的 top 候选
        self.ai_info = None                        # 最近一次 AI 步的搜索信息
        self.analysis = None                       # AI 局势分析结果（供前端展示）
        self.log = []                              # AI 步日志
        self.game_over = False
        self.final_score = None
        self.search_progress = None
        self._last_prog_t = 0.0
        # 缓存形势分：score() 是 O(n²) Python flood-fill，原实现每次 /api/state
        # 都重算（且算两次），这里改为落子/悔棋时算一次。
        self.lead = self.board.score()
        self.wr_hist = []   # 胜率曲线采样 [{mc:手数, wr:AI视角胜率}]（AI 每手记一次）

    def _progress_cb(self, sims_done, root):
        """MCTS 每次模拟后的进度回调：快照根 children 的 visits/胜率供前端轮询。"""
        # 前端每 120ms 才拉一次进度，没必要每次模拟都重建快照（会拖慢搜索）。
        now = time.perf_counter()
        if now - self._last_prog_t < 0.05:
            return
        self._last_prog_t = now
        bs = self.size
        cands = []
        for mv, child in root.children.items():
            q_child = child.q()  # child.to_play（=人类）视角
            cands.append({
                "mv": mv, "r": mv // bs, "c": mv % bs,
                "visits": int(child.visit),
                "prior": round(float(child.prior), 4),
                "ai_winrate": round(max(0.0, min(1.0, 0.5 - q_child / 2.0)), 3),
            })
        cands.sort(key=lambda x: -x["visits"])
        snap = {"sims": sims_done, "candidates": cands[:10]}
        with self._progress_lock:
            self.search_progress = snap

    def progress(self):
        with self._progress_lock:
            return self.search_progress

    # ---- 视图 ---------------------------------------------------------------

    def state(self):
        over = self.board.passes >= 2
        score = None
        if over and self.final_score is None:
            self.final_score = self.board.score()
        if self.final_score is not None:
            score = self.final_score
        return {
            "size": self.size,
            "board": self.board.board.reshape(-1).tolist(),
            "to_play": self.board.current_player,
            "human_color": self.human_color,
            "move_count": self.move_count,
            "last_move": self.last_move,
            "over": over,
            "score": score,
            "lead": self.lead,   # 缓存的形势分（中国规则数子估分，含 7.5 贴目）
            "candidates": self.candidates,
            "ai_info": self.ai_info,
            "analysis": self.analysis,
            "log": self.log[-40:],
            "wr_hist": self.wr_hist,
        }

    def _apply_move(self, mv, mover):
        """mv: 扁平坐标或 -1(pass)。mover: 'human'/'ai'。"""
        if self.board.passes >= 2:
            return
        ok = self.board.play(mv)
        if not ok:
            return
        self.path_moves.append(mv)
        to_play_before = -self.board.current_player  # 落子方
        if mv >= 0:
            hist = self.hist[0] if to_play_before == 1 else self.hist[1]
            hist.pop(0)
            hist.append(mv)
            self.last_move = (mv // self.size, mv % self.size)
        else:
            self.last_move = "pass"
        self.move_count += 1
        self.lead = self.board.score()  # 落子后更新缓存的形势分
        if self.board.passes >= 2 and self.final_score is None:
            self.final_score = self.lead
            self.game_over = True

    def _rebuild_after_undo(self):
        """从 board.move_history 重建悔棋后的派生状态（hist/last_move/终局判定等）。"""
        n = self.size
        hist = [[-1, -1, -1], [-1, -1, -1]]
        last_move = None
        for idx, mv in enumerate(self.board.move_history):
            color = 1 if idx % 2 == 0 else -1  # 黑先
            if mv >= 0:
                h = hist[0] if color == 1 else hist[1]
                h.pop(0)
                h.append(mv)
                last_move = (mv // n, mv % n)
            else:
                last_move = "pass"
        self.hist = hist
        self.last_move = last_move
        self.move_count = len(self.board.move_history)
        self.candidates = []
        self.analysis = None
        self.ai_info = None
        self.wr_hist = [e for e in self.wr_hist if e["mc"] <= self.move_count]
        if self.board.passes >= 2:
            self.final_score = self.board.score()
            self.game_over = True
        else:
            self.final_score = None
            self.game_over = False

    # ---- 动作 ---------------------------------------------------------------

    def human_move(self, mv):
        with self.lock:
            if self.game_over:
                return {"error": "对局已结束"}
            if self.board.current_player != self.human_color:
                return {"error": "当前轮到 AI"}
            legal = self.board.get_legal_moves()
            if mv != PASS and (mv < 0 or mv >= len(legal) or not legal[mv]):
                return {"error": "非法着法"}
            self._apply_move(mv, "human")
            return self.state()

    def human_pass(self):
        return self.human_move(PASS)

    def undo(self):
        """悔棋：撤销到上一次人类落子之前。

        - AI 已应手（轮到人类）：连撤 AI 一手 + 人类一手，共两手
        - AI 未应手（轮到 AI，人类刚落子）：只撤人类一手
        - 终局后也可悔棋复活对局
        path_moves（MCTS 树复用路径）同步回退，保证搜索树位置一致。
        """
        with self.lock:
            if not self.board._undo_stack:
                return {"error": "没有可撤销的着法"}
            steps = 2 if self.board.current_player == self.human_color else 1
            steps = min(steps, len(self.board._undo_stack))
            for _ in range(steps):
                if not self.board.undo():
                    break
                if self.path_moves:
                    self.path_moves.pop()
            self._rebuild_after_undo()
            return self.state()

    def _ai_move_policy(self):
        """纯策略模式：单次网络前向选点（policy_depth>=2 时做 2 步批量推演）。"""
        to_play = self.board.current_player
        legal = self.board.get_legal_moves()
        bs = self.size
        n_actions = bs * bs + 1
        t0 = time.perf_counter()
        if self.policy_depth >= 2:
            out, masked, move_int, value = self.mcts.lookahead(
                self.board, self.hist[0], self.hist[1], to_play,
                topk=self.policy_topk, width=self.policy_width,
                depth=self.policy_depth)
        else:
            policy, value = self.ai.predict(self.board, self.hist[0], self.hist[1], to_play)
            masked = policy.copy()
            for m in range(n_actions - 1):
                if not legal[m]:
                    masked[m] = 0.0
            move_int = int(np.argmax(masked))
        elapsed = time.perf_counter() - t0

        if self.policy_depth >= 2:
            # top 候选按推演价值排序（prior 列=根策略概率，visits 列=概率×1000 供热力）
            ranked = sorted(out.items(), key=lambda t: -t[1])[:10]
            self.candidates = [{
                "mv": m, "r": m // bs, "c": m % bs,
                "visits": max(1, int(round(float(masked[m]) * 1000))),
                "prior": round(float(masked[m]), 4),
                "ai_winrate": round(max(0.0, min(1.0, (v + 1) / 2.0)), 3),
            } for m, v in ranked]
        else:
            # top 候选（policy 概率；visits 字段放概率×1000 供棋盘热力渲染）
            ranked = sorted(
                ((m, float(masked[m])) for m in range(n_actions - 1) if masked[m] > 0),
                key=lambda t: -t[1])[:10]
            self.candidates = [{
                "mv": m, "r": m // bs, "c": m % bs,
                "visits": max(1, int(round(p * 1000))), "prior": round(p, 4),
                "ai_winrate": round(max(0.0, min(1.0, (value + 1) / 2.0)), 3),
            } for m, p in ranked]

        is_pass = (move_int == n_actions - 1)
        self._apply_move(PASS if is_pass else move_int, "ai")
        ai_winrate = round(max(0.0, min(1.0, (value + 1) / 2.0)), 3)
        mv_str = "pass" if is_pass else f"{chr(ord('a') + self.last_move[1])}{chr(ord('a') + self.last_move[0])}"
        info = {
            "move": mv_str,
            "visits": 1,
            "simulations": 1,
            "ai_winrate": ai_winrate,
            "elapsed": round(elapsed, 3),
            "sps": int(1 / max(elapsed, 1e-6)),
            "mode": "policy",
        }
        self.ai_info = info
        self.log.append(info)
        self.wr_hist.append({"mc": self.move_count, "wr": ai_winrate})
        return self.state()

    def _ai_move_hybrid(self):
        """策略+少量MCTS：策略网络主导选点，小规模搜索做价值修正。

        score = blend * policy(合法归一) + (1-blend) * visits(归一)。
        少量模拟下 visits 分布噪声大，策略分量保证下限；搜索分量提供
        value 头/子节点评估对局部战术的修正。建议配合 --priors-leaf。
        """
        to_play = self.board.current_player
        legal = self.board.get_legal_moves()
        bs = self.size
        n_actions = bs * bs + 1
        sims = self.hybrid_sims
        t0 = time.perf_counter()
        with self._progress_lock:
            self.search_progress = None
        visits, _probs, root_value = self.mcts.search(
            self.board, self.hist[0], self.hist[1], to_play,
            simulations=sims, path_moves=self.path_moves,
            progress_cb=self._progress_cb)
        if self.policy_depth >= 2:
            # 策略分量升级为 2 步推演价值分布（softmax(T=0.2) 伪概率）
            vals, _p, _bm, _bv = self.mcts.lookahead(
                self.board, self.hist[0], self.hist[1], to_play,
                topk=self.policy_topk, width=self.policy_width,
                depth=self.policy_depth)
            ks = np.full(n_actions, -np.inf)
            for m, v in vals.items():
                ks[m] = v
            fin = np.isfinite(ks)
            pol_n = np.zeros(n_actions)
            if fin.any():
                ex = np.exp((ks[fin] - ks[fin].max()) / 0.2)
                pol_n[fin] = ex / ex.sum()
        else:
            policy, _value = self.ai.predict(self.board, self.hist[0], self.hist[1], to_play)
            pol = np.asarray(policy).reshape(-1).astype(np.float64).copy()
            for m in range(n_actions - 1):
                if not legal[m]:
                    pol[m] = 0.0
            ps = pol.sum()
            pol_n = pol / ps if ps > 0 else np.zeros_like(pol)
        elapsed = time.perf_counter() - t0
        vs = visits.astype(np.float64)
        vs_n = vs / vs.sum() if vs.sum() > 0 else np.zeros_like(vs)
        score = self.hybrid_blend * pol_n + (1.0 - self.hybrid_blend) * vs_n
        move_int = int(np.argmax(score))

        # top 候选：MCTS 根子节点，按混合得分排序（prior 列显示策略分量）
        root = getattr(self.mcts, "_prev_root", None)
        cands = []
        if root is not None:
            for mv, child in root.children.items():
                cands.append({
                    "mv": mv, "r": mv // bs, "c": mv % bs,
                    "visits": int(child.visit),
                    "prior": round(float(pol_n[mv]), 4),
                    "ai_winrate": round(max(0.0, min(1.0, 0.5 - child.q() / 2.0)), 3),
                    "score": round(float(score[mv]), 4),
                })
            cands.sort(key=lambda x: -x["score"])
        self.candidates = cands[:10]

        is_pass = (move_int == n_actions - 1)
        self._apply_move(PASS if is_pass else move_int, "ai")
        ai_winrate = round(max(0.0, min(1.0, (root_value + 1) / 2.0)), 3)
        mv_str = "pass" if is_pass else f"{chr(ord('a') + self.last_move[1])}{chr(ord('a') + self.last_move[0])}"
        info = {
            "move": mv_str,
            "visits": int(visits.sum()),
            "simulations": sims,
            "ai_winrate": ai_winrate,
            "elapsed": round(elapsed, 2),
            "sps": int(sims / max(elapsed, 1e-6)),
            "mode": "hybrid",
        }
        self.ai_info = info
        self.analysis = self._build_analysis(info, self.candidates)
        self.log.append(info)
        self.wr_hist.append({"mc": self.move_count, "wr": ai_winrate})
        return self.state()

    def ai_move(self, simulations, temperature=0.0, mode=None):
        with self.lock:
            if self.game_over:
                return {"error": "对局已结束"}
            if self.board.current_player == self.human_color:
                return {"error": "当前轮到人类"}
            mode = mode or self.default_mode
            if self.engine is not None:
                # 引擎后端**忽略 mode**：搜索在引擎里，webui 只负责同步棋盘与取着法。
                return self._ai_move_engine()
            if mode == "policy":
                return self._ai_move_policy()
            if mode == "hybrid":
                return self._ai_move_hybrid()
            to_play = self.board.current_player
            legal = self.board.get_legal_moves()
            t0 = time.perf_counter()
            with self._progress_lock:
                self.search_progress = None
            visits, probs, root_value = self.mcts.search(
                self.board, self.hist[0], self.hist[1], to_play,
                simulations=simulations, path_moves=self.path_moves,
                progress_cb=self._progress_cb)
            elapsed = time.perf_counter() - t0

            move_int = int(np.argmax(visits)) if visits.sum() > 0 else len(visits) - 1
            if move_int != len(visits) - 1 and not legal[move_int]:
                # 极端情况回退：取合法着中访问最高者
                legal_visits = [(int(m), int(visits[m])) for m in range(len(visits) - 1) if legal[m]]
                legal_visits.append((len(visits) - 1, int(visits[-1])))
                move_int = max(legal_visits, key=lambda x: x[1])[0]

            # top 候选（来自本次搜索树根的 children：visits/prior/Q）
            root = getattr(self.mcts, "_prev_root", None)
            cands = []
            if root is not None:
                for mv, child in root.children.items():
                    r, c = divmod(mv, self.size)
                    q_child = child.q()          # child.to_play（=人类）视角
                    ai_winrate = max(0.0, min(1.0, 0.5 - q_child / 2.0))
                    cands.append({
                        "mv": mv, "r": r, "c": c,
                        "visits": int(child.visit),
                        "prior": round(float(child.prior), 4),
                        "ai_winrate": round(ai_winrate, 3),
                    })
                cands.sort(key=lambda x: -x["visits"])
            self.candidates = cands[:10]

            is_pass = (move_int == len(visits) - 1)
            mv_play = PASS if is_pass else move_int
            self._apply_move(mv_play, "ai")
            # AI（白）视角胜率
            ai_winrate = round(max(0.0, min(1.0, (root_value + 1) / 2.0)), 3)
            mv_str = "pass" if is_pass else f"{chr(ord('a') + self.last_move[1])}{chr(ord('a') + self.last_move[0])}"
            info = {
                "move": mv_str,
                "visits": int(visits.sum()),
                "simulations": simulations,
                "ai_winrate": ai_winrate,
                "elapsed": round(elapsed, 2),
                "sps": int(simulations / max(elapsed, 1e-6)),
                "mode": "mcts",
            }
        self.ai_info = info
        self.analysis = self._build_analysis(info, self.candidates)
        self.log.append(info)
        self.wr_hist.append({"mc": self.move_count, "wr": ai_winrate})
        return self.state()

    def _engine_moves(self):
        """本局已落子的 `[(color_letter, flat), ...]`，按 GTP 顺序。

        **每次都从 `board.move_history` 全量重放**，不做增量同步：增量要处理
        悔棋/改判/超时中止各种回退分支，而全量重放的唯一成本是几十条 `play`
        （本机毫秒级），却不可能与棋盘走偏。
        """
        return [('b' if idx % 2 == 0 else 'w', int(mv))
                for idx, mv in enumerate(self.board.move_history)]

    def _ai_move_engine(self):
        """AI 走后端 KataGo 引擎（GTP）。

        **拿不到的东西一律留空**：visits / 胜率 / 候选着法。普通 GTP 没有这些
        （`kata-analyze` 才有），编一个默认值就是在 UI 上放一个看似正常的假数字
        —— 那正是这个仓一直在消灭的那类静默错误。所以：
        `visits=None`、`ai_winrate=None`、`candidates=[]`、**不**往 `wr_hist`
        追加数据点（没有就留空档，而不是画一条 0.5 的平线）。
        """
        to_play = self.board.current_player
        color = 'b' if to_play == 1 else 'w'
        t0 = time.perf_counter()
        try:
            self.engine.set_position(self._engine_moves(), to_move=color)
            mv_play = self.engine.genmove(color)
        except GTPError as e:
            # 引擎起不来/崩了就**响亮**返回，不静默退化成随机走子
            return {"error": "引擎不可用：%s" % e}
        elapsed = time.perf_counter() - t0

        if mv_play < 0:
            self.game_over = True               # resign
            info = {"move": "resign", "visits": None, "simulations": None,
                    "ai_winrate": None, "elapsed": round(elapsed, 2),
                    "sps": None, "mode": "engine", "backend": "katago-gtp"}
            self.ai_info = info
            self.analysis = None
            self.log.append(info)
            return self.state()

        is_pass = (mv_play == self.size * self.size)
        # 两套 pass 约定必须在这里翻译：GTP 用扁平下标 81（= N*N）表示 pass，
        # 而 `_apply_move` 判 pass 的标准是 `mv < 0`。直接把 81 传下去，
        # `board.play(81)` 会当成越界着点判非法**静默丢弃** —— 于是引擎明明
        # 叫了 pass，棋盘上却什么都没发生。
        self._apply_move(-1 if is_pass else mv_play, "ai")
        mv_str = ("pass" if is_pass
                  else "%s%s" % (chr(ord('a') + self.last_move[1]),
                                 chr(ord('a') + self.last_move[0])))
        info = {
            "move": mv_str,
            "visits": None,            # GTP 不提供 —— 见上面 docstring
            "simulations": None,
            "ai_winrate": None,        # 同上
            "elapsed": round(elapsed, 2),
            "sps": None,
            "mode": "engine",
            "backend": "katago-gtp",
        }
        self.candidates = []
        self.ai_info = info
        self.analysis = None          # 候选为空 ⇒ 没有可展示的分析
        self.log.append(info)
        # **不**追加 wr_hist：没有胜率就别画点。留空档比画一条假的平线诚实。
        return self.state()

    def _mv_to_str(self, mv):
        """扁平坐标转坐标字符串，如 305 -> 'o10'。"""
        if mv < 0:
            return "pass"
        r, c = divmod(mv, self.size)
        return f"{chr(ord('a') + c)}{self.size - r}"

    def _build_analysis(self, ai_info, candidates):
        """根据 AI 落子和候选着法，生成局势分析文本。"""
        if not ai_info or not candidates:
            return None
        mv = ai_info["move"]
        wr = ai_info.get("ai_winrate", 0.5)
        human_color = self.human_color
        ai_color_name = "白" if human_color == 1 else "黑"

        # 胜率解读
        if wr >= 0.75:
            wr_text = f"【形势大优】{ai_color_name}胜率 {wr*100:.0f}%，优势明显"
        elif wr >= 0.60:
            wr_text = f"【形势略优】{ai_color_name}胜率 {wr*100:.0f}%，局面主动"
        elif wr >= 0.45:
            wr_text = f"【局势均衡】双方胜率接近，{wr*100:.0f}% vs {(1-wr)*100:.0f}%"
        elif wr >= 0.25:
            wr_text = f"【形势略劣】{ai_color_name}胜率 {wr*100:.0f}%，注意防守"
        else:
            wr_text = f"【形势不利】{ai_color_name}胜率 {wr*100:.0f}%，需寻找机会"

        # 推荐着法
        if candidates:
            top = candidates[0]
            top_mv_str = f"{chr(ord('a') + top['c'])}{self.size - top['r']}"
            top_wr = top.get('ai_winrate', wr)
            rec_text = f"推荐着法：{top_mv_str}（胜率 {top_wr*100:.0f}%）"
            if len(candidates) >= 2:
                sec = candidates[1]
                sec_mv_str = f"{chr(ord('a') + sec['c'])}{self.size - sec['r']}"
                rec_text += f"，备选 {sec_mv_str}（{sec.get('ai_winrate', 0)*100:.0f}%）"
        else:
            rec_text = "暂无推荐着法"

        # 形势判断
        lead = self.lead
        if lead is not None:
            if lead > 3:
                lead_text = f"黑领先 {lead:.1f} 子"
            elif lead < -3:
                lead_text = f"白领先 {abs(lead):.1f} 子"
            else:
                lead_text = "形势接近"
        else:
            lead_text = "形势未知"

        return {
            "winrate_text": wr_text,
            "recommendation": rec_text,
            "lead_text": lead_text,
            "ai_move": mv,
            "top_candidates": [
                {"mv": f"{chr(ord('a') + c)}{self.size - r}", "visits": cd.get('visits', 0),
                 "winrate": cd.get('ai_winrate', 0)}
                for cd in candidates[:5]
                for r, c in [(cd['r'], cd['c'])]
            ],
        }
