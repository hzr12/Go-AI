"""棋块（连接组/气）维护层（P1-2 自 src/game/go_rules.py 原样搬入，逐字未改）。

``_GroupsMixin`` 不单独使用：由 go.board.GoBoard 组装；``_groups_desync_error``
也被 rules / hashing 显式 import（对账断言共用同一函数对象）。
"""

import numpy as np

from src.game.go.coords import _NB4


def _groups_desync_error(r, c):
    """棋块/气表与盘面脱钩时的异常（就地改写 board 却没 resync_hash 的后果）。

    P2.7a 之前这个契约违反**不抛**：查气走的是 flood fill，它直接读活盘面，
    所以只有 PSK 那一半用的是陈旧哈希。改成查表之后，一颗没有块号的棋子会变成
    `KeyError: -1` —— 对调用者毫无信息量。这里换成人话，并说清怎么修。

    守卫是热路径上每次查表前的一次整数比较（`g < 0`），只在**真的脱钩**时才
    走到构造异常那条路。
    """
    return RuntimeError(
        f"棋块/气表与盘面脱钩：({r},{c}) 上有棋子却没有块号。"
        "直接就地改写 board.board 之后必须调 resync_hash()"
        "（见 GoBoard 类 docstring 的「局面状态字段的读写契约」）。")


class _GroupsMixin:
    """_ensure_groups / *_after_move / _group_* 的宿主 mixin。"""

    def _ensure_groups(self) -> None:
        """保证增量表与盘面一致（不一致才按盘面全量 flood fill 重建）。

        失效**只有一个来源**：`_adopt_as_new_game()`（reset / 外部换 board 数组 /
        外部改 current_player / resync_hash）。`play()` 与 `undo()` 走增量路径，
        永不置失效。

         **惰性重建的陷阱正在这里**：本方法看着安全，但它把成本从「查询时」挪到
        「变更后第一次查询」，而 MCTS 是变更远多于查询的形态。所以表**必须**在
        `play()` 入口就备好 —— 只有 adopt 之后才付这一次全盘重建。
        """
        if self._groups_valid:
            return
        n = self.board_size
        board = self.board.tolist()
        gid = [[-1] * n for _ in range(n)]
        groups = {}
        for r0 in range(n):
            row = board[r0]
            for c0 in range(n):
                v = row[c0]
                if v == 0 or gid[r0][c0] >= 0:
                    continue
                g = r0 * n + c0
                stack = [(r0, c0)]
                gid[r0][c0] = g
                libs = set()
                stones = set()
                while stack:
                    r, c = stack.pop()
                    stones.add(r * n + c)
                    for dr, dc in _NB4:
                        nr = r + dr
                        nc = c + dc
                        if nr < 0 or nr >= n or nc < 0 or nc >= n:
                            continue
                        w = board[nr][nc]
                        if w == 0:
                            libs.add(nr * n + nc)
                        elif w == v and gid[nr][nc] < 0:
                            gid[nr][nc] = g
                            stack.append((nr, nc))
                groups[g] = (v, frozenset(libs), frozenset(stones))
        # 数组必须在**填完** `gid` 之后才建（早一步建出来的是一张全 -1 的表）。
        self._gid = np.array(gid, dtype=np.int32)
        # 气数查找表：第 g 号槽 = 块 g 的气数。**第 n*n 号槽是哨兵，恒为 0** ——
        # 掩码向量化时，越界邻居与空点都被映射到它，于是「除落点外的气数」= -1，
        # 既不 >0（非自杀判据）也不 ==0（提子判据），对结果零贡献。
        lc = np.zeros(n * n + 1, dtype=np.int32)
        for g, rec in groups.items():
            lc[g] = len(rec[1])
        self._lib_count = lc
        # 扁平视图：增量写回一次只碰 1 + 合并 + 被提 个点，而 numpy 的
        # fancy-index 在这个量级**比 Python 循环还慢**（实测 1 点 1.24 vs 0.71 µs、
        # 8 点 1.73 vs 1.29 µs，交叉点在 ~20 点）。视图只在重建时取一次。
        self._gid_flat = self._gid.reshape(-1)
        self._groups = groups
        self._groups_valid = True

    def _sorted_history_keys(self):
        """去重历史键的**有序 uint64 数组** —— 掩码批量查重的唯一数据源。

        走向量化的盘口：直接返回 `_commit_position` / `_rollback_position` 同步维护的
        `_pos_sorted`（见那里的条件与代价说明）。
        不走向量化的盘口：标量掩码查的是 dict，本来用不着它；但测试会在 5/9/13 路
        **直接调** `_legal_masks_vectorized()` 做逐位对拍（那条路在这些盘口上不是
        生产路径，却必须给出同样的答案），所以这里按需**临时**构造一个返回。

         临时的那份**绝不缓存**：缓存它等于给一条「不再被维护」的数组开后门 ——
        下一次 commit/rollback 不会更新它，向量化路径就会拿着过期数据算 PSK，
        症状是「静默放行一手 superko」。
        """
        if self._vectorized_mask_worth_it():
            srt = self._pos_sorted
            if srt is None:
                # 防御：`board_size` 是公开属性，被改写成更大盘口（或 clone 早于
                # 任何一次 commit）时可能轮到「走向量化但没有维护好的数组」。
                # 那就补建一次并缓存 —— 从这一刻起 commit/rollback 会开始维护它。
                srt = np.array(sorted(self._pos_hash_counts), dtype=np.uint64)
                self._pos_sorted = srt
            return srt
        return np.array(sorted(self._pos_hash_counts), dtype=np.uint64)

    def _libs_excluding_count(self, libs, point):
        """`libs`（frozenset）中除 `point` 之外的气数 —— 「这个块除落点外还有气吗」。

        O(1)（集合大小 + 一次成员判定），替代原来的「整块 flood fill 数气」。
        掩码 docstring「自杀判定的等价变形」用的正是这个量：己方邻块 >=1 -> 非自杀，
        敌块 ==0 -> 提子。
        """
        return len(libs) - (1 if point in libs else 0)

    def _update_groups_after_move(self, move, color, own_gids, cap_gids, neighbor_gids):
        """把「落子 + 提子」增量写进棋块表，并返回可回滚的记录。

        必须在**盘面已经改完**（落点放了子、被提子删了）之后调用：新气要算给
        周围**还活着**的块，而被提点的块号要在这一步复位成 -1。

        只碰这些块（与盘面大小**无关**）：
          - 落点所在的新块：气 = 各同色邻块的气的并集，剔掉落点，再加落点自己的空邻点；
          - 未被提的敌邻块：各少一口气（= 落点）；
          - 被提的敌块：整块删除，其每颗子的**存活邻居**各多一口气（= 该被提点）。
        返回 `(old_values, points, old_gids, new_gids)`：
          old_values  {块号: 旧值}，值为 None 表示该块本次才新建（undo 时删掉）
          points/old_gids/new_gids  gid 数组里被改写的点及其改写前后的块号
        """
        n = self.board_size
        r, c = divmod(move, n)
        g_new = move                # 新块号取落点：它就是这块里的一颗子，天然唯一
        old_values = {}
        points = [move]
        old_gids = [int(self._gid[r, c])]
        new_gids = [g_new]

        # ---- 1) 落点新块：并入同色邻块的棋子与气 ----
        libs = set()
        stones = [move]
        for g in own_gids:
            ocol, olibs, ostones = self._groups[g]
            old_values[g] = self._groups[g]
            libs |= olibs
            for flat in ostones:
                stones.append(flat)
                points.append(flat)
                old_gids.append(g)
                new_gids.append(g_new)
            del self._groups[g]
        libs.discard(move)          # 落点不再是自己块的气
        for dr, dc in _NB4:         # 落点自己的空邻点成为新气（含刚被提掉的位置）
            nr = r + dr
            nc = c + dc
            if 0 <= nr < n and 0 <= nc < n and int(self.board[nr, nc]) == 0:
                libs.add(nr * n + nc)
        old_values[g_new] = None    # 本次新建
        self._groups[g_new] = (color, frozenset(libs), frozenset(stones))

        # ---- 2) 未被提的敌邻块：失去落点这口气 ----
        for g in neighbor_gids:
            if g == g_new or g in cap_gids or g not in self._groups:
                continue
            ocol, olibs, ostones = self._groups[g]
            if move not in olibs:
                continue
            if g not in old_values:
                old_values[g] = self._groups[g]
            self._groups[g] = (ocol, olibs - {move}, ostones)

        # ---- 3) 被提块：整块从表里摘掉 ----
        cap_stones = []
        for g in cap_gids:
            rec = self._groups[g]
            old_values[g] = rec
            del self._groups[g]
            cap_stones.extend(rec[2])
            for flat in rec[2]:
                points.append(flat)
                old_gids.append(g)
                new_gids.append(-1)

        # ---- 4) gid 数组先落定（合并后的新块号 / 被提点复位 -1）----
        # **顺序是正确性要求**：第 5 步要按「存活邻居的块号」找块加气，
        #   而合并块的旧块号已经被删掉了。数组若还停在旧值，第 5 步查到的是
        #   一个已不存在的块号，于是**整段长气被静默跳过** —— 表现为合并块的
        #   气莫名少掉几个（实测：白方合并后的块少了一口气 (7,6)，
        #   而那口气是被提黑子的位置）。
        flat_view = self._gid_flat
        for pt, g in zip(points, new_gids):
            flat_view[pt] = g
        # ---- 5) 被提的每颗子：它现在的空位是周围存活块的新气 ----
        for flat in cap_stones:
            cr, cc = divmod(flat, n)
            for dr, dc in _NB4:
                nr = cr + dr
                nc = cc + dc
                if not (0 <= nr < n and 0 <= nc < n):
                    continue
                if int(self.board[nr, nc]) == 0:
                    continue
                ng = int(self._gid[nr, nc])
                if ng < 0 or ng not in self._groups or flat in self._groups[ng][1]:
                    continue
                ncol, nlibs, nstones = self._groups[ng]
                if ng not in old_values:
                    old_values[ng] = self._groups[ng]
                self._groups[ng] = (ncol, nlibs | {flat}, nstones)

        # ---- 6) 气数表：被碰过的块全部重算一遍 ----
        #
        # **必须排在第 5 步之后**（与上面 gid 写回排在第 4 步之后是同一条理由，
        #   这里踩的是同一个坑）：第 5 步才给「被提子周围的存活块」加气，而那些块
        #   的新气**晚于**任何更早的刷新。实测（9 路随机第 42 手）：一个 2 气的黑块
        #   提子后长到 5 气，气数表却停在 3，于是掩码把它误判成「唯一一口气」=
        #   提子点，放行了一手自杀 —— 而 `play()` 用的是块表里的真值，正确地拒了。
        #   两套真相源分叉，症状是「掩码放行、play 拒绝」。
        #
        # `old_values` 恰好就是**被碰的块集合**（新建的落点块、合并掉的同色块、
        # 被删的提子块、增减过气的邻居块），一次 ≤8 次赋值，与盘面大小无关；
        # 块被删掉了就写 0。
        lc = self._lib_count
        gs = self._groups
        for g in old_values:
            rec = gs.get(g)
            lc[g] = len(rec[1]) if rec is not None else 0
        return old_values, points, old_gids, new_gids

    def _restore_groups_after_move(self, record) -> None:
        """回滚一次 `_update_groups_after_move()`：把被碰过的块与块号原样换回去。

        因为块的值是**不可变元组**，「换回去」只是换引用，不需要任何拷贝 ——
        这就是撤销记录能只存旧值的原因。

         **只在记录可信时调**（判据在 `undo()` 里）：`play(record=False)` 落子
        会打断「撤销 = 回退一手」的前提（这是**哈希那边早就存在**的同一条限制，
        本表只是继承了它），此时旧记录描述的已经不是当前表，必须改成作废重建。
        """
        old_values, points, old_gids, _new_gids = record
        for g, val in old_values.items():
            if val is None:
                self._groups.pop(g, None)
            else:
                self._groups[g] = val
        flat_view = self._gid_flat
        for pt, g in zip(points, old_gids):
            flat_view[pt] = g
        lc = self._lib_count
        gs = self._groups
        for g in old_values:
            rec = gs.get(g)
            lc[g] = len(rec[1]) if rec is not None else 0

    def _neighbor_groups(self, r, c):
        """返回 (r,c) 的 4 邻域内不同颜色的连通块列表。"""
        groups = []
        seen = set()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if not self.is_on_board(nr, nc):
                continue
            color = self.board[nr, nc]
            if color == 0:
                continue
            if (nr, nc) in seen:
                continue
            # flood fill 同色连通块
            stack = [(nr, nc)]
            comp = []
            seen.add((nr, nc))
            while stack:
                cr, cc = stack.pop()
                comp.append((cr, cc))
                for dr2, dc2 in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    gnr, gnc = cr + dr2, cc + dc2
                    if not self.is_on_board(gnr, gnc):
                        continue
                    if (gnr, gnc) in seen:
                        continue
                    if self.board[gnr, gnc] == color:
                        seen.add((gnr, gnc))
                        stack.append((gnr, gnc))
            groups.append((color, comp))
        return groups

    def _group_has_liberty(self, seed_r, seed_c) -> bool:
        """判断 (seed_r, seed_c) 所在连通块是否还有气。

         **P2.7a 起不在热路径上**：热路径走 `_groups` 增量表。本方法与
        `_neighbor_groups` / `_group_has_liberty_excluding` / `_group_liberty_count`
        一起**保留为参考实现（oracle）**，供测试对拍，别再挂进 MCTS 路径。
        """
        color = self.board[seed_r, seed_c]
        stack = [(seed_r, seed_c)]
        seen = {(seed_r, seed_c)}
        while stack:
            r, c = stack.pop()
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if not self.is_on_board(nr, nc):
                    continue
                v = self.board[nr, nc]
                if v == 0:
                    return True
                if v == color and (nr, nc) not in seen:
                    seen.add((nr, nc))
                    stack.append((nr, nc))
        return False

    def _group_has_liberty_excluding(self, board, seed_r, seed_c, ex_r, ex_c) -> bool:
        """判断 board 上 (seed_r, seed_c) 所在同色连通块是否还有**除 (ex_r, ex_c) 以外**的气。

        只服务 `get_legal_moves()` 的禁自杀判定。落点 (ex_r, ex_c) 落子**前**是空点，
        所以它必然落在每个相邻块的气里；「这个块除落点外还有没有别的气」于是同时
        回答两个问题（详见 get_legal_moves 的 docstring）：
          - 己方邻块：除落点外还有气 ⟹ 落子合并后己方有气 ⟹ 非自杀；
          - 敌块：除落点外**没有**气 ⟹ 落子把它提掉 ⟹ 非自杀（提子后落点旁必空）。

        为什么**不**用 `_group_liberty_count` 判（那个也能答，判据是 >=2 / ==1）：
        气数必须数**完**所有气，没有早退；而这里要的正是「有没有」这一个布尔。
        实测差别很大：19 路中盘一次掩码 26.6 ms → 6.1 ms（早退把「大气块」压成 O(1)）。

         **P2.7a 起本方法已不在热路径上**：`get_legal_moves()` / `is_legal()` /
        `play()` / `_forecast_delta()` 全部改用增量棋块/气表（O(1) 查表，
        19 路 5.2 µs/点），本方法**保留下来当 oracle** ——
        `tests/test_go_incremental_groups.py` 用测试内独立实现的 flood fill
        对拍整张表，另有测试直接拿本方法的结果当期望值。**别再挂进热路径**。

        `board` 是**读快照**（`GoBoard.get_legal_moves` 传的是 `self.board.tolist()`，
        逐格读比 numpy 标量快约 10x）。本方法只读它、不写；传 numpy 数组也能工作
        （`board[nr][nc]` 对两者都成立）。

        早退语义与 `_group_has_liberty` 一致：找到第一个「非落点」的气就返回 True。
        前提：(ex_r, ex_c) 在 board 上**必须仍是空点** —— 本方法只读棋盘、不落子，
        所以从 `get_legal_moves()` 调用时天然满足；绝不能在已落子的盘面上调它。
        """
        n = self.board_size
        color = board[seed_r][seed_c]
        stack = [(seed_r, seed_c)]
        seen = {(seed_r, seed_c)}
        while stack:
            r, c = stack.pop()
            for dr, dc in _NB4:
                nr = r + dr
                nc = c + dc
                if nr < 0 or nr >= n or nc < 0 or nc >= n:
                    continue
                v = board[nr][nc]
                if v == 0:
                    if nr != ex_r or nc != ex_c:
                        return True
                elif v == color and (nr, nc) not in seen:
                    seen.add((nr, nc))
                    stack.append((nr, nc))
        return False

    def _group_liberty_count(self, seed_r, seed_c) -> int:
        """返回 (seed_r, seed_c) 所在同色连通块的气数。"""
        color = self.board[seed_r, seed_c]
        stack = [(seed_r, seed_c)]
        seen = {(seed_r, seed_c)}
        libs = set()
        while stack:
            r, c = stack.pop()
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if not self.is_on_board(nr, nc):
                    continue
                v = self.board[nr, nc]
                if v == 0:
                    libs.add((nr, nc))
                elif v == color and (nr, nc) not in seen:
                    seen.add((nr, nc))
                    stack.append((nr, nc))
        return len(libs)

    # ---- Zobrist 哈希与重复局面（位置超级劫 PSK 的地基）--------------------
    #
    # **两套键，分工不可混用**（P2.6a-2a 写死）：
    #   _zobrist / hash()          棋盘 + 行棋方 -> 通用局面指纹（缓存、诊断、对拍）。
    #                               **不用于重复判定**。
    #   _pos_zobrist / position_hash()
    #                               仅棋盘染色   -> **重复判定专用**（Tromp-Taylor /
    #                               OpenSpiel 的 position：不含「轮到谁」）。
    # 为什么需要两套：通用指纹要能区分「同形但轮到对方」（否则缓存 / 对拍分不清两局），
    # 而重复判定按规则**不能**区分。用错的后果具体是：拿含行棋方的键判重复 = SSK
    # （situational superko），在「同一染色 + 异手方」的局面上与 Tromp-Taylor 分歧 ——
    # 最小可见的一例是 pass（染色不变、行棋方翻转）。
    # 两套键都在 play / undo / clone / reset / 接管路径上同步增量维护。
    #
    # 哈希按落子**增量**维护（提子与行棋方翻转都计入），不做每手全盘重算；
    # undo() 复用同一份增量精确回退。
    #
    # 两个谓词，语义必须分清（P2.6a-2b 接入 PSK 时直接依赖这个区分）：
    #   _would_repeat(candidate_pos_key) —— 「若下一手把**染色**变成 candidate，
    #       会不会命中历史」。**落子前**问，用于合法性判定。候选键必须用
    #       `position_hash_after_move(mv)` 算，不能用 `hash_after_move(mv)`。
    #   is_repetition()                   —— 「当前染色（不含本次落子）此前是否出现过」。
    #       **落子后**自查历史用。
    # 不能互相替代：play() 每次落子后都会把新染色的键追加进历史，所以落子后再问
    # is_repetition() 答案恒为真（自己那一次出现）。
