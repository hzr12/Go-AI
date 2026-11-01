"""行棋规则层（P1-2 自 src/game/go_rules.py 原样搬入，方法体逐字未改）。

``_RulesMixin`` 不单独使用：由 go.board.GoBoard 组装。外部一律经 facade
``src.game.go_rules`` 使用。``_VECTORIZED_MASK_MIN_CELLS`` 的调参说明见
``GoBoard._vectorized_mask_worth_it`` docstring（**别拍脑袋改**）。
"""

import numpy as np

from src.game.go.coords import _NB4
from src.game.go.groups import _groups_desync_error
from src.game.go.zobrist import _zobrist_key, _zkey_array


# 掩码走向量化的盘口面积阈值（格）。数值来自实测交叉点，见
# `GoBoard._vectorized_mask_worth_it` 的 docstring —— **别拍脑袋改**，改之前先重测。
_VECTORIZED_MASK_MIN_CELLS = 256


class _RulesMixin:
    """get_legal_moves / is_legal / play / undo 等行棋规则的宿主 mixin。"""

    def get_legal_moves(self) -> np.ndarray:
        """返回长度为 size*size 的 bool 掩码，True 表示该点可落子。

        口径 = **Tromp-Taylor 的完整合法点集合，外加一条有意偏离（禁自杀）**：
        TT 规则 6 只有一句「A turn is either a pass; or a move that doesn't repeat an
        earlier grid coloring.」，本方法的第 3 条就是它，一字不多；而第 2 条禁自杀是
        **相对 TT 的有意偏离**（TT 规则本身允许自提，见模块头）。

        **合法性判定唯一的真相源**。判三条（`ko_point` 不再单独判罚，见类 docstring）：

          1. **空点**；
          2. **禁自杀**（ 相对 TT 的有意偏离）：落子后己方连通块（落点 + 邻接同色块
             合并）总气 ≥ 1，**或者**该手提掉了敌子。**绝不原地改 `self.board` 做模拟** ——
             判定只用邻接棋块的气数，见下面「自杀判定的等价变形」；
          3. **位置超级劫（PSK）** = TT 规则 6：落子后的染色若命中历史集合则非法。

        P2.7a 起第 2 条走**增量棋块/气表**（O(1) 查气）而不是对邻块做 flood fill；
        第 3 条的两段式与临时落子的历史见下面那段说明。

        **顺序：先禁自杀，再判 PSK。** 这是正确性要求而不是性能偏好：
        `position_hash_after_move()` 内部会**临时写 `self.board[r, c]`** 来推演提子，
        所以绝不能在「盘上已经放了子」的状态里调它。自杀点压根没有「落子后的染色」，
        对它算候选键也没有意义。

         **本掩码就是完整的 TT 合法点集合**（除上面那条声明的禁自杀偏离之外），
        而 `play()` 判的**也是同一套**（P2.6a-2c 起：占点 / 禁自杀 / PSK，pass 豁免），
        所以两条路径对**任意手**给出**相同答案**。
         历史上这里有过一处偏差（`play()` 多一道 TT 没有的
        `if move == self.ko_point: return False` 劫禁，导致「多子提子形成的劫」的立即
        回提被掩码放行、却被 `play()` 拒绝，实测 9 路随机自对弈约 1.2% 的取点撞上），
        已随 P2.6a-2c 删除。**别再把任何一条 TT 之外的禁令加回 `play()`**，那会让本方法
        重新变成「两套判据」；逐点对拍的锁是
        `tests/test_go_rules_legality.py::test_play_and_mask_agree_on_every_move`。

        ---- 自杀判定的等价变形（不写盘） ----
        落点 (r, c) 落子**前**是空点，因此它**必然**落在每个相邻块的气里。据此：
          - 邻接**敌**块气数 == 1  ⟹ 它的气全被落点占掉 ⟹ 该手**提子** ⟹ 合法
            （提子后落点旁边必然空出被提子的位置，落子方有气）；
          - 邻接**同色**块气数 ≥ 2  ⟹ 除落点外还有别的气 ⟹ 合并后己方有气 ⟹ 合法；
          - 落点有**空的**正交邻点 ⟹ 落子方有气 ⟹ 合法；
          - 三条都不成立 ⟹ 落子后己方块无气且未提子 ⟹ **自杀，非法**。
        「气数 ≥ 2」而不是「有气」是关键：同色邻块那唯一的一口气**就是落点本身**，
        落上去等于自己把那口气堵死。只判「有气」会把这类点错放成合法。

        ---- PSK 的两段式（掩码被 MCTS 与自对弈每手调用，必须压成本） ----
          1. 廉价判据：该候选是否**提子**（上面已经算出来了，不额外花钱）；
          2. **不提子**的候选走**纯算术**：候选染色 = 落点从「空」变「己方子」，
             不提子就没有别的染色变化，而 position 键只含棋盘染色（连行棋方翻转都
             不影响），所以 `position_hash() ^ _zobrist_key(r, c, color)` 就是候选键 ——
             **O(1)，不动棋盘**；
             （P2.7a 之前这条也是「不动棋盘」的，但**提子**那一支要靠
             `position_hash_after_move()` 临时落子再还原；现在那一支也不落子了。）
          3. **提子**的候选才走 `position_hash_after_move(mv)` 的完整推演（数量极少）；
          4. 命中历史 → 该点置 False。
         **不许**用「只有提子才可能违反 PSK」这种剪枝：提子与否与「是否复现历史染色」
        无关，P2.6a-1 已给出理论反例，至今未被证明或推翻。
         候选键必须是 **position-only** 口径。喂 `hash_after_move(mv)`（含行棋方 =
        SSK）会**静默**查不中历史，表现为「超级劫手被判合法」。

        ---- pass ----
        **本掩码没有 PASS 槽**（长度恒为 n*n），所以 pass 天然不进入 PSK 判定 ——
        这就是 TT 规则 6「禁的是重复棋、不是 pass」在这一层的落法，也正是
        简报要求「不要在这里写 `if mv == -1: continue`」的原因：那在长度 n*n 的掩码里
        是死代码。动作空间层（`legal_actions()` / MCTS 的候选表）要把 PASS 作为**永远
        合法**的动作显式加进去（见 P2.6a-2b-2）。

        ---- 状态变更收口 ----
        `_ensure_hash()` 收在**函数入口、缓存检查之前**。它可能触发
        `_adopt_as_new_game()` —— 那是一次状态变更（重置 `move_number` / `passes` /
        `_undo_stack` 并把 `_legal_cache` 置 None）。本方法被文档描述为只读且带缓存，
        绝不能在扫描中途发生这种变更，所以它必须排在扫描之前。

         **必须排在缓存检查之前**（顺序反了会拿到过期掩码）：`_adopt_as_new_game()`
        会失效缓存，所以「先缓存检查、后 `_ensure_hash()`」在外部换掉 `board` 数组之后
        会让第一次调用**直接返回属于旧盘面的掩码** —— 哈希已被重置、掩码还是旧的，
        那是最糟的组合（比单纯的过期掩码更难查）。当前顺序下，采纳必然把缓存清掉、
        紧接着的缓存检查必然不命中，于是掩码一定是在接管之后算出来的。

        结果缓存在 `_legal_cache`，由 `play()` / `undo()` / `reset()` /
        `_adopt_as_new_game()` 失效。
        """
        # 入口收口：可能触发 _adopt_as_new_game()（状态变更），必须在扫描开始前发生，
        # 也必须在缓存检查之前 —— 采纳会失效缓存，顺序反了就会返回属于旧盘面的过期掩码。
        self._ensure_hash()

        if self._legal_cache is not None:
            return self._legal_cache

        # 实际计算走哪条实现由**盘口大小**决定（见 `_vectorized_mask_worth_it`）：
        # 大盘口走向量化，小盘口走标量。本方法的 docstring 描述的是**规则语义**；
        # 实现在哪条路上、谁快谁慢，是实现细节。
        if self._vectorized_mask_worth_it():
            legal = self._legal_masks_vectorized()
        else:
            legal = self._legal_masks_reference()
        self._legal_cache = legal.copy()
        return legal

    def _vectorized_mask_worth_it(self) -> bool:
        """掩码该走向量化还是标量？**按盘口面积分派**，理由是实测出来的。

        两条实现的成本形状完全不同：

          - 标量（`_legal_masks_reference`）：成本**正比于空点数**。
            实测 9 路 81 点 0.056 ms、13 路 0.090 ms、19 路中局 179 点 0.257 ms。
          - 向量化（`_legal_masks_vectorized`）：成本**近乎固定**在 ~0.10 ms ——
            numpy 每个算子调用的固定开销约 1.5-2 µs，而那条实现一次要 ~50 个算子
            （补边 2 次 `full` + 1 次 `copyto`、四个方向各 2 次切片 + 1 次聚集 +
            3 次比较 + 2 次 `|=`、PSK 的 XOR/searchsorted/clip/比较/花式赋值、
            外加脱钩守卫的两次归约）。81 个点的工作量根本填不满这些调用开销。

        于是交叉点落在 13 路与 19 路之间：19 路向量化快 1.9 倍，小盘口标量快
        1.8~4.8 倍。阈值取 256 格（16 路及以上；仓库里实际只有 19 路触发）。

         **这不是「向量化总是更好」**：把一条 numpy 实现当唯一实现、只在大盘口上
        测过，是很常见的自欺。两条实现都被 `tests/test_go_vectorized_mask.py`
        在随机对弈的每一手上**逐位对拍**，所以分派阈值调整不会带来语义风险。
        """
        return self.board_size * self.board_size >= _VECTORIZED_MASK_MIN_CELLS

    def _legal_masks_reference(self):
        """**逐候选标量实现**，与 `_legal_masks_vectorized()` 逐位同义。

        双重身份：
          - **小盘口的生产路径**（见 `_vectorized_mask_worth_it`）；
          - **大盘口的语义 oracle** —— `tests/test_go_vectorized_mask.py` 在随机对弈的
            **每一手**上断言 `get_legal_moves()` 与本方法**逐位相同**。两条实现风格
            完全不同（一条逐点 Python + 查表，一条整盘 numpy 聚集），互为对照，
            任何一条 drifted 都不会被另一条的实现细节掩盖。

        保留它的理由与 P2.7a 保留 flood fill 版 `_group_has_liberty*` 完全一样。

        本方法与向量化版共享同一条不变量：
          「落点此刻是空点 -> 它必然落在每个相邻块的气里」
        所以「除落点外的气数」这一个整数就同时回答了非自杀（>0）与提子（==0）。
        **别在这里加新判据** —— 加了就得同步到向量化版，而向量化版靠
        `tests/test_go_vectorized_mask.py` 与随机局不变量兜底。
        """
        # 本方法只在**小盘口**当生产路径（见 _vectorized_mask_worth_it），
        #   同时是向量化那条路的语义 oracle（测试逐位对拍）。
        n = self.board_size
        color = self.current_player
        legal = (self.board == 0).reshape(-1)
        if legal.any():
            # 读路径用 **Python int 列表快照**，不用 numpy 数组：逐候选 4 邻域扫描里
            # `board[nr, nc] == 0` 会造 numpy 标量再取 __bool__，实测 19 路空盘一次
            # 掩码 2.53 ms → 0.26 ms（10x），而 tolist() 本身只要 0.003 ms。
            # 掩码是热路径（MCTS 每个展开节点、自对弈每手都要），这个便宜必须占。
            # 快照与 numpy 数组在本方法内**始终一致**：扫描过程不写盘，而
            # position_hash_after_move() 只读盘面（P2.7a 起它连临时落子都没有了）。
            board = self.board.tolist()
            # 局部绑定：热循环里逐候选调用，属性查找与 _ensure_hash 的重复调用都省掉。
            # PSK 历史集合与 position 键在整轮扫描里不变（扫描不写盘、不换行棋方），
            # 所以 `cand in counts` 与 `_would_repeat(cand)` **完全等价**。
            counts = self._pos_hash_counts
            pos_key = self._pos_zobrist
            # P2.7a：气的查询走增量表（O(1)），不再对每个邻块做一次 flood fill。
            # `_ensure_groups()` 排在最前：adopt 之后表可能是失效的。
            # `_gid.tolist()` 一次（19 路 0.003 ms）换掉内层成千上万次 numpy
            # 标量构造 —— 与上面 `board.tolist()` 同一个理由。
            self._ensure_groups()
            gids = self._gid.tolist()
            groups = self._groups
            excl = self._libs_excluding_count
            zkey = _zobrist_key

            for i in np.flatnonzero(legal).tolist():
                r, c = divmod(i, n)
                # ---- 2. 禁自杀 + 提子判据：一次邻域扫描同时得到两件事 ----
                capture = False
                liberty = False
                for dr, dc in _NB4:
                    nr = r + dr
                    nc = c + dc
                    if nr < 0 or nr >= n or nc < 0 or nc >= n:
                        continue
                    v = board[nr][nc]
                    if v == 0:
                        liberty = True                  # 落点自身的气
                    else:
                        # 落点此刻是空点 -> 它必然在这个邻块的气里，于是
                        # 「除落点外的气数」一个整数就同时回答己方（非自杀）
                        # 与敌方（提子）两个问题。
                        g = gids[nr][nc]
                        if g < 0:
                            raise _groups_desync_error(nr, nc)
                        rest = excl(groups[g][1], i)
                        if v == color:
                            if rest > 0:
                                liberty = True
                        elif rest == 0:
                            capture = True              # -> 提子
                if not capture and not liberty:
                    legal[i] = False
                    continue

                # ---- 3. PSK（两段式；必须在自杀判定之后，见本方法 docstring）----
                if capture:
                    cand = self.position_hash_after_move(i)
                else:
                    cand = pos_key ^ zkey(r, c, color)
                if cand in counts:
                    legal[i] = False
        return legal

    def _legal_masks_vectorized(self):
        """**向量化实现（生产路径）** —— 整盘 numpy，一次算完所有候选点。

        语义与 `_legal_masks_reference()`（标量 oracle）**逐位相同**，由
        `tests/test_go_vectorized_mask.py` 逐步对拍钉住。这里只讲「怎么算」。

        ---- 结构判据（禁自杀 + 提子）整盘化 ----
        标量版对每个空点做一次 4 邻域扫描；这里改成「对每个方向做一次整盘比较」：
        用一个 **1 格补边**的 (n+2, n+2) 数组把越界邻居纳入运算 ——
          - board 补 **2**（既不是 0 也不是 ±1）；
          - gid 补**哨兵号 n*n**；
        于是越界邻居对三个判据都零贡献，不需要任何越界分支。
        哨兵槽的气数恒为 0，于是它的「除落点外的气数」= -1，既不 >0 也不 ==0。
         **空点也映射到哨兵槽**，且这一步是**显式**的（`np.copyto(..., where=)`）：
        空点的 gid 是 -1，而 numpy 的 -1 索引会**绕到数组末尾** —— 末尾恰好也是哨兵槽，
        值同样是 0，所以「碰巧对」。**不许依赖这个巧合**，显式换掉更便宜也更清楚。

        气数靠**一次聚集**拿到：`rest = _lib_count[shifted_gid] - 1`。
        `_lib_count` 由 `play()` / `undo()` 增量维护（与 `_groups` 同步），
        所以这里没有任何 Python 层的逐点循环。

        ---- PSK 整盘化 ----
        不提子的候选键是 `pos_key ^ zkey(r, c, color)`，整盘一次 XOR 算完；
        「命中历史」用 **排序 + searchsorted**（历史是 uint64 键的 dict，
        一次 mask 调用里历史不变，所以每轮排序一次即可）。
        提子的候选才逐个走 `position_hash_after_move()` 的完整推演 —— 数量极少
        （中盘通常 0~3 个），保留 Python 循环是划算的。

        ---- 脱钩守卫 ----
        表与盘面脱钩（就地改写 board 却没 resync）时，标量版会抛
        `_groups_desync_error`；这里若不查就会**静默算错**（哨兵槽让 -1 看起来
        像空点）。所以先花两次归约确认「表里的空点数 == 盘面空点数」，
        不等就抛同一个错 —— 保住「失败方式大声」这条性质。
        """
        n = self.board_size
        n2 = n * n
        color = self.current_player
        opponent = -color
        self._ensure_groups()

        board = self.board
        is_empty = (board == 0)

        # ---- 脱钩守卫：逐点比较「有块号」与「是棋子」，精确、不留后门 ----
        # 这里**必须逐点比**，不能比「空点数 == gid<0 数」那种计数代理：
        #   一次「石头 -> 空」加一次「空 -> 石头」的成对改写会让两个计数**都保持
        #   不变**，于是计数代理放行、而标量实现会抛 —— 两条路径对同一个契约违反
        #   给出不同答案（实测 9 路 30 手后成对改写：向量化静默返回掩码，标量抛）。
        # 代价：一次 `!=` + 一次 `any`（19 路 ~3 µs，占掩码 138 µs 的 2%）。
        mismatch = (self._gid >= 0) != ~is_empty
        if mismatch.any():
            bad = np.argwhere(mismatch)
            raise _groups_desync_error(int(bad[0][0]), int(bad[0][1]))

        # ---- 补边 ----
        # 承重的性质其实只有一条：**哨兵号 n*n 是 `_lib_count` 的合法下标**
        # （该数组长度 n*n+1），于是 `lib_count[哨兵]` 恒为 0，而越界邻居与空点
        # 都被映射到它。至于「气数 0 -> rest = -1 -> 既不 >0 也不 ==0」——
        # 那条推理**用不上**：`rest` 只在 `(shb == color)` / `(shb == opponent)`
        # 的分支里被读，而哨兵格子的 `shb` 恒为 2（补边）或 0（空点），两个分支都进不去。
        # 别照着「rest = -1 所以安全」去简化这两个判断。
        bp = np.full((n + 2, n + 2), 2, dtype=np.int8)
        bp[1:-1, 1:-1] = board
        gp = np.full((n + 2, n + 2), n2, dtype=np.int32)
        # 空点的 gid 是 -1，而 numpy 的 -1 索引会绕到数组末尾 —— 末尾恰好也是哨兵槽，
        # 值同样是 0，所以「不换也对」。仍然显式换掉：这条正确性不该建立在
        # 「负索引绕回到我们想要的那一格」这种巧合上。
        np.copyto(gp[1:-1, 1:-1], self._gid, where=self._gid >= 0)
        lib_count = self._lib_count

        # ---- 四个方向各一次整盘比较 ----
        liberty = np.zeros((n, n), dtype=bool)
        capture = np.zeros((n, n), dtype=bool)
        for dr, dc in _NB4:
            shb = bp[1 + dr:1 + dr + n, 1 + dc:1 + dc + n]
            shg = gp[1 + dr:1 + dr + n, 1 + dc:1 + dc + n]
            rest = lib_count[shg] - 1          # 「除落点外的气数」
            liberty |= (shb == 0) | ((shb == color) & (rest > 0))
            capture |= (shb == opponent) & (rest == 0)

        legal = is_empty & (liberty | capture)
        flat = legal.reshape(-1)
        idx = np.flatnonzero(flat)
        if idx.size:
            # ---- PSK（TT 规则 6）----
            cap_flat = capture.reshape(-1)
            plain = idx[~cap_flat[idx]]         # 不提子的候选：纯算术
            if plain.size:
                cand = np.uint64(self._pos_zobrist) ^ _zkey_array(n, color)[plain]
                hist = self._sorted_history_keys()   # 已有序
                if hist.size:
                    pos = np.searchsorted(hist, cand)
                    np.clip(pos, 0, hist.size - 1, out=pos)
                    flat[plain[hist[pos] == cand]] = False
            for i in idx[cap_flat[idx]].tolist():   # 提子的候选：完整推演（极少）
                if self._would_repeat(self.position_hash_after_move(i)):
                    flat[i] = False
        return legal.reshape(-1)

    # ---- 动作空间（OpenSpiel 风格）------------------------------------------
    #
    # **三套编码并存，混用会静默出错 —— 动手前先读完这一段**
    #
    #   | 编码            | 取值                     | pass      | 谁在用                                   |
    #   |-----------------|--------------------------|-----------|------------------------------------------|
    #   | 棋盘方言        | 0 .. n*n-1               | **-1**    | `play()` / `move_history` / `undo_stack` |
    #   |                 |                          |           | `feature_planes` 的历史通道 / MCTS 的    |
    #   |                 |                          |           | `path_moves` / webui 的 `PASS = -1`       |
    #   | 动作空间（本段）| 0 .. n*n-1，**外加 n*n** | **n*n**   | `PASS` / `num_actions()` /               |
    #   |                 |                          |           | `legal_actions()` / `is_legal()` /       |
    #   |                 |                          |           | MCTS 的树内编码（`n_actions - 1`）       |
    #   | 掩码            | 长度恒为 n*n 的 bool 数组 | **无槽位**| `get_legal_moves()` / 通道 8             |
    #
    # 三个必然踩到的坑，全部**由结构保证**而不是靠调用方记得：
    #   - `is_legal(-1)` → **False**（-1 在动作空间里越界），而 `play(-1)` → **True**（合法的
    #     pass）。两者**不可比**，不要拿 `is_legal(x)` 的结果去预判 `play(x)`；
    #   - `is_legal(PASS)` → **True**，而 `play(PASS)` → **False**（n*n 越界，pass 在
    #     `play()` 里是 -1）。要落一个动作必须先换算：`play(-1 if a == PASS else a)`；
    #   - `legal_actions()` 里的 PASS 是**无条件追加**的，不查 PSK（理由见下）。
    #
    # 为什么动作空间要把 PASS 放进编号里：这是 OpenSpiel 的约定（`num_actions()` 覆盖
    # 全部动作，策略网络的输出维度因此是 n*n+1，掩码类接口不需要为 pass 开后门），
    # 本仓库的 MCTS 早就按这个约定写死了 `n_actions = n*n+1`（见 `src/search/mcts.py`），
    # 本段只是把那套**已经存在但只存在于调用点里**的约定收进引擎，给出唯一名字与
    # 换算函数。它**没有**改变任何既有调用点的行为。

    def is_legal(self, action: int) -> bool:
        """单个动作是否合法 —— **单点判定，绝不物化全掩码**。

        判据与 `get_legal_moves()` 掩码**逐条同源、同一顺序**（空点 / 禁自杀 / PSK，
        见掩码 docstring 的等价变形与两段式），所以对任意 `0 <= action < n*n`：
        `is_legal(a) == bool(get_legal_moves()[a])`。掩码是合法点集合的**唯一**真相源，
        本方法是它对单个点的投影（O(1) 级邻域扫描 + 至多一次提子推演），
        逐点对拍由 `tests/test_go_action_api.py::test_is_legal_matches_mask` 钉住。

         **上面那条等价是有前提的，前提就是类 docstring 的「局面状态字段的读写
        契约」**：**就地改写 `board.board` 之后必须调 `resync_hash()`**。
        `_ensure_hash()` 只侦测「board **数组对象**被换掉」与「current_player 被改写」
        两种脱钩，**察觉不到就地改写**，于是增量哈希仍属于旧盘面：带缓存的
        `get_legal_moves()` / `legal_actions()`（旧掩码）与现算的 `is_legal`（新盘面）
        可能给出不同答案 —— 而**此时 `is_legal` 才是对的那个**（它直接读 `self.board`）。
        所以看到两者不一致时，先查有没有漏 `resync_hash()`，别急着判 `is_legal` 有 bug。
        本方法的 docstring 刻意把这条写在这里而不是只放在 `_ensure_hash` 里：
        契约的**受益方**是这里那条等价声明。

        边界：
          - `action == PASS` → **True**（结构保证；理由见 `legal_actions` 的 段）；
          - `action` 越界（含 `-1` 与 `>= num_actions()`）→ **False**，**不抛**。
            这是「问一个非法编号合不合法」的答案，与 `action_to_coord` 的「把非法编号
            换算成坐标」不同 —— 后者才抛。
          - 占点 → False（不落任何子）。

         **绝不写成 `return bool(self.get_legal_moves()[action])`**：那会把 `is_legal`
          退化成「每次调用都物化整张 n*n 掩码」，单点 O(1) 的 API 变成 O(n²)，
          在按候选调用的场景（UI 逐点问、rollout 采样）上是数量级的差别。
          `tests/test_go_action_api.py::test_is_legal_does_not_materialize_the_mask`
          用一个「被调用就抛异常」的 `get_legal_moves` 桩把这条钉死。

        **成本**：与盘面**面积无关**，也**与邻块大小无关**（P2.7a 起）：
        ≤4 次查表（`len(libs) - (落点在不在里面)`）+ 至多一次提子推演，
        全部与 n² 和块的大小无关。
        实测 19 路随机自对弈中盘（180 手后、179 个合法点）：
        一次**冷**掩码 0.14 ms（19 路走向量化那条路，见 `_vectorized_mask_worth_it`），
        而本方法逐点判定 ≈ 5.0 µs/点 —— 约 1/28。
        （P2.7a 之前这里是「≤4 个邻块各一次带早退的 flood fill」，19 路 23 µs/点、
        冷掩码 0.66 ms；增量棋块/气表把两者都换成了查表。）
         别拿「掩码有缓存时按位取值只要 0.5 µs」来比：那不是本方法的工作量。
        本方法**不读** `_legal_cache`：复用缓存当然更快，但那样「绝不物化全掩码」
        这条保证就只在缓存冷时成立（依赖调用顺序），而本方法的成本模型要的是
        「与 n² 无关」这个无条件性质。 这条性质有个前提：表在 adopt 之后是失效的，
        第一次调用要付一次 O(n²) 重建（19 路 0.7 ms，正常对局**每局一次**）——
        那次重建由 `_ensure_hash()` 触发的采纳一并决定，不在本方法的 O(1) 承诺之内，
        因为它属于「换盘面」这个显式动作，而不是「问一个点」。
         同一节开头那句「就地改写 board 后 `is_legal` 才是对的那个」在本表之后要补
        一个前提：违反契约现在会**抛** `RuntimeError`（`_groups_desync_error`）而不是
        给答案 —— 查表需要块号，而陈旧表里没有。修法不变：`resync_hash()`。

         **`-1` 在动作空间里越界**，所以 `is_legal(-1) is False`；而 `play(-1)`
          是**合法**的 pass（棋盘方言）。两者**不可比**，别拿本方法的返回值去预判
          `play()` 的返回值 —— `is_legal(PASS)` 为真而 `play(PASS)` 也为假正是同一个
          道理（pass 在 `play()` 里是 -1）。落子请先换算：
          `play(-1 if a == self.PASS else a)`。

        只读，但入口同样过 `_ensure_hash()`：PSK 判定读的是重复局面历史，
        历史若属于别的盘面，命中判定毫无意义（这与掩码的契约完全一致）。
        """
        n = self.board_size
        self._ensure_hash()
        if action == self.PASS:
            return True
        if action < 0 or action >= n * n:
            return False
        r, c = divmod(action, n)
        color = self.current_player
        if self.board[r, c] != 0:
            return False
        # 判据与掩码逐字同源（get_legal_moves docstring 的「自杀判定的等价变形」）：
        # 落点落子前是空点 -> 它必然落在每个相邻块的气里，于是「除落点外还有没有气」
        # 一个布尔同时回答「己方合并后有气吗」与「敌块是不是被打吃」。
        # 这里**不**取 tolist() 快照：单点判定只读 ≤4 个邻点、≤4 个块记录，
        # 整盘快照是 O(n²) 的无用拷贝（掩码需要它是因为要扫全盘）。
        # `_gid` 同理：只逐点索引 4 次，numpy 标量的那点开销远小于一次 O(n²) 拷贝。
        # **与掩码的差异是有意的取舍，不是等价，也不是漏改**：掩码走
        # `self.board.tolist()` 是因为它逐候选扫全盘 n*n 次邻域，那里 numpy 标量
        # 每次比较都要造一个标量再取 __bool__，实测 19 路空盘一次掩码
        # 2.53 ms → 0.26 ms（10x，见掩码 docstring）。本方法每点只碰 ≤4 个邻点，
        # 一次 tolist() 的 O(n²) 拷贝**远超**那点省下来的开销，而本方法对外承诺的
        # 是「与 n² 无关」（见上文成本段）—— 换成 tolist() 会把这个无条件性质悄悄
        # 变成 O(n²)。正确性两边一致（`board[nr, nc] == 0` 对 Python int 与
        # np.int8 同义，查表也只做整数比较），所以**别顺手「对齐」**。
        # P2.7a：气的查询走增量表（O(1) 查表，不做 flood fill）。
        # 「与 n² 无关」这条对外承诺**照样成立**：`_ensure_groups()` 只在表
        # 失效时才重建（adopt 之后，或撤销链被 record=False 打断之后），
        # 而重建是 O(n²) 但通常一局只发生一次；稳态下本方法只碰 <=4 个邻点。
        self._ensure_groups()
        groups = self._groups
        gid_of = self._gid
        capture = False
        liberty = False
        for dr, dc in _NB4:
            nr = r + dr
            nc = c + dc
            if nr < 0 or nr >= n or nc < 0 or nc >= n:
                continue
            v = int(self.board[nr, nc])
            if v == 0:
                liberty = True               # 落点自身的气
                continue
            g = int(gid_of[nr, nc])
            if g < 0:
                raise _groups_desync_error(nr, nc)
            rest = self._libs_excluding_count(groups[g][1], action)
            if v == color:
                if rest > 0:                 # 同色邻块除落点外还有气
                    liberty = True
            elif rest == 0:                  # 敌块的气全被落点占掉 -> 提子
                capture = True
        if not capture and not liberty:
            return False # 自杀（ 相对 TT 的有意偏离）
        # PSK（TT 规则 6），两段式与掩码相同：提子才走完整推演，不提子走纯算术。
        # 历史集合直接查 `_pos_hash_counts`（与掩码同一个理由，见 `_would_repeat` 的
        # docstring）：入口已过 `_ensure_hash()`，扫描期间不写盘也不换行棋方，
        # 所以两种写法完全等价。
        if capture:
            cand = self.position_hash_after_move(action)
        else:
            cand = self._pos_zobrist ^ _zobrist_key(r, c, color)
        return cand not in self._pos_hash_counts

    # ---- 连通块 / 气 -------------------------------------------------------
    #
    # 本节有**两套**棋块查询，别混用：
    #   - `_groups` / `_gid`（P2.7a 增量表）：**热路径**用这个，查气 O(1)；
    #   - `_neighbor_groups` / `_group_has_liberty*` / `_group_liberty_count`
    #     （flood fill）：**参考实现**，留给测试当 oracle，别再挂进热路径。
    # 踩过的坑：「惰性重建表」那版正是把热路径换成查表，却让每个候选
    # `clone()+play()` 都付一次 O(n²) 全盘重建（19 路 87 µs → 2080 µs），
    # 掩码也跟着从 0.66 ms 涨到 2.19 ms。教训（同一次失败尝试的完整记录）见
    # `.superpowers/sdd/2026-09-25-v21-roadmap/task-p2-7a-record.md`（原先引用的
    # `task-p2-7a-negative-result.md` 已不在库中）。

    # ---- 增量棋块/气表（P2.7a） -------------------------------------------
    #
    # 三件套，缺一不可：
    #   self._gid       (n,n) int32 数组，每点的块号；空点 = -1
    #   self._groups    {块号: (颜色, frozenset(气), frozenset(棋子))}
    #   self._group_undo 与 _undo_stack 同步的撤销记录栈
    #
    # **块号 = 该块里那颗「扫描到的第一个点」的扁平坐标**，因此块号天然唯一
    # （一个点同一时刻只属于一个块）且在表被重建后可能改变 —— 这没问题，
    # 因为表内从不留悬挂引用：撤销记录里的块号只活到它自己那次 undo，
    # 而任何重建都发生在 `_adopt_as_new_game()`，它会连 `_undo_stack` 一起清空。
    #
    # **值一律不可变**（tuple + frozenset）：`clone()` 因此只需 `dict(...)`
    # 浅拷贝；任何修改都换新元组（写时复制），共享者永远看不到变化。

    @property
    def to_play(self) -> int:
        """当前行棋方（1=黑, -1=白）。current_player 的只读别名，不新增真相源。"""
        return self.current_player

    @property
    def num_passes(self) -> int:
        """**连续** pass 计数（任何实着归零）。

        passes 的只读别名；字段名 passes 保留给 scripts/cli_play.py 与
        scripts/webui.py 等既有调用点。
        """
        return self.passes

    # ---- 落子 --------------------------------------------------------------

    def play(self, move: int, record: bool = True) -> bool:
        """
        落子。move 为扁平坐标 (0..size*size-1)，或 -1 表示 pass。
        返回是否成功（非法落子返回 False 且不改变状态）。

        record=True（默认）时把撤销信息压入 _undo_stack，可用 undo() 撤销
        本次落子（含提子恢复 / `ko_point` / pass 计数 / 历史 / 执子方 / 两套 Zobrist 键
        （通用指纹 + 重复判定用的 position 键）/ 重复局面历史 / 落子数）。

        ---- 判定：与 `get_legal_moves()` 掩码**同一套**（P2.6a-2c 起）----
        拒的只有三类，判据、顺序、用的键都与掩码逐条一致：
          1. **占点** / **越界**（含 `move < -1`）；
          2. **禁自杀**（ 相对 TT 的有意偏离）：落子后己方块无气且未提子；
          3. **位置超级劫（PSK）** = TT 规则 6：`position_hash_after_move(move)`
             命中重复局面历史。
        **顺序与掩码相同：先结构（1、2）后 PSK（3）。** 所以对**任意** `move ∈ [0, n*n]`
        本方法与 `bool(get_legal_moves()[move])` 必然同答案；逐点对拍由
        `tests/test_go_rules_legality.py::test_play_and_mask_agree_on_every_move` 钉住。
         **没有第四条**：`ko_point` 不参与判罚（见类 docstring）。曾经存在的
        `if move == self.ko_point: return False` **不是 TT 规则**（TT 规则 6 全文只有
        「doesn't repeat an earlier grid coloring」，没有任何 ko-capture 从句），已删除 ——
        它比掩码更严，会让「多子提子形成的劫」的立即回提「掩码放行、本方法拒绝」
        （实测 1.2% 的取点）。 **只删它是不够的**：本方法当时也不查 PSK，删掉之后会
        反向变宽松、连经典单子劫的立即回提都放行。补上的 PSK 检查与那条劫禁**必须同进同退**。

        **pass（`move == -1`）恒合法** —— 它在 PSK 判定**之前**就 return 了。豁免必须是
        显式的：pass 不改变染色，`position_hash_after_move(-1)` 恒等于当前键，而当前键
        必然已在历史里，查下去恒为「重复」。TT 规则 6 禁的是重复**棋**，不是 pass；
        终局由两次连续 pass 表达（`is_terminal()`）。

         **本方法说棋盘方言（pass = -1），不是动作空间**（那里 pass = `PASS` = n*n）。
        `play(PASS)` 越界返回 False，`is_legal(-1)` 也是 False 而 `play(-1)` 是 True ——
        落子一个动作编号前必须换算 `play(-1 if a == self.PASS else a)`，
        见模块头「动作空间」段。

        判定失败时**不改变任何状态**（PSK 那一支的试落子已还原）。
        """
        n = self.board_size
        self._ensure_hash()
        if move == -1:
            # pass
            if record:
                # pass 不改盘面，所以第 6 位（表记录）是 None；第 7 位照记，
                # 让 undo() 能对「这条记录是不是可信」用同一把尺子量所有条目。
                self._undo_stack.append(
                    (-1, None, self.ko_point, self.passes, self.current_player,
                     None, self._unrecorded_seq))
            self.passes += 1
            self.ko_point = -1
            self.move_history.append(-1)
            self.move_number += 1
            self._commit_position(self.current_player, -1, None)
            self.current_player = -self.current_player
            self._legal_cache = None
            return True

        if move < 0 or move >= n * n:
            return False
        r, c = divmod(move, n)
        if self.board[r, c] != 0:
            return False

        color = self.current_player

        # ---- 结构判定：全走增量表，零 flood fill、**零试落子**（P2.7a）----
        #
        # 落点此刻是**空点**，因此它必然落在每个相邻块的气里 —— 这就是掩码
        # docstring「自杀判定的等价变形」那条不变式。于是一次 4 邻域扫描同时得到：
        #   own_gids  待合并的同色邻块
        #   cap_gids  唯一的气就是落点的敌块 -> 本手提掉它们
        #   liberty   落子后己方块除落点外还有气
        # `_ensure_groups()` 排在最前：表失效（adopt 之后）必须先备好，
        # 否则每个候选都要付一次全盘重建 —— 那正是惰性重建版的致命处。
        self._ensure_groups()
        own_gids = []
        cap_gids = []
        seen_gids = set()
        liberty = False
        for dr, dc in _NB4:
            nr = r + dr
            nc = c + dc
            if nr < 0 or nr >= n or nc < 0 or nc >= n:
                continue
            v = int(self.board[nr, nc])
            if v == 0:
                liberty = True              # 落点自身的气
                continue
            g = int(self._gid[nr, nc])
            if g < 0:
                raise _groups_desync_error(nr, nc)
            if g in seen_gids:              # 同一块可能被多个邻点触及，必须去重
                continue
            seen_gids.add(g)
            rest = self._libs_excluding_count(self._groups[g][1], move)
            if v == color:
                own_gids.append(g)
                if rest > 0:              # 除落点外还有气 -> 合并后己方有气
                    liberty = True
            elif rest == 0:                # 敌块的气全被落点占掉 -> 提子
                cap_gids.append(g)
        # 检查自身是否还有气（禁自杀）
        if not cap_gids and not liberty:
            return False

        # 位置超级劫（TT 规则 6 = TT 规则的全文；与 get_legal_moves() **同一判据、同一键**）。
        # 必须排在上面那批结构检查**之后**：`psk` 的历史只有「每一手成功落子之后」的
        #   染色，这一手还不算数；反过来，先判 PSK 就得为一个注定被拒的着法走完整的
        #   提子推演。与掩码「先禁自杀、再判 PSK」是同一条理由。
        # 此刻盘面是**本手之前**的（结构判定已全部走表，一个子都没落），
        #   这正是 `position_hash_after_move()` 唯一允许的前置状态 ——
        #   P2.7a 之前这里是靠「落子 -> 判提子 -> 把子拿掉 -> 推演 -> 再放回去」
        #   的手工 dance 达成的，现在那套 dance 整个删掉了。
        # 两段式与掩码**逐字同源**（掩码 docstring 的「PSK 的两段式」）：
        # 不提子的候选走**纯算术** —— 候选染色 = 落点从「空」变「己方子」，
        # 不提子就没有别的染色变化，而 position 键只含棋盘染色，于是
        # `position_hash() ^ zkey(r, c, color)` 就是候选键，**连推演都不用调**。
        # 提子的候选才走 `position_hash_after_move()` 的完整推演。
        # 判据用 `cap_gids`（结构判定顺手算出来的）而不是「盘面上提没提子」：
        #   此刻盘面还没改，两者同义，而前者白拿。
        # 实测（P2.7b）: 19 路一次 `position_hash_after_move` 2.0 µs，占
        # `clone+play+undo`（32.2 µs）的 6% —— 不大，但这是**每候选**都付的钱。
        if cap_gids:
            cand = self.position_hash_after_move(move)
        else:
            cand = self._pos_zobrist ^ _zobrist_key(r, c, color)
        if self._would_repeat(cand):
            return False        # 盘面自始至终未改，无需还原

        # 到这里才真正改盘：落子 + 提子
        self.board[r, c] = color
        captured = []
        for g in cap_gids:
            for flat in self._groups[g][2]:
                cr, cc = divmod(flat, n)
                captured.append((cr, cc))
                self.board[cr, cc] = 0
        # 增量维护棋块/气表（P2.7a）。必须在提子**已从盘上删掉**之后：新气要算给
        # 周围还活着的块，而被提点的块号在这里复位成 -1。
        group_record = self._update_groups_after_move(
            move, color, own_gids, cap_gids, seen_gids)

        # 压撤销信息（此时 ko/passes/player 尚未更新）。
        # 棋块表的撤销记录是**同一条记录里的第 6 个元素**，不是第二条栈 ——
        #   两条栈会错位（`record=False` 的着法只推其中一条），而这里两者
        #   由同一次 `if record:` 一起进出，结构上不可能错位。
        #   第 7 个元素是「此刻的未记录落子计数」：撤销时用它判断这条记录
        #   描述的还是不是当前表（见 undo()）。
        if record:
            self._undo_stack.append(
                (move, captured, self.ko_point, self.passes, self.current_player,
                 group_record, self._unrecorded_seq))
        else:
            # `record=False` 的着法没有撤销记录，而它**改变了盘面与表** ——
            # 于是撤销链上更早的那些记录从这一刻起全部失效。用单调计数标记，
            # 旧记录在弹出时会自己发现「我这一段里有过未记录落子」。
            # 这不是本表引入的限制：哈希那边同样要求「撤销 = 回退一手」，
            #   混用 record=False 与 undo 会让增量哈希与盘面脱钩。本表选择
            #   **作废重建**（表是纯派生物，重建永远正确），而不是留在错的状态。
            self._unrecorded_seq += 1

        # 打劫判定：提掉恰好 1 子，且落子子本身恰好只剩 1 气（即被提点）-> 形成劫
        if len(captured) == 1 and len(self._groups[move][1]) == 1:
            self.ko_point = captured[0][0] * n + captured[0][1]
        else:
            self.ko_point = -1

        self.passes = 0
        self.move_history.append(move)
        self.move_number += 1
        self._commit_position(color, move, captured)
        self.current_player = -self.current_player
        self._legal_cache = None
        return True

    def apply_action(self, action: int, record: bool = True) -> bool:
        """落子一个**动作空间编号** —— 动作空间的落子入口，落子请用本方法。

        动作空间里 pass = `PASS`（= n*n），而 `play()` 的棋盘方言里 pass = -1。
        两套编号并存，于是每个消费者都得自己写一遍
        `play(-1 if a == board.PASS else a)`；漏掉 `a == PASS` 那一支的后果是
        **`play(n*n)` 返回 False**（越界）——「想 pass 却什么都没发生」，
        静默地少一手。所以本方法把那处换算收进**一处**，`play()` 保持只说
        棋盘方言。

        `mcts.py` 里原本有 **5 处**同样的换算（其中 4 处是复制粘贴），全部改走本方法。

        边界与 `play()` 一致（**不抛**）：
          - `action == PASS` → 落一个 pass（恒成功）；
          - `action` 越界（含棋盘方言的 -1 与 `>= num_actions()`）→ False；
          - 其余 → `play(action)`，返回是否成功（占点 / 自杀 / PSK 重复 → False）。
        """
        if action == self.PASS:
            return self.play(-1, record=record)
        if action < 0 or action >= self.PASS:     # PASS == board_size ** 2
            return False
        return self.play(action, record=record)

    def undo(self) -> bool:
        """撤销最近一次成功 play（须 play(record=True)）。

        完整恢复：棋盘子与被提子、`ko_point`（只读信息位）、pass 计数、着法历史、执子方、
        落子数、两套 Zobrist 键（通用指纹 + 重复判定用的 position 键）、
        重复局面历史（含出现次数）。
        返回是否成功（栈空返回 False）。

        入口同样先过 `_ensure_hash()`：若盘面/行棋方已被外部改写，接管会连带清空
        属于旧局的撤销栈，于是这里返回 False —— 而不是拿旧局的着法去恢复一颗
        新盘上不存在的棋子。
        """
        self._ensure_hash()
        if not self._undo_stack:
            return False
        (move, captured, ko, passes, player,
         group_record, unrecorded_at) = self._undo_stack.pop()
        n = self.board_size
        if move != -1:
            r, c = divmod(move, n)
            self.board[r, c] = 0
            if captured:
                cap_color = -player  # 被提子为落子方对手
                for (cr, cc) in captured:
                    self.board[cr, cc] = cap_color
            # 棋块/气表回滚（P2.7a）：只对**实着**回滚（pass 没改盘面，
            # 它的记录里也没有表的部分）。
            # 可信性判据：`play(record=False)` 打断过撤销链时，这条记录
            #   描述的已经不是当前表，回滚它会把表恢复到从未存在过的状态。
            #   那就作废等重建 —— 表是盘面的纯派生物，重建永远正确。
            if unrecorded_at == self._unrecorded_seq:
                self._restore_groups_after_move(group_record)
            else:
                self._groups_valid = False
        self.move_history.pop()
        self.ko_point = ko
        self.passes = passes
        self.move_number -= 1
        self.current_player = player
        self._rollback_position(player, move, captured)
        self._legal_cache = None
        return True

    # ---- 终局与计分 --------------------------------------------------------

    def is_terminal(self, max_moves: int = None) -> bool:
        """终局判定：连续两次 pass（对局认输），或达到 move 上限。

         **重复局面不是终局条件**：Tromp-Taylor 规则 6/8 下「重复」是**非法手**
        （PSK 已于 P2.6a-2b-1 接入 `get_legal_moves()`、于 P2.6a-2c 接入 `play()`），
        终局只由两次连续 pass 表达。本方法不查重复历史，不要在这里加。

        max_moves 为 None 时取 2 * board_size ** 2 —— 沿用仓库既有约定
        （tests/test_go_rules.py 随机对弈的步数上限、light_rollout 的
        max_steps 都是 n*n*2），因此取这个默认值不会改变任何既有调用点的行为；
        传参可让调用方按自己的对局长度约定覆盖。
        """
        if self.num_passes >= 2:
            return True
        if max_moves is None:
            max_moves = 2 * self.board_size * self.board_size
        return self.move_number >= max_moves

    def is_game_over(self) -> bool:
        """[保留] is_terminal() 的别名，维持既有调用点可用
        （tests/test_go_rules.py 在用）。新代码请用 is_terminal()，它多了
        move 上限且允许传上限。"""
        return self.is_terminal()
