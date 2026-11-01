"""哈希与重复判定层（P1-2 自 src/game/go_rules.py 原样搬入，方法体逐字未改）。

``_HashingMixin`` 不单独使用：由 go.board.GoBoard 组装。``hash``/``position_hash``
的 docstring 被测试锁定，勿改措辞。
"""

import numpy as np

from src.game.go.coords import _NB4
from src.game.go.groups import _groups_desync_error
from src.game.go.zobrist import _ZOBRIST_TO_PLAY, _ZOBRIST_TO_PLAY_XOR, _zobrist_key


class _HashingMixin:
    """_board_coloring_xor ... _rollback_position 的宿主 mixin。"""

    def _board_coloring_xor(self) -> int:
        """仅棋盘染色的 Zobrist 异或（不含行棋方项）—— position 键的计算核心。

        空点无项：空 = 该点的黑/白钥匙都不异或上去。
        """
        h = 0
        board = self.board
        rows, cols = np.nonzero(board)
        for r, c in zip(rows.tolist(), cols.tolist()):
            h ^= _zobrist_key(r, c, int(board[r, c]))
        return h

    def _hash_from_board(self) -> int:
        """按盘面全量重算**通用指纹**（棋盘 + 行棋方）。

        只在重置 / 侦测到哈希与盘面脱钩时用；正常落子走增量，不做全盘重算。

         前提：board 的取值只可能是 -1/0/1（本类只写这三个值），因此 `_zobrist_key`
        里用 `color > 0` 判黑在这里是等价的。若将来同一个数组里要放别的非零取值
        （例如死活 / 气紧之类的辅助标记），**这里会静默把它们按白子算进哈希** ——
        那时必须改成按取值分派钥匙，而不是继续沿用 `> 0`。
        """
        return self._board_coloring_xor() ^ _ZOBRIST_TO_PLAY[0 if self.current_player > 0 else 1]

    def _position_hash_from_board(self) -> int:
        """按盘面全量重算 **position 键**（仅棋盘染色，不含行棋方）。

        重复判定专用的那把；与 `_hash_from_board()` 的差别就是那一项行棋方。
        """
        return self._board_coloring_xor()

    def _adopt_as_new_game(self) -> None:
        """把当前盘面 + 行棋方**采纳**为「从此刻开局的一局新对局」。唯一实现。

        这是「外部盘面接管」的唯一入口，三处共用同一个函数（所以三条路径不可能长歪）：
          - `reset()`：造完空盘后调用；
          - `_ensure_hash()`：侦测到 board 数组被换掉 / current_player 被改写时自动调用；
          - `resync_hash()`：调用方手搓盘面后的显式入口。

        **归零而不是沿用旧值**：来路不明的旧状态与新盘面之间没有任何因果关系，留着只会
        让「盘面 / 哈希 / 历史」三者互相矛盾。实测过的两种症状：字段拷贝路径上
        move_number 停在上一局的计数（却是 0），而「只改写 current_player」那一支
        （旧实现）只重算键、却保留旧历史，于是当前局面的键根本不是历史的键，
        谓词 `_would_repeat(position_hash())` 对「就是当前局面」的位置返回假。
         这里配的必须是 **position-only** 键：历史里存的是染色键（见 _commit_position），
        拿 `hash()`（含行棋方）去配这个谓词会对**任何**局面都返回假 —— 那就不再是
        「一个症状」，而是谓词静默失效、整条 PSK 判定失灵。
        反过来说也解释了为什么今天仍要重建历史：正因为键只看染色，单改 current_player
        已经影响不到它，上面那条症状如今只能由「陈旧 / 异源的历史」造成 —— 而那正是
        这里选择重建（而不是沿用旧历史）要挡的东西。
        宁可漏判重复，也绝不误禁合法着法。

        归零（**对局进度**，属于上一局）：
          passes = 0        连续 pass 计数
          move_number = 0   已落手数（含 pass）。刻意不从 move_history 派生：clone() 有意
                            不带 move_history（MCTS 叶子只要推演状态），派生会让子局归零。
          move_history = [] 落子扁平坐标序列，pass 记为 -1
          _undo_stack = []  撤销栈，每项 (move, captured|None, prev_ko, prev_passes,
                            prev_player)。必须一起清：栈里存的是上一局的着法，撤销它会把
                            上一局的子恢复到新盘上，并且回滚时会把刚重建的历史弹空。
          _legal_cache = None    盘面可能被换过，缓存的掩码属于旧盘面。
        保留（**局面描述**，调用方写了什么就是什么）：
          board、current_player、**ko_point**。ko_point 是「盘面 + 上一手」的性质而不是
          对局进度：它是「上一手是否形成简单劫」的信息位（见类 docstring），从该局面
          开新局时「上一手形成了简单劫」这件事照样成立，所以不能在这里清掉 ——
          light_rollout 显式拷贝 ko_point 要的就是这个语义。
           但要注意：历史被重建成 {当前局面} 之后，**提子之前那个染色不在历史里**，
          PSK 判不出那个回提点 —— 掩码与 `play()` 因此**一致地**放行它（两边同答案，
          不是分歧）。这是「绝不伪造父局历史」这条取舍的已知代价（宁可漏判重复），
          正常对局下历史完整，两者永远一致地拒它。

        重建：按盘面重算**两套**键，历史 = {当前染色的 position 键}（**绝不伪造父局历史**）。
        """
        self.passes = 0
        self.move_number = 0
        self.move_history = []
        self._undo_stack = []
        self._legal_cache = None
        # 棋块/气表（P2.7a）同样作废：这张表是**增量维护**的，旧表属于旧盘面。
        # 撤销记录**不存在第二条栈**：它就存放在 `_undo_stack` 的每一项里
        #   （第 6 个元素），而上面刚把 `_undo_stack` 清空，旧记录因此无处可寻、
        #   天然作废 —— 不需要第二处生命周期，也就不可能出现两条栈错位。
        self._groups = None
        self._gid = None
        self._gid_flat = None
        self._lib_count = None
        self._groups_valid = False
        self._unrecorded_seq = 0
        self._zobrist = self._hash_from_board()
        self._pos_zobrist = self._position_hash_from_board()
        self._zobrist_ref = self.board
        self._zobrist_player = self.current_player
        self._pos_hash_history = [self._pos_zobrist]
        self._pos_hash_counts = {self._pos_zobrist: 1}
        # 去重后历史键的**有序数组**（掩码向量化那段的批量查重靠它，见
        # `_sorted_history_keys`）。它是 `_pos_hash_counts` 的**派生缓存**：dict
        # 仍是唯一真相源（单键 `in` 判定仍走 dict）。
        # **只在本盘口真的走向量化时才维护**（见 `_commit_position`）：维护它
        #   要一次 `np.insert`，实测 ~10 µs/手（H=40~200 都一样，它按次数重分配），
        #   而小盘口走标量路径、压根不查这个数组 —— 白付。实测不条件化时
        #   9 路自对弈吞吐 8090 -> 5863 步/秒，正是这 13 µs/手。
        self._pos_sorted = np.array([self._pos_zobrist], dtype=np.uint64)

    def _ensure_hash(self) -> None:
        """O(1) 守卫：侦测「增量哈希与盘面/行棋方脱钩」，并把当前局面**接管成一局新局**。

        入口（与本 docstring 保持一致）：`play()` / `undo()` / `hash()` /
        `position_hash()` / `hash_after_move()` / `position_hash_after_move()` /
        `is_repetition()` / `_would_repeat()` / `get_legal_moves()` 全部先调它。

        `get_legal_moves()` 自 P2.6a-2b-1 起也是入口（它要查 PSK 历史）。它虽然是
        「只读且带缓存」的方法，但**必须**把本调用放在函数入口、且排在它的缓存检查
        **之前**：本方法可能触发 `_adopt_as_new_game()`，那是一次状态变更（重置
        `move_number` / `passes` / `_undo_stack` 并把 `_legal_cache` 置 None），绝不能
        发生在一次掩码扫描的中间；而正因为采纳会失效缓存，把调用放在缓存检查之后就会
        让「外部换掉 board 数组后的第一次 `get_legal_moves()`」直接返回属于**旧盘面**
        的过期掩码。

        两种脱钩的处置**完全相同**，都走 `_adopt_as_new_game()`（契约见其 docstring）：
          - board **数组对象**被整体换掉（如 light_rollout 的只读推演逐字段赋值）；
          - 只有 current_player 被直接改写。
        两者都按「以此局面为新局」处理：不保留来路不明的旧历史，也不保留旧的对局计数。
        （就地改写 board 元素、不换数组对象是察觉不到的 —— 那条路径必须由调用方
        显式 resync_hash()，见该方法。）
        """
        if self._zobrist_ref is self.board and self._zobrist_player == self.current_player:
            return
        self._adopt_as_new_game()

    def resync_hash(self) -> None:
        """把当前盘面与行棋方**采纳**为「从此刻开局的一局新对局」（显式入口）。

        外部直接手搓棋盘（测试夹具、导入外部局面、只读推演）后必须调用，否则增量
        哈希与盘面不一致。整体替换 board 数组的场景 `_ensure_hash()` 会自动采纳，
        本方法是给「就地改写」用的显式入口。

        语义与自动采纳**逐字段一致**（共用 `_adopt_as_new_game`）：move_number /
        passes / move_history / _undo_stack 归零，重复局面历史重建为 {当前局面}；
        ko_point 与盘面、行棋方一样按调用方写的保留。
        """
        self._adopt_as_new_game()

    def hash(self) -> int:
        """通用局面指纹（棋盘 + **行棋方**）的 Zobrist 哈希。

        返回 [0, 2**64) 的 Python int。语义稳定：盘面与行棋方相同 => 哈希相同，
        跨实例、跨进程逐位一致（固定种子 + 模块加载时预生成）。

         **不用于重复判定**。重复判定必须用 `position_hash()`（仅棋盘染色）。
        拿本方法去查重复历史 = SSK（situational superko），与 Tromp-Taylor /
        OpenSpiel 的 PSK 在「同一染色 + 异手方」的局面上分歧 —— 最小可见的一例是
        pass：染色不变、行棋方翻转，SSK 判它是新局面，PSK 判它重复同一染色。

        只读：不改盘面、行棋方、历史集合，也不失效合法性缓存。唯一可能的写入是
        按当前盘面重算**过期**的增量哈希缓存（见 _ensure_hash）。
        """
        self._ensure_hash()
        return self._zobrist

    def position_hash(self) -> int:
        """**重复判定专用**键：仅棋盘染色的 Zobrist 哈希（不含行棋方）。

        这就是 Tromp-Taylor / OpenSpiel 口径下的 position —— 棋盘涂色本身，
        既不含「轮到谁」，也不含历史着法。与 `hash()` 的差别就是那一项行棋方。

        与 `hash()` 的分工（写死，别用反）：
          - 重复判定（`_pos_hash_history` / `_pos_hash_counts` / `_would_repeat` /
            `is_repetition`）**只**用本方法及其增量版本 `position_hash_after_move()`；
          - `hash()` 是通用指纹（缓存键、诊断、对拍），需要区分「同形但轮到对方」。

        为什么必须两套：规则要求重复判定**不**区分行棋方，而通用指纹**要**区分。
        用错的后果 = SSK = 与 Tromp-Taylor 分歧（见 `hash()` 的 docstring）。

        返回 [0, 2**64) 的 Python int，跨实例 / 跨盘口 / 跨进程确定性：只由
        (行, 列, 颜色) 决定（空盘恒为 0）。

        只读：不改盘面、行棋方、历史集合，也不失效合法性缓存。
        """
        self._ensure_hash()
        return self._pos_zobrist

    def _forecast_delta(self, move: int) -> int:
        """只读推演一手棋对**棋盘染色**的哈希增量（落子点提子），不含行棋方翻转。

        **不改盘面、不改对局状态**（P2.7a）：提子探测走增量棋块/气表，既不临时落子
        也不写棋盘，所以本方法**可重入**（唯一可能的写入是 `_ensure_groups()` 惰性
        重建那张**纯派生**的表，见其 docstring）。move == -1（pass）返回 0：
        pass 不改变染色。

        对**非法**着法（占点 / 自杀 / 重复）返回值是未定义的，调用方须先过合法性检查。
        """
        if move == -1:
            return 0
        n = self.board_size
        r, c = divmod(move, n)
        color = self.current_player
        opponent = -color
        # P2.7a：提子探测走增量表，**全程不写盘**（旧实现要临时落子再还原）。
        # 判据与旧实现逐条同义：落点此刻是空点、必然在被提块的气里，
        # 所以「该块被提掉」⟺「它的气恰好只有落点这一个」。
        self._ensure_groups()
        groups = self._groups
        delta = 0
        seen_gids = set()
        for dr, dc in _NB4:
            nr = r + dr
            nc = c + dc
            if nr < 0 or nr >= n or nc < 0 or nc >= n:
                continue
            if int(self.board[nr, nc]) != opponent:
                continue
            g = int(self._gid[nr, nc])
            if g < 0:
                raise _groups_desync_error(nr, nc)
            if g in seen_gids:      # 同一块可能被多个邻点触及，必须去重
                continue            # （不去重会把该块的钥匙异或两次、抵消掉）
            seen_gids.add(g)
            _ocol, olibs, ostones = groups[g]
            if len(olibs) == 1 and move in olibs:
                # 整块提掉：必须遍历**整块**的棋子，只扫邻域是不够的
                # （惰性重建那版就错在这里，见负面结论笔记）。
                for flat in ostones:
                    delta ^= _zobrist_key(flat // n, flat % n, opponent)
        delta ^= _zobrist_key(r, c, color)
        return delta

    def hash_after_move(self, move: int) -> int:
        """只读推演：若现在下 move（-1 = pass），落子后**通用指纹**的值。不改任何状态。

        与 `position_hash_after_move()` 的差别就是行棋方那一项，所以
        **重复判定不要用本方法**（含行棋方 = SSK 的候选键）。PSK 合法性请用
        `position_hash_after_move()`。

        只对合法着法（含 pass）有定义；占点 / 自杀 / 重复局面（PSK）等非法落子语义未定义，
        调用方须先过合法性检查（`get_legal_moves()` 掩码或 `play()` 的返回值）。
        **不改盘面**（P2.7a：`_forecast_delta()` 不再临时落子），故可重入。
        """
        self._ensure_hash()
        return self._zobrist ^ _ZOBRIST_TO_PLAY_XOR ^ self._forecast_delta(move)

    def position_hash_after_move(self, move: int) -> int:
        """只读推演：若现在下 move（-1 = pass），落子后**position 键**（仅染色）。

        **算 PSK 候选键只能用本方法**：
            `board._would_repeat(board.position_hash_after_move(mv))`
        不可改用 `hash_after_move(mv)`（那是含行棋方的通用指纹 = SSK；喂进去会
        **静默**查不中历史，表现为「超级劫手被判合法」）。

        move == -1（pass）返回**当前**键：pass 不改变染色，因此「pass 之后的染色」
        必然已经在历史里，谓词会返回真。**调用方必须把 pass 排除在 PSK 判定之外**
        （Tromp-Taylor 规则 6 禁的是重复棋，不是 pass；终局由两次连续 pass 表达），
        否则任何 pass 都会被误判非法。
         两处豁免都已就位：`play()` 的 pass 分支在 PSK 判定**之前**就 return 了
        （P2.6a-2c）；`get_legal_moves()` 返回的掩码长度恒为 n*n、**没有 PASS 槽**，
        所以 pass 天然不进 PSK 判定。动作空间层（P2.6a-2b-2 的 `legal_actions()`、
        MCTS 的 `+ [n_actions - 1]` 候选表）负责把 PASS 作为**永远合法**的动作显式加回去
        —— 别在那里对 PASS 调本方法再查 `_would_repeat`，那会把 pass 全禁。
         不要为了「表达豁免」在 `get_legal_moves()` 里加 `if mv == -1: continue`
        —— 那个循环遍历的是 n*n 个点，`mv` 永远取不到 -1，是死代码。

        只对合法着法有定义；占点 / 自杀 / 重复局面（PSK）等非法落子语义未定义，调用方须先过
        合法性检查（`get_legal_moves()` 掩码或 `play()` 的返回值）。
        **不改盘面**（P2.7a：`_forecast_delta()` 不再临时落子，所以「盘面上已经放了子」
        这件事不再有任何技术后果）。但**语义**上仍要求传入的是「本手之前」的盘面 ——
        染色的定义就是如此。`get_legal_moves()` 的「先禁自杀、再判 PSK」顺序保留着，
        它保证推演发生在合法的候选上。
        """
        self._ensure_hash()
        return self._pos_zobrist ^ self._forecast_delta(move)

    def _would_repeat(self, candidate_pos_key: int) -> bool:
        """PSK 谓词：局面**染色**变成 candidate_pos_key 会不会命中历史。

        candidate 必须是 **position-only 键**（`position_hash()` /
        `position_hash_after_move()`）；传 `hash()` 的值几乎必然查不到，表现为
        「重复判定静默失效」。

        「历史」含初始空局面。**落子前**在候选键上问 —— 因为 play() 每次落子后
        都会把新染色的键追加进历史，落子后再自查必然为真。

        同样先过 `_ensure_hash()`：历史若属于另一个盘面，命中判定就毫无意义
        （O(1) 恒等比较，不在热路径上）。

        `get_legal_moves()` 在热路径上**不调本方法**，而是直接查 `_pos_hash_counts`
        —— 那里已经在函数入口调过一次 `_ensure_hash()`，且扫描过程不写盘、不换行棋方，
        所以两种写法完全等价。改那段代码时别把这个前提弄丢。

        `play()` **调本方法**（P2.6a-2c 起，它判 PSK），但只在结构检查全部通过之后调用，
        所以它不在热路径的「每个候选」位置上：失败的候选在占点 / 自杀那一步就返回了。
        """
        self._ensure_hash()
        return candidate_pos_key in self._pos_hash_counts

    def is_repetition(self) -> bool:
        """当前**染色**此前是否出现过 —— **不含本次落子**。

        历史记录的是「每一手落子之后」的染色（含初始空局面），所以当前染色的那
        一次出现总在集合里；真正要问的是「除本手之外当前染色此前是否出现过」，
        即该键的出现次数 > 1。undo() 之后当前局面回到父局，语义同样成立。

        注意 pass：pass 不改变染色，所以**任何一手 pass 之后本方法都为真**
        （该染色第二次出现）。这不是 bug，是 PSK 的定义；因此合法性判定必须把
        pass 排除在外（见 `position_hash_after_move()` 的 docstring）。
        """
        self._ensure_hash()
        return self._pos_hash_counts.get(self._pos_zobrist, 0) > 1

    def _board_delta(self, moved_by: int, move: int, captured) -> int:
        """一手棋对**棋盘染色**的哈希增量（落子点 + 提子），不含行棋方翻转。

        pass（move < 0）返回 0：染色没变。

        XOR 是对合运算 => 增量的逆就是它本身，所以「落子」与「撤销落子」用的是**同一条**
        表达式（而不是各存一份父哈希），两套键都能精确回到父局，且两处不可能写歪。
        通用指纹的增量 = 本增量 ^ 行棋方翻转项。
        """
        delta = 0
        if move >= 0:
            n = self.board_size
            r, c = divmod(move, n)
            delta ^= _zobrist_key(r, c, moved_by)
            for (cr, cc) in captured:
                delta ^= _zobrist_key(cr, cc, -moved_by)
        return delta

    def _commit_position(self, moved_by: int, move: int, captured) -> None:
        """增量更新**两套**键，并把新染色的键追加进历史（每次成功落子一次）。

        两套键共用同一条棋盘增量：通用指纹额外异或一次行棋方翻转项，position 键不异或。
        历史集合只收 position 键 —— 重复判定的键只有这一把。
        """
        delta = self._board_delta(moved_by, move, captured)
        self._zobrist ^= delta ^ _ZOBRIST_TO_PLAY_XOR
        self._pos_zobrist ^= delta
        self._zobrist_player = -moved_by
        h = self._pos_zobrist
        self._pos_hash_history.append(h)
        self._pos_hash_counts[h] = self._pos_hash_counts.get(h, 0) + 1
        # 有序数组只收**首次出现**的键（去重）：批量查重只问「在不在」，不问次数。
        # 已在里面就什么都不做 —— 这一步就是为什么下面 rollback 能无脑 np.delete。
        # 条件化维护：小盘口（标量掩码）不查它，别替它付 np.insert 的 ~10 µs。
        if self._vectorized_mask_worth_it():
            srt = self._pos_sorted
            if srt.size == 0:
                self._pos_sorted = np.array([h], dtype=np.uint64)
            else:
                pos = int(np.searchsorted(srt, np.uint64(h)))
                if pos >= srt.size or srt[pos] != h:
                    self._pos_sorted = np.insert(srt, pos, np.uint64(h))

    def _rollback_position(self, moved_by: int, move: int, captured) -> None:
        """回退**两套**键并把历史末尾那一项弹出（undo 一次）。

        注意必须按**出现次数**回退而不是 set.discard()：同一染色可能出现多次
        （例如实着 + 随后的 pass），直接 discard 会把更早那次出现也抹掉，于是
        「已经重复过」被误判成「没重复过」—— 一个静默放行 superko 的 bug。
        """
        # 离场局面（撤销前的当前局面）必须就是历史末项，否则哈希与历史已经脱钩
        leaving = self._pos_zobrist
        delta = self._board_delta(moved_by, move, captured)
        self._zobrist ^= delta ^ _ZOBRIST_TO_PLAY_XOR
        self._pos_zobrist ^= delta
        self._zobrist_player = moved_by
        last = self._pos_hash_history.pop()
        assert last == leaving, (
            f"哈希回退与历史不自洽: 历史末项 {last} != 离场局面 {leaving}")
        remaining = self._pos_hash_counts[last] - 1
        if remaining:
            self._pos_hash_counts[last] = remaining
        else:
            del self._pos_hash_counts[last]
            # 计数归零 = 这个染色在历史里不再存在 -> 从有序数组里删掉它。
            # （中途还有更早的一次出现时计数 > 0，数组里保留，正确。）
            # 条件化理由同 `_commit_position`。
            if self._vectorized_mask_worth_it():
                srt = self._pos_sorted
                pos = int(np.searchsorted(srt, np.uint64(last)))
                if pos < srt.size and srt[pos] == last:
                    self._pos_sorted = np.delete(srt, pos)
