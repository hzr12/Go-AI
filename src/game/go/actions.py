"""动作编解码层（P1-2 自 src/game/go_rules.py 原样搬入，方法体逐字未改）。

``_ActionsMixin`` 不单独使用：由 go.board.GoBoard 组装。
"""

import numpy as np


class _ActionsMixin:
    """num_actions / action_to_* / to_string / parse_move_str 的宿主 mixin。"""

    def num_actions(self) -> int:
        """动作空间大小 = `board_size * board_size + 1`（末位是 PASS）。

        与 `PASS` 同源（`num_actions() == PASS + 1`），所以「动作编号上界」永远
        不用在调用点各写一遍 `bs*bs + 1`（`MCTS.n_actions` / `inference.choose_move` /
        webui / rollout 都是同一份）。策略网络的输出维度也等于本值。
        """
        return self.board_size * self.board_size + 1

    def action_to_coord(self, action: int) -> tuple:
        """动作编号 → 棋盘坐标 `(r, c)`。**PASS 不是坐标**，对它抛 `ValueError`。

        只接受 `0 <= action < PASS`（即 `0 .. n*n-1`）。越界（含负数、`PASS`、
        `>= num_actions()`）一律 `ValueError` —— 这里**不**返回 `None`：
        返回 `None` 会让 `r, c = board.action_to_coord(a)` 抛一句
        「cannot unpack non-sequence」或者更糟的 NoneType 栈，调用方根本看不出
        自己漏了 `a == PASS` 的分支；显式异常把「pass 没有坐标」这件事说清楚。

        `PASS` 请走 `action_to_string()`，落子请走 `play(-1)`。
        """
        n = self.board_size
        if action < 0 or action >= n * n:
            raise ValueError(
                f"action={action} 不是落子动作：落子动作范围是 [0, {n * n})，"
                f"而 PASS={self.PASS}（=n*n）没有坐标。pass 用 action_to_string()"
                f"（返回 'pass'），落子用 play(-1)。")
        return divmod(action, n)

    def coord_to_action(self, r: int, c: int) -> int:
        """棋盘坐标 `(r, c)` → 动作编号 `r * board_size + c`。越界抛 `ValueError`。

        与 `action_to_coord` 严格互逆（`coord_to_action(*action_to_coord(a)) == a`
        对全部 `a < PASS` 成立）。编号用 `r * n + c` 而不是 SGF 的 `c * n + r`，
        与 `move_history` / `apply_symmetry_batch` / 掩码下标**同一套**；
        只有**文本**记法是 SGF 风格（列字母在前），见 `action_to_string`。
        """
        n = self.board_size
        if not (0 <= r < n and 0 <= c < n):
            raise ValueError(
                f"坐标 ({r}, {c}) 越界：{n} 路盘的合法坐标是 0..{n - 1}。")
        return r * n + c

    def action_to_string(self, action: int) -> str:
        """动作编号 → 文本记法。`PASS` → `'pass'`，落子 → **两字母** SGF 风格串。

        **记法只有一套，就是 `parse_move_str` 那一套**（先读它，别造第二套）：
        小写字母，**列字母在前、行字母在后**（SGF 约定），`'aa'` = (行 0, 列 0) = 角，
        `'ee'` = 天元。`action_to_string(a) == parse_move_str` 的逆，
        `string_to_action(action_to_string(a)) == a` 对全部合法 a 成立。

         **「小写字母」只在 `board_size <= 26` 时为真**：本实现按
        `chr(ord('a') + 索引)` 造字母（无查表，所以没有字母表可越界），而
        `__init__` 允许 `board_size` 到 `_ZOBRIST_STRIDE = 32`（Zobrist 坐标表的
        覆盖上限）—— 于是 27 路起越出 `a..z`：第 27..30 行/列落成 `{ | } ~`，
        31/32 路落成 `\x7f` / `\x80`（**连可打印都不是**，别拿去写 SGF 或 JSON）。
        **往返仍然成立**（`parse_move_str` 用的是同一套算术，两边同进同出，已实测
        26/27/30/31/32 路往返一致），所以这不是错误、只是用词要准确：别拿
        `s.isalpha()` / `s.islower()` 当落子串的合法性判据（判据用
        `string_to_action`），也别照着 `parse_move_str` 自己的 docstring
        （「统一用小写字母 a-s」）去推 26 以上的盘口。
        在用盘口（5/7/9/13/19）都远在 26 以内。

        越界（含 `-1`）抛 `ValueError`：`-1` **不是**动作空间的编码（见段首的表）。
        """
        if action == self.PASS:
            return "pass"
        n = self.board_size
        if action < 0 or action >= n * n:
            raise ValueError(
                f"action={action} 越界：合法动作是 [0, {n * n}]，末位 {self.PASS} "
                f"是 PASS（棋盘方言里的 pass 是 -1，不是动作编号）。")
        r, c = divmod(action, n)
        return chr(ord('a') + c) + chr(ord('a') + r)

    def string_to_action(self, s: str) -> int:
        """文本记法 → 动作编号。`parse_move_str` 的**严格版**（非法输入抛异常）。

        与 `parse_move_str` 的唯一区别是**失败处理**，接受的记法完全相同
        （`'pass'` / `'resign'` / `''` → PASS；两字母串 → `r*n+c`；SGF 风格、列在前）。
        这里抛 `ValueError` 而不是返回 `(ok, mv)`，因为动作空间层的调用方要的是
        「一个动作编号」，`ok=False` 那种 `(False, -1)` 的返回值会把 -1 混进
        动作编号里 —— 那正是段首表里最危险的那一格。

         **`'pass'` 映射到 `PASS`（n*n），不是 -1**。`-1` 留在棋盘方言里。

        接受的记法与 `action_to_string` **同一个 26 的天花板**（那里写全了，
        含 31/32 路会落到不可打印字符这件事）：`board_size > 26` 时两字母串的字符
        会越出 `a..z`，两边仍然严格互逆。
        """
        ok, mv = self.parse_move_str(s)
        if not ok:
            raise ValueError(
                f"{s!r} 不是合法的着法串（记法见 action_to_string：'aa'=左上角、"
                f"'pass'=虚着，{self.board_size} 路用 a.."
                f"{chr(ord('a') + self.board_size - 1)}）")
        return self.PASS if mv == -1 else mv

    def legal_actions(self) -> list:
        """全部合法动作的**升序**列表 = 掩码里的真点 + 末位 `PASS`（**无条件**）。

        掩码长度为 n*n 且**没有** PASS 槽，所以 pass 天然不进 PSK 判定；
        本方法把 PASS 作为**永远合法**的动作显式追加到末位。因为 PASS = n*n 大于
        掩码里任何下标，「掩码下标升序 + 末尾追加」**天然就是升序**，不需要再排一次。

         **追加是无条件的，且绝不可改成「对 PASS 查一次 PSK」**：
        pass 不改变棋盘染色，所以 `position_hash_after_move(-1)` 恒等于当前键，
        而当前键必然已在重复局面历史里（每次落子都记它）—— 谓词**恒为真**。
        一旦接上，所有 pass 都会被判非法，对局将**永远无法终局**（终局 = 两次连续 pass）。
        `is_legal()` 里对 PASS 的短路与本行的无条件追加是同一件事的两面。

        只读**意图**（不落子、不改行棋方），但入口同样过 `_ensure_hash()`：PSK 判定读
        的是重复局面历史，历史若属于别的盘面，命中判定毫无意义（这与掩码的契约完全
        一致，调用由掩码那一侧代劳）。
         **别把它读成「绝不改状态」**：`_ensure_hash()` 可能触发
        `_adopt_as_new_game()`，那是一次实打实的状态变更（重置 `move_number` /
        `passes` / `_undo_stack` **并把 `_legal_cache` 置 None**）。措辞与
        `is_legal` 的同一句保持一致。

        **不适用于 MCTS 热路径**：那里要的是 `np.flatnonzero(mask)` 之后接
        `n_actions - 1`，省掉中间的 Python list。
        """
        mask = self.get_legal_moves()
        return [int(i) for i in np.flatnonzero(mask).tolist()] + [self.PASS]

    def to_string(self, markers=None, last_move=None) -> str:
        """返回可读的棋盘字符串，'X'=黑 'O'=白 '.'=空。

        markers   : 可选 dict {(r,c): char} 在对应点叠加标记（如候选着法）
        last_move : 可选 (r,c) 用 '*' 标记上一手
        """
        n = self.board_size
        coord = " abcdefghijklmnopqrs"
        lines = [f"   {coord[1:n + 1]}"]
        for r in range(n):
            row = []
            for c in range(n):
                if markers and (r, c) in markers:
                    row.append(markers[(r, c)])
                elif last_move is not None and (r, c) == last_move:
                    row.append('*')
                else:
                    v = self.board[r, c]
                    row.append('X' if v == 1 else 'O' if v == -1 else '.')
            lines.append(f"{r + 1:2d} {' '.join(row)}")
        return "\n".join(lines)

    def parse_move_str(self, s: str, color=1):
        """把坐标字符串（如 'ce' 或 SGF 风格 'ce'）解析为整数 move。

        s 为避免歧义统一用小写字母 a-s。返回 (ok, move_int)；pass 返回 -1。
        """
        n = self.board_size
        s = s.strip().lower()
        if s in ("", "pass", "resign"):
            return (True, -1)
        if len(s) != 2:
            return (False, -1)
        c = ord(s[0]) - ord('a')
        r = ord(s[1]) - ord('a')
        if not (0 <= r < n and 0 <= c < n):
            return (False, -1)
        return (True, r * n + c)

    # ---- 特征平面（17 通道；`n_channels` 可裁到 12 保旧行为）------------------
    #
    # 布局（当前执子方视角，to_play 为当前落子方 1/黑 -1/白）：
    #   0      : 己方棋子
    #   1..3   : 己方前 1/2/3 手落子（**最近一手在 idx 1**，其次 2，再次 3）
    #   4      : 对手棋子
    #   5..7   : 对手前 1/2/3 手落子（**最近一手在 idx 5**，次序同上）
    #   8      : 合法点掩码（= get_legal_moves()：空点 ∧ 非自杀 ∧ 非 PSK 重复。
    #             P2.6a-2b-1 起**取值变严** —— 通道序号与含义不变，只是这一格更严；
    #             它仍然只有 n*n 个点、**不含 PASS**）
    #   9      : 执子方常数（to_play，±1）
    #   10     : 己方气数=1 的块掩码
    #   11     : 对手气数=1 的块掩码
    #   12     : 己方眼位（空点 ∧ **严格内点** ∧ 4 邻全为己方）          ← v21 新增
    #   13     : 对方眼位（空点 ∧ **严格内点** ∧ 4 邻全为对方）          ← v21 新增
    #   14     : 己方气数=2 的块掩码                                    ← v21 新增
    #   15     : 对方气数=2 的块掩码                                    ← v21 新增
    #   16     : 劫禁点掩码（`ko_point` 的单点，无劫则全零）              ← v21 新增
    #
    # my_hist / op_hist: 长度均为 3 的扁平坐标序列（不足补 -1），最近一手在 index 0。
    #
    # **0-11 的语义与下标一个字都没动** —— P4.3 只在尾部追加 5 格。尾部 5 格是
    # 为已退役的 v21 代 stem（`Conv3×3(17→184)`，用户给定规格）加的；v21 删除后
    # **默认值仍是 17**（`tests/test_go_feature_planes_v21.py` 逐字钉住默认与白名单
    # 12..17），而现役 V7 走独立的 22 通道特征（`src/search/v7_features.py`），
    # 不消费本表。旧数据 / 旧权重路径用 `n_channels=12` 裁回前 12 格，输出与
    # P4.3 之前**逐字节相同**（C7「12↔17，默认 12 保零回归」在 feature 侧的落法）。
    # **通道定义是跨进程契约**：数据侧（`src/data/dataset.py`）、训练侧、
    # 推理侧（`src/inference.py` 的 in_channels 构建器注册表）
    # 必须同时改，只改一处会得到「模型与数据的通道数不一致」的静默错答案。
    #
    # ---- 为什么是 12-16 这 5 个（用户 2026-09-27 直接给定，不容改写）----
    #   - 12/13 **眼位**是死活 / 做眼的核心信号，而 12 通道版本里**完全没有**；
    #     代价 = 每个颜色 4 次移位比较（`_neighbor_all`），**没有 flood fill**。
    #   - 14/15 补 **atari 梯度**：已有「气==1」、缺「气==2」，只多一个 bucket、
    #     **零额外标注** —— 块的气数本来就按连通块数算出来一次，`==1` 与 `==2`
    #     是同一份气数结果上的两次比较。
    #   - 16 **劫禁点**此前被**合并进通道 8 且不可分辨**（8 只说「不是合法点」，
    #     推不出「为什么」）；`ko` 列本来就在手上，**零成本**。
    #   合起来：5 个新增通道**全部来自已有列或批量路径已算好的标签 + 气数**。
    #
    # ---- 三处语义上必须钉死的含糊（裁定，不留解释空间）----
    #   ① 「4 邻全为己方」对边界点怎么办 → **规定：点必须严格内点**（4 个正交邻点
    #      全在盘内）且四邻全是该颜色。**边界点与角落点永远不是眼位。**
    #      实现上不需要额外的内点掩码，见 `_neighbor_all` 的 docstring。
    #   ② 「气=2」是**整块的气数**，与 10/11 的「块气==1」同一口径：按连通块数气，
    #      **不是按点**。所以 14/15 是**块掩码**，与 10/11 同型。
    # 口径的**内容**也一并钉死：**气数 = 与该块相邻的「去重」空点个数**
    #      （同块的两颗子夹住同一个气点时，那一点对该块只算 1 气；不同块各算 1 气）。
    #      批量路径与单图路径共用 `_distinct_liberty_counts` / `_group_liberty_count`
    #      这一份口径，通道 10/11/14/15 因此在两条路径上逐位相同。
    #   ③ 通道 16 = `GoBoard.ko_point`（**只读派生位**，「上一手是否形成简单劫」，
    #      见类 docstring；`-1` 表示无 → 该通道全零）。它**不参与合法性判定**
    #      （PSK 已覆盖），只是把「现在混在通道 8 里、不可分辨」的信息单独显式化。
