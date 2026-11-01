"""棋盘核心与 GoBoard 组装（P1-2 自 src/game/go_rules.py 原样搬入）。

``GoBoard`` 由各 ``_*Mixin`` 组装（方法体逐字未改）；核心状态管理
（``__init__/reset/clone``，``clone`` 里裸 ``GoBoard.__new__`` 引用在本模块合法）
与静态对称变换留在此处。外部一律经 facade ``src.game.go_rules`` 使用。
"""

import numpy as np

from src.game.go.coords import SYMMETRIES
from src.game.go.zobrist import _ZOBRIST_STRIDE
from src.game.go.actions import _ActionsMixin
from src.game.go.features import _FeaturesMixin
from src.game.go.groups import _GroupsMixin
from src.game.go.hashing import _HashingMixin
from src.game.go.rules import _RulesMixin
from src.game.go.scoring import _ScoringMixin


class _PassSlot:
    """`GoBoard.PASS` 的描述符：PASS 的动作值恒等于 `board_size * board_size`。

    为什么是描述符而不是一个普通类属性：PASS 的值**随盘口变**（5 路 25 / 9 路 81 /
    19 路 361），写成 `PASS = 361` 那种类级 int 就等于把「默认盘口」硬编码进引擎 ——
    5 路的 `board.PASS` 会静默变成 361，而 `coord_to_action(5, 0)` 返回 25，
    于是「动作空间」与「扁平坐标」两套编号错位 336，症状是 pass 被当成棋盘上的一个点、
    或者随机走子下出越界动作。宁可让它**大声报错**。

    因此**类上访问（`GoBoard.PASS`）直接抛 AttributeError**，只允许实例访问
    （`board.PASS` / `self.PASS`）。这条报错是设计的一部分：它拦住
    `PASS = GoBoard.PASS` 这类模块级常量（那会在 5 路与 19 路共用一个值）。

    **写入 / 删除也一并封死**（`__set__` / `__delete__`）。只定义 `__get__` 的话本类
    是**非数据描述符**，而实例 `__dict__` 在描述符之前查找 —— 于是
    `board.PASS = 5` 会**静默**在实例上挂一个 int 5，把描述符整个遮蔽掉：此后
    `board.PASS` 恒为 5，与 `board_size * board_size`（5 路 25 / 19 路 361）分叉，
    `num_actions() == PASS + 1` 这条不变式当场失效，症状是「pass 被当成棋盘上的
    一个点」而且**没有任何报错**。补上 `__set__` 之后本类成为数据描述符，
    属性查找永远走它，赋值只能大声失败。
    真想给一个具体盘面钉一个 pass 编号，请写**局部变量** `pass_action = board.PASS` ——
    它的作用域天然不会跨盘口。

     覆盖范围：这两个方法只拦**实例**上的写入。类级重绑定
    （`GoBoard.PASS = 5`）是给类属性赋值、不经过描述符协议，拦不住 —— 要拦它得上
    metaclass，超出本任务范围（那一处至少还是**可见**的：改完之后类上访问不再抛
    AttributeError，单元测试第 1 条会立刻发现）。
    """
    __slots__ = ()

    def __get__(self, obj, objtype=None):
        if obj is None:
            raise AttributeError(
                "GoBoard.PASS 必须从实例读（board.PASS）：它的值是 board_size * "
                "board_size，随盘口变化（5 路 25 / 9 路 81 / 19 路 361），类上没有"
                "「默认盘口」可言。要一个模块级常量就写 "
                "`PASS = GoBoard(board_size).PASS`。")
        return obj.board_size * obj.board_size

    def __set__(self, obj, value):
        raise AttributeError(
            f"GoBoard.PASS 是只读槽位，不得赋值（board.PASS = {value!r}）：它的值"
            f"由 board_size * board_size 唯一决定（{obj.board_size} 路 = "
            f"{obj.board_size * obj.board_size}），写进去就等于凭空造出第二个"
            f"真相源，且会静默遮蔽本描述符。真要一个 pass 编号就写局部变量 "
            f"`pass_action = board.PASS`。")

    def __delete__(self, obj):
        raise AttributeError(
            "GoBoard.PASS 是只读槽位，不得删除（del board.PASS）：它是全类共享的"
            "动作空间约定，删掉之后所有实例访问都会退化成 AttributeError，而调用点"
            "（legal_actions / is_legal / MCTS 的 n_actions-1）会一起崩。")


class GoBoard(_FeaturesMixin, _ScoringMixin, _ActionsMixin, _HashingMixin, _GroupsMixin, _RulesMixin):
    """围棋棋盘。内部棋盘取值：-1=白, 0=空, 1=黑。

    ---- 局面状态字段的读写契约 ----
    `board` / `current_player` 是**真相源**（也是「外部盘面接管」的唯一入口：
    改写它们之后必须让 `_ensure_hash()` 或 `resync_hash()` 跑一次）。
    `ko_point` 是**只读派生量**，见下面的专门说明。
    `passes` / `move_number` / `move_history` / `_undo_stack` 是**对局进度**，
    由 `play()` / `undo()` / `_adopt_as_new_game()` 维护，消费者只读
    （只读别名：`to_play` / `num_passes`）。

    ---- `ko_point`：只读派生量，**不参与合法性判罚** ----
    语义只剩一句话：「**上一手是否形成了简单劫**」——若上一手恰好提掉一颗子、且落下的
    这颗子自身只剩 1 口气（正好是被提点），`ko_point` 记下那颗被提子的扁平坐标，
    否则为 -1。它由 `play()` 写、`undo()` 回退，**任何消费者都只该拿它当信息位读**
    （`feature_planes_batched` 的 ko 通道就是这种读法）。

    为什么不参与判罚（P2.6a-2b-1 降级、P2.6a-2c 收口，v21 路线图 D14）：**位置超级劫
    覆盖了经典的单子劫**。单子劫的回提会把染色复现成「上一手之前」那个局面，而那个染色
    的 position 键必然记在 PSK 历史里，所以 PSK 判定会独立地把它禁掉 —— 两条判罚叠加
    没有增量信息，却让「合法性由谁裁决」这件事多了一个真相源。
    实测后果：掩码里 `ko_point` 置 -1 与不置，掩码**逐位相同**
    （`tests/test_go_rules_legality.py::test_ko_point_does_not_affect_legality`）。
     「PSK 覆盖简单劫」这句话**只对单子劫成立**：`ko_point` 的成劫判据并不要求落子后
    那块是单子，多子提子形成的劫其回提不复现染色，PSK 判不出来 —— 而按 TT，**那一手
    本来就合法**，PSK 判不出来正是规则要的答案。**两条路径在这一点上永远一致。**

    ---- 与 TT 的对齐：判据只有 PSK 一条（P2.6a-2c）----
    Tromp-Taylor 规则 6 的原文**只有一句**：
    「A turn is either a pass; or a move that doesn't repeat an earlier grid coloring.」
    —— **没有**「禁劫争」那半句。合法性判据因此就是**位置超级劫**（position-only 键），
    「多子提子形成的劫，其立即回提」是**合法手**（回提后的染色与提子前**不同**）。

    曾经存在的偏差**在 `play()` 侧**，已在本任务删除：那里另有一道
    `if move == self.ko_point: return False`，它自己的成劫判据不要求那块是单子，于是
    出现两种棋「掩码放行、`play()` 拒绝」（实测 9 路随机自对弈里约 **1.2%** 的取点撞上）：
      (1) **多子提子形成的劫**（`play()` 的成劫判据是「恰好提 1 子 **且** 落子后己方块
          总气 == 1」，**没有**要求那块是单子）。若那块有 2 颗以上，回提会一次提掉
          整块，落子后的染色与「提子之前」那个染色**不同** -> 不是 PSK 重复，掩码按 TT
          放行是对的，而那道额外的劫禁仍然拒它。
      (2) **外部盘面接管**（`_ensure_hash()` 触发 `_adopt_as_new_game()`）之后：历史被
          重建成 {当前局面}，提子之前那个染色不在历史里，PSK 同样判不出 —— 掩码放行，
          而那道劫禁仍然拒它。

    收口方式：**拿掉 `play()` 的劫禁 + 补上 PSK 检查**。两者必须**同时**做，只删不补
    会让 `play()` 反向变宽松（连经典单子劫的立即回提都接受，因为它压根不查重复历史）。
    现在 `play()` 与 `get_legal_moves()` 判**同一套**：占点 / 禁自杀 / PSK，pass 豁免。
    `ko_point` 在两条路径上都不参与判罚，纯粹是信息位。

    （**另一条同样可行的收法，本任务没选**：把成劫判据收窄成「那块必须是单子」，让
    `ko_point` 只标记经典劫。它与掩码的 PSK 完全重合、不再有任何增量严格性，但会在
    引擎里留下一条 TT 没有的禁令 —— 与「判据只有 PSK 一条」这个更干净的立场冲突。）

    ---- PASS：类级常量，值 = board_size * board_size ----
    `GoBoard.PASS` 是**动作空间**里 pass 的编号（`board_size * board_size`），
    它是描述符而不是普通 int —— 因为值随盘口变，见 `_PassSlot` 的 docstring。
    读走实例、写入删除一律报错（`__get__` 只在实例上给值，`__set__` / `__delete__`
    抛 `AttributeError`），所以「类上取」与「实例上写」两种错法都是**结构性地**
    出声，而不是静默分叉。
    动作空间与 `play()` 的「棋盘方言」（pass = -1）是**两套编号**，
    `legal_actions()` / `is_legal()` 只认动作空间；详见动作空间段的注释。
    """

    # 动作空间的 PASS 槽（描述符：值 = board_size * board_size，见 _PassSlot）
    PASS = _PassSlot()

    def __init__(self, board_size: int = 19, komi: float = 7.5):
        if board_size > _ZOBRIST_STRIDE:
            # 超出 Zobrist 坐标表的覆盖范围会静默产生钥匙碰撞（哈希恒失效、
            # PSK 判定形同虚设），因此直接拒绝而不是悄悄算错。
            raise ValueError(
                f"board_size={board_size} 超过 Zobrist 坐标表上限 "
                f"{_ZOBRIST_STRIDE}；请调大 go_rules._ZOBRIST_STRIDE 并同步更新种子")
        self.board_size = board_size
        self.komi = komi
        self.reset()

    def reset(self):
        n = self.board_size
        self.board = np.zeros((n, n), dtype=np.int8)
        self.current_player = 1  # 1=黑, -1=白
        # 「上一手是否形成简单劫」的只读派生量，**不参与合法性判罚**（PSK 已覆盖），
        # 详见类 docstring 的专门段落。
        self.ko_point = -1       # 上一手形成的简单劫：被提子的扁平坐标，-1 表示无
        # 其余全部字段（对局进度 + 哈希 + 重复局面历史）由 _adopt_as_new_game()
        # 统一重建 —— 「新的一局」在 GoBoard 里只有这一处实现，reset 与外部盘面接管
        # 共用它，两条路径不可能长歪。
        self._adopt_as_new_game()

    def clone(self) -> "GoBoard":
        """轻量克隆：复制推演所需状态（盘面/执子方/劫/连续 pass 计数/落子数/
        **两套 Zobrist 键 + 重复局面历史**）。

        **不复制** _undo_stack 与 move_history。原实现用 copy.deepcopy，会把随手数
        线性增长的撤销栈与着法历史整份复制，是叶子批量展开的主要开销之一。克隆出的
        棋盘撤销栈为空，仍可正常 play/undo 自己的后续着法（推演不需要旧历史）。

        重复局面历史必须深拷贝：PSK 要看的是**整盘**历史，共享可变对象会让
        克隆体落子污染源棋盘的历史（反之亦然），表现为随机的假重复。
        """
        nb = GoBoard.__new__(GoBoard)
        nb.board_size = self.board_size
        nb.komi = self.komi
        nb.board = self.board.copy()
        nb.current_player = self.current_player
        nb.ko_point = self.ko_point
        nb.passes = self.passes
        nb.move_number = self.move_number
        nb.move_history = []
        nb._undo_stack = []
        nb._legal_cache = None
        # 棋块/气表（P2.7a）：**容器**浅拷贝、**值是不可变元组** -> 未修改的块
        # 跨克隆体零拷贝共享，修改走写时复制。这是「MCTS 每个候选一次 clone()」
        # 能付得起的关键：深拷贝整张块表会让每个候选都付 O(#块) 的重建。
        nb._groups = dict(self._groups) if self._groups is not None else None
        nb._gid = self._gid.copy() if self._gid is not None else None
        # 扁平视图必须指向**克隆体自己**那份数组（否则写回会写进源棋盘的数组）
        nb._gid_flat = nb._gid.reshape(-1) if nb._gid is not None else None
        nb._groups_valid = self._groups_valid
        # 气数查找表（掩码向量化用）：必须各自一份，否则一个克隆体落子会改掉
        # 源棋盘的气数
        nb._lib_count = self._lib_count.copy() if self._lib_count is not None else None
        # 克隆体的撤销栈从空开始，所以「未记录落子」的计数也从 0 起算
        nb._unrecorded_seq = 0
        nb._zobrist = self._zobrist
        nb._pos_zobrist = self._pos_zobrist
        # 哈希所对应的盘面对象 = 克隆体**自己**的 board 数组（否则 hash() 会把它
        # 当成「外部替换了棋盘」而重新采纳，反倒丢掉刚深拷贝来的历史）
        nb._zobrist_ref = nb.board
        nb._zobrist_player = self._zobrist_player
        nb._pos_hash_history = list(self._pos_hash_history)
        nb._pos_hash_counts = dict(self._pos_hash_counts)
        # 只在本盘口走向量化时才维护它（小盘口可能是 None）—— 见 _sorted_history_keys
        nb._pos_sorted = (self._pos_sorted.copy()
                          if (self._pos_sorted is not None
                              and self._vectorized_mask_worth_it()) else None)
        return nb

    # ---- 基础查询 ----------------------------------------------------------

    def __getitem__(self, idx):
        return self.board[idx]

    def is_on_board(self, r, c):
        return 0 <= r < self.board_size and 0 <= c < self.board_size

    @staticmethod
    def apply_symmetry_batch(states, moves, transform_ids, board_size):
        """批量对称增强（全向量化，无逐样本 Python 循环）。

        states: (B, C, H, W)；moves: (B,) 扁平坐标（-1=pass 不变换）；
        transform_ids: (B,)，取值 0..7。
        变换顺序与单样本版一致：先 flip W（transform>=4），
        再顺时针旋转 k=transform%4 次（k=1/2/3 对应 90°/180°/270°）。
        """
        x = np.asarray(states)
        transform_ids = np.asarray(transform_ids)
        out = np.empty_like(x)
        flip_mask = transform_ids >= 4
        if flip_mask.any():
            out[flip_mask] = x[flip_mask][..., :, ::-1]
        keep = ~flip_mask
        if keep.any():
            out[keep] = x[keep]
        # 旋转：按 k 分组，每组一次向量化变换（无逐样本循环）
        # CW90 = 转置后翻转新 W 轴；180 = 双轴翻转；CW270 = 转置后翻转新 H 轴
        for k in (1, 2, 3):
            mask = (transform_ids % 4) == k
            if not mask.any():
                continue
            if k == 1:
                out[mask] = out[mask].transpose(0, 1, 3, 2)[..., :, ::-1]
            elif k == 2:
                out[mask] = out[mask][..., ::-1, ::-1]
            else:
                out[mask] = out[mask].transpose(0, 1, 3, 2)[..., ::-1, :]
        # moves 变换：SYMMETRIES 为纯算术 lambda，天然支持 numpy 数组
        moves_out = np.array(moves, copy=True)
        idxs = np.flatnonzero(moves_out >= 0)
        if idxs.size:
            n = board_size
            mv = moves_out[idxs]
            r = mv // n
            c = mv % n
            ids = transform_ids[idxs]
            for t in range(8):
                m = ids == t
                if not m.any():
                    continue
                rr, cc = SYMMETRIES[t](r[m], c[m], n)
                mv[m] = rr * n + cc
            moves_out[idxs] = mv
        return out, moves_out

    @staticmethod
    def apply_symmetry(state_12ch, move, transform_id, board_size):
        """单样本对称增强（内部走批量实现，保持旧接口兼容）。

         形参名 `state_12ch` 是 17 通道落地**之前**留下的，**通道数其实不受限**
          （按 C 轴整体变换）。为了不破坏可能的关键字调用而保留旧名。
        """
        planes, moves = GoBoard.apply_symmetry_batch(
            np.asarray(state_12ch)[None],
            np.asarray([move]),
            np.asarray([transform_id]),
            board_size,
        )
        return planes[0], int(moves[0])
