"""特征平面层（P1-2 自 src/game/go_rules.py 原样搬入）。

方法体除把 facade 侧 kernel/seam 名改为 ``_facade().X`` 调用外逐字未改。
seam 契约（tests/test_go_feature_planes_v21）：``_neighbor_all``、
``_warn_ko_out_of_range_once``、``_ko_range_warned``、``_LIB_PARALLEL_MIN_ELEMS``、
``_label_pool``、``_STRUCT3``、``_distinct_liberty_counts`` 住在 facade 模块
（``src/game/go_rules``）的 dict 里；测试 ``monkeypatch.setattr(gr, ...)`` 与
复位 ``gr._ko_range_warned`` 依赖**调用时**经 facade dict 解析这些名字，
因此这里不做模块级 facade import（避免 facade↔包 import 环），
统一经 ``_facade()`` 在调用时取 facade 模块对象。
"""

import numpy as np
from scipy.ndimage import label as _scipy_label


def _facade():
    """调用时解析 facade 模块（monkeypatch seam 契约 + 防 import 环）。"""
    import src.game.go_rules as m

    return m


def _check_n_channels(n_channels):
    """`n_channels` 只允许落在 12..17（通道表是一个**前缀**连续的契约，见段注释）。

    为什么不放开：`>= 12` 保证 0-11 永远齐（那 12 格是现役与一切旧权重的全部输入），
    `<= 17` 保证不越界（越界要么静默写进 planes 之外、要么被裁掉，两种都是错答案）。
    13/14/15 这些中间值允许，是为了让「只加眼位」「只加 atari 梯度」这类实验
    不用改生产代码。

     白名单按**通道表**（17 行）定，不按当前消费方收窄：现役 V7 走 22 通道
    特征、不消费本表，但 13..17 档的尾部通道仍在本模块实现且被
    `tests/test_go_feature_planes_v21.py` 钉住 —— 收窄成 `== 12` 会把它们一起砸掉。
    """
    if not 12 <= n_channels <= 17:
        raise ValueError(
            f"n_channels={n_channels} 越界：特征平面的通道表恒为 17 格，"
            f"只允许取前缀 12..17（12 = 现役布局，17 = 通道表全表；"
            f"满布局是已退役 v21 代用过的，白名单仍放行）。")


class _FeaturesMixin:
    """feature_planes / feature_planes_batched 的宿主 mixin。"""

    def feature_planes(self, my_hist, op_hist, to_play=None, n_channels=17):
        """构造特征平面，返回 `(n_channels, n, n)` float32。通道表见上方段注释。

        `n_channels` 取 12..17 的前缀（越界抛 ValueError，见 `_check_n_channels`）：
        12 = P4.3 之前的布局（旧权重的输入分布，**逐字节零回归**），
        17 = 通道表全表（v21 代退役后无现役模型消费，白名单与默认值仍按全表保留）。
        取值只影响**尾部 5 格算不算**，0-11 的取值在任何取值下都相同。
        """
        n = self.board_size
        if to_play is None:
            to_play = self.current_player
        _check_n_channels(n_channels)
        # 与 `feature_planes_batched` 同一个 dtype（fp16）：两路必须一致，否则
        # RL/推理（走单图）与训练（走批量）会拿到不同精度的 planes。
        planes = np.zeros((n_channels, n, n), dtype=np.float16)
        opp = -to_play

        mine = (self.board == to_play)
        theirs = (self.board == opp)
        planes[0] = mine
        planes[4] = theirs

        for k, mv in enumerate(my_hist):
            if mv >= 0:
                r, c = divmod(mv, n)
                planes[1 + k][r, c] = 1.0
        for k, mv in enumerate(op_hist):
            if mv >= 0:
                r, c = divmod(mv, n)
                planes[5 + k][r, c] = 1.0

        # 通道 8 = 合法点（TT 口径：禁自杀 + PSK）
        # 供 P4.2 / P4.3 引用：这一格的值 = `get_legal_moves()`，即 TT 规则 6 的
        # 完整合法点集合，外加一条**有意偏离**（禁自杀，TT 本身允许自提）。
        # 只有 n*n 个点、**不含 PASS**（动作空间里的 pass 是 n*n，见 `GoBoard.PASS`）。
        planes[8] = self.get_legal_moves().reshape(n, n).astype(np.float32)
        planes[9] = float(to_play)

        # 通道 12/13：眼位。**严格内点 ∧ 4 邻同色 ∧ 该点为空**（裁定 ①）。
        # 与批量路径共用 `_neighbor_all`，两条路径因此在结构上不可能分叉。
        # 逐格判 `>= idx + 1`，不能合成一个 `>= 13`：那会让 `n_channels=13`
        #   去写不存在的 planes[13]（前缀语义是「前 13 格」= 0..12）。
        if n_channels >= 13:
            empty = (self.board == 0)
            planes[12] = _facade()._neighbor_all(mine) & empty
            if n_channels >= 14:
                planes[13] = _facade()._neighbor_all(theirs) & empty

        # 通道 10/11/14/15：块气掩码。口径是**整块**的气数 = 与该块相邻的**去重**空点
        # 个数（`_group_liberty_count` 用 `set` 收集气点坐标，同一个气点被同块两子共享
        # 时只算 1 气），每块**只数一次**，`==1` / `==2` 是同一份结果的两个 bucket。
        # 循环体里 flood fill（连同 `seen` 的标记）在 `nlibs` 的分派**之外**：
        #   它对**每个**块无条件跑，包括气数 ≥ 3 的块 —— 因为 `seen` 既是输出也是
        #   「这个块已经数过」的记账。P4.3 之前 flood fill 缩在 `liberty_count == 1`
        #   分支之内，于是任何气数 ≥ 2 的块会被**每颗子重新枚举一遍**：k 颗子的块要
        #   `_group_liberty_count` 调 k 次，每次都重扫整块 ⇒ **O(k²)**（19 路 62%
        #   密度的随机盘面上 k 动辄十几，这是 P4.3 的真实性能成本）。改成条件外 +
        # `seen` 无条件标记后是 **O(k)**。 **取值逐位不变**（老写法在「只数一次」
        #   的地方本来就没数错，变的只是重复的活干了几遍；review 用 120 个随机盘面核对
        #   `old == new(12) == new(17)[:12]`，0 分叉），**变的是成本**：
        #   19 路 2.83 ms → 1.78 ms（**-36.9%**）、9 路 0.465 → 0.357 ms（**-23.2%**）。
        #   任何把 `while stack` 那段挪回条件里的改动都会把 O(k) 打回 O(k²)（取值仍然
        #   一样，所以**纯值断言抓不到** —— 抓它的是
        #   `test_group_liberty_count_called_once_per_group`，它数每块被数气的次数）。
        # `my_liberties2` / `op_liberties2` 与批量路径同样按 `n_channels` 加守卫
        #   （`n_channels < 15` 时不分配、不写），两条路径口径一致：`n_channels=12`
        #   不算 14/15 也不为它分配。
        # 批量路径**共用同一口径**（`_distinct_liberty_counts`）：它曾用入射计数，
        #   共享气点会多算，已在 P4.3-fix 订正。改这个口径前先看那里 docstring 的记账。
        my_liberties1 = np.zeros((n, n), dtype=bool)
        op_liberties1 = np.zeros((n, n), dtype=bool)
        my_liberties2 = np.zeros((n, n), dtype=bool) if n_channels >= 15 else None
        op_liberties2 = np.zeros((n, n), dtype=bool) if n_channels >= 15 else None
        seen = np.zeros((n, n), dtype=bool)
        for r in range(n):
            for c in range(n):
                v = self.board[r, c]
                if v == 0 or seen[r, c]:
                    continue
                nlibs = self._group_liberty_count(r, c)
                if nlibs == 1:
                    bucket = my_liberties1 if v == to_play else op_liberties1
                elif nlibs == 2 and my_liberties2 is not None:
                    bucket = my_liberties2 if v == to_play else op_liberties2
                else:
                    # 气 >= 3（或 `n_channels < 15` 时气 == 2）：四个通道都不标，
                    # 但仍然要 flood 一趟把 `seen` 标上 —— 漏了这一趟会退化成 O(k²)。
                    bucket = None
                stack = [(r, c)]
                seen[r, c] = True
                while stack:
                    y, x = stack.pop()
                    if bucket is not None:
                        bucket[y, x] = True
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        ny, nx = y + dr, x + dc
                        if 0 <= ny < n and 0 <= nx < n and not seen[ny, nx] and self.board[ny, nx] == v:
                            seen[ny, nx] = True
                            stack.append((ny, nx))
        planes[10] = my_liberties1
        planes[11] = op_liberties1
        # 逐格判 `>= idx + 1`：合成一个 `>= 15` 会让 `n_channels=15` 去写
        #   不存在的 planes[15]（前缀语义是「前 15 格」= 0..14）。
        if n_channels >= 15:
            planes[14] = my_liberties2
            if n_channels >= 16:
                planes[15] = op_liberties2

        # 通道 16：劫禁点。**只读信息位，不参与合法性判定**（PSK 已覆盖，裁定 ③）。
        # `ko_point` 越界**不抛、也不静默**：两条路径的约定是「降级成无劫」——
        #   通道 16 留全零、通道 8 不排除任何点，并**整个进程告警一次**
        #   （`_warn_ko_out_of_range_once`）。这么定是因为批量路径的 `ko` 来自 npz
        #   （外部数据）而它跑在训练预取线程上，抛异常会打挂预取；两条路径取同一个
        #   答案「全零」比一条抛一条不抛更安全（**取不到就当没有**，不会分叉成两种错）。
        #   单图侧结构上不该出现越界（`ko_point` 由 `play()` 写，恒为 -1 或合法扁平
        #   坐标），但检查保留 —— 契约要对齐，不能靠「本不该发生」。
        # 检查只在 `n_channels >= 17` 里：更低档既没有通道 16、ch8 也不读
        #     `ko_point`（走 `get_legal_moves()`）—— **不读就不告警**。批量侧任意档
        #     `ko` 都进 ch8，所以任意档都查。两边的告警条件恰好都是
        #     「这个字段对本次输出有可见影响」。
        if n_channels >= 17:
            if 0 <= self.ko_point < n * n:
                planes[16].flat[self.ko_point] = 1.0
            elif self.ko_point != -1:
                _facade()._warn_ko_out_of_range_once([self.ko_point], n)
        return planes

    @staticmethod
    def feature_planes_batched(boards, my_hist, op_hist, to_play, ko=None,
                               n_channels=17):
        """向量化批量版 feature_planes，**通道 8 除外**（见下）。通道表与单图版
        逐格相同（见「特征平面」段注释），默认返回 17 通道。

        输入:
            boards   : (B, n, n) int8，取值 -1/0/1
            my_hist  : (B, 3) int16，己方前 3 手扁平坐标（-1 填充）
            op_hist  : (B, 3) int16
            to_play  : (B,) int8，轮到谁落子（1 黑 / -1 白）
            ko       : (B,) int16，劫禁着点扁平坐标（-1 无）；可选。
                       双重用途：① 通道 8 的遗留排除（**保留既有行为**，见下）；
                       ② 通道 16 的只读信息位（v21 新增）。
                        越界值（既不是 -1 也不在 0..n²-1）**不抛**：按「无劫」降级
                         —— 通道 8 不排除任何点、通道 16 留全零，并**整个进程告警
                         一次**。与单图侧同一套约定（见下「通道 16」条）。
            n_channels: 12..17，通道表的前缀长度（越界抛 ValueError）。
        返回: (B, n_channels, n, n) float32

        ---- 与单图 `feature_planes()` 的一致性（逐格裁定）----
          - 通道 **0-7、9-15 逐位相同**（P4.3-fix 起不再有例外）：
            眼位共用 `_neighbor_all`；**块气共用 `_distinct_liberty_counts` 的「去重空点
            个数」口径**（与单图 `_group_liberty_count` 的 `set` 去重同口径）；
            历史/棋子/to_play 都是同一份输入的同一套 scatter。
            `tests/test_go_feature_planes_v21.py::test_batched_matches_scalar` 对拍
            （含 10/11/14/15，且**不挂任何前提**）。
             订正记录：本路径的块气曾经是**入射计数**（对块内每颗子数自己的空邻点再
            求和），同一块的两颗子共享一个气点时会多算，于是 10/11 与 14/15 都可能漏标
            —— 那与单图版不一致，**是 bug 而不是取舍**，P4.3-fix 已修批量侧。
          - 通道 **8 存在已文档化的分歧**（不是回归，见下）。
          - 通道 **16 依赖调用方传 `ko`**：不传 `ko`（None）则该通道恒为全零，
            而单图版永远能从 `GoBoard.ko_point` 读到。这不是算不出来，是**签名里
            根本没有那个信息**（裸 int8 board 不携带上一手）—— 与通道 8 的
            「无重复历史」同源。
             `ko` **越界时两条路径同答案**（P4.3-fix2 钉的契约）：都按「无劫」降级
              —— 通道 16 全零、通道 8 不排除任何点，**都不抛**，都**整个进程告警一次**。
              选「降级」而不是「两边都抛」是因为本方法跑在训练预取线程上（见
              `_warn_ko_out_of_range_once` 的理由）；选「同答案」而不是「一条抛一条
              不抛」是因为分叉成两种错更难查。

         **通道 8 与单图版不再等价（P2.6a-2b-1 起，已知分歧，非回归）**：
        两条路径的通道 8 差在**三件**互相独立的事上，别混成一句「更松」：
          1. **PSK：算不出来**（不是选择）。本方法只拿到裸 `boards` 数组，**没有
             GoBoard、因而没有重复局面历史**，超级劫在这条路径上**物理上无法判**。
             单图 `feature_planes()` 的通道 8 走 `get_legal_moves()`，含 PSK，取值更严。
          2. **禁自杀：算得出来，但本路径有意没做**（是**选择**，不是物理不可能）。
             它是纯局部判定（只看邻接块的气），`boards` 数组本身就够算；不做是为了
             保持热路径成本（每节点一次批量前向的成本敏感）。
              单图侧**永远**禁自杀：它的通道 8 走 `get_legal_moves()`，而那个方法
             **没有** `check_suicide` 形参、不查自杀本就是规则的一部分（TT 规则 6 的
             完整合法点集 + 禁自杀这条有意偏离）。本路径既算不出 PSK 也不查自杀，
             于是两边都「不查自杀」这件事**掩盖在**分歧 ① 之下 —— 真正的分歧是单图侧
             禁、本路径不禁（填自己真眼处单图 0 / 批量 1）。
             `tests/test_go_feature_planes_v21.py::test_channel8_batch_ignores_suicide_while_scalar_forbids_it`
             钉的就是这一条。**可以直接向量化补上**（仍留给后续任务）。
          3. **排除 `ko` 点：一条遗留近似，且单图侧已不再有对应判罚**（P2.6a-2b-1/2c）。
             `ko_point` 早已降级为**只读信息位**（见 `GoBoard` 类 docstring），单图掩码
             **不读它** —— 简单劫由 PSK 独立禁掉。所以这里的「排除 ko」不再镜像任何
             规则，只是**碰巧**与单图侧一致：单子劫两边都禁（一个靠 PSK、一个靠字段）；
             而在「多子提子形成的劫」（`ko_point` 的成劫判据不要求那块是单子）与
             「外部盘面接管后无历史」两种情形下，本路径会比规则**更严**（禁掉按 TT 合法的
             着法）。 改本函数时不要把这个更严当成「安全」：它与单图通道 8 的差
             正是训练分布的来源之一（输入分布登记见路线图 D14）。
        收口需要把重复局面历史一起批量喂进来（P2.6b 的下游语义同步），
        不要在这里假装两条路径一致。

        性能: 用 scipy.ndimage.label 一次性标注连通块并向量化计算气数，
            大批量时两个颜色分派到线程池（scipy 释放 GIL，可真并行；门槛见
            `_LIB_PARALLEL_MIN_ELEMS` 与下方那段分派注释）。
            multiprocessing prefetcher 提供跨 worker 的真正 CPU 并行。
             **新增的 5 通道（12-16）没有引入任何 flood fill**：14/15 复用已经算好的
            `lib_counts`（只是多两次 `==2` 比较），12/13 是 4 次移位比较，16 是一次
            scatter。
             **块气的去重**（`_distinct_liberty_counts`）是 O(B·n²) 的 4 方向链式比较。
            19 路 62% 密度下整条函数相对「P4.3 之前（入射计数 + 恒开线程池）」的实测
            （`task-p4-3-fix-report.md` §2.4，同一进程内交错采样）：17 通道
            B=1 **-22.6%**、B=8 **-4.2%**、B=32 **+31.7%**（run-to-run 噪声带
            +31.7% ~ +43%）；**12 通道**（旧权重真正跑的那条，去重成本没有新通道可摊）
            B=1 **-25.6%**、B=8 **-2.3%**、B=32 **+38.9%**。B=32 那档**超了 +30% 的
            目标**（B=1/B=8 都在目标内或更快），取舍与完整数字见该报告 §2 —— 那一档
            落在**训练预取线程**上（被 multiprocessing prefetcher 掩盖），MCTS 热路径
            （B=1）反而快了 ~23%。 上述 B=32 两档是**门槛还在 10_000 时**测的
            （B=32 = 11552 元素 ≥ 10_000 → 走线程池）；门槛提到 200_000 后 B=32 改走
            顺序分支，本机实测该档线程池净亏 +5.5% ~ +19.0%，所以 +31.7% / +38.9%
            都是**上界**（见 Fix2 增补）。
            实测原始数字另见 `task-p4-3-report.md`（12→17 通道的成本）。
        """
        _check_n_channels(n_channels)
        boards = np.asarray(boards)
        B, n, _ = boards.shape
        # 特征平面用 **fp16** 而不是 fp32（2026-10-01）：
        # 平面里的值全是 **计数与布尔**（棋盘 int8 的 -1/0/1、四个组合权
        # 掩码 0/1、捕获计数），没有任何除法/比值（已逐行核过
        # feature_planes_batched）。fp16 对 ≤2048 的整数逐位精确，低精度**不改任何数值**。
        # 为什么不用 bf16：bf16 只有 8 位尾数，整数精确到 256 为止。
        # 收益：主机内存（预取队列）+ H2D 字节 + 设备侧输入张量全部减半。
        planes = np.zeros((B, n_channels, n, n), dtype=np.float16)
        to_play = np.asarray(to_play).reshape(B, 1, 1)
        opp = -to_play  # (B,1,1)

        # 通道 0/4: 己方/对手棋子（`mine`/`theirs` 复用给眼位通道 12/13）
        mine = (boards == to_play)
        theirs = (boards == opp)
        planes[:, 0] = mine
        planes[:, 4] = theirs

        # 通道 1-3 / 5-7: 历史手（向量化 scatter）
        my_hist = np.asarray(my_hist).reshape(B, 3)
        op_hist = np.asarray(op_hist).reshape(B, 3)
        
        for hist, ch_base in ((my_hist, 1), (op_hist, 5)):
            valid = hist >= 0 # (B, 3) bool
            if valid.any():
                # 【修复】获取所有有效位置的扁平化索引
                valid_flat_indices = np.flatnonzero(valid)
                
                # 【修复】根据扁平化索引，分别获取对应的 batch、channel 和棋盘坐标
                b_idx = valid_flat_indices // 3          # 对应的 batch 索引
                c_idx = valid_flat_indices % 3           # 对应的 history 索引 (0, 1, 2)
                r, c = np.divmod(hist[valid], n)         # 对应的棋盘坐标
                
                # 【修复】使用对齐后的索引进行赋值
                planes[b_idx, ch_base + c_idx, r, c] = 1.0

        # 通道 8: 合法点掩码（空点，ko 点排除）。 **与单图 get_legal_moves() 不等价**，
        # 差在三件独立的事上（PSK 算不出 / 禁自杀有意没做 / 排除 ko 是遗留近似，
        # 单图侧已改由 PSK 判简单劫、不再读该字段）—— 见本方法 docstring 的
        # 「通道 8 除外」段。禁自杀是纯局部判定、boards 就够算，本路径**有意没做**
        # （保持热路径成本），是选择不是算不出来；「排除 ko」则不是选择也不是算不出，
        # 它比规则更严，别当成安全边际。
        empty = (boards == 0)
        legal = empty.astype(np.float32)
        if ko is not None:
            ko = np.asarray(ko).reshape(B)
            # 范围守卫（P4.3-fix2）：`ko` 来自 npz（**外部数据**），损坏的
            #   `ko >= n*n` 曾经直接进 `np.divmod(ko, n)` 再拿去索引 `legal`，抛
            #   `IndexError` —— 而单图侧同一个坏值得到的是「通道 16 全零」，两条路径
            #   分叉成两种错，且**抛异常会打挂训练预取线程**。现在两边统一成
            #   「降级成无劫」：越界值不进 `vk`，通道 8 不排除任何点、通道 16 留全零，
            #   并**整个进程告警一次**（约定与理由见 `_warn_ko_out_of_range_once`）。
            # Fix3：`badm` 是「合法 ko ∪ {-1}」的**精确补集**，逐元素可证：
            #   `badm == (ko != -1) & ~vk == (ko < -1) | (ko >= n*n)`（整数 `ko`）。
            #   旧写法 `ko[~((ko == -1) | vk)]` 要多一次取反 + 一次**布尔索引**，而且
            #   越界集合的表达依赖 `vk` 的形状（改 `vk` 就可能改掉告警集合）。
            #   新写法把越界掩码一次算清、只在真越界时才索引，与单图侧
            #   `0 <= ko_point < n*n` / `elif ko_point != -1` 逐句同构。
            # **代价诚实披露**（详见 `task-p4-3-fix-report.md`「Fix3 增补」§M6）：
            #     段内单测 B=1 约 7.5→8.2 µs（**+0.7 µs，比 review 估的更贵**，
            #     不是更便宜 —— 1 元素 int16 上每次 numpy 调用 ≈1.5 µs，省下一次
            #     布尔索引正好抵掉多出的两次比较）；但整次调用 ≈270~350 µs，
            #     端到端交错实测 **-1.4% ~ +0.7%（噪声内）**。选它是为了**更短 +
            #     更少状态**，不是为了快。
            vk = (ko >= 0) & (ko < n * n)
            badm = (ko < -1) | (ko >= n * n)
            if badm.any():
                _facade()._warn_ko_out_of_range_once(ko[badm], n)
            if vk.any():
                # 向量化：只处理真正有劫的样本，取代逐样本 Python 循环
                bidx = np.nonzero(vk)[0]
                r, c = np.divmod(ko[bidx].astype(np.int64), n)
                legal[bidx, r, c] = 0.0
                # 通道 16（v21 新增）：同一个 `ko` 列的**只读信息位**读法。
                # 与通道 8 共用上面算好的 bidx/r/c，所以这一格不额外花 scatter 的钱；
                # 它不参与合法性判定（PSK 已覆盖），只是把「混在通道 8 里、不可分辨」
                # 的信息单独显式化。
                if n_channels >= 17:
                    planes[bidx, 16, r, c] = 1.0
        planes[:, 8] = legal

        # 通道 9: 执子方常数
        planes[:, 9] = to_play.astype(np.float32)

        # 通道 12/13: 眼位（空点 ∧ 严格内点 ∧ 4 邻同色）。与单图版共用
        # `_neighbor_all`，`empty` 也复用上面通道 8 已经算好的那张 —— 4 次移位比较，
        # **无 flood fill**。严格内点是结构性的（盘外读到 zeros），见该函数 docstring。
        # 逐格判 `>= idx + 1`，不能合成一个 `>= 13`（见单图版同名注释）。
        if n_channels >= 13:
            planes[:, 12] = _facade()._neighbor_all(mine) & empty
            if n_channels >= 14:
                planes[:, 13] = _facade()._neighbor_all(theirs) & empty

        # 通道 10/11/14/15: 气数=1 / =2 掩码（整批向量化连通块标注 + **去重**气数）
        # 同上：组合权掩码只是 0/1，fp16 逐位精确
        my_lib1 = np.zeros((B, n, n), dtype=np.float16)
        op_lib1 = np.zeros((B, n, n), dtype=np.float16)
        my_lib2 = np.zeros((B, n, n), dtype=np.float16) if n_channels >= 15 else None
        op_lib2 = np.zeros((B, n, n), dtype=np.float16) if n_channels >= 15 else None
        # 这里**不再**算「每颗子的空邻点数」（旧的 `neigh_empty`）：那个量数的是
        #   「(子, 气) 关联次数」而不是「去重气点数」，U 形块会被多算（曾经的气数口径
        #   bug，见 `_distinct_liberty_counts` 的 docstring）。去重直接在块号层面做，
        #   所以这 4 次移位累加整体删掉 —— 新算法比旧的入射计数**只贵一点点**。
        # 并行标注：scipy.ndimage.label 释放 GIL，两个颜色的标注可真正并行
        def _label_and_mark(mask, lib_plane1, lib_plane2):
            if not mask.any():
                return
            labelled, num = _scipy_label(mask, structure=_facade()._STRUCT3)
            if num == 0:
                return
            lib_counts = _facade()._distinct_liberty_counts(labelled, num, empty)
            # 每格的气数（整块口径，= 去重空点数，与单图 `_group_liberty_count` 相同）。
            # **物化一次、比较两次** —— 通道 14/15 因此相对通道 10/11 只多一次 `==2`
            # 比较，不多一遍 flood fill。
            per = lib_counts[labelled]
            lib_plane1[(per == 1) & mask] = 1.0
            if lib_plane2 is not None:
                lib_plane2[(per == 2) & mask] = 1.0

        # 两个颜色分派：**大**批量走线程池（`scipy.ndimage.label` 释放 GIL，真并行），
        # **小**批量直接顺序跑。
        # 这不是拆掉并行，而是按实测给并行设门槛。去重核（`_distinct_liberty_counts`）
        #   是 ~30 次**小** numpy 调用，每次都要过一遍 GIL；B=1（19 路 = 361 元素）时
        #   numpy 根本不释放 GIL，于是两次 submit 的 GIL 乒乓**比活本身还贵**。
        # **交叉点对机器/盘面分布/库版本/系统负载都敏感，且压在噪声边缘** ——
        #   下面是本机（Ryzen 7 5800H，8 核 16 线程；19 路 17ch；密度 0.62/0.35 各
        #   三轮，每轮逐次交错两分支、取中位数；测量时并行批里还有其他任务在跑）的
        #   **三轮范围**，别当常量：
        #       B   elems    池 vs 顺序（三轮范围）
        #       1    361     +59.7% ~ +106.7%
        #       8   2888     +42.6%  ~ +76.5%
        #       16  5776     +27.9%  ~ +52.1%
        #       24  8664     +10.4%  ~ +27.4%
        #       32 11552     +5.5%   ~ +19.0%   （训练预取档 —— 净亏）
        #       48 17328     -5.6%   ~ +6.9%    （零附近摆动，三轮正负不一）
        #       64 23104     -7.3%   ~ -0.6%    （小幅净赚，仍在噪声边缘）
        #   即 B≤32（真实使用规模）**三轮全部净亏**，交叉点 ≈ 1.7万~2.3万元素。
        #   review 机与控制器机在 B≤48（≤17328 元素）上**全部净亏**
        #   （+12%~+103%、+111%~+173%），见模块级 `_LIB_PARALLEL_MIN_ELEMS` 注释。
        #   **重测方法**：把门槛临时设成 0（恒走池）与 1<<62（恒走顺序），在**同一
        #   进程内逐次交错**（顺序一次、池一次地来回切），各跑若干轮取**中位数**
        #   （本机漂移可达 ±20%，不交错必然测歪）：
        #       old = gr._LIB_PARALLEL_MIN_ELEMS
        #       gr._LIB_PARALLEL_MIN_ELEMS = 1 << 62   # 顺序
        #       ... 每档 B 交错采样，取两组各自的中位数 ...
        #       gr._LIB_PARALLEL_MIN_ELEMS = 0          # 线程池
        #   两条分支的输出**逐位相同**（已核对），所以这个门是纯性能开关、不影响语义。
        #   这跟本仓库已有的「按盘口分派标量/向量两条路」是同一个套路（见 3427b9f）。
        if boards.size >= _facade()._LIB_PARALLEL_MIN_ELEMS:
            future_my = _facade()._label_pool.submit(_label_and_mark,
                                           boards == to_play, my_lib1, my_lib2)
            future_op = _facade()._label_pool.submit(_label_and_mark,
                                           boards == -to_play, op_lib1, op_lib2)
            future_my.result()
            future_op.result()
        else:
            _label_and_mark(boards == to_play, my_lib1, my_lib2)
            _label_and_mark(boards == -to_play, op_lib1, op_lib2)

        planes[:, 10] = my_lib1
        planes[:, 11] = op_lib1
        # 逐格判 `>= idx + 1`（见单图版同名注释）
        if n_channels >= 15:
            planes[:, 14] = my_lib2
            if n_channels >= 16:
                planes[:, 15] = op_lib2
        return planes
