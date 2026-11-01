"""
围棋规则引擎（纯 Python + numpy）。

这是整个项目的规则真相来源（single source of truth）。
同时服务于：
  - 棋谱重放（SGF -> 状态张量）
  - 自我对弈（将来）
  - 评估

规则范围（按诊断结论取舍，聚焦监督学习可用的最小正确集）：
  - 提子（连通块气计算）
  - 打劫 —— **完全由位置超级劫承载，没有单独的劫禁**。Tromp-Taylor 规则 6 的全文只有
    「A turn is either a pass; or a move that doesn't repeat an earlier grid coloring.」
    一句，**没有** ko-capture 从句（全文见 `GoBoard` 类 docstring），所以本引擎**不设**
    「不能回提劫」的禁令：`play()` 曾经那道 `move == self.ko_point` 的劫禁已于
    P2.6a-2c 删掉，经典单子劫由 PSK 独立覆盖，而「多子提子形成的劫」的立即回提
    按 TT 本就合法。`ko_point` 随之降为「上一手是否形成简单劫」的**只读信息位**。
  - 禁自杀（落子后自身无气且未提子则非法）—— **相对 TT 的有意偏离**：TT 规则**本身
    允许自杀**。TT 规则 5 就是「coloring an empty point one's own color; then clearing
    the opponent color, **and then clearing one's own color**」——「清自己的子」那一步
    就是自提（自杀），Tromp-Taylor 并不禁它；Tromp 原话：「Suicide. Neutral; I have a
    slight preference for allowing it.」本引擎选择**禁止**自杀，是向日式 / OpenSpiel
    等多数规则集靠拢的**取舍**，不是 TT 合规要求。**别拿 TT 原文来「纠正」这一条。**
  - pass（连续两次 pass 终局）
  - 中国规则计分：数子法（区域计分）+ 贴目 7.5
    （计分算法与 Tromp-Taylor 等价：空点归最近同色连通块；差异见 score() 注释）
  - 位置超级劫（PSK）：确定性 Zobrist 哈希 + 重复局面历史，**并已接入合法性**。
    重复判定的键是 **position-only**（`position_hash()`，只含棋盘染色）——
    Tromp-Taylor / OpenSpiel 口径；`hash()` 是含行棋方的通用局面指纹，**不用于**
    重复判定（见「Zobrist 哈希与重复局面」段与 position_hash 的 docstring）
未实现（监督学习不需要）：积攒劫、多劫循环判定、终局死子人工判定。

 合法性判据**只有一套**：`get_legal_moves()` 定义它（那里判**三条**：
空点 / 禁自杀 / PSK；经典单子劫由 PSK 覆盖，**不单独判**），`play()` 逐条照判
（P2.6a-2c 起）。两点必须记住：
  - 重复**不是终局条件**：Tromp-Taylor 规则 6/8 下重复是**非法手**，终局是两次连续
    pass（`is_terminal()` 的语义，见其 docstring）。
  - **`play()` 判的是同一套**（P2.6a-2c 起：占点 / 禁自杀 / PSK，pass 豁免），
    所以两条路径对**任意手**给出相同答案 —— 掩码是合法点集合的**唯一**真相源，
    而 `play()` 是它唯一的执行口，二者不再有分工也没有偏差。
    逐点对拍由 `tests/test_go_rules_legality.py::test_play_and_mask_agree_on_every_move`
    钉住；改动其中任何一侧的判定时，那条测试会红。

---- 动作空间（OpenSpiel 风格，P2.6a-2b-2）----
三套编码并存，**各自的 pass 编号不同**，这是本引擎最容易静默出错的地方：
  - **棋盘方言**：`play()` / `move_history` / `feature_planes` 历史通道 / MCTS 的
    `path_moves` / webui 与 cli_play 的 `PASS = -1` —— pass 记作 **-1**；
  - **动作空间**：`GoBoard.PASS`（= `n*n`）、`num_actions()`（= `n*n+1`）、
    `legal_actions()`、`is_legal()`、MCTS 的树内编码（`n_actions - 1`）——
    pass 记作 **n*n**；
  - **掩码**：长度恒为 n*n，**没有** pass 槽位。
所以 `is_legal(-1)` 为 **False**（越界）而 `play(-1)` 为 **True**（合法 pass）；
`is_legal(PASS)` 为 **True** 而 `play(PASS)` 为 **False**（越界）——
**这两对都不可比**，`is_legal()` 的返回值不能拿去预判 `play()` 的返回值，
要落一个动作编号必须先换算：`play(-1 if a == board.PASS else a)`。
PASS 恒合法且**不查 PSK**：pass 不改变染色，`position_hash_after_move(-1)` 恒等于
当前键（该键必然已在历史里），谓词恒为真，接上去就会把所有 pass 判成非法、
对局永远无法终局。完整说明见「动作空间」段与各方法 docstring。
"""


# ----------------------------------------------------------------------------
# P1-2 拆分说明：本文件是 src/game/go/ 包的**兼容 facade**。
# 包内分层：coords(对称) / zobrist(Zobrist 表) / features(特征平面) / rules(行棋)
#   / actions(动作) / groups(棋块) / hashing(哈希与重复) / scoring(数目) / board(GoBoard 组装)。
# 下方 kernel 段（_label_pool / _LIB_PARALLEL_MIN_ELEMS / _STRUCT3 / _LIB_DIR_SLICES /
#   _neighbor_all / _distinct_liberty_counts / _warn_ko_out_of_range_once / _ko_range_warned）
#   **有意留在本模块**：test_go_feature_planes_v21 用 monkeypatch.setattr(gr, ...) 与
#   gr._ko_range_warned = False 打在本模块 dict 上；go/features.py 经 _facade() 在
#   调用时解析这些名字，补丁契约原样生效。
# 文件尾逐名显式 re-export 包内公开名（不用 import *）：所有既有的
#   `from src.game.go_rules import X` 与 `go_rules.X` 用法字节不变。
# 不要在本文件新增逻辑；新逻辑进 src/game/go/ 对应分层模块。
# ----------------------------------------------------------------------------

import warnings

import numpy as np
from concurrent.futures import ThreadPoolExecutor


_label_pool = ThreadPoolExecutor(max_workers=2)

# `feature_planes_batched` 里「两个颜色要不要分派到线程池」的门槛，按**元素数**
# （= B·n²）而不是按 B 计 —— 真正决定 GIL 乒乓划不划算的是数组多大。
#
# **这个数是「实测交叉点上界再放 ~10 倍」的保守值，不是任何一台机器的交叉点。**
#   三台机器各自实测（方法：强制两分支各跑，同一进程内**逐次交错**，各取中位数 ——
#   详见 `feature_planes_batched` 里的分派注释），交叉点互不一致，而 **≤17328
#   元素（B≤48 @19 路）这一档 review 机与控制器机全部测到净亏、本机在大 batch
#   附近正负不一**（本机 B=48 的三轮里两轮反而是净赚，故**不能**说三台一致）：
#     · review 机（19 路 17ch）：B=1..48 **全部净亏**。
# 这里**不给百分比**：拿到那组数字的人没留下出处，本任务的 brief 也只给了
#         「全部净亏」，实现者本人从未在该机上跑过 —— 宁可少写，不可写一个查不到
#         来源的区间。控制器机与本机的区间见下（那两台有可复现的测量方法）。
#     · 控制器机（16 核，19 路 62% 密度 17ch，交错 200 次中位数）：
#       B=1..48 **全部净亏**（+111% ~ +173%）。
#     · 本机（Ryzen 7 5800H，8 核 16 线程，19 路 17ch，密度 0.62/0.35 × 3 轮）：
#       B=1..32（≤11552 元素）**全部净亏**（+5.5% ~ +107%）；B=48（17328）在零
#       附近摆动（-5.6% ~ +6.9%，三轮正负不一）；只有 B=64（23104）测到小幅净赚
#       （-7.3% ~ -0.6%）。即本机交叉点 ≈ 1.7万~2.3万元素，且压在噪声边缘。
#   「线程池在哪里开始赚」对**机器 + 盘面分布 + 库版本 + 当时的系统负载**都敏感
#   （本机测量时并行批里还有其他任务在跑，绝对值偏高、对池的偏置不为零）。
#   取 200_000（19 路约 B=555）≈ 观测到的最大交叉点的 10 倍，于是**真实使用规模下
#   这条分支永不进入**：训练预取 B=32（11552 元素）、MCTS B=1（361 元素），都远在
# 门槛之下。 **换机器必须重测，别把这个数当事实**：重测方法写在
#   `feature_planes_batched` 的分派注释里（强制两分支各跑一次、交错、中位数；
#   两分支输出逐位相同，是纯性能开关）。
_LIB_PARALLEL_MIN_ELEMS = 200_000

# scipy.ndimage.label 的 4 邻域 3D 结构元素（模块级常量，避免每次调用重建）
_STRUCT3 = np.zeros((3, 3, 3), dtype=bool)
_STRUCT3[1] = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)


# ---- 17 通道特征平面的三个共享核 --------------------------------------------
# 单图 `GoBoard.feature_planes` 与批量 `GoBoard.feature_planes_batched` 共用下面
# 三个函数：**眼位**（`_neighbor_all`）与**块气**（`_distinct_liberty_counts`）的判定
# 口径必须只有一份实现，否则两条路径的通道 10/11/12/13/14/15 会随实现漂移
# （而这些通道的输出最终进的是同一份模型输入平面）。放模块级而不是做成方法，是因为
# `feature_planes_batched` 是 `@staticmethod`（只拿到裸 int8 board，没有 GoBoard 实例）。

def _neighbor_all(mask):
    """返回「4 个正交邻点全为 True」的点掩码。接受任意前置维（(n,n) 或 (B,n,n)）。

    四个方向的移位比较，没有内点掩码、没有分支 —— 「严格内点」是**结构性**的：
    行/列两个方向各自先 `zeros_like` 再把 mask 挪一格**赋值**进去，于是该方向的
    第 0 行（或第 0 列）从没被赋值、恒为 False；末行/末列被赋值填过却**没有**对应的
    `&=`（盘外那一维不存在），所以各补一次显式清零。四边因此自动出局。

     三个都必须记住的写法约束（每条都只会给出「看起来能跑」的错值，不抛异常）：
      1. 行/列永远是**最后两轴**，`...` 只吃前面的轴。`out[..., 1:, :]` 是**行**，
         `out[..., :, 1:]` 才是**列**；写反 → 结果恒为全 False。
      2. 每个方向的第一个动作必须是**赋值**（`=`），不能是 `&=`：`zeros & x` 恒为
         False，四步全 `&=` 会把整张掩码抹平。
      3. 行方向与列方向必须落在**两张独立**的数组上（`up` / `lf`）：在同一个
         `out` 上先做行方向再 `out[..., :, 1:] = ...`，第二次赋值会把行方向的结果
         整片覆盖掉。
     边长 1 / 2 时四个方向全落在空切片或只剩边界，结果恒为全 False —— 同样正确。

    性能（19×19 bool，CPU，`time.perf_counter` × 4000 次取均值）：
    本函数（2 次分配）**12.5 µs**；写成 4 次分配（上下左右各一张临时量再 `&`）
    实测 **23.3 µs**；1 次分配 + 3 次清零 **12.3 µs**（差别在噪声内）。
    批量路径每调要跑 2 次（两个颜色），所以这里翻倍就是 17 通道相对 12 通道的
    眼位成本 —— 选 2 次分配那一版省下 0.9 µs/通道（B=32 时省 30 µs/通道）。
    """

    def _shift_axis(mask, axis):
        """沿 `axis`（-2 = 行 / -1 = 列）做「上下都邻」的两条件合并。"""
        t = np.zeros_like(mask)
        if axis == -2:                      # 行
            t[..., 1:, :] = mask[..., :-1, :]
            t[..., :-1, :] &= mask[..., 1:, :]
            t[..., -1, :] = False
        else:                               # 列
            t[..., :, 1:] = mask[..., :, :-1]
            t[..., :, :-1] &= mask[..., :, 1:]
            t[..., :, -1] = False
        return t

    return _shift_axis(mask, -2) & _shift_axis(mask, -1)


# 四个正交方向上「位置 → 相邻子」的取样切片。`_LIB_DIR_SLICES[d] = (dst, src)`：
# 在 `dst` 指定的那些位置上，读 `src` 指定的那个**邻点**的块号（邻点不是该颜色 ⇒ 0）。
# `dst`/`src` 的形状必须逐轴相同（都是整块切掉一行**或**一列），否则后面没法把两张表
#   逐元素互相比 —— 写成 (B,n-1,n) 对 (B,n,n-1) 就会 broadcasting 失败。
# 边界那一圈**故意不写**（`np.zeros` 保持 0）：那里本来就没有邻子，0 正是要的语义。
#   代价是这 4 张表必须每次新建（复用缓冲会带上一次调用的脏边界）。
_LIB_DIR_SLICES = (
    ((slice(None), slice(0, -1), slice(None)), (slice(None), slice(1, None), slice(None))),  # 邻子在下方
    ((slice(None), slice(1, None), slice(None)), (slice(None), slice(0, -1), slice(None))),  # 邻子在上方
    ((slice(None), slice(None), slice(0, -1)), (slice(None), slice(None), slice(1, None))),  # 邻子在右方
    ((slice(None), slice(None), slice(1, None)), (slice(None), slice(None), slice(0, -1))),  # 邻子在左方
)


def _distinct_liberty_counts(labelled, num, empty):
    """整批返回「每块的气数」，形状 `(num + 1,)` int64。**口径：去重空点个数**。

    与单图 `GoBoard._group_liberty_count`（flood fill + `set((r, c))`）**逐块相同**：
    一个空点被同块的两颗子共享时，对该块**只算 1 气**。

     **口径订正（P4.3-fix）**：批量路径此前用「入射计数」——对块内每颗子求自己的
      空邻点数再 `bincount` 求和，那数的是「(子, 气) 关联**次数**」而不是「去重坐标
      **数**」。U 形块（围棋里极常见的形状，两颗子夹住同一个气点）因此被多算：一个
      **真实 2 气**的 U 形块按入射算是 3~5 气，于是它既不进通道 10/11（「气==1」）
      也不进通道 14/15（「气==2」）—— **两个 bucket 都漏**。单图侧一直是对的（`set`
      天然去重），所以这是批量侧的纯 bug，不是取舍：修批量侧，标量侧不动。
      代价要记账：12 通道路径的**取值**随之变化（见 task-p4-3-fix-report.md 的
      「输入分布变更说明」，P4.12 run.txt / P4.13 GoAI 双代要用）。

    实现（O(B·n²)，既不排序、也没有 `(num+1)·n²` 的巨型 bincount）：
      把「(空点 q, 邻子 p, 块号 g)」的关联拆成**按方向**的 4 张表 —— 第 d 张在每个
      位置 q 上记「q 在方向 d 上的邻子属于哪块」（邻子不是该颜色 ⇒ 0；**这一步不判
      q 是否为空**，判空留给下面的 `fresh` 掩码，省一次 masked copy）。气 = 对每个
      **空点** q 收集到的**非零块号集合的大小**，去重分两步：
        1. **同一方向内天然不重复**：给定 q 与方向 d，q 在 d 上的邻点位置唯一，
           所以 (q, d) 至多贡献一个块号。
        2. **跨方向去重**：块号 k 在 q 上算「新」当且仅当 k>0 ∧ q 为空 ∧ q 的**其它**
           方向都没报过 k。链式写法（对第 k 个方向逐个与前 k 个方向比）正好覆盖
           C(4,2)=6 对方向组合。
       **只与紧邻的前一个方向比（`k != d_{k-1}`）是不够的** —— 形如 (1, 2, 1, 3) 的
        跨位撞号会漏掉，`test_liberty_count_is_distinct_not_incidence` 的第 ④ 个形状
        （黑 {(1,2),(2,1),(2,2)} + 空 (0,2)(1,1)）专抓这个。
       **不要用单个 `last[q]` 槽记「上一个块号」** —— 同一个 q 上可能有 3~4 个**不同**
        块号，单槽会把「第 3 个方向报回第 1 个方向的块号」误判成重复。
       **不要把不同方向的结果「加」进同一个 key 槽**（`key += seen_k`）—— 一个 q
        可以同时邻接 3~4 个**不同**块号，相加会撞出一个既不是块号也不在任何 bin 里的值。
       `np.bincount` 只**累加**、不去重，所以「是不是新出现」必须在累加**之前**判完。
        这里借 `bincount(x, weights=w)` 的权重位把那张 0/1 掩码直接送进去（`w=0` 的项
        贡献 0），**省掉一次把掩码写回标签数组的 masked copy** —— 那一步是本函数
        曾经的真正瓶颈（`np.where` / `int32*bool` / `np.copyto(where=)` 在 19 路 B=32
        上各要 6~14 µs，而 `bincount(weights=)` 只要 2.2 µs）。

    实测代价（19 路 62% 密度，`time.perf_counter`，warmup 40 + 400 reps 均值，单颜色，
    含 `scipy.ndimage.label` 本身）：
        B=1  0.035 ms    B=8  0.081 ms    B=32 0.228 ms
    同机旧的「入射计数 + neigh_empty」是 0.019 / 0.044 / 0.122 ms
    （`label` 本身占 0.024 / 0.039 / 0.093 ms，两者都含）。整条 `feature_planes_batched`
    的前后对比（B=1 **-22.6%** / B=8 **-4.2%** / B=32 **+31.7%**）见
    task-p4-3-fix-report.md §2 —— B=32 那档**微超 +30% 的目标**，取舍在该报告里说明。
    """
    lab = np.asarray(labelled)
    shape = lab.shape
    seen = []
    for dst, src in _LIB_DIR_SLICES:       # 纯移位拷贝，**不乘 empty 掩码**
        buf = np.zeros(shape, dtype=np.int32)
        buf[dst] = lab[src]
        seen.append(buf)
    fresh = np.empty(shape, dtype=bool)
    dup = np.empty(shape, dtype=bool)
    lib = np.zeros(num + 1, dtype=np.float64)
    for k in range(4):
        cur = seen[k]
        np.greater(cur, 0, out=fresh)      # 邻子必须是本颜色的子
        np.logical_and(fresh, empty, out=fresh)   # 且该点本身是空的
        for j in range(k):                 # 链式：与**全部**先前方向比
            np.not_equal(cur, seen[j], out=dup)
            np.logical_and(fresh, dup, out=fresh)
        lib += np.bincount(cur.ravel(), weights=fresh.ravel(), minlength=num + 1)
    return lib.astype(np.int64)


def _warn_ko_out_of_range_once(bad, n):
    """`ko` 越界时告警，**至多响一次**。返回 None（调用方直接忽略返回值）。

    为什么不抛：`feature_planes_batched` 跑在训练预取线程上
    （`SupervisedDataset.sample_batch_numpy`），在那里抛异常会打挂预取、进而打挂训练；
    而 `ko` 是**外部数据**（npz 的一列），坏值应该被**降级**而不是让整批崩掉。
    为什么不用 `warnings` 自带的去重：两个调用点是**两行代码**，Python 的 "default"
    过滤器按「位置」去重，于是同进程里两条路径各告警一次 = 两次；这里用模块级
    `_ko_range_warned` 闩锁，测试用它做复位。

     **「只响一次」是有条件的保证，不是无条件的**（Fix3 更正 —— 原 docstring 写
    「整个进程只响一次」，代码并不严格兑现）：
      · **单线程下**才严格成立：这里是「先读 `_ko_range_warned`、再置位」的
        check-then-set，**没有锁**。两个预取线程同时撞上坏 `ko` 时可能都读到
        False，于是**各响一次**（重复告警，无害）。
      · **不再复位**：生产路径没有任何地方把它清回 False（只有测试会）。所以一个在
        第 0 步就踩到坏 `ko` 的训练任务，**后面出现的新的坏值不会再有任何信号**。
    两者都是有意接受：这里的目的是「别让告警刷屏/打挂训练」，不是「精确统计坏值」。
    要精确统计就别依赖告警，去查数据。
    """
    global _ko_range_warned
    if _ko_range_warned:
        return
    _ko_range_warned = True
    bad = np.asarray(bad)
    uniq = np.unique(bad)
    shown = uniq[:4]
    warnings.warn(
        f"ko 越界（合法取值只有 -1 表示无劫，或 0..{n * n - 1} 的扁平坐标）："
        f"{bad.size} 个样本，取值 {shown.tolist()}{' …' if uniq.size > 4 else ''}。"
        f"已按「无劫」处理：通道 16 留全零，通道 8 不再排除该点。"
        f"后续同类的坏值不再告警。",
        RuntimeWarning, stacklevel=3)


_ko_range_warned = False


# ---- facade re-exports（逐名显式；勿改签名/勿增逻辑）--------------------------
from src.game.go.coords import SYMMETRIES, transform_coord
from src.game.go.features import _check_n_channels
from src.game.go.zobrist import (
    _ZOBRIST_STRIDE,
    _ZOBRIST_TABLE,
    _zobrist_entry,
    _zobrist_key,
    _zkey_array,
)
from src.game.go.board import GoBoard
