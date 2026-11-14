# -*- coding: utf-8 -*-
"""V7 特征的 **GPU 张量实现**（torch、设备无关；CPU 可跑、可与 numpy 版对拍）。

----
**定位（goal-9217919d 的第二条加速路径）**

numpy 版（:mod:`src.features.v7`）在预取 worker 里逐批算 22 通道，A 段训练日志里
``d``（数据等待）占 59% 墙钟——特征计算跟不上 GPU。两条加速路径：

  1. **编译化**（已完成）：ladder DFS 的 numba 内核
     （:mod:`src.features.v7_ladders_fast`，15.9x，占热点 99%）。
  2. **GPU 张量**（本模块）：把特征计算整体搬到 device 上——CPU 只传原始
     盘面/坐标列， ``(B,22,19,19)`` 的空间平面与 Benson 属地图在 GPU 上算。

----
**逐位一致承诺与实现口径**

输出与 numpy 版 :func:`src.features.v7.spatial_channels_v7` **逐位相同**
（空间通道取值域 {0,1}，fp16 无损）。达成方式不是「重写一遍碰运气」，而是
三条结构性保证：

  1. **所有下游只依赖「分区」，不依赖「标号」**。scipy 的连通块标号与本模块的
     「块内最小扁平下标」标号数值不同，但气数（每链去重空点数）、Benson 的
     vital 计数/判死、围空落笔全部由分区决定 ⇒ 分区一致 ⇒ 输出逐位一致。
  2. **校验与解析复用 numpy 版的同一批函数**（``_as_batch_boards`` /
     ``_as_to_play`` / ``_as_ko`` / ``_as_batch_moves`` /
     ``resolve_ladder_boards``）——报错信息、容错口径（ko 越界静默跳过等）
     与 numpy 版一字不差。
  3. **全局 19 维不张量化**：它是 ``(B,19)`` 的 38 KB 标量（B=512），
     张量化零性能收益、纯增对拍面 ⇒ 直接调 numpy 版 :func:`global_features_v7`
     再搬运（逐位一致是平凡的）。张量化的价值全在空间通道。

----
**各通道的实现映射**

  ============  ==========================================================
  通道          实现
  ============  ==========================================================
  ch0           常量 1（on-board；**不能改黑**，见 v7.py 的 docstring）
  ch1 / ch2     绝对色 ``b>0`` / ``b<0``
  ch3/4/5       `_chain_lib_counts`：torch 连通块 + (空点,链) 对去重计数
                —— 与 ``go_rules._distinct_liberty_counts`` 同口径
                （「(空点 q, 链 g) 关联只数一次」，U 形眼不多算）
  ch6           `_ko_plane_tensor`（越界静默跳过）
  ch7/8/20/21   恒 0（encore-only / 源码从未写入 / second-encore）
  ch9..13       `history_five_tensor`（opp,pla,opp,pla,opp 交错；
                pass/-1 占位不前挤——``-1`` 的两个含义在此输出相同）
  ch14..17      **不张量化**：DFS 搜索留在 CPU（numba 快路径
                `v7_ladders.ladder_channels`，含其自带的历史门控与回退链），
                算完搬运 —— 搜索是分支密集的栈式 DFS，SIMT 不擅长；
                且 numba 路径已被 25 条测试钉死，复用即免费拿到逐位一致
  ch18/19       `calculate_area_tensor`：Benson 定点迭代的 torch 版
                （链/区域标注 + vital 对 + 定点判死 + 围空，逐字对照
                ``board.cpp:1949-2244`` 与 v7.py 的移植）
  ============  ==========================================================

----
**连通块标注（torch 版 scipy.ndimage.label）**

`_cc_labels` 用「最小标号传播 + 指针跳跃」：每个连通块收敛到「块内最小扁平
下标」，再加 batch 偏移（``b*n*n``）做成**全批唯一**标号——与 scipy
「``_STRUCT3`` 第 0 轴是单位阵 ⇒ 块号全批唯一」的约定同构，后面所有
``bincount``/查表才能共用一张全批表。收敛性：传播单调下降、有下界（块内最小
下标），不动点处逐点等于块内最小值（论证见函数 docstring）；指针跳跃把
迭代数从 O(直径) 压到近 O(log)。迭代上限 ``N+16`` 纯防御（数学上到不了），
超限抛 RuntimeError 由调度层回退 numpy。

----
**与训练管线的接法（flag 控制 + 回退链）**

调度层（``batches.py`` / ``train_sft.py``，见集成轮次）：flag 开且 torch
可用 ⇒ 走本模块；任何异常（ImportError / RuntimeError / CUDA 不可用）⇒
回退 numpy 版。预取 worker 的 fork 约束不变：**worker 内不碰 device**，
张量路径只在主进程/主循环里跑（集成轮次的接线遵守
``tests/test_prefetch_fork_order.py`` 的切片扫描）。
"""

import numpy as np
import torch

from src.features.v7 import (
    BOARD_SIZE,
    SPATIAL_CHANNELS,
    GLOBAL_CHANNELS,
    HISTORY_MOVES,
    KOMI_SCALE,
    DEFAULT_RULES_FLAGS,
    FLAG_SCORING_TERRITORY,
    FLAG_TAX_MASK,
    FLAG_KO_MASK,
    FLAG_MULTISTONE_SUICIDE,
    FLAG_HAS_BUTTON,
    SCORING_AREA,
    SCORING_TERRITORY,
    TAX_NONE,
    TAX_SEKI,
    TAX_ALL,
    KO_SIMPLE,
    KO_POSITIONAL,
    KO_SITUATIONAL,
    LADDER_CH_BASE,
    SPATIAL_DTYPE,
    GLOBAL_DTYPE,
    GameRow,
    LadderBoards,
    resolve_ladder_boards,
    _as_batch_boards,
    _as_batch_moves,
    _as_to_play,
    _as_ko,
    _HISTORY_SLOTS,
    global_features_v7,
)
from src.features.v7_ladders import ladder_channels

__all__ = [
    'tensor_features_available',
    'liberties_123_tensor',
    'history_five_tensor',
    'calculate_area_tensor',
    'area_ownership_map_tensor',
    'spatial_channels_v7_tensor',
    'v7_features_tensor',
]

# 4 个正交方向（与 v7._NB4_DIRS / go_rules._STRUCT3 的十字同族）。
_DIRS4 = ((-1, 0), (1, 0), (0, -1), (0, 1))


def tensor_features_available():
    """调度层用：torch 可导入即视为可用（设备在调用点再探）。"""
    return True


# --------------------------------------------------------------------------- #
# 基础张量核：平移 / 膨胀 / 连通块
# --------------------------------------------------------------------------- #

def _shift_fill(t, dr, dc, fill):
    """``(B,n,n)`` 张量按 ``(dr,dc)`` 平移一格，越界填 ``fill``（**不环绕**）。

    与 ``v7._shift4`` 同一语义（``np.roll`` 会环绕、边界会读到对面的子，是静默
    错——那条注释在这里同样成立）。
    """
    out = torch.full_like(t, fill)
    if dr == -1:
        r_src, r_dst = slice(1, None), slice(0, -1)
    elif dr == 1:
        r_src, r_dst = slice(0, -1), slice(1, None)
    else:
        r_src, r_dst = slice(None), slice(None)
    if dc == -1:
        c_src, c_dst = slice(1, None), slice(0, -1)
    elif dc == 1:
        c_src, c_dst = slice(0, -1), slice(1, None)
    else:
        c_src, c_dst = slice(None), slice(None)
    out[:, r_dst, c_dst] = t[:, r_src, c_src]
    return out


def _dilate4(mask):
    """4 邻域二元膨胀（含原掩码）—— ``scipy.ndimage.binary_dilation(m, _STRUCT3)`` 的 torch 版。"""
    out = mask.clone()
    for dr, dc in _DIRS4:
        out |= _shift_fill(mask, dr, dc, False)
    return out


def _cc_labels(mask):
    """4 邻域连通块标注 —— ``scipy.ndimage.label(mask, _STRUCT3)`` 的分区等价 torch 版。

    返回 ``(B,n,n)`` int64：连通块内每点 = 「块内最小扁平下标 + ``b*n*n + 1``」
    （**全批唯一**，与 scipy 的「``_STRUCT3`` 第 0 轴是单位阵 ⇒ 块号全批唯一」
    同构；标号数值与 scipy 不同——所有下游只依赖分区），非块点 = 0。

    算法：最小标号传播 + 指针跳跃。
      · 传播：每点取「自己 + 4 邻」标号的最小值（背景/越界 = 哨兵 ``N``），
        单调下降、有下界（块内最小下标）⇒ 必收敛。
      · 指针跳跃：``lab[p] = min(lab[p], lab[lab[p]])``。不变量「lab[p] 恒为
        同块成员的下标」逐步成立（自环起点 + 邻域传播都只在块内取值，跳跃
        沿成员下标走不跨块）⇒ 收敛不动点处，对块内任意 r 有
        ``lab[p] ≤ lab[r]``（沿邻接路径链式传递）且 ``lab[p]`` 是块内下标
        ⇒ ``lab[p] == 块内最小扁平下标``。
      · 迭代上限 ``N+16`` 纯防御（纯传播也已 ≤ 直径 ≤ N-1 步收敛），
        超限抛 RuntimeError，由调度层回退 numpy。
    """
    B, n, _ = mask.shape
    N = n * n
    dev = mask.device
    flat = mask.reshape(B, N)
    idx = torch.arange(N, device=dev, dtype=torch.long).unsqueeze(0).expand(B, -1)
    nbig = N  # 背景/越界哨兵（> 任何板内下标 0..N-1）
    lab = torch.where(flat, idx, torch.full_like(idx, nbig))
    cap = N + 16
    it = 0
    while True:
        m3 = lab.reshape(B, n, n)
        acc = m3
        for dr, dc in _DIRS4:
            acc = torch.minimum(acc, _shift_fill(m3, dr, dc, nbig))
        acc = torch.where(flat, acc.reshape(B, N), nbig)
        # 指针跳跃：ext[nbig] = nbig（背景自指）⇒ gather 永不越界
        ext = torch.cat([acc, torch.full((B, 1), nbig, device=dev, dtype=torch.long)], dim=1)
        jumped = ext.gather(1, acc)
        new = torch.where(flat, torch.minimum(acc, jumped), nbig)
        if bool((new == lab).all()):
            lab = new
            break
        lab = new
        it += 1
        if it > cap:
            raise RuntimeError(
                f'_cc_labels 不收敛（>{cap} 轮）——理论不可能，请报 bug')
    b_off = (torch.arange(B, device=dev, dtype=torch.long) * N).reshape(B, 1)
    out = torch.where(flat, lab + b_off + 1, torch.zeros_like(lab))
    return out.reshape(B, n, n)


# --------------------------------------------------------------------------- #
# ch3/4/5 · 每链去重气数（与 _distinct_liberty_counts 同口径）
# --------------------------------------------------------------------------- #

def _chain_lib_counts(stone_mask, empty_mask):
    """每条链的「去重气数」→ ``(B,n,n)`` int64（非链点 = 0）。

    口径与 ``go_rules._distinct_liberty_counts`` 逐位同构：一个空点被同块的多颗
    子夹住（U 形眼）时对该块**只算 1 气**——按「(空点, 链)」关联去重，不按
    「(子, 气) 入射」计数（后者正是 P4.3 修掉的那个 bug，勿倒退）。
    """
    B, n, _ = stone_mask.shape
    N = n * n
    dev = stone_mask.device
    lab = _cc_labels(stone_mask)                       # 0=非链，1..B*N=链（全批唯一）
    pairs = []
    for dr, dc in _DIRS4:
        nb = _shift_fill(lab, dr, dc, 0)               # 越界=0（非链）
        m = empty_mask & (nb > 0)
        if bool(m.any()):
            bidx, r, c = torch.nonzero(m, as_tuple=True)
            pt = bidx * N + r * n + c                  # 全批扁平点号
            ch = nb[bidx, r, c]
            pairs.append(pt * (B * N + 1) + ch)        # (点,链) 唯一编码
    if not pairs:
        return torch.zeros(B, n, n, dtype=torch.long, device=dev)
    key = torch.unique(torch.cat(pairs))
    ch = key % (B * N + 1)
    table = torch.bincount(ch, minlength=B * N + 1)    # 每链的去重空点数
    return table[lab]                                  # 链点 → 该链气数；背景 → table[0]=0


def liberties_123_tensor(boards):
    """``(B,3,n,n)`` bool —— :func:`src.features.v7.liberties_123` 的 torch 版（ch3/4/5）。

    每色各标一次连通块、物化一次气数、比较三次（与 numpy 版同构）；两色掩码
    不相交，``|=` 累加与拼接等价。
    """
    empty = boards == 0
    out = None
    for color in (1, -1):
        mask = boards == color
        per = _chain_lib_counts(mask, empty)
        ch = torch.stack([(per == k + 1) & mask for k in range(3)], dim=1)
        out = ch if out is None else (out | ch)
    if out is None:                                    # B==0 的退化批
        B, n = boards.shape[0], boards.shape[1]
        out = torch.zeros(B, 3, n, n, dtype=torch.bool, device=boards.device)
    return out


# --------------------------------------------------------------------------- #
# ch6 / ch9..13
# --------------------------------------------------------------------------- #

def _ko_plane_tensor(kos, n):
    """``(B,n,n)`` bool —— :func:`src.features.v7._ko_plane` 的 torch 版。

    越界的 ko 值**静默跳过**（与 numpy 版同一容错：只丢一个点，不让预取死掉）。
    """
    B = kos.shape[0]
    out = torch.zeros(B, n, n, dtype=torch.bool, device=kos.device)
    upper = n * n
    ok = (kos >= 0) & (kos < upper)
    if bool(ok.any()):
        bidx = torch.nonzero(ok, as_tuple=True)[0]
        r = torch.div(kos[bidx], n, rounding_mode='floor')
        c = kos[bidx] % n
        out[bidx, r, c] = True
    return out


def history_five_tensor(boards, my_hist, op_hist):
    """``(B,5,n,n)`` bool —— :func:`src.features.v7.history_five` 的 torch 版（ch9..13）。

    交错顺序取自 :data:`src.features.v7._HISTORY_SLOTS`（模块级唯一定义，
    **不在这里重写**——全局 ch0..4 的 pass 标志与这里是同一份顺序）；
    pass/``-1`` 占住自己的物理手序位、**不前挤**。
    """
    B, n, _ = boards.shape
    my = _as_batch_moves(my_hist, B, 'my_hist')
    op = _as_batch_moves(op_hist, B, 'op_hist')
    if my.shape[1] < 3 or op.shape[1] < 3:
        raise ValueError(f'需要每人最近 3 手（5 格交错用 3+2），'
                         f'实得 my={my.shape[1]} / op={op.shape[1]}')
    dev = boards.device
    my_t = torch.as_tensor(np.ascontiguousarray(my)).to(device=dev, dtype=torch.long)
    op_t = torch.as_tensor(np.ascontiguousarray(op)).to(device=dev, dtype=torch.long)
    out = torch.zeros(B, HISTORY_MOVES, n, n, dtype=torch.bool, device=dev)
    upper = n * n
    for ch in range(HISTORY_MOVES):
        who = _HISTORY_SLOTS[2 * ch]
        slot = _HISTORY_SLOTS[2 * ch + 1]
        col = (op_t if who == 'op' else my_t)[:, slot]
        valid = (col >= 0) & (col < upper)
        if bool(valid.any()):
            bidx = torch.nonzero(valid, as_tuple=True)[0]
            r = torch.div(col[bidx], n, rounding_mode='floor')
            c = col[bidx] % n
            out[bidx, ch, r, c] = True
    return out


# --------------------------------------------------------------------------- #
# ch18/19 · Benson 定点迭代（board.cpp:1949-2244 的 torch 移植）
# --------------------------------------------------------------------------- #

def _vital_pairs_torch(b, rid, pc, suicide_legal):
    """Benson 的 vital 表 —— :func:`src.features.v7._vital_pairs` 的 torch 版。

    返回 ``(vp_r, vp_c, vital_count)``。两个官方坑（都在 numpy 版注释里钉过）
    在这里原样保留：
      · 去重必须按「(点, 链)」——U 形眼同点同链两方向只数一次；
      · ``suicide_legal=False`` 时**只过滤空点**（区域里的对方子不参与、
        也不进分母——``board.cpp:2036``）。
    键空间：``pt`` = 全批扁平点号（0..B·n²-1），``ch`` = 全批唯一链号（1..B·n²），
    ``W = B·n²+1`` 保证 ``(pt, ch)`` 编码唯一；查表统一 ``B·n²+1`` 长度
    （numpy 版用实测块数做 minlength，这里用上界——标号只依赖分区，等价）。
    """
    B, n, _ = b.shape
    N = n * n
    dev = b.device
    W = B * N + 1
    in_region = rid > 0
    eligible = in_region if suicide_legal else (in_region & (b == 0))
    keys = []
    for dr, dc in _DIRS4:
        nb = _shift_fill(pc, dr, dc, 0)
        m = eligible & (nb > 0)
        if bool(m.any()):
            bidx, r, c = torch.nonzero(m, as_tuple=True)
            pt = bidx * N + r * n + c
            keys.append(pt * W + nb[bidx, r, c])
    empty64 = torch.zeros(0, dtype=torch.long, device=dev)
    if not keys:
        return empty64, empty64.clone(), torch.zeros(W, dtype=torch.long, device=dev)
    pt_ch = torch.unique(torch.cat(keys))
    pt = torch.div(pt_ch, W, rounding_mode='floor')
    ch = pt_ch - pt * W
    rid_flat = rid.reshape(-1)
    size = torch.bincount(rid_flat[eligible.reshape(-1)], minlength=W)
    pair = rid_flat[pt] * W + ch
    upair, ucount = torch.unique(pair, return_counts=True)
    up_r = torch.div(upair, W, rounding_mode='floor')
    up_c = upair - up_r * W
    vital = ucount >= size[up_r]
    vp_r = up_r[vital]
    vp_c = up_c[vital]
    vital_count = torch.bincount(vp_c, minlength=W)
    return vp_r, vp_c, vital_count


def _area_for_pla_torch(b, pc, pla, suicide_legal, result):
    """``Board::calculateAreaForPla`` 的 torch 版（**就地**写 ``result``）。

    与 :func:`src.features.v7._area_for_pla` 逐段对照移植；``result`` 跨黑/白
    两次调用共享同一缓冲、**黑先白后**（``board.cpp:1861-1862``——``:2233`` 的
    ``result==0`` 守卫依赖这个顺序，**顺序不能换**）。
    """
    B, n, _ = b.shape
    N = n * n
    dev = b.device
    W = B * N + 1
    opp = -pla
    nonpla = (b == 0) | (b == opp)
    rid = _cc_labels(nonpla)
    # 区域只能从空点起头（board.cpp:2083-2086；numpy 版注释里那颗「被四面围住的
    # 对方子」的坑同款）。
    if bool((b == 0).any()):
        sel = rid.reshape(-1)[(b == 0).reshape(-1)]
        has_empty = torch.zeros(W, dtype=torch.bool, device=dev)
        has_empty[sel] = True
        rid = torch.where(has_empty[rid], rid, torch.zeros_like(rid))
    at_least_one_pla = (pc != 0).any(dim=2).any(dim=1)          # board.cpp:2077-2086

    vp_r, vp_c, vital_count = _vital_pairs_torch(b, rid, pc, suicide_legal)

    # ---- Benson 定点迭代（board.cpp:2159-2195）-------------------------------
    killed = torch.zeros(W, dtype=torch.bool, device=dev)
    borders_non_pass_alive = torch.zeros(W, dtype=torch.bool, device=dev)
    while True:
        newly = (~killed) & (vital_count < 2)                    # board.cpp:2168
        newly[0] = False
        if not bool(newly.any()):
            break
        killed |= newly
        # 新判死链**周边**的区域：链上任意点做 4-邻域膨胀，只保留区域点。
        around = torch.zeros(B, n, n, dtype=torch.bool, device=dev)
        newly_at = newly[pc]
        for dr, dc in _DIRS4:
            around |= _shift_fill(newly_at, dr, dc, False)
        just_bordered = (rid > 0) & around & ~borders_non_pass_alive[rid]
        if not bool(just_bordered.any()):
            continue
        newly_bordered_rids = torch.unique(rid[just_bordered])
        borders_non_pass_alive[newly_bordered_rids] = True
        # 拿**区域号**比 vp_r（不是扁平下标——numpy 版注释里 B>1 撞号的坑同款）。
        hit = torch.isin(vp_r, newly_bordered_rids)
        if bool(hit.any()):
            vital_count = vital_count - torch.bincount(vp_c[hit], minlength=W)
        vital_count[0] = 0

    # ---- 无条件存活子（board.cpp:2202-2211，允许覆盖已有值）------------------
    alive = ~killed
    alive[0] = False
    result[alive[pc]] = pla

    # ---- 围空（board.cpp:2214-2243）------------------------------------------
    # 三条判据的顺序就是优先级：前两条无条件写（会覆盖对方颜色），
    # 第三条只在 result 仍为 0 时写。
    adj_pla = _dilate4(pc != 0)
    internal = (rid > 0) & ~adj_pla                              # board.cpp:2052-2054
    num_internal = torch.zeros(W, dtype=torch.long, device=dev)
    if bool(internal.any()):
        cnt = torch.bincount(rid.reshape(-1)[internal.reshape(-1)], minlength=W)
        num_internal = torch.minimum(cnt, torch.tensor(2, dtype=torch.long, device=dev))
    contains_opp = torch.zeros(W, dtype=torch.bool, device=dev)  # board.cpp:2056-2057
    opp_stones = b == opp
    if bool(opp_stones.any()):
        contains_opp = torch.bincount(
            rid.reshape(-1)[opp_stones.reshape(-1)], minlength=W) > 0

    should_mark_r = ((num_internal <= 1) | (~contains_opp)) & ~borders_non_pass_alive
    should_mark_r[0] = False
    if_empty_r = ~contains_opp                                   # board.cpp:2233
    if_empty_r[0] = False
    gate = at_least_one_pla.reshape(B, 1, 1)
    in_region = rid > 0
    should_mark = should_mark_r[rid] & in_region & gate
    if bool(should_mark.any()):
        result[should_mark] = pla
    if_empty = if_empty_r[rid] & in_region & gate & (result == 0)
    if bool(if_empty.any()):
        result[if_empty] = pla
    return result


def area_ownership_map_tensor(boards, *, is_multi_stone_suicide_legal=False):
    """``(B,n,n)`` int8 归属图 —— :func:`src.features.v7.area_ownership_map` 的 torch 版。

    只实现 ``tax_rule == TAX_NONE`` 分支（``calculate_area`` 唯一能走到的分支，
    与 numpy 版同构；SEKI/ALL 的双活过滤在 numpy 版里也只被抛错的路径引用）。
    """
    b = boards
    B, n, _ = b.shape
    dev = b.device
    blk = _cc_labels(b == 1)
    wht = _cc_labels(b == -1)
    basic = torch.zeros(B, n, n, dtype=torch.int8, device=dev)
    _area_for_pla_torch(b, blk, 1, is_multi_stone_suicide_legal, basic)
    _area_for_pla_torch(b, wht, -1, is_multi_stone_suicide_legal, basic)
    # nonPassAliveStones 兜底（board.cpp:1892-1898）：仍为空的**子**归自己的颜色。
    unclaimed = (basic == 0) & (b != 0)
    basic[unclaimed] = b[unclaimed].to(torch.int8)
    return basic


def calculate_area_tensor(boards, to_play, rules_flags=0):
    """``(B,2,n,n)`` int8 —— :func:`src.features.v7.calculate_area` 的 torch 版。

    分支顺序照抄官方（先 AREA 后 TERRITORY；``TAX_SEKI/ALL`` 抛错而不是返回
    全 0——全 0 会与 TERRITORY 恒 0 在张量上逐位相同，静默污染训练）。
    """
    b = boards
    B, n, _ = b.shape
    scoring = rules_flags & 0x1
    tax = (rules_flags >> 1) & 0x3
    dev = b.device
    out = torch.zeros(B, 2, n, n, dtype=torch.int8, device=dev)
    if scoring == SCORING_TERRITORY:
        return out
    if tax != TAX_NONE:
        tax_name = {TAX_SEKI: 'TAX_SEKI', TAX_ALL: 'TAX_ALL'}.get(tax, f'tax={tax}')
        raise NotImplementedError(
            f'calculate_area_tensor 暂未实现 {tax_name} 分支（官方走 '
            f'calculateIndependentLifeArea(keepStones=true)）；与 numpy 版 '
            f'calculate_area 同口径故意抛错。')
    own = area_ownership_map_tensor(
        b, is_multi_stone_suicide_legal=bool(rules_flags & FLAG_MULTISTONE_SUICIDE))
    tp = to_play.reshape(B, 1, 1).to(torch.int8)
    pla = own * tp
    out[:, 0] = pla
    out[:, 1] = -pla
    return out


# --------------------------------------------------------------------------- #
# 装配层
# --------------------------------------------------------------------------- #

def spatial_channels_v7_tensor(boards, to_play, ko, my_hist, op_hist,
                               prev_board=None, prev_prev_board=None,
                               rules_flags=0, prev_valid=None,
                               prev_prev_valid=None, device=None):
    """``(B,22,19,19)`` fp16 torch 张量 —— :func:`src.features.v7.spatial_channels_v7` 的
    GPU 张量版，**逐位一致**。

    与 numpy 版的差异只有两点：
      1. 计算发生在 ``device`` 上（默认 CPU——本机无 GPU 时用它做对拍）；
      2. ch14..17（ladder）**留在 CPU**：调 :func:`v7_ladders.ladder_channels`
         （numba 快路径 + 自带回退链），算完搬运。搜索是分支密集 DFS，
         SIMT 不擅长；numba 版已被 25 条测试钉死。

    参数与校验同 numpy 版（同一批 ``_as_*`` / ``resolve_ladder_boards`` 函数，
    报错信息一字不差）；``prev_board`` 等 numpy 数组在 host 侧解析门控后再喂给
    ladder（``pb is b`` 身份快路径因此保留）。
    """
    b_np = _as_batch_boards(boards)
    B, n, _ = b_np.shape
    if n != BOARD_SIZE:
        raise ValueError(f'V7 固定 {BOARD_SIZE}x{BOARD_SIZE}（spec §1.3），'
                         f'收到 {n}x{n}。ladder 通道的移植本身就是固定盘面，'
                         f'放行其它尺寸只会让静默错位更难发现。')
    tp_np = _as_to_play(to_play, B)
    kos_np = _as_ko(ko, B)
    dev = torch.device(device) if device is not None else torch.device('cpu')

    b = torch.from_numpy(np.ascontiguousarray(b_np)).to(dev)
    kos_t = torch.from_numpy(np.ascontiguousarray(kos_np)).to(dev)

    out = torch.zeros(B, SPATIAL_CHANNELS, n, n, dtype=torch.float16, device=dev)

    # ---- ch0 · on-board（必须是 on-board，不是「黑」）------------------------
    out[:, 0] = 1.0

    # ---- ch1 / ch2 · 绝对色（黑 / 白）----------------------------------------
    out[:, 1] = (b > 0).to(torch.float16)
    out[:, 2] = (b < 0).to(torch.float16)

    # ---- ch3 / ch4 / ch5 · 1/2/3 气（不分色，不读 to_play）-------------------
    out[:, 3:6] = liberties_123_tensor(b).to(torch.float16)

    # ---- ch6 · ko-ban --------------------------------------------------------
    out[:, 6] = _ko_plane_tensor(kos_t, n).to(torch.float16)

    # ---- ch7 / ch8 · 恒 0（encore-only / 源码从未写入）------------------------

    # ---- ch9..ch13 · 过去 5 手落点 -------------------------------------------
    out[:, 9:14] = history_five_tensor(b, my_hist, op_hist).to(torch.float16)

    # ---- ch14..ch17 · 梯子三通道 + working-move（CPU numba，见 docstring）-----
    gate = resolve_ladder_boards(b_np, prev_board, prev_prev_board,
                                 prev_valid, prev_prev_valid)
    lad_np = ladder_channels(
        b_np, tp_np,
        # 整批缺失时传 None，让 ladder_channels 自己走它那份（唯一的）门控解析、
        # 并保住 `is` 快路径——与 numpy 版装配层同一份约定。
        None if gate.prev_all_missing else gate.prev,
        None if gate.prev_prev_all_missing else gate.prev_prev,
        ko=kos_np)
    out[:, 14:18] = torch.from_numpy(np.ascontiguousarray(lad_np)).to(dev)

    # ---- ch18 / ch19 · 当前区域（官方是两条 bool 平面）------------------------
    tp_t = torch.from_numpy(np.ascontiguousarray(tp_np)).to(dev)
    area = calculate_area_tensor(b, tp_t, rules_flags=rules_flags)
    out[:, 18] = (area[:, 0] > 0).to(torch.float16)
    out[:, 19] = (area[:, 1] > 0).to(torch.float16)

    # ---- ch20 / ch21 · 恒 0（second-encore 起始子，仅 encorePhase≥2）----------
    return out


def v7_features_tensor(boards, to_play, ko, my_hist, op_hist, *,
                       prev_board=None, prev_prev_board=None, rules_flags=0,
                       prev_valid=None, prev_prev_valid=None,
                       game_row=None, board_area=None, encore_phase=0,
                       history_length=None, device=None):
    """``(spatial, global)`` —— 张量版的 :func:`src.training.batches.v7_batch_features`。

    返回两个**已在 device 上**的 torch 张量：``spatial (B,22,19,19) fp16`` 与
    ``global (B,19) fp16``。global 走 numpy 版 :func:`global_features_v7`
    再搬运——``(B,19)`` 是 38 KB 标量（B=512），张量化零收益、纯增对拍面
    （见模块 docstring 的定位段）；spatial 是本模块的正文。
    """
    spatial = spatial_channels_v7_tensor(
        boards, to_play, ko, my_hist, op_hist,
        prev_board=prev_board, prev_prev_board=prev_prev_board,
        rules_flags=rules_flags, prev_valid=prev_valid,
        prev_prev_valid=prev_prev_valid, device=device)
    g_np = global_features_v7(game_row, my_hist, op_hist,
                              prev_board, prev_prev_board,
                              history_length=history_length,
                              rules_flags=rules_flags,
                              to_play=to_play, board_area=board_area,
                              encore_phase=encore_phase)
    dev = spatial.device
    global_t = torch.from_numpy(np.ascontiguousarray(g_np)).to(dev)
    return spatial, global_t
