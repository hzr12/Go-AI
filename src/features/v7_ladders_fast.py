# -*- coding: utf-8 -*-
"""``v7_ladders`` 的 numba 编译版 —— ch14/15/16/17 的热点内核。

profile 实测（data/sgf_19x19_full.npz，batch=128）：``ladder_channels`` 占
``spatial_channels_v7`` 全部耗时的 **99%**（464.5ms / 276 行/s），其余通道合计
<5%。本模块把这条 DFS 热点编译成机器码；入口 :func:`ladder_channels_fast` 与
纯 Python 版 ``v7_ladders.ladder_channels`` **逐位等价**，对拍由
``tests/test_v7_ladders_fast.py``（随机 + 真实行）与既有 stdata oracle 钉住。

---- 与纯 Python 版的结构差异（语义等价）----
纯 Python 版用 ``_Board``（list 状态 + 增量块表记账 + 快照 undo）。增量记账是
那份代码里 bug 最密集的部分（其 docstring 里「实测错 30 行 / 凭空多 4%」的教训
全在那）。编译版改用**派生式查询**：

  · 块身份 = 块内最小扁平下标（代表元 rep）。纯 Python 版 ``ch_stones`` 列表
    按升序排列，``stones[0]`` 恰好就是 rep —— 两版对「块」的定义逐字相同。
  · 气数 / 块大小 / 气集合从 ``colors`` 现场 BFS 派生（``_block_info``），不再
    维护增量表。C++ 的表查询 O(1)、派生 O(k)（k=块大小），但梯子块平均只有
    几颗子，而消掉的「记账 + 快照整个块表」远比 O(k) 内层循环贵。
  · ``play`` 只改 ``colors``（落子 + 提 1 气对方块 + 算劫点）；``undo`` = 恢复
    按层快照的 ``colors`` 行 + ``ko_loc``。
  · 候选块发现（原版 ``_label_chains``）换成逐行 BFS 扫描：块首碰点 = 块内
    最小扁平下标 = rep，扫描按扁平下标升序 ⇒ 发现序天然就是原版的候选排序
    （「块内最小扁平下标」序），无需再排。

---- 必须逐字保留的上游行为（与纯 Python 版同一份清单）----
  · 栈满 ⇒ 判赢；25000 节点预算耗尽 ⇒ 判不赢且**不还原** ``ko_loc``。
  · 1 气块**不清** ``working_moves``（ch17 靠官方 ``libs > 1`` 挡板防泄漏）；
    2 气块先清（``del buf[:]`` / ``working_moves.clear()`` 的编译版等价物是
    ``n_wm = 0``；``buf`` 是按下标写的定长数组，根层永远从 0 写起，残留不可见）。
  · ch15/16 复用**当前盘的 ko 列**（``_ladder_row(pb, kos)`` 的既定口径，
    stdata 对拍 1.000000 —— 不要"修正"成各盘面自带 ko）。
  · ``is_legal`` 的 multistone-suicide 恒 false。

---- numba 兼容性约定 ----
  · 所有状态是 numpy 数组 + 标量；集合语义用「时间戳 stamp + gen 计数器
    （``ctx[0]``）」或小块线性扫实现。
  · **分层工作缓冲**：派生查询会嵌套（外层块 BFS 的成员遍历中再查邻块），工作
    缓冲按 depth 分层（``work_m/work_l`` 是 ``(MAX_DEPTH, _W2)``），嵌套调用传
    ``depth+1``。实测最深 2 层，``MAX_DEPTH=4`` 冗余。
  · ``cache=True``：编译产物落盘，worker 进程二次启动无编译等待；模块尾部的
    空盘 warmup 把首次编译挪到 import 时。
  · 本模块**不 import** ``v7_ladders``（避免循环依赖）；分派在
    ``v7_ladders.ladder_channels`` 做（import 失败 / ``KT_NO_NUMBA`` ⇒ 回退）。
"""

from __future__ import annotations

import numpy as np
from numba import njit

# ---------------------------------------------------------------------------
# 常量（与 v7_ladders.py 逐字一致）
# ---------------------------------------------------------------------------
BOARD_SIZE = 19
C_EMPTY, C_BLACK, C_WHITE, C_WALL = 0, 1, 2, 3
MAX_LADDER_SEARCH_NODE_BUDGET = 25000

_W = BOARD_SIZE + 2                                   # 21
_W2 = _W * _W                                         # 441
_STACK_SIZE = BOARD_SIZE * BOARD_SIZE * 3 // 2 + 1    # 542（C++ 同款上限）
_BUF_CAP = 8192                                       # DFS 共享 buf（远超所需）
_MAX_CAND = _W2 + 1                                 # 候选块上限（块数 ≤ 361，不会溢出）
_MAX_DEPTH = 4                                        # 派生查询嵌套深度

_NE = np.array([-_W, -1, 1, _W], dtype=np.int64)      # 上/左/右/下


# ---------------------------------------------------------------------------
# 派生式块查询（对应 _Board 的各查询方法）
# ---------------------------------------------------------------------------
@njit(cache=True)
def _block_info(colors, loc, work_m, work_l, depth, queue, stamp, ctx):
    """BFS 出 ``loc`` 所在块：成员写 ``work_m[depth][:size]``、气写
    ``work_l[depth][:nlibs]``，返回 ``(size, nlibs, rep)``。

    rep = 块内最小扁平下标（与纯 Python 版 ``ch_stones[cid][0]`` 同定义）。
    成员/气按发现序写入，调用方只当**集合**用（顺序不影响输出）。
    """
    m = work_m[depth]
    l = work_l[depth]
    gen = ctx[0] + 1
    ctx[0] = gen
    pla = colors[loc]
    qn = 1
    queue[0] = loc
    stamp[loc] = gen
    size = 0
    nlibs = 0
    rep = loc
    while qn > 0:
        qn -= 1
        cur = queue[qn]
        m[size] = cur
        size += 1
        if cur < rep:
            rep = cur
        for k in range(4):
            q = cur + _NE[k]
            c = colors[q]
            if c == C_EMPTY:
                if stamp[q] != gen:
                    stamp[q] = gen
                    l[nlibs] = q
                    nlibs += 1
            elif c == pla and stamp[q] != gen:
                stamp[q] = gen
                queue[qn] = q
                qn += 1
    return size, nlibs, rep


@njit(cache=True)
def _num_libs(colors, loc, work_m, work_l, depth, queue, stamp, ctx):
    return _block_info(colors, loc, work_m, work_l, depth, queue, stamp,
                       ctx)[1]


@njit(cache=True)
def _chain_size(colors, loc, work_m, work_l, depth, queue, stamp, ctx):
    return _block_info(colors, loc, work_m, work_l, depth, queue, stamp,
                       ctx)[0]


@njit(cache=True)
def _num_immediate_liberties(colors, loc):
    k = 0
    for d in range(4):
        if colors[loc + _NE[d]] == C_EMPTY:
            k += 1
    return k


@njit(cache=True)
def _is_illegal_suicide(colors, loc, pla, work_m, work_l, queue, stamp, ctx):
    """落点四周「有空点 / 己方块 >1 气 / 对方块 1 气」任一 ⇒ 不自杀。"""
    opp = C_BLACK + C_WHITE - pla
    for d in range(4):
        q = loc + _NE[d]
        c = colors[q]
        if c == C_EMPTY:
            return False
        if c == pla:
            if _num_libs(colors, q, work_m, work_l, 1, queue, stamp, ctx) > 1:
                return False
        elif c == opp:
            if _num_libs(colors, q, work_m, work_l, 1, queue, stamp, ctx) == 1:
                return False
    return True


@njit(cache=True)
def _is_legal(colors, ko_loc, loc, pla, work_m, work_l, queue, stamp, ctx):
    """``isLegal``（multistone-suicide 恒 false）。"""
    if colors[loc] != C_EMPTY or loc == ko_loc:
        return False
    return not _is_illegal_suicide(colors, loc, pla, work_m, work_l, queue,
                                   stamp, ctx)


@njit(cache=True)
def _has_liberty_gaining_captures(colors, loc, work_m, work_l, queue, stamp,
                                  ctx):
    """块旁是否有 1 气对方块（``hasLibertyGainingCaptures``）。"""
    opp = C_BLACK + C_WHITE - colors[loc]
    size, _, _ = _block_info(colors, loc, work_m, work_l, 0, queue, stamp, ctx)
    for i in range(size):
        cur = work_m[0][i]
        for d in range(4):
            adj = cur + _NE[d]
            if colors[adj] == opp:
                if _num_libs(colors, adj, work_m, work_l, 1, queue, stamp,
                             ctx) == 1:
                    return True
    return False


@njit(cache=True)
def _bound_num_liberties_after_play(colors, loc, pla, work_m, work_l, queue,
                                    stamp, ctx):
    """``getBoundNumLibertiesAfterPlay`` → ``(lower, upper)``。

    两处上游写法照抄：pot_from_caps 按被提块大小**按重数累加**；num_caps /
    num_conn 按方向数、**不对块去重**。
    """
    opp = C_BLACK + C_WHITE - pla
    num_immediate = 0
    num_caps = 0
    pot_from_caps = 0
    num_conn = 0
    max_conn = 0
    for d in range(4):
        adj = loc + _NE[d]
        c = colors[adj]
        if c == C_EMPTY:
            num_immediate += 1
        elif c == opp:
            nl = _num_libs(colors, adj, work_m, work_l, 1, queue, stamp, ctx)
            if nl == 1:
                num_caps += 1
                pot_from_caps += _chain_size(colors, adj, work_m, work_l, 1,
                                             queue, stamp, ctx)
        elif c == pla:
            conn = _num_libs(colors, adj, work_m, work_l, 1, queue, stamp,
                             ctx) - 1
            num_conn += conn
            if conn > max_conn:
                max_conn = conn
    lower = num_caps + (max_conn if max_conn > num_immediate else num_immediate)
    upper = num_immediate + pot_from_caps + num_conn
    return lower, upper


@njit(cache=True)
def _count_heuristic_connection_liberties_x2(colors, loc, pla, work_m, work_l,
                                             queue, stamp, ctx):
    """``countHeuristicConnectionLibertiesX2``（块**不去重**，照抄）。"""
    total = 0
    for d in range(4):
        adj = loc + _NE[d]
        if colors[adj] == pla:
            nl = _num_libs(colors, adj, work_m, work_l, 1, queue, stamp, ctx)
            if nl > 1:
                total += nl * 2 - 3
    return total


@njit(cache=True)
def _would_be_ko_capture(colors, loc, pla, work_m, work_l, queue, stamp, ctx):
    """``wouldBeKoCapture``。"""
    if colors[loc] != C_EMPTY:
        return False
    opp = C_BLACK + C_WHITE - pla
    cap_loc = -1
    for d in range(4):
        adj = loc + _NE[d]
        c = colors[adj]
        if c != C_WALL and c != opp:
            return False
        if c == opp:
            if _num_libs(colors, adj, work_m, work_l, 1, queue, stamp,
                         ctx) == 1:
                if cap_loc != -1:
                    return False
                cap_loc = adj
    if cap_loc == -1:
        return False
    return _chain_size(colors, cap_loc, work_m, work_l, 1, queue, stamp,
                       ctx) == 1


@njit(cache=True)
def _num_liberties_after_play(colors, loc, pla, cap, work_m, work_l, queue,
                              stamp, ctx):
    """``getNumLibertiesAfterPlay(loc, pla, cap)`` = min(去重真实气, cap)。

    found ≤ cap（调用处恒 3）⇒ 线性去重；captured 块 / 已连接块按 rep 线性
    去重（≤4 项）。``would_be_empty(lc)`` = lc 空，或 lc 是 opp 且其块 rep 在
    captured 表里 —— 与原版 ``cof[lc] in captured_heads`` 等价（rep 即块身份）。
    """
    opp = C_BLACK + C_WHITE - pla
    caps_rep = np.empty(8, dtype=np.int64)
    n_caps = 0
    found = np.empty(16, dtype=np.int64)
    n_found = 0
    num = 0

    for d in range(4):
        adj = loc + _NE[d]
        c = colors[adj]
        if c == C_EMPTY:
            dup = False
            for i in range(n_found):
                if found[i] == adj:
                    dup = True
                    break
            if not dup:
                found[n_found] = adj
                n_found += 1
            num += 1
            if num >= cap:
                return cap
        elif c == opp:
            size, nl, rep = _block_info(colors, adj, work_m, work_l, 1, queue,
                                        stamp, ctx)
            if nl == 1:
                dup = False
                for i in range(n_caps):
                    if caps_rep[i] == rep:
                        dup = True
                        break
                if not dup:
                    caps_rep[n_caps] = rep
                    n_caps += 1
                dup = False
                for i in range(n_found):
                    if found[i] == adj:
                        dup = True
                        break
                if not dup:
                    found[n_found] = adj
                    n_found += 1
                num += 1
                if num >= cap:
                    return cap

    seen_rep = np.empty(8, dtype=np.int64)
    n_seen = 0
    for d in range(4):
        adj = loc + _NE[d]
        if colors[adj] == pla:
            msize, _, rep = _block_info(colors, adj, work_m, work_l, 1, queue,
                                        stamp, ctx)
            dup = False
            for i in range(n_seen):
                if seen_rep[i] == rep:
                    dup = True
                    break
            if dup:
                continue
            seen_rep[n_seen] = rep
            n_seen += 1
            for i in range(msize):
                cur = work_m[1][i]
                for d2 in range(4):
                    pl = cur + _NE[d2]
                    if pl == loc:
                        continue
                    dup = False
                    for j in range(n_found):
                        if found[j] == pl:
                            dup = True
                            break
                    if dup:
                        continue
                    c = colors[pl]
                    if c == C_EMPTY:
                        pass
                    elif c == opp:
                        _, _, pl_rep = _block_info(colors, pl, work_m, work_l,
                                                   2, queue, stamp, ctx)
                        hit = False
                        for j in range(n_caps):
                            if caps_rep[j] == pl_rep:
                                hit = True
                                break
                        if not hit:
                            continue
                    else:
                        continue
                    found[n_found] = pl
                    n_found += 1
                    num += 1
                    if num >= cap:
                        return cap
    return num


# ---------------------------------------------------------------------------
# move list 生成（findLiberties / findLibertyGainingCaptures）
# ---------------------------------------------------------------------------
@njit(cache=True)
def _find_liberties(colors, loc, buf, buf_start, buf_idx, work_m, work_l, queue,
                    stamp, ctx):
    """块的气（去重）写 ``buf[buf_idx:]``，返回个数。

    去重范围是 ``buf[buf_start : buf_idx+已写]``（与 C++ 一致）——段很短，
    线性扫比 stamp 更省。
    """
    size, _, _ = _block_info(colors, loc, work_m, work_l, 0, queue, stamp, ctx)
    added = 0
    for i in range(size):
        cur = work_m[0][i]
        for d in range(4):
            q = cur + _NE[d]
            if colors[q] != C_EMPTY:
                continue
            dup = False
            for j in range(buf_start, buf_idx + added):
                if buf[j] == q:
                    dup = True
                    break
            if not dup:
                buf[buf_idx + added] = q
                added += 1
    return added


@njit(cache=True)
def _find_liberty_gaining_captures(colors, loc, buf, buf_start, buf_idx, work_m,
                                   work_l, queue, stamp, ctx):
    """块旁 1 气对方块的气（即提子点）写 ``buf[buf_idx:]``，返回个数。

    块身份按 rep 去重（原版 seen_cap 按块头）；点按 buf 段线性去重。
    """
    opp = C_BLACK + C_WHITE - colors[loc]
    seen_rep = np.empty(8, dtype=np.int64)
    n_seen = 0
    size, _, _ = _block_info(colors, loc, work_m, work_l, 0, queue, stamp, ctx)
    added = 0
    for i in range(size):
        cur = work_m[0][i]
        for d in range(4):
            adj = cur + _NE[d]
            if colors[adj] != opp:
                continue
            _, nlibs_adj, rep = _block_info(colors, adj, work_m, work_l, 1,
                                            queue, stamp, ctx)
            if nlibs_adj != 1:
                continue
            dup = False
            for j in range(n_seen):
                if seen_rep[j] == rep:
                    dup = True
                    break
            if dup:
                continue
            seen_rep[n_seen] = rep
            n_seen += 1
            q = work_l[1][0]                      # 1 气块的唯一气
            dup = False
            for j in range(buf_start, buf_idx + added):
                if buf[j] == q:
                    dup = True
                    break
            if not dup:
                buf[buf_idx + added] = q
                added += 1
    return added


# ---------------------------------------------------------------------------
# 假设落子（play）
# ---------------------------------------------------------------------------
@njit(cache=True)
def _play(colors, ko_loc, loc, pla, work_m, work_l, queue, stamp, ctx,
          captured_flat, caps_rep):
    """假设落子：落子 + 提 1 气对方块 + 算劫点。

    Returns:
        ``(new_ko_loc, num_captured)``。``colors`` 被原地修改；快照由调用方
        （search 栈层 / attacker-first 的临时行）负责。
    """
    opp = C_BLACK + C_WHITE - pla
    colors[loc] = pla
    n_cap_total = 0
    n_cap_blocks = 0
    for d in range(4):
        adj = loc + _NE[d]
        if colors[adj] != opp:
            continue
        size, nl, rep = _block_info(colors, adj, work_m, work_l, 1, queue,
                                    stamp, ctx)
        # 落子后 loc 已占位：对方块若本来唯一气是 loc，则 _block_info 见不到
        # 空的 loc，返回 nl==0 ⇒ 被提；nl==1 表示除 loc 外还剩一口气，不提。
        if nl != 0:
            continue
        dup = False
        for j in range(n_cap_blocks):
            if caps_rep[j] == rep:
                dup = True
                break
        if dup:
            continue
        caps_rep[n_cap_blocks] = rep
        n_cap_blocks += 1
        for i in range(size):
            captured_flat[n_cap_total + i] = work_m[1][i]
        n_cap_total += size

    for i in range(n_cap_total):
        colors[captured_flat[i]] = C_EMPTY

    # 劫点：提且只提 1 子、落下的子是孤子（合并后新块只含落点）且恰 1 气；
    # ko 候选 = 被提块里与落点相邻的那个点（C++ 的 possible_ko_loc）。
    new_ko = -1
    if n_cap_total == 1:
        lone = True
        for d in range(4):
            if colors[loc + _NE[d]] == pla:
                lone = False
                break
        if lone:
            nlibs = 0
            for d in range(4):
                if colors[loc + _NE[d]] == C_EMPTY:
                    nlibs += 1
            if nlibs == 1:
                q = captured_flat[0]
                delta = q - loc
                if delta == 1 or delta == -1 or delta == _W or delta == -_W:
                    new_ko = q
    return new_ko, n_cap_total


# ---------------------------------------------------------------------------
# ladder 判定（逐字移植 board.cpp 的两个搜索）
# ---------------------------------------------------------------------------
@njit(cache=True)
def _search_captured(colors, ko_loc_in, loc, defender_first, buf, move_starts,
                     move_lens, move_cur, snap_colors, snap_ko, work_m, work_l,
                     queue, stamp, ctx, captured_flat, caps_rep):
    """``Board::searchIsLadderCaptured`` 的逐字移植（含两个上限）。

    Returns:
        ``(captured, ko_loc_out)``。``ko_loc_out``：正常路径 = 恢复后的
        ``ko_saved``；预算耗尽路径 = **不还原**（上游疏漏，照抄）——即根层
        defender_first 清掉的值（或 attacker-first 内层的 play 后劫点）。
    """
    if colors[loc] != C_BLACK and colors[loc] != C_WHITE:
        return False, ko_loc_in
    nl = _num_libs(colors, loc, work_m, work_l, 0, queue, stamp, ctx)
    if nl > 2 or (defender_first and nl > 1):
        return False, ko_loc_in

    pla = colors[loc]
    opp = C_BLACK + C_WHITE - pla
    ko_loc = ko_loc_in
    ko_saved = ko_loc
    if defender_first:
        ko_loc = -1

    stack_size = _STACK_SIZE
    move_starts[0] = 0                    # 原版每次调用分配新数组 ⇒ 入口归零
    stack_idx = 0
    node_count = 0
    return_value = False
    from_deeper = False
    move_cur[0] = -1

    while True:
        if stack_idx <= -1:
            return return_value, ko_saved
        if stack_idx >= stack_size - 1:
            return_value = True
            from_deeper = True
            stack_idx -= 1
            continue
        if node_count >= MAX_LADDER_SEARCH_NODE_BUDGET:
            stack_idx -= 1
            while stack_idx >= 0:
                colors[:] = snap_colors[stack_idx]
                # undo 记录含 ko（原版 bd.undo 恢复它）⇒ 逐层还原，但缺最外层
                # 的 ``ko_loc = ko_saved`` 修复 —— 预算耗尽后 ko 停在「根层落
                # 子前」的值（defender_first 时即被清掉的 -1）。这正是上游
                # 疏漏的语义，照抄。
                ko_loc = snap_ko[stack_idx]
                stack_idx -= 1
            return False, ko_loc

        if defender_first:
            is_defender = (stack_idx % 2) == 0
        else:
            is_defender = (stack_idx % 2) == 1

        if move_cur[stack_idx] == -1:
            libs = _num_libs(colors, loc, work_m, work_l, 0, queue, stamp, ctx)
            # base cases（逐条照抄）
            if (not is_defender) and libs <= 1:
                return_value = True
                from_deeper = True
                stack_idx -= 1
                continue
            if (not is_defender) and libs >= 3:
                return_value = False
                from_deeper = True
                stack_idx -= 1
                continue
            if is_defender and libs >= 2:
                return_value = False
                from_deeper = True
                stack_idx -= 1
                continue
            if is_defender and ko_loc != -1:
                return_value = False
                from_deeper = True
                stack_idx -= 1
                continue

            start = move_starts[stack_idx]
            if is_defender:
                mlen = _find_liberty_gaining_captures(colors, loc, buf, start,
                                                      start, work_m, work_l,
                                                      queue, stamp, ctx)
                mlen += _find_liberties(colors, loc, buf, start, start + mlen,
                                        work_m, work_l, queue, stamp, ctx)
                # C++ 注释：list 最后一个元素恒为防守块那口唯一的气
                lb, ub = _bound_num_liberties_after_play(
                    colors, buf[start + mlen - 1], pla, work_m, work_l, queue,
                    stamp, ctx)
                if lb >= 3:
                    return_value = False
                    from_deeper = True
                    stack_idx -= 1
                    continue
                if mlen == 1 and ub <= 1:
                    return_value = True
                    from_deeper = True
                    stack_idx -= 1
                    continue
            else:
                mlen = _find_liberties(colors, loc, buf, start, start, work_m,
                                       work_l, queue, stamp, ctx)
                libs0 = _num_immediate_liberties(colors, buf[start])
                libs1 = _num_immediate_liberties(colors, buf[start + 1])

                # 双劫必死特例
                if (libs0 == 0 and libs1 == 0
                        and _would_be_ko_capture(colors, buf[start], opp,
                                                 work_m, work_l, queue, stamp,
                                                 ctx)
                        and _would_be_ko_capture(colors, buf[start + 1], opp,
                                                 work_m, work_l, queue, stamp,
                                                 ctx)):
                    if (_num_liberties_after_play(colors, buf[start], pla, 3,
                                                  work_m, work_l, queue, stamp,
                                                  ctx) <= 2
                            and _num_liberties_after_play(
                                colors, buf[start + 1], pla, 3, work_m, work_l,
                                queue, stamp, ctx) <= 2):
                        if not _has_liberty_gaining_captures(
                                colors, loc, work_m, work_l, queue, stamp,
                                ctx):
                            return_value = True
                            from_deeper = True
                            stack_idx -= 1
                            continue

                delta = buf[start + 1] - buf[start]
                adjacent = (delta == -_W or delta == -1 or delta == 1
                            or delta == _W)
                if not adjacent:
                    if libs0 >= 3 and libs1 >= 3:
                        return_value = False
                        from_deeper = True
                        stack_idx -= 1
                        continue
                    elif libs0 >= 3:
                        mlen = 1
                    elif libs1 >= 3:
                        buf[start] = buf[start + 1]
                        mlen = 1
                if mlen > 1:
                    h0 = (libs0 * 2
                          + _count_heuristic_connection_liberties_x2(
                              colors, buf[start], pla, work_m, work_l, queue,
                              stamp, ctx))
                    h1 = (libs1 * 2
                          + _count_heuristic_connection_liberties_x2(
                              colors, buf[start + 1], pla, work_m, work_l,
                              queue, stamp, ctx))
                    if h1 > h0:
                        t = buf[start]
                        buf[start] = buf[start + 1]
                        buf[start + 1] = t
            move_lens[stack_idx] = mlen
            move_cur[stack_idx] = 0
        else:
            if from_deeper:
                colors[:] = snap_colors[stack_idx]
                ko_loc = snap_ko[stack_idx]
            if is_defender and not return_value:
                from_deeper = True
                stack_idx -= 1
                continue
            if (not is_defender) and return_value:
                from_deeper = True
                stack_idx -= 1
                continue
            move_cur[stack_idx] += 1

        if move_cur[stack_idx] >= move_lens[stack_idx]:
            return_value = is_defender
            from_deeper = True
            stack_idx -= 1
            continue

        move = buf[move_starts[stack_idx] + move_cur[stack_idx]]
        if is_defender:
            p = pla
        else:
            p = opp
        if not _is_legal(colors, ko_loc, move, p, work_m, work_l, queue, stamp,
                         ctx):
            # 非法着法与"失败"同等处理：不回一层，直接试下一手
            return_value = is_defender
            from_deeper = False
            continue

        snap_colors[stack_idx, :] = colors
        snap_ko[stack_idx] = ko_loc
        new_ko, _ = _play(colors, ko_loc, move, p, work_m, work_l, queue,
                          stamp, ctx, captured_flat, caps_rep)
        ko_loc = new_ko
        node_count += 1
        stack_idx += 1
        move_cur[stack_idx] = -1
        move_starts[stack_idx] = move_starts[stack_idx - 1] + move_lens[
            stack_idx - 1]
        move_lens[stack_idx] = 0


@njit(cache=True)
def _search_attacker_first_2_libs(colors, ko_loc_in, loc, buf, wm,
                                  snap_tmp, move_starts, move_lens, move_cur,
                                  snap_colors, snap_ko,
                                  work_m, work_l, queue, stamp, ctx,
                                  captured_flat, caps_rep):
    """``searchIsLadderCapturedAttackerFirst2Libs`` 的逐字移植。

    Returns:
        ``(captured, n_wm, ko_loc_out)``。captured 时 ``wm[:n_wm]`` 是进攻方
        成功的那几手（ch17 的来源）。
    """
    if colors[loc] != C_BLACK and colors[loc] != C_WHITE:
        return False, 0, ko_loc_in
    if _num_libs(colors, loc, work_m, work_l, 0, queue, stamp, ctx) != 2:
        return False, 0, ko_loc_in
    pla = colors[loc]
    opp = C_BLACK + C_WHITE - pla
    _find_liberties(colors, loc, buf, 0, 0, work_m, work_l, queue, stamp, ctx)
    move0 = buf[0]
    move1 = buf[1]
    ko_loc = ko_loc_in

    # attempt(move)：is_legal → play → searchIsLadderCaptured(defenderFirst=True)
    # → undo。play/undo 用独立一行快照（不在 DFS 栈里）。
    move0_works = False
    if _is_legal(colors, ko_loc, move0, opp, work_m, work_l, queue, stamp, ctx):
        snap_tmp[:] = colors
        ko_tmp = ko_loc
        new_ko, _ = _play(colors, ko_loc, move0, opp, work_m, work_l, queue,
                          stamp, ctx, captured_flat, caps_rep)
        ok, _ = _search_captured(colors, new_ko, loc, True, buf, move_starts,
                                 move_lens, move_cur, snap_colors, snap_ko,
                                 work_m, work_l, queue, stamp, ctx,
                                 captured_flat, caps_rep)
        colors[:] = snap_tmp
        ko_loc = ko_tmp
        move0_works = ok

    move1_works = False
    if _is_legal(colors, ko_loc, move1, opp, work_m, work_l, queue, stamp, ctx):
        snap_tmp[:] = colors
        ko_tmp = ko_loc
        new_ko, _ = _play(colors, ko_loc, move1, opp, work_m, work_l, queue,
                          stamp, ctx, captured_flat, caps_rep)
        ok, _ = _search_captured(colors, new_ko, loc, True, buf, move_starts,
                                 move_lens, move_cur, snap_colors, snap_ko,
                                 work_m, work_l, queue, stamp, ctx,
                                 captured_flat, caps_rep)
        colors[:] = snap_tmp
        ko_loc = ko_tmp
        move1_works = ok

    if move0_works or move1_works:
        n_wm = 0
        if move0_works:
            wm[n_wm] = move0
            n_wm += 1
        if move1_works:
            wm[n_wm] = move1
            n_wm += 1
        return True, n_wm, ko_loc
    return False, 0, ko_loc


# ---------------------------------------------------------------------------
# iterLadders 核心 + 批量内核
# ---------------------------------------------------------------------------
@njit(cache=True)
def _iter_ladders_core(root, colors, ko_padded, opp,
                       ladder_out, working_out,
                       cand_loc, cand_nlibs, cand_size, cand_off,
                       cand_members, visited,
                       queue, stamp, ctx, work_m, work_l,
                       buf, wm, captured_flat, caps_rep,
                       move_starts, move_lens, move_cur,
                       snap_colors, snap_ko, snap_tmp):
    """单盘 iterLadders（``v7_ladders._iter_ladders`` 的编译版）。

    Args:
        root: 带墙根盘（441 int8，**永不修改**）——候选发现与 ``c == opp``
            判定都读它（原版读未污染的 ``bd.colors``）。
        colors: 工作盘（调用方已 ``colors[:] = root``），被 DFS 原地修改。
        ko_padded: 带墙劫点（-1 = 无）。
        opp: 内部色（ch17 用；0 = 占位 ⇒ 永不匹配）。
        ladder_out/working_out: 带墙 441 bool 输出（调用方负责清零）。

    Returns:
        求解完成后的 ko_loc（最终等于 ``ko_padded``，除非中途预算耗尽——
        上游疏漏语义）。
    """
    # ---- 候选发现：按扁平下标升序扫描，块首碰点 = 块内最小下标 = rep ----
    # 发现序 == 原版 cand.sort(key=min(stones)) 的次序（y-major 首碰），
    # 无需再排序。
    for k in range(_W2):
        visited[k] = 0
    n_cand = 0
    members_n = 0
    for flat in range(_W2):
        c0 = root[flat]
        if c0 != C_BLACK and c0 != C_WHITE:
            continue
        if visited[flat] != 0:
            continue
        size, nlibs, rep = _block_info(root, flat, work_m, work_l, 3, queue,
                                       stamp, ctx)
        for i in range(size):
            visited[work_m[3][i]] = 1
        if (nlibs == 1 or nlibs == 2) and n_cand < _MAX_CAND:
            cand_loc[n_cand] = rep
            cand_nlibs[n_cand] = nlibs
            cand_size[n_cand] = size
            cand_off[n_cand] = members_n
            for i in range(size):
                cand_members[members_n + i] = work_m[3][i]
            members_n += size
            n_cand += 1

    # ---- 逐块求解（发现序 = rep 升序）----
    ko_loc = ko_padded
    n_wm = 0
    for ci in range(n_cand):
        loc = cand_loc[ci]
        libs = cand_nlibs[ci]
        c = root[loc]
        if libs == 1:
            # 官方此处不清 working_moves（挡板是下面的 libs > 1）
            laddered, ko_loc = _search_captured(
                colors, ko_loc, loc, True, buf,
                move_starts, move_lens, move_cur, snap_colors, snap_ko,
                work_m, work_l, queue, stamp, ctx, captured_flat, caps_rep)
        else:
            # 2 气块：先清 working_moves（原版 del buf[:]+working_moves.clear()
            # 的等价物 —— buf 按下标写、根层从 0 写起，残留不可见）
            n_wm = 0
            laddered, n_wm, ko_loc = _search_attacker_first_2_libs(
                colors, ko_loc, loc, buf, wm, snap_tmp,
                move_starts, move_lens, move_cur, snap_colors, snap_ko,
                work_m, work_l, queue, stamp, ctx, captured_flat, caps_rep)
        if laddered:
            off = cand_off[ci]
            for i in range(cand_size[ci]):
                ladder_out[cand_members[off + i]] = True
            # 官方 addLadderFeature 两条件逐字照抄；``libs > 1`` 挡板不能省
            # （1 气块不清 workingMoves 的官方残留靠它挡）
            if c == opp and libs > 1:
                for i in range(n_wm):
                    working_out[wm[i]] = True
    return ko_loc


@njit(cache=True)
def _ladder_batch_kernel(boards, kos, opps, out_lad, out_work):
    """批量内核：boards (B,19,19) int8（±1/0）→ out_* (B,19,19) bool。

    kos (B,) int64 **紧凑**扁平下标（-1 = 无劫）；opps (B,) int64 内部色
    （0 = 占位）。所有工作缓冲在 B 循环外一次性分配。
    """
    B = boards.shape[0]
    root = np.empty(_W2, np.int8)
    colors = np.empty(_W2, np.int8)
    ladder441 = np.empty(_W2, np.bool_)
    working441 = np.empty(_W2, np.bool_)
    cand_loc = np.empty(_MAX_CAND, np.int64)
    cand_nlibs = np.empty(_MAX_CAND, np.int64)
    cand_size = np.empty(_MAX_CAND, np.int64)
    cand_off = np.empty(_MAX_CAND, np.int64)
    cand_members = np.empty(_W2, np.int64)
    visited = np.empty(_W2, np.int8)
    queue = np.empty(_W2, np.int64)
    # stamp 必须清零：gen 从 1 开始递增，未初始化的旧值若恰为当前 gen 会把
    # 未访问点误判为已访问（跨 kernel 调用复用内存时可复现，导致序列相关的错判）。
    stamp = np.zeros(_W2, np.int64)
    ctx = np.zeros(1, np.int64)
    work_m = np.empty((_MAX_DEPTH, _W2), np.int64)
    work_l = np.empty((_MAX_DEPTH, _W2), np.int64)
    buf = np.empty(_BUF_CAP, np.int64)
    wm = np.empty(8, np.int64)
    captured_flat = np.empty(_W2, np.int64)
    caps_rep = np.empty(8, np.int64)
    move_starts = np.empty(_STACK_SIZE, np.int64)
    move_lens = np.empty(_STACK_SIZE, np.int64)
    move_cur = np.empty(_STACK_SIZE, np.int64)
    snap_colors = np.empty((_STACK_SIZE, _W2), np.int8)
    snap_ko = np.empty(_STACK_SIZE, np.int64)
    snap_tmp = np.empty(_W2, np.int8)

    for i in range(B):
        # pack：全墙 + 内区（±1 → 内部色）
        for k in range(_W2):
            root[k] = C_WALL
        for r in range(BOARD_SIZE):
            base_p = (r + 1) * _W + 1
            base_b = r * BOARD_SIZE
            for c in range(BOARD_SIZE):
                v = boards[i, r, c]
                if v > 0:
                    root[base_p + c] = C_BLACK
                elif v < 0:
                    root[base_p + c] = C_WHITE
                else:
                    root[base_p + c] = C_EMPTY
        colors[:] = root
        k = kos[i]
        ko_padded = -1
        if k >= 0:
            ko_padded = (k // BOARD_SIZE + 1) * _W + (k % BOARD_SIZE + 1)
        ladder441[:] = False
        working441[:] = False
        _iter_ladders_core(root, colors, ko_padded, opps[i],
                           ladder441, working441,
                           cand_loc, cand_nlibs, cand_size, cand_off,
                           cand_members, visited,
                           queue, stamp, ctx, work_m, work_l,
                           buf, wm, captured_flat, caps_rep,
                           move_starts, move_lens, move_cur,
                           snap_colors, snap_ko, snap_tmp)
        for r in range(BOARD_SIZE):
            base_p = (r + 1) * _W + 1
            base_b = r * BOARD_SIZE
            for c in range(BOARD_SIZE):
                out_lad[i, r, c] = ladder441[base_p + c]
                out_work[i, r, c] = working441[base_p + c]


# ---------------------------------------------------------------------------
# Python 包装（校验 + 历史门控 + 三路调用）
# ---------------------------------------------------------------------------
LADDER_DTYPE = np.float16

__all__ = ['ladder_channels_fast', 'LADDER_DTYPE']


def _ko_list_fast(ko, nb):
    """``ko`` kwarg → ``(nb,) int64``（None ⇒ 全 -1；标量广播；长度校验同原版）。"""
    if ko is None:
        return np.full(nb, -1, dtype=np.int64)
    k = np.asarray(ko).reshape(-1)
    if k.size == 1:
        return np.full(nb, int(k[0]), dtype=np.int64)
    if k.size != nb:
        raise ValueError(f'ko 长度 {k.size} != B {nb}')
    return np.ascontiguousarray(k, dtype=np.int64)


def _ladder_rows_fast(boards, kos_arr, opps_arr):
    """单路批量：返回 (lad (B,19,19) bool, work (B,19,19) bool)。"""
    b = np.ascontiguousarray(boards, dtype=np.int8)
    nb = b.shape[0]
    lad = np.empty((nb, BOARD_SIZE, BOARD_SIZE), dtype=np.bool_)
    work = np.empty((nb, BOARD_SIZE, BOARD_SIZE), dtype=np.bool_)
    _ladder_batch_kernel(b, kos_arr, opps_arr, lad, work)
    return lad, work


def ladder_channels_fast(boards, to_play, prev_board=None,
                         prev_prev_board=None, ko=None):
    """``v7_ladders.ladder_channels`` 的 numba 批量版；输出逐位一致。

    校验与历史门控（``pb is b`` / ``p2b is pb`` 身份判断）同原版。
    ch14/17 用 to_play 推 opp（仅 ch17 生效）；ch15/16 opp 传 0 占位。
    三路都用**当前盘 kos**（原版 `_ladder_row(pb, kos)` 既定口径）。
    """
    b = np.asarray(boards, dtype=np.int8)
    if b.ndim != 3 or b.shape[1] != b.shape[2]:
        raise ValueError(f'boards 形状不符：{b.shape}，期望 (B,19,19)')
    if b.shape[1] != BOARD_SIZE:
        raise ValueError(f'只支持 {BOARD_SIZE}x{BOARD_SIZE}，收到 {b.shape[1]}')
    nb = b.shape[0]
    tp = np.asarray(to_play, dtype=np.int8).reshape(-1)
    if tp.size != nb:
        raise ValueError(f'to_play 长度 {tp.size} != B {nb}')
    pb = b if prev_board is None else np.asarray(prev_board, dtype=np.int8)
    p2b = pb if prev_prev_board is None else np.asarray(
        prev_prev_board, dtype=np.int8)
    for name, arr in (('prev_board', pb), ('prev_prev_board', p2b)):
        if arr.shape != b.shape:
            raise ValueError(f'{name} 形状不符：{arr.shape}，期望 {b.shape}')

    kos_arr = _ko_list_fast(ko, nb)
    out = np.zeros((nb, 4, BOARD_SIZE, BOARD_SIZE), dtype=LADDER_DTYPE)
    if nb == 0:
        return out

    opps_cur = np.where(tp < 0, C_BLACK, C_WHITE).astype(np.int64)
    opps_ph = np.zeros(nb, dtype=np.int64)

    cur_lad, cur_work = _ladder_rows_fast(b, kos_arr, opps_cur)
    out[:, 0] = cur_lad
    out[:, 3] = cur_work
    if pb is b:
        out[:, 1] = cur_lad
    else:
        pb_lad, _ = _ladder_rows_fast(pb, kos_arr, opps_ph)
        out[:, 1] = pb_lad
    if p2b is pb:
        out[:, 2] = out[:, 1]
    else:
        p2_lad, _ = _ladder_rows_fast(p2b, kos_arr, opps_ph)
        out[:, 2] = p2_lad
    return out


def _warmup():
    """空盘 warmup：``_ladder_batch_kernel`` 首调触发整条静态调用图编译
    （numba 对被调 @njit 函数随调用方一并编译，分支是否执行无关），
    挪到 import 时刻 + ``cache=True`` 落盘 ⇒ 进程重启无编译成本。"""
    b = np.zeros((1, BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
    tp = np.ones(1, dtype=np.int8)
    lad = np.empty((1, BOARD_SIZE, BOARD_SIZE), dtype=np.bool_)
    work = np.empty((1, BOARD_SIZE, BOARD_SIZE), dtype=np.bool_)
    kos = np.full(1, -1, dtype=np.int64)
    opps = np.full(1, C_WHITE, dtype=np.int64)
    _ladder_batch_kernel(b, kos, opps, lad, work)
    ladder_channels_fast(b, tp)


_warmup()
