# -*- coding: utf-8 -*-
"""rollout 策略助手 + augment8 + 并行 worker 管理（P4-1 task-15 拆分）。

verbatim 自 scripts/selfplay_train.py:67-81 / 301-345 / 421-507，逻辑零改动。

`sample_move` 的 monkeypatch 落在薄壳命名空间（读点 `self_play_game` 未搬家），
本模块不引用模块级 `sample_move`。
"""
import queue

import numpy as np

from src.game.go_rules import GoBoard
from src.search.light_rollout import DiverseRolloutPolicy, FastPolicy


# --------------------------------------------------------------------------- #
# Playout 随机化增强：根据步数轮换策略
# --------------------------------------------------------------------------- #
def _get_rollout_policy(use_diverse=False, board_size=19):
    """创建 rollout 策略（基础或多样化）。"""
    if use_diverse:
        return DiverseRolloutPolicy(board_size, num_strategies=4)
    return FastPolicy(board_size)


def _sample_rollout_move(policy, board, step, rng):
    """根据策略类型采样 move。"""
    if isinstance(policy, DiverseRolloutPolicy):
        return policy.sample_move(board, step, rng)
    return policy.sample_move(board, rng)

def augment8(plane, target, n, action=None, n_transforms=8):
    """8 对称增强：4 旋转 × 2 镜像（全向量化，复用 GoBoard.apply_symmetry_batch）。

    旧版逐 t 8 次 np.rot90 + 8 次 Python 循环；新版把平面与目标棋盘各走一次
    分组向量化变换，尾部一次批量构造 target，消除全部逐样本循环。
    返回 8 个 (plane, target) 元组（顺序与旧版 t=0..7 一致）—— 传了 action
    时返回 8 个 (plane, target, action)，见下。

    P3-C：策略侧改成 PPO 后，增强必须**同时**置换动作与掩码（同一 D4 变换，
    路线图 P3-C-b「置换引擎只一个真相源」）。action 为 int 时走这条：
      · 棋盘动作（0..n²-1）：直接复用 apply_symmetry_batch 自带的 moves 通道
        （flat 坐标，按 SYMMETRIES[t] 变换）—— 与平面/掩码同一次调用、同一
        t，不另写变换代码；变换后动作天然仍落在变换后的合法掩码内；
      · pass 槽（n²）：进引擎前夹成 -1（引擎对 -1 不做任何变换），出引擎再
        还原 n²；
      · action=None：返回 2 元组，与旧行为逐位一致（legacy 对照测试钉死）。

    B3（2026-11-08）：`n_transforms` 参数 —— 只算**前 K 个** D4 变换
    （1..8，缺省 8 = 旧行为逐位一致）。B3 的 --aug-mult 靠它省掉「算了 8 路
    再 [:K] 丢弃」的 8-K 路无效计算（K<8 时 believe 一次批量调用就省回来）。
    """
    plane = np.asarray(plane)
    n_t = max(1, min(8, int(n_transforms)))
    ids = np.arange(n_t, dtype=np.int64)
    # moves 占位（-1 = pass 不参与变换）；给了 action 时 8 路同入一个动作，
    # 引擎按各自 t 变换后返回 moves_out
    tfs = np.full(n_t, -1, dtype=np.int64)
    if action is not None and int(action) < n * n:
        tfs[:] = int(action)
    planes_in = np.broadcast_to(plane, (n_t, plane.shape[0], n, n))
    planes_out, moves_out = GoBoard.apply_symmetry_batch(planes_in, tfs, ids, n)

    board_t = np.asarray(target[:n * n]).reshape(n, n)
    tb_in = np.broadcast_to(board_t, (n_t, 1, n, n))
    tb_out, _ = GoBoard.apply_symmetry_batch(tb_in, tfs, ids, n)  # (8,1,n,n)
    pass_t = target[n * n]

    # 一次批量构造 target：(8, n²+1) = 棋盘部分 flatten + 末尾 pass 列
    tv = np.concatenate(
        [tb_out[:, 0].reshape(n_t, n * n),
         np.full((n_t, 1), pass_t, dtype=tb_out.dtype)], axis=1)

    if action is None:
        return [(np.ascontiguousarray(planes_out[i]), np.ascontiguousarray(tv[i]))
                for i in range(n_t)]
    return [(np.ascontiguousarray(planes_out[i]), np.ascontiguousarray(tv[i]),
             (n * n if int(moves_out[i]) < 0 else int(moves_out[i])))
            for i in range(n_t)]



# --------------------------------------------------------------------------- #
# 多进程结果收集与子进程收尾
# --------------------------------------------------------------------------- #
def _reap_processes(processes, join_timeout=5.0):
    """收尾全部子进程：先 join(timeout)，仍存活的 terminate 后再无超时 join。

    保证任何异常路径都不泄漏子进程，也不会被 join() 无限阻塞。
    """
    for p in processes:
        p.join(timeout=join_timeout)
    for p in processes:
        if p.is_alive():
            p.terminate()
            p.join()


def _poll_worker_results(result_queue, processes, on_result, gids=None,
                         poll_timeout=0.5, dead_grace=1.0):
    """带 timeout 轮询收集全部 worker 结果，交给 on_result 逐个处理。

    processes 必须**全部已 start**。on_result 必填，每收一局调用一次。
    gids 省略时按位置取 range(len(processes))；显式传入时长度必须与 processes
    一致，否则直接 ValueError —— zip 会静默截断并让末尾 worker 永远不被监控。

    get 超时后检查进程存活：只要有 worker「已退出却没交付结果」，先给队列
    dead_grace 秒的宽限（容忍「进程已退出」与「管道数据可见」之间的竞态；
    这是有界等待，最坏多等 dead_grace 秒，**不保证**挽回已丢失的 put），
    仍无结果即判定崩溃并抛 RuntimeError —— 绝不无限阻塞。
    """
    if gids is None:
        gids = range(len(processes))
    else:
        gids = list(gids)
        if len(gids) != len(processes):
            raise ValueError(
                f"gids 长度 {len(gids)} 与进程数 {len(processes)} 不一致，"
                f"拒绝静默截断（否则末尾 worker 永远不被监控）")
    total = len(processes)
    results = []
    delivered = set()

    while len(results) < total:
        try:
            result = result_queue.get(timeout=poll_timeout)
        except queue.Empty:
            # 还没死过（或已死的都交付过了）→ 继续等，绝不误报崩溃
            dead = next(((p, gid) for p, gid in zip(processes, gids)
                         if gid not in delivered and not p.is_alive()), None)
            if dead is None:
                continue
            p, dead_gid = dead
            try:
                result = result_queue.get(timeout=dead_grace)
            except queue.Empty:
                raise RuntimeError(
                    f"[selfplay] worker gid={dead_gid} 已退出（exitcode={p.exitcode}）"
                    f"但未交付结果，判定为崩溃；已收集 {len(results)}/{total} 局"
                ) from None
        if 'error' in result:
            raise RuntimeError(
                f"[selfplay] worker gid={result.get('gid')} 内部异常：\n"
                f"{result['error']}")
        results.append(result)
        delivered.add(result.get('gid'))
        on_result(result)
    return results


def _run_parallel_workers(result_queue, processes, on_result, gids=None,
                          poll_timeout=0.5, join_timeout=5.0, dead_grace=1.0):
    """start → 带 timeout 轮询收集 → finally 收尾，整段不泄漏子进程。

    只把**已成功 start** 的进程交给 _reap_processes：未 start 的进程 _popen
    为 None，join() 会触发 stdlib 断言「can only join a started process」，
    把真正的失败原因（高 --parallel-games 下的 EAGAIN / fd 耗尽）盖掉。
    """
    started = []
    try:
        for p in processes:
            p.start()
            started.append(p)
        return _poll_worker_results(result_queue, started, on_result, gids,
                                    poll_timeout, dead_grace)
    finally:
        _reap_processes(started, join_timeout)


