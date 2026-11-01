# -*- coding: utf-8 -*-
"""TD 目标 / 异步流水线粘合 / 权重落盘 / 对局数据装配（P4-1 task-15 拆分）。

verbatim 自 scripts/selfplay_train.py:346-389 / 508-654 / 1628-1680，逻辑零改动。

依赖包内 `.rollout` 的 `augment8`；`_ensure_async_pipeline` 体内的 lazy import
在调用时解析，因此 lifecycle 测试 patch `src.selfplay.async_pipeline` 仍生效。
"""
import time

import numpy as np
import torch

from .rollout import augment8


# --------------------------------------------------------------------------- #
# TD (C+E) 价值标签
# --------------------------------------------------------------------------- #
def compute_td_target(players, root_values, score, t,
                      td, td_steps, td_alpha_init, td_alpha_end):
    """计算数据下标 t 处的价值标签 z（纯函数，selfplay/async 两处共享）。

    players:     (n_total,) 每个数据位置执子方（±1）
    root_values: (n_total,) 每个数据位置 MCTS 根价值（该位置 to_play 视角）
    score:       终局分（黑-白，>0 黑胜）
    t:           当前数据下标

    返回 (z, z_raw, alpha)：
      z_raw  = 终局胜负（t 处 player 视角, ±1/0）
      r_soft = 旧位置软化标签 tanh(z_raw·(0.3+0.7·t/T))
      td 关闭 → z = r_soft（与旧公式逐位一致，回归保证）
      td 开启 → v_td = sign·root_values[t+td_steps]（越界回退 z_raw；sign 按
                 players[t] vs players[t+td_steps]，兼容被跳过的无气 pass）
                 alpha = td_alpha_init + (td_alpha_end-td_alpha_init)·t/T
                 z = clip(alpha·v_td + (1-alpha)·r_soft, -1, 1)
    """
    player = players[t]
    n_total = len(players)
    if score > 0:
        z_raw = 1.0 if player == 1 else -1.0
    elif score < 0:
        z_raw = -1.0 if player == 1 else 1.0
    else:
        z_raw = 0.0
    T = max(n_total - 1, 1)
    r_soft = float(np.tanh(z_raw * (0.3 + 0.7 * (t / T))))
    if not td:
        return r_soft, z_raw, 0.0
    t2 = t + td_steps
    if t2 >= n_total:
        v_td = z_raw
    else:
        sign = 1.0 if players[t2] == player else -1.0
        v_td = sign * float(root_values[t2])
    alpha = td_alpha_init + (td_alpha_end - td_alpha_init) * (t / T)
    z = float(np.clip(alpha * v_td + (1.0 - alpha) * r_soft, -1.0, 1.0))
    return z, z_raw, alpha



# --------------------------------------------------------------------------- #
# 异步流水线队列收集
# --------------------------------------------------------------------------- #
def _pipeline_has_live_worker(pipeline):
    """判定异步流水线是否还有可能继续产出：stop_event 未置位且任一 worker 存活。

    只看 is_alive() 不够：stop() 置位 stop_event 后，仍在跑长对局的 worker 会继续
    is_alive() 好一阵（run() 的 while 只在每局之间检查 stop_event），但它绝不会再 put
    —— 继续等就是白等。两个条件任一不满足即视为「不再产出」。
    """
    if pipeline.stop_event.is_set():
        return False
    return any(w.is_alive() for w in pipeline.workers)


def _ensure_async_pipeline(holder, args, model_path=None, onnx_model=None):
    """按需构造并启动异步流水线，挂在 holder._pipeline 上，返回该流水线。

    holder 是持有 `_pipeline` 属性的对象（生产传 main）。`getattr(..., None) is None`
    才构造 —— 判据是「**本轮迭代还没有活着的流水线**」，不是「这个进程有没有建过」。

    为什么必须能重建：stop() 会置位 `stop_event` 并回收 worker，而
    `AsyncSelfPlayPipeline.start()` 只往 `self.workers` 里 append（不重置
    `stop_event`、不清空列表）。所以同一个对象**无法**二次 start()：新 worker
    一进 run() 的 while 就看到 stop_event 已置位而秒退。因此每轮迭代 stop 之后
    必须由 `_shutdown_async_pipeline` 把引用置 None，这里在下一轮重新构造。
    """
    from src.selfplay.async_pipeline import AsyncSelfPlayPipeline

    pipeline = getattr(holder, '_pipeline', None)
    if pipeline is None:
        pipeline = AsyncSelfPlayPipeline(
            args, model_path=model_path, onnx_model=onnx_model)
        pipeline.start()
        holder._pipeline = pipeline
    return pipeline


def _shutdown_async_pipeline(holder):
    """停止流水线并解挂，使下一轮迭代能重建。无流水线时为空操作。"""
    pipeline = getattr(holder, '_pipeline', None)
    if pipeline is None:
        return
    try:
        pipeline.stop()
    finally:
        # 解挂是「下一轮重新构建」的前置条件：即使 stop() 自身抛错也必须置
        # None，否则残留的半死流水线会被下一轮当成「已启动」而复用。
        holder._pipeline = None


def _drain_queue_into_buffer(data_queue, buffer, args, bs, n_actions, max_stall=120,
                             alive_fn=None, max_wait=1800.0):
    """从异步流水线数据队列收集到 buffer 达标，返回本轮 collected 局数。

    AsyncDataQueue.get 超时会自行吞掉 queue.Empty 并返回 None。

    max_stall 度量的是「连续无产出 **且** 无存活 worker 的空轮询次数」，不是「慢」。
    仓库自己推荐的 19x19 / 400 sims 配置（见本文件 docstring）首局常需数分钟，
    加上各 worker 首次加载模型，慢而活着是常态 —— 纯「队列空」预算会误杀
    数小时的健康训练。

    - alive_fn 给了且返回 True（还有 worker 存活）→ 空轮询计数**重置**并继续等；
    - 只有计数达到 max_stall **且**（alive_fn is None 或 alive_fn() 为 False）
      才抛 RuntimeError，并带 collected / len(buffer) / 阈值 / max_stall 诊断；
    - alive_fn 为 None 时退化为纯「队列空」预算（仅适合已知无 worker 存活的场景，
      如单测，或调用点在流水线 start() 之前）。真实调用点传
      `_pipeline_has_live_worker`。

    max_wait 是与存活判定**正交**的最后一道兜底（绝对无产出预算，默认 30 分钟）：
    `SelfPlayWorker.run()` 的 `except Exception` 吞掉一切异常并无限重试
    （`_play_one_game` 与 MCTS 构造都在该 try 内），所以「每局必失败」的错误
    （--sims/--dir-alpha 等 MCTS 配置错误、规则层断言、MCTS 内 MemoryError）会让
    worker 永远 is_alive()、永远不 put —— 此时 stall 恒被重置、上一条判据永远
    不触发，等待退化成静默无限进行。只要有产出（哪怕很稀疏）就归零重计；
    超过 max_wait 即抛 RuntimeError，与 worker 是否存活无关。传 None 关闭该上限。
    """
    target = args.batch_size * 20
    collected = 0
    stall = 0
    silent_since = time.monotonic()
    while len(buffer) < target:
        item = data_queue.get(timeout=0.5)
        if item:
            _process_game_data(item['data'], item['score'], bs, n_actions, buffer, args)
            collected += 1
            stall = 0
            silent_since = time.monotonic()
            continue
        # 还有活着的 worker → 视为「慢而非死」，重置空轮询预算继续等
        if alive_fn is not None and alive_fn():
            stall = 0
        else:
            stall += 1
            if stall >= max_stall:
                raise RuntimeError(
                    f"[selfplay] 异步流水线连续 {stall} 次（≈{stall * 0.5:.0f}s）无产出且"
                    f"无存活 worker，判定已停止：collected={collected} "
                    f"len(buffer)={len(buffer)} / 目标 {target}（max_stall={max_stall}）。"
                    f"请检查自对弈 worker 是否崩溃（模型加载失败/OOM/board 断言）"
                    f"或流水线 stop() 是否已调用。")
        silent = time.monotonic() - silent_since
        if max_wait is not None and silent > max_wait:
            raise RuntimeError(
                f"[selfplay] 异步流水线已连续 {silent:.1f}s 一局都没产出"
                f"（max_wait={max_wait}s）：worker 存活但无产出，判定已卡死 —— "
                f"collected={collected} len(buffer)={len(buffer)} / 目标 {target}。"
                f"存活信号可信不代表会出数据：SelfPlayWorker.run() 的 except "
                f"Exception 会吞掉每局必失败的异常并无限重试（src/selfplay/async_pipeline.py），"
                f"典型成因是 MCTS 配置错误（--sims/--dir-alpha 等）、规则层断言或 "
                f"MCTS 内 MemoryError。请核对这些参数与 worker 的 stderr。")
    return collected


# --------------------------------------------------------------------------- #
# 权重落盘
# --------------------------------------------------------------------------- #
def _save_checkpoint(ai, args, bs, it):
    """按训练格式把当前权重落盘，返回**实际写入的路径**。

    沿用既有命名规则：`args.out` 不以 `.pth` 结尾时补后缀。所以真实路径在
    `--out models/az` 时是 `models/az.pth` —— 与 `args.out` 不是同一个文件，
    返回真实路径而不是让调用方复用 `args.out`，收尾打印的「最佳权重」才是
    磁盘上真实存在的那个。
    """
    out_path = args.out if args.out.endswith('.pth') else args.out + '.pth'
    torch.save({"model": ai.model.state_dict(), "iter": it,
                "board_size": bs, "args": vars(args)}, out_path)
    return out_path


def _finalize_checkpoint(ai, args, bs, it, best_path, saved_any):
    """收尾保证「最佳权重」一定落盘，返回真实存在的路径。

    buffer 从未攒到训练阈值（`train_epochs` 一次都没跑）时一个权重文件都不存在，
    收尾却无条件打印「最佳权重: {best_path}」—— 下游 eval_elo.py 会拿到一个
    打不开的路径。宁可在这种情况下把当前权重（此时是初始权重）存下来，也不能
    宣称一个不存在的产物。

    saved_any 为真说明途中已经存过，原样返回 `best_path`（不再写盘，避免覆盖
    真正的最佳权重 —— 收尾这一刻的权重未必比最佳权重好）。
    """
    if saved_any:
        return best_path
    return _save_checkpoint(ai, args, bs, it)



def _process_game_data(game_data, score, bs, n_actions, buffer, args):
    """处理一局自对弈数据（TD 价值标签 + 8 对称增强），加入 buffer。

    2026-09-30（去 MCTS + B2）行契约：
      输入行 **8 元组** (planes, action, logp_old, to_play, mc, v_collect, mask,
      logq) —— 采集端 self_play_game / async _play_one_game 共用；
      输出行 **7 元组** (planes, action, logp_old, z, v_old, mask, logq)：
        z 由 compute_td_target 现算（index 3）；
        v_old = **v_collect**（index 5）= 采集期 value 头的输出 = 标准 PPO 的
          V_θ_old(s)。改造前这里是 MCTS 根价值；位置没变、语义变了 —— 无搜索
          自博弈里 value 头是**唯一**价值源（TD 的终局分混合项仍在）；
        logq = log q(action)（index 7），B2 重要性权重 w = π_θold/q 靠它。
      旧 6 元组（无 logq）与更早的 5 元组一律拒收并提示。
    增强时动作与掩码走 augment8 的同一 D4 置换（动作亦被置换，见 augment8）。
    """
    if game_data and len(game_data[0]) != 8:
        raise ValueError(
            f"采集行应为 8 元组 (planes, action, logp_old, to_play, mc, "
            f"v_collect, mask, logq)，实得 {len(game_data[0])} 元组 —— "
            f"旧 7 元组是 2026-09-30 之前的布局（去 MCTS 前无 logq），"
            f"6 元组是 P3-C 的 buffer 布局，5 元组是 PPO 之前的采集布局"
            f"（self_play_game / async _play_one_game 需同步升级）")
    td = getattr(args, 'td', 0) == 1
    td_steps = getattr(args, 'td_steps', 3)
    td_ai = getattr(args, 'td_alpha_init', 0.2)
    td_ae = getattr(args, 'td_alpha_end', 0.9)
    players = np.asarray([row[3] for row in game_data])
    v_collect = np.asarray([row[5] for row in game_data])
    for mc_idx, row in enumerate(game_data):
        planes, action = row[0], int(row[1])
        logp_old, mask, logq = float(row[2]), row[6], float(row[7])
        # 第 5 列的语义：MCTS 根价值 → 采集期 V_θ_old(s)。TD 公式一个字没改
        # （compute_td_target 仍按 root_values 收），只是数据源换了。
        z, _z_raw, _alpha = compute_td_target(
            players, v_collect, score, mc_idx,
            td, td_steps, td_ai, td_ae)
        v_old = float(v_collect[mc_idx])
        if isinstance(planes, tuple):
            # V7: (spatial, global)。增强只作用于 spatial（贴目/规则是 D4 不变的
            # 局级标量），global 原样跟着每一行走。buffer 行仍是 7 元组，
            # 第一项是 (spatial, global) 元组 —— 训练循环按 b[0][0]/b[0][1] 解。
            spatial, gfeat = planes
            if getattr(args, 'no_augment', 0) == 1:
                buffer.append(((spatial, gfeat), action, logp_old, z, v_old, mask, logq))
            else:
                for pl, mk, ac in augment8(spatial, mask, bs, action=action):
                    buffer.append(((pl, gfeat), int(ac), logp_old, z, v_old, mk, logq))
        else:
            if getattr(args, 'no_augment', 0) == 1:
                buffer.append((planes, action, logp_old, z, v_old, mask, logq))
            else:
                for pl, mk, ac in augment8(planes, mask, bs, action=action):
                    buffer.append((pl, int(ac), logp_old, z, v_old, mk, logq))
