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
                      td, td_steps, td_alpha_init, td_alpha_end,
                      score_mix=0.0, score_margin=20.0):
    """计算数据下标 t 处的价值标签 z（纯函数，selfplay/async 两处共享）。

    players:     (n_total,) 每个数据位置执子方（±1）
    root_values: (n_total,) 每个数据位置 MCTS 根价值（该位置 to_play 视角）
    score:       终局分（黑-白，>0 黑胜）
    t:           当前数据下标
    score_mix:   B3 分差 value 混合比（默认 0=纯胜负三态，旧行为逐位不变）
    score_margin: 分差刻度（目数）；score/margin 进 tanh

    返回 (z, z_raw, alpha)：
      z_raw  = 终局胜负（t 处 player 视角, ±1/0）；score_mix>0 时按
               tanh(score·player/score_margin) 线性混合成「分差梯度」目标
               ——z_raw 三态只有赢/输/平，小胜大胜同标签；混入分差后
               19 路小胜 6.5 目 ≈ 0.31、大胜 40 目 ≈ 0.96（margin=20），
               胜负方向由 score 符号保证不变，mix 只改「赢多少」的刻度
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
    # B3（2026-11-14）：分差 value 标签。score·player = to_play 视角的终局
    # 分差（黑 +score / 白 −score），tanh 压回 (-1,1) 后与三态 z_raw 线性
    # 混合；score=0 时 z_margin=0 与 z_raw=0 一致，无平局特判。
    _sm = float(score_mix)
    if _sm > 0.0:
        z_margin = float(np.tanh(score * player / float(score_margin)))
        z_raw = (1.0 - _sm) * z_raw + _sm * z_margin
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
                             alive_fn=None, max_wait=1800.0, stats_out=None):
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
            # A3 配套（2026-11-08）：SelfPlayWorker.run() 连续失败后会把
            # {'gid','error'} 回传再退出进程。此前收集循环只认 'data' ——
            # 错误项会被无声跳过、worker 消失后靠 stall/max_wait 兜底报一个
            # 「没产出」。现在立即抛出真实 traceback。
            if 'error' in item:
                raise RuntimeError(
                    f"[selfplay] async worker gid={item.get('gid')} 内部异常：\n"
                    f"{item['error']}")
            _st = _process_game_data(item['data'], item['score'], bs,
                                     n_actions, buffer, args)
            # B1：单局质量指标顺手带出（调用方传列表就收集，不传不影响）
            if stats_out is not None:
                stats_out.append(_st)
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

    C3（2026-11-08）：附带保存 RL 训练的**续训状态**—— optimizer/GradScaler
    状态与 β 自适应值（ai._kl_beta）。旧版只存 model.state_dict()，断点续训时
    AdamW 动量二阶矩从零开始、β 从 --kl-coef 初值重launch，首个 PPO step 的
    ratio/KL 会突跳。恢复逻辑在 main() 的加载侧（键不存在时保持旧行为）。
    """
    out_path = args.out if args.out.endswith('.pth') else args.out + '.pth'
    ckpt = {"model": ai.model.state_dict(), "iter": it,
            "board_size": bs, "args": vars(args)}
    # C3: optimizer/scaler/β 状态（拿不到时省略，checkpoint 仍有效）
    opt = getattr(ai, '_opt', None)
    if opt is not None:
        try:
            ckpt['optimizer'] = opt.state_dict()
        except Exception:      # pragma: no cover - state_dict 极少失败
            pass
    scaler = getattr(ai, '_scaler', None)
    if scaler is not None:
        try:
            ckpt['scaler'] = scaler.state_dict()
        except Exception:      # pragma: no cover
            pass
    kl_beta = getattr(ai, '_kl_beta', None)
    if kl_beta is not None:
        ckpt['kl_beta'] = float(kl_beta)
    # B5（2026-11-14）：记下这份权重是哪种精度训出来的。它**不影响**加载
    # （权重始终 fp32，AMP 只在算子内部转换），作用是可追溯：换精度续训时
    # 能一眼看出断点前后是不是同一条数值路径，而不是靠猜日志。
    amp_dtype = getattr(ai, '_amp_dtype', None)
    if amp_dtype is not None:
        ckpt['amp_dtype'] = str(amp_dtype).split('.')[-1]
    torch.save(ckpt, out_path)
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



# --------------------------------------------------------------------------- #
# B1（2026-11-08）：预分配连续样本池 —— 替代「逐行 append 小 ndarray + 训练期
# 每 micro-batch np.stack(256 个 (C,n,n))」的双重开销。
# --------------------------------------------------------------------------- #
class SamplePool:
    """连续大数组样本池（B1）。

    每行仍是同样的 7 元组语义（planes, action, logp_old, z, v_old, mask,
    logq；V7 时 planes = (spatial, global)），但物理存储是一个 (N,C,n,n)
    连续 spatial 数组 +（V7 时）一个 (N,19) global 数组 + 6 个 (N,…) 常量数组。
    写入端 `_process_game_data` 逐行写切片（无 Python 层 stack）；读端
    `train_epochs` 用 fancy-index 一次取 (B,C,n,n)（numpy 层单次拷贝，
    替代 256 次小数组 stack）。

    V7 判断与掩码宽度在**首行写入时**惰性定型（构造时不要求 in_channels /
    n_actions，与既有调用方解耦）。容量满自动 ×2 扩容；`clear()` 重置计数
    （底层数组复用，不打回零分配）。
    """

    def __init__(self, capacity=4096):
        self._cap = max(16, int(capacity))
        self.count = 0
        self._v7 = None          # 首行定型
        self._n_actions = None
        self.spatial = None      # (N,C,n,n) f32
        self.gfeat = None        # (N,19) f32（仅 V7）
        self.action = None       # (N,) i64
        self.logp_old = None     # (N,) f32
        self.z = None            # (N,) f32
        self.v_old = None        # (N,) f32
        self.mask = None         # (N,A) bool
        self.logq = None         # (N,) f32

    def __len__(self):
        return self.count

    def _ensure(self, planes_row, mask_row):
        if self.spatial is not None:
            return
        mask_row = np.asarray(mask_row)
        self._n_actions = int(mask_row.shape[0])
        if isinstance(planes_row, tuple):
            sp, gf = planes_row
            self._v7 = True
            c, n = int(sp.shape[0]), int(sp.shape[-1])
            self.spatial = np.empty((self._cap, c, n, n), np.float32)
            self.gfeat = np.empty((self._cap, int(np.asarray(gf).shape[0])),
                                  np.float32)
        else:
            self._v7 = False
            c, n = int(planes_row.shape[0]), int(planes_row.shape[-1])
            self.spatial = np.empty((self._cap, c, n, n), np.float32)
        self.action = np.empty(self._cap, np.int64)
        self.logp_old = np.empty(self._cap, np.float32)
        self.z = np.empty(self._cap, np.float32)
        self.v_old = np.empty(self._cap, np.float32)
        self.mask = np.empty((self._cap, self._n_actions), np.bool_)
        self.logq = np.empty(self._cap, np.float32)

    def _grow(self, need):
        cap = self._cap
        while cap < need:
            cap *= 2
        self.spatial = np.concatenate([self.spatial,
                                       np.empty((cap - self._cap,
                                                 *self.spatial.shape[1:]),
                                                self.spatial.dtype)])
        if self.gfeat is not None:
            self.gfeat = np.concatenate([self.gfeat,
                                         np.empty((cap - self._cap,
                                                   self.gfeat.shape[1]),
                                                  self.gfeat.dtype)])
        self.action = np.concatenate([self.action, np.empty(cap - self._cap, np.int64)])
        self.logp_old = np.concatenate([self.logp_old, np.empty(cap - self._cap, np.float32)])
        self.z = np.concatenate([self.z, np.empty(cap - self._cap, np.float32)])
        self.v_old = np.concatenate([self.v_old, np.empty(cap - self._cap, np.float32)])
        self.mask = np.concatenate([self.mask, np.empty((cap - self._cap,
                                                         self._n_actions), np.bool_)])
        self.logq = np.concatenate([self.logq, np.empty(cap - self._cap, np.float32)])
        self._cap = cap

    def add_rows(self, rows):
        """rows: 与 list 模式一致的 7 元组行序列（同一行的增强产物连续给出）。"""
        if not rows:
            return
        if self.spatial is None:
            self._ensure(rows[0][0], rows[0][5])
        need = self.count + len(rows)
        if need > self._cap:
            self._grow(need)
        i0 = self.count
        i1 = need
        if self._v7:
            self.spatial[i0:i1] = np.stack([r[0][0] for r in rows])
            self.gfeat[i0:i1] = np.stack([r[0][1] for r in rows])
        else:
            self.spatial[i0:i1] = np.stack([r[0] for r in rows])
        self.action[i0:i1] = np.asarray([int(r[1]) for r in rows], np.int64)
        self.logp_old[i0:i1] = np.asarray([float(r[2]) for r in rows], np.float32)
        self.z[i0:i1] = np.asarray([float(r[3]) for r in rows], np.float32)
        self.v_old[i0:i1] = np.asarray([float(r[4]) for r in rows], np.float32)
        self.mask[i0:i1] = np.stack([np.asarray(r[5], bool) for r in rows])
        self.logq[i0:i1] = np.asarray([float(r[6]) for r in rows], np.float32)
        self.count = i1

    def gather(self, idx):
        """Fancy-index 取一个 batch，返回已切片的 numpy 视图/拷贝。

        返回 (planes, mask, action, logp_old, z(,1), v_old(,1), logq, gfeat|None)
        —— 形状与 train_epochs 消费端逐位一致（z/v_old 保持 (B,1) 与旧
        unsqueeze(1) 后同形）。
        """
        i = np.asarray(idx)
        if self._v7:
            g = self.gfeat[i]
        else:
            g = None
        return (self.spatial[i], self.mask[i], self.action[i],
                self.logp_old[i], self.z[i].reshape(-1, 1),
                self.v_old[i].reshape(-1, 1), self.logq[i], g)

    def zs(self, max_n=4096):
        """C2 指标上报用：z 列前 max_n 个样本的 ndarray。"""
        if self.count == 0:
            return np.zeros(0, np.float32)
        return self.z[:min(self.count, max_n)]

    def trim_keep_last(self, keep):
        """超容量裁剪：保留最新 keep 行（与旧 list del buffer[:drop] 同语义）。"""
        if self.count <= keep:
            return
        drop = self.count - keep
        self.spatial = self.spatial[drop:]
        if self.gfeat is not None:
            self.gfeat = self.gfeat[drop:]
        self.action = self.action[drop:]
        self.logp_old = self.logp_old[drop:]
        self.z = self.z[drop:]
        self.v_old = self.v_old[drop:]
        self.mask = self.mask[drop:]
        self.logq = self.logq[drop:]
        self.count = keep

    def clear(self):
        """清空但保留已分配容量（每轮迭代训完即清的路径走这里）。"""
        self.count = 0


def game_quality_stats(game_data, score, n_actions):
    """单局自对弈质量指标（B1 仪表盘，纯函数——不写 buffer、不落盘）。

    selfplay_train 的 sync/async 两条采集路径每局都过 `_process_game_data`，
    在那里顺手算一份本函数的返回值，迭代末聚合上报（swanlab game/* 键 +
    console 行）。六指标里的「盘面重复率」需要采集端做盘面哈希，留给 B2；
    本函数只算**能从采集行直接得到**的五个：

      moves           手数（行数）。19 路健康值 200-300；<50 或顶满上限
                      说明采集塌缩（开局崩溃 / 劫循环 / 一边倒）。
      pass_rate       pass 手占比（action == n_actions-1）。健康值 <5%；
                      飙升 = value/策略头对「无路可走」的退化共识。
      black_win_rate  黑胜率（score>0 → 1.0；score<0 → 0.0；平局折 0.5）。
                      贴目下黑白应大致均衡，长期偏离 = 采集或贴目口径有偏。
      value_mse       value 校准误差：mean((v_collect - z_final)²)，z_final
                      与 compute_td_target 的 z_raw 同口径（to_play 视角终局
                      胜负 ±1/0）。这是「采集时 value 头对结局有多惊讶」——
                      TD 标签质量与探索效率的先行指标。
      open_neglogq    开局熵代理：mc<10 的行取 -log q(a) 均值。a~q 采样下
                      E[-log q(a)] = H(q)（无偏单样本估计）。开局熵塌缩 =
                      多样性丢失（开局全是同一套），是 19 路自弈最先坏掉的
                      指标；logq==0.0 的钳制行会低估熵，忽略不计。

    采集行 8 元组 (planes, action, logp_old, to_play, mc, v_collect, mask,
    logq)——与 _process_game_data 的输入契约一致；行按时间序。
    """
    n = len(game_data)
    if n == 0:
        return {"moves": 0, "pass_rate": 0.0, "black_win_rate": 0.5,
                "value_mse": 0.0, "open_neglogq": 0.0}
    actions = np.asarray([int(r[1]) for r in game_data])
    players = np.asarray([float(r[3]) for r in game_data])
    v_collect = np.asarray([float(r[5]) for r in game_data])
    logq = np.asarray([float(r[7]) for r in game_data])
    # 终局 z（to_play 视角）——逐字对照 compute_td_target 的 z_raw 三分支
    if score > 0:
        z_final = np.where(players == 1.0, 1.0, -1.0)
    elif score < 0:
        z_final = np.where(players == 1.0, -1.0, 1.0)
    else:
        z_final = np.zeros(n)
    opening = logq[np.asarray([int(r[4]) for r in game_data]) < 10]
    return {
        "moves": n,
        "pass_rate": float(np.mean(actions == n_actions - 1)),
        "black_win_rate": 1.0 if score > 0 else (0.0 if score < 0 else 0.5),
        "value_mse": float(np.mean((v_collect - z_final) ** 2)),
        "open_neglogq": float(np.mean(-opening)) if opening.size else 0.0,
    }


def _aggregate_game_stats(stats_list):
    """把一批单局指标聚合成 swanlab game/* 键（空列表 → 空 dict）。

    键名即 swanlab 键名（game/ 前缀与 td/ 同款分组）；console 行也复用它。
    """
    if not stats_list:
        return {}
    keys = ("moves", "pass_rate", "black_win_rate",
            "value_mse", "open_neglogq")
    out = {}
    for k in keys:
        out["game/" + k] = float(np.mean([s[k] for s in stats_list]))
    return out


def _process_game_data(game_data, score, bs, n_actions, buffer, args):
    """处理一局自对弈数据（TD 价值标签 + 对称增强 ×aug_mult），加入 buffer。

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
    增强时动作与掩码走同一 D4 置换（动作亦被置换，见 augment8）。

    B3（2026-11-08）：增强倍数 `--aug-mult`（args.aug_mult，默认 8 = 旧行为）。
    倍数 n 取 augment8 输出的**前 n 个 D4 变换**（god's identity t=0 恒含，
    t=4 是镜像——前 1 个 = 不含任何翻转的弱增强）。1 = 每手只存原变换（等价
    no_augment=1 但走同一路径）。训练吞吐 vs 数据余量的实验旋钮。

    B1（2026-11-14）：返回单局质量指标 dict（game_quality_stats）——增强与
    TD 都不改变它，所以在动 buffer 前算好、出口原样返回。调用方此前忽略
    返回值（None），升级后攒列表交给 _log_iter_metrics 上报；忽略返回值的
    旧调用方不受影响。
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
    aug_mult = int(getattr(args, 'aug_mult', 8) or 1)
    if aug_mult < 1 or aug_mult > 8:
        raise ValueError(f'--aug-mult 应在 1..8，实得 {aug_mult}')
    players = np.asarray([row[3] for row in game_data])
    v_collect = np.asarray([row[5] for row in game_data])
    # B1：单局质量指标只依赖采集行本身，在动 buffer 前算好（增强/TD 不影响）
    stats = game_quality_stats(game_data, score, n_actions)
    # B1：SamplePool 在场时按「一局的全部行」聚集后一次 add_rows —— 写入端
    # 从「逐行 append 小对象」变成「每局一次连续写」；list 模式行为逐位不变。
    _pool_rows = [] if hasattr(buffer, 'add_rows') else None
    for mc_idx, row in enumerate(game_data):
        planes, action = row[0], int(row[1])
        logp_old, mask, logq = float(row[2]), row[6], float(row[7])
        # 第 5 列的语义：MCTS 根价值 → 采集期 V_θ_old(s)。TD 公式一个字没改
        # （compute_td_target 仍按 root_values 收），只是数据源换了。
        z, _z_raw, _alpha = compute_td_target(
            players, v_collect, score, mc_idx,
            td, td_steps, td_ai, td_ae,
            score_mix=float(getattr(args, 'score_value_mix', 0.0)),
            score_margin=float(getattr(args, 'score_value_margin', 20.0)))
        v_old = float(v_collect[mc_idx])
        if isinstance(planes, tuple):
            # V7: (spatial, global)。增强只作用于 spatial（贴目/规则是 D4 不变的
            # 局级标量），global 原样跟着每一行走。buffer 行仍是 7 元组，
            # 第一项是 (spatial, global) 元组 —— 训练循环按 b[0][0]/b[0][1] 解。
            spatial, gfeat = planes
            if getattr(args, 'no_augment', 0) == 1:
                _row = ((spatial, gfeat), action, logp_old, z, v_old, mask, logq)
                if _pool_rows is not None:
                    _pool_rows.append(_row)
                else:
                    buffer.append(_row)
            else:
                for pl, mk, ac in augment8(spatial, mask, bs, action=action,
                                           n_transforms=aug_mult):
                    _row = ((pl, gfeat), int(ac), logp_old, z, v_old, mk, logq)
                    if _pool_rows is not None:
                        _pool_rows.append(_row)
                    else:
                        buffer.append(_row)
        else:
            if getattr(args, 'no_augment', 0) == 1:
                _row = (planes, action, logp_old, z, v_old, mask, logq)
                if _pool_rows is not None:
                    _pool_rows.append(_row)
                else:
                    buffer.append(_row)
            else:
                for pl, mk, ac in augment8(planes, mask, bs, action=action,
                                           n_transforms=aug_mult):
                    _row = (pl, int(ac), logp_old, z, v_old, mk, logq)
                    if _pool_rows is not None:
                        _pool_rows.append(_row)
                    else:
                        buffer.append(_row)
    if _pool_rows is not None:
        buffer.add_rows(_pool_rows)
    return stats
