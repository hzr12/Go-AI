"""RL 自对弈的走子器：**N 步 minimax 推演采样**，不构造 MCTS。

背景（2026-09-30 的 RL 改造）
------------------------------
RL 采集原来每手跑 `MCTS.search(simulations=sims)`：1 卡 910A 上 `--sims 48`
意味着**每手约 48 次前向**，占 RL 算力的绝大部分，而 8 进程 × 3 线程的 CPU 搜索
还要互相抢核。改造的方向是把 RL 的落子器换成「一次根前向 + 一次批量推演」，
**MCTS 引擎保留给 webui / cli_play / evaluate / eval_elo**（那些入口照旧）。

本模块承担三件事，恰好是原来 `MCTS.search` 在采集侧提供的三件
------------------------------------------------------------------
1. **给出一个覆盖全部合法动作的行为分布 q**（推演价值派生 + 与根策略混合）；
2. **从 q 采样**，并同时给出 PPO/B2 需要的两个 log-prob：
   - `logq`     = log q(action)      —— 重要性权重 w = π_θold/q 的分母；
   - `logp_old` = log π_θold(action) —— ratio 的分母（**网络策略族**，不是 q）。
   两者不同源是形态 B 的固有事实（MCTS 时代同样如此，只是错配更大），B2 的
   重要性权重就是为这件事存在的；
3. **返回该局面的网络估值**（根局面的 value，to_play 视角）= 标准 PPO 里的
   `v_old = V_θ_old(s)`，写进 buffer 第 5 列，替代原来的 MCTS 根价值。

为什么 q 必须**满支撑**（不能只在 top-K 候选上有质量）
---------------------------------------------------
若 q 只覆盖推演出的 top-K，其余合法点概率为 0，那么**策略永远学不到那些点**
（梯度里永远不出现）—— 采样器能走的集合会随模型变弱而单调缩小，早期剪掉的
坏点再也回不来。所以 q = (1-mix)·推演分布 + mix·根策略：推演信号主导，同时给
全部合法点留一条非零通道。`mix` 默认 0.1，可按探索强度调。

温度
----
两级（形态与搬迁前的 `_temperature_sample` 相同）：先随手数线性把温度从
`temp_init` 衰减到 `temp_end`（`progress = mc/30`，进度满即到 `temp_end`），
再作用在 q 上。它在这个模块里而不是调用方，因为
「采样分布 = 温度作用后的分布」是本模块的契约，而 `logq` 必须取**同一次**
采样分布上的 log-prob（动作与 logq 锚定同一个分布，否则重要性权重无意义）。

A1（2026-11-08）：温度端点从硬编码 `1.0→0.1` 改为**可传参**
（`temp_init` / `temp_end`，默认值 = 旧硬编码值，默认行为逐位不变）。此前
`scripts/selfplay_train.py` 的 `--temperature` 只是把值传进
`self_play_game` 然后被丢弃 —— 调参者改 CLI 温度没有任何效果。现在
`--temperature` = 开局温度，真正的衰减终点由 `--temp-end` 显式给出。
`temp_init <= 0` 语义贪心：不走指数锐化，直接在**未锐化的 q** 上取 argmax
（确定性），此时 logq 取未锐化分布上的 log-prob（q 仍是一个可定义的分布，
重要性权重 w = π/q 仍有意义；比「假装锐化 flyers」的糊弄语义诚实）。
"""
from typing import NamedTuple, Tuple, Union

import numpy as np

from src.search import lookahead as lookahead_mod
from src.search.v7_features import (
    DEFAULT_RULES_FLAGS,
    is_v7_spatial,
    v7_batch_features,
    v7_leaf_features,
)

#: q 里分给「根策略」的混合质量（保证满支撑）。见模块 docstring。
DEFAULT_MIX = 0.1


class MoveSample(NamedTuple):
    """一次采样的全部产物（字段名即契约）。

    planes   **根局面的输入特征**：
                - V7（22 通道）: ``(spatial, global_features)`` **元组**
                  ``(22,19,19) float16`` / ``(19,) float16`` —— 与
                  :func:`src.search.v7_features.v7_leaf_features` 一致。
                - 12 通道: ``(C,n,n) float32`` 单数组。
                **与前瞻共用同一次计算**，调用方直接把它写进 buffer，不必再算一遍。
    action   实际采到的动作（含 pass = n_actions-1）
    logq     log q(action)，q = 温度作用后的行为分布
    logp_old log π_θold(action)，π_θold = 根 masked policy（**不带温度**：
             ratio 的两侧必须同族，温度只作用在采样分布上）
    value    根局面的网络估值（to_play 视角）= V_θ_old(s)
    mask     (n_actions,) bool 合法动作掩码（n² 个点 + 恒合法的 pass 槽）
    probs    (n_actions,) 温度作用后的 q，调用方要复查分布时用
    policy   (n_actions,) **不带温度**的根 masked policy π_θold。必须单独给出：
             play 拒绝把动作回退成 pass 时，调用方要按**同一个 π** 重算
             `log π(pass)` —— 拿 `probs`（那是 q）算就等于把 B2 的重要性权重
             悄悄从 π/q 退化成 1，PPO 直接有偏。
    """

    planes: Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]
    action: int
    logq: float
    logp_old: float
    value: float
    mask: np.ndarray
    probs: np.ndarray
    policy: np.ndarray


def temperature_sample(probs, mc, rng=None, temp_init=1.0, temp_end=0.1,
                       progress_moves=None):
    """温度衰减采样（搬迁前的 `_temperature_sample`，逐字未改的默认行为）。

    返回 (mv, logp_old, p_norm)：
      - `p_norm` 是**温度作用后**的归一化行为分布；
      - `logp_old` = log p_norm[mv]，必须是这个分布上的 log-prob；
      - 退化分支（p 全零，实践中不可达）强制 pass、不消耗 RNG、log-prob 记 0.0。

    A1：`temp_init`/`temp_end` 可传（默认 = 旧硬编码 1.0/0.1，即「随手数从
    temp_init 线性衰减到 temp_end」的原公式）。`temp_init <= 0` 走**贪心**：
    不做指数锐化，直接在未锐化的 q 上取 argmax（确定性，不消耗 RNG），
    log-prob 记未锐化分布上的 log q(mv)（q 仍可定义，w = π/q 语义成立）。

    默认仍用全局 `np.random`（保持既有 RNG 序列不变）；传 `rng` 给测试一个确定的
    采样源（`np.random.Generator` 或 `RandomState` 都有 `.choice`）。

    B2（2026-11-14）：`progress_moves` = 衰减**视界**（多少手走完 temp_init→
    temp_end）。旧公式把 30 写死在分母里：9 路（max_moves 162）尚可，19 路
    （max_moves 640）等于**第 31 手起就恒在 temp_end=0.1 附近采样**，后 610 手
    全是近贪心走子 —— 自对弈的探索在布局阶段就结束了，采集回来的几乎都是同一个
    「最佳」分支。传 None（默认）仍走 30，逐位保持旧行为；selfplay 侧按
    max_moves 比例传（见 `--temp-moves`）。
    """
    n_actions = len(probs)
    horizon = 30 if progress_moves is None else int(progress_moves)
    progress = min(1.0, mc / max(horizon, 1))
    temp = temp_init - progress * (temp_init - temp_end)
    p = np.asarray(probs).reshape(-1).astype(np.float64)
    p[-1] = max(p[-1], 0.0)
    if temp_init > 0:
        if temp > 0 and temp != 1.0:
            p = p ** (1.0 / temp)
        s = p.sum()
        p_norm = p / s if s > 0 else np.zeros(n_actions, dtype=np.float64)
        if s <= 0:
            return n_actions - 1, 0.0, p_norm
        chooser = np.random if rng is None else rng
        mv = int(chooser.choice(n_actions, p=p_norm))
        logp_old = float(np.log(p_norm[mv])) if p_norm[mv] > 0 else 0.0
        return mv, logp_old, p_norm
    # 贪心：未锐化分布上取 argmax；平票取第一个（np.argmax 的确定性行为）
    p_sum = p.sum()
    if p_sum <= 0:
        return n_actions - 1, 0.0, np.zeros(n_actions, dtype=np.float64)
    qg = p / p_sum
    mv = int(np.argmax(qg))
    logp_old = float(np.log(qg[mv])) if qg[mv] > 0 else 0.0
    return mv, logp_old, qg


def behavior_distribution(values, masked_policy, n_actions, lookahead_temp,
                          mix=DEFAULT_MIX, legal_mask=None):
    """由推演价值构造**满支撑**的行为分布 q（温度作用之前）。

    Args:
        values: {根候选着法: 根玩家视角价值}（`lookahead` 的返回值）。
        masked_policy: 根 masked policy（非法点 0、pass 恒合法）。
        n_actions: bs*bs+1。
        lookahead_temp: 价值 → 概率的 softmax 温度（τ_v）。0.2 是 webui hybrid
            沿用的档位（`webui.py` 的 `softmax((ks - ks.max()) / 0.2)`）。
        mix: 分给根策略的质量（见模块 docstring 的「满支撑」）。
        legal_mask: (n_actions,) bool 合法动作掩码（含 pass 槽）。A6：pi 全零
            （网络 logits 全 ≤0）退化到均匀分布时，只在**合法点**上均匀 ——
            旧实现给非法点也分了质量，采到非法点会被 `board.play()` 拒绝后
            回退 pass（行为分布声称的概率与实际执行的动作不一致）。None 时
            保留旧的全动作均匀回退（仅缺掩码的旧调用方会走到）。

    Returns:
        (n_actions,) float64，已归一；非法点恒为 0。
    """
    pi = np.asarray(masked_policy, dtype=np.float64).reshape(-1).copy()
    pi[pi < 0] = 0.0
    tot = pi.sum()
    if tot > 0:
        pi = pi / tot
    else:
        # A6：退化回退只允许合法动作。无掩码时退回旧的全动作均匀（旧行为）。
        if legal_mask is None:
            pi = np.full(n_actions, 1.0 / max(n_actions, 1))
        else:
            lm = np.asarray(legal_mask, dtype=np.bool_).reshape(-1)
            cnt = int(lm.sum())
            pi = np.zeros(n_actions, dtype=np.float64)
            if cnt > 0:
                pi[lm] = 1.0 / cnt
            else:
                pi[-1] = 1.0   # 极端兜底：pass 恒合法

    if values:
        ks = np.full(n_actions, -np.inf)
        for m, v in values.items():
            ks[m] = float(v)
        finite = np.isfinite(ks)
        if finite.any():
            ex = np.exp((ks[finite] - ks[finite].max()) / max(lookahead_temp, 1e-6))
            q = np.zeros(n_actions)
            q[finite] = ex / ex.sum()
            mix = float(min(max(mix, 0.0), 1.0))
            q = (1.0 - mix) * q + mix * pi
            s = q.sum()
            return q / s if s > 0 else pi
    return pi


def sample_move(ai, board, my_hist, op_hist, to_play, topk=12, width=4, depth=2,
                lookahead_temp=0.2, mix=DEFAULT_MIX, mc=0, rng=None,
                temp_init=1.0, temp_end=0.1, progress_moves=None,
                root_noise=0.0, mix_end=None) -> MoveSample:
    """推演 + 采样一步。返回 `MoveSample`（字段见其 docstring）。

    Args:
        ai: `GoAI`（只用 `predict_batch` 与 `in_channels`）。
        board / my_hist / op_hist / to_play: 当前局面（`board` 只 play/undo）。
        topk / width / depth: 推演参数（与 webui 的 `--policy-topk/width/depth`
            同一套语义，默认 12/4/2）。
        lookahead_temp: 价值 → 概率的 τ_v（默认 0.2）。
        mix: q 里分给根策略的质量（满支撑，默认 0.1）。
        mc: 当前手数（温度衰减用）。
        rng: 采样源（默认全局 np.random；测试传 Generator）。
        temp_init / temp_end: A1 采样温度端点（CLI 的 `--temperature` /
            `--temp-end`；默认 1.0/0.1 = 旧硬编码）；<=0 的 temp_init 走贪心。
        progress_moves: B2 温度衰减视界（手）。None = 30（旧行为，逐位不变）；
            selfplay 传 `--temp-moves`（默认 max_moves 的 40%）—— 19 路上
            30 手的视界会让后 600 手全部近贪心采样。
        root_noise: B2 开局多样性 —— 在行为分布 q 上叠加的 Dirichlet 扰动
            强度（0 = 关闭，旧行为逐位不变）。每次采样前对 q 有效支撑重新抽
            一份噪声：q' = (1-a)·q + a·Dir(1)，a = root_noise。只在 mc <
            progress_moves（即温度尚在衰减的开局阶段）生效，中后盘关掉 ——
            那是收敛阶段，加噪只会污染标签。
        mix_end: B2 mix 课程的终点。None = 用 mix 恒定（旧行为）。给了就按
            手数进度把「分给根策略的质量」从 mix 线性移到 mix_end：开盘多信
            推演（mix 小 → q 更锐、更多样），中后盘多信策略（mix 大 → 更稳）。
            与 temp 共用同一 progress_moves 视界。

     调用方负责：把 `sample.action` 落到盘上，若 `board.play()` 拒绝（理论上
    不会：q 只在合法点上有质量，但 pass 槽与 ko 规则仍可能拒绝），要回退 pass
    并**用同一个分布**重算 logq（既有约定，见 `selfplay_train` 的采样段）。
    """
    n = board.board_size * board.board_size + 1
    n_channels = getattr(ai, 'in_channels', 12)
    legal = board.get_legal_moves()
    mask = np.concatenate((legal, np.array([True])))

    if is_v7_spatial(n_channels):
        # V7 是 (spatial, global) 双输入。`lookahead` 已支持 `feature_fn`
        # （见其 docstring），这里只负责：根特征算一次供 buffer 复用，逐层
        # 批量特征交给 `v7_batch_features`。两者同口径（都走 `feature_v7`）。
        #
        # komi / rules_flags 整局不变 → 闭包捕获，`feature_fn(nodes)` 不用
        # 每个节点各自猜。默认值与 `GoBoard(board_size)` 一致（7.5 / 0），
        # 但仍从 board 读：换 komi 的对局不该被静默按默认值算特征。
        komi = float(getattr(board, 'komi', 7.5))

        def _feat(nodes):
            return v7_batch_features(nodes, komi=komi,
                                    rules_flags=DEFAULT_RULES_FLAGS)

        sp, gl = v7_leaf_features(board, my_hist, op_hist, to_play,
                                  komi=komi, rules_flags=DEFAULT_RULES_FLAGS)
        res = lookahead_mod.lookahead(
            ai, board, my_hist, op_hist, to_play, n_actions=n,
            n_channels=n_channels, topk=topk, width=width, depth=depth,
            feature_fn=_feat)
        planes = (sp, gl)
    else:
        planes = np.ascontiguousarray(board.feature_planes_batched(
            board.board[None], [list(my_hist)], [list(op_hist)], [to_play],
            [board.ko_point], n_channels=n_channels)[0], dtype=np.float32)
        res = lookahead_mod.lookahead(
            ai, board, my_hist, op_hist, to_play, n_actions=n,
            n_channels=n_channels, topk=topk, width=width, depth=depth,
            planes=planes)

    # B2：mix 课程 —— 与温度共用同一视界，开盘到中后盘把「根策略质量」从
    # mix 线性移到 mix_end。None = 恒定 mix（旧行为逐位不变）。
    _mix = float(mix)
    if mix_end is not None:
        _hz_m = 30 if progress_moves is None else int(progress_moves)
        _prog_m = min(1.0, mc / max(_hz_m, 1))
        _mix = _mix + _prog_m * (float(mix_end) - _mix)
    q0 = behavior_distribution(res.values, res.policy, n, lookahead_temp, _mix,
                               legal_mask=mask)
    # B2：开局多样性扰动 —— 只在温度仍在衰减的开局阶段叠加。logq 必须锚定
    # **扰动后**的行为分布（它就是真正被采样的分布），所以这一步必须在
    # temperature_sample 之前、且在 logq 计算之前完成。
    _noise = float(root_noise)
    if _noise > 0.0:
        _hz = 30 if progress_moves is None else int(progress_moves)
        if mc < _hz:
            _chooser = np.random if rng is None else rng
            sup = np.flatnonzero(q0 > 0.0)
            if sup.size > 1:
                # 合法的 rng 来源（np.random 模块 / numpy Generator）都直接有
                # dirichlet；这里兜一层底是为了不让「不相干的 RNG 替身」把整局
                # 采集炸掉 —— 多样性扰动是可选增强，不该成为崩溃点。
                _dir = getattr(_chooser, 'dirichlet', None)
                if _dir is None:
                    _dir = np.random.dirichlet
                dir_noise = _dir(np.ones(sup.size))
                q0 = (1.0 - _noise) * q0
                q0[sup] += _noise * dir_noise
    mv, _, p_norm = temperature_sample(q0, mc, rng=rng,
                                       temp_init=temp_init, temp_end=temp_end,
                                       progress_moves=progress_moves)

    pi = np.asarray(res.policy, dtype=np.float64).reshape(-1)
    pis = pi.sum()
    if pis > 0:
        pi = pi / pis
    else:
        # A6：网络输出全 ≤0 时只在**合法点**上均匀（非法点保持 0）——旧实现给
        # 全动作均匀，非法点质量会被 play 拒绝后回退 pass，分布口径不一致。
        pi = np.zeros(n, dtype=np.float64)
        cnt = int(mask.sum())
        if cnt > 0:
            pi[mask] = 1.0 / cnt
        else:
            pi[-1] = 1.0
    logp_old = float(np.log(pi[mv])) if pi[mv] > 0 else 0.0
    logq = float(np.log(p_norm[mv])) if p_norm[mv] > 0 else 0.0

    return MoveSample(planes=planes, action=int(mv), logq=logq,
                      logp_old=logp_old, value=float(res.root_value),
                      mask=mask, probs=p_norm, policy=pi)