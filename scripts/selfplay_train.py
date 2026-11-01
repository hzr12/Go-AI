#!/usr/bin/env python3
"""AlphaZero 式自我对弈无监督训练（自对弈生成数据 → 训练 → 循环）。

每轮迭代：
  1. 自对弈 --games 局（MCTS visit 分布当 policy 标签，终局胜负当 value 标签，
     根先验混 Dirichlet 噪声 + 温度采样保证探索）
  2. 数据 8 对称增强（4 旋转 × 2 镜像，动作↔掩码同一置换）入 replay buffer
  3. PPO 更新 --epochs 轮（P3-C：裁剪代理目标 + k1 KL 惩罚 + β 自适应 + 信任域
     提前中止；P3-D：value 侧 = MSE + PPO value clipping，ε 复用 --ppo-clip。
     三个 P3.0 参数 --ppo-clip/--kl-coef/--kl-target 在此真正被消费），
     value 标签按手数位置做 tanh 软化（开局弱信号、终局强信号）

50GB 空间约束：
  - 流式处理：自对弈数据不写临时 npz，用共享内存队列传递
  - 只保存最佳权重：latest + best 两个文件
  - 紧凑 buffer：内存中最多保留 500 局数据

CPU 上建议 9 路小规模验证流程；19 路正式训练请上 GPU 并加大 --sims。
每个迭代保存 models/az_<size>_iter<N>.pth，可用 eval_elo.py 对比新旧棋力。

用法:
    python scripts/selfplay_train.py --board-size 9 --iters 5 --games 4 --sims 32 \
        --model models/sft_19x19_v3.pth --out models/az

V100 32GB 单卡正式训练:
    python scripts/selfplay_train.py \
        --board-size 19 --iters 20 --sims 48 \
        --parallel-games 8 --mcts-threads 3 --streaming \
        --device cuda --model models/c_v7_a100.pth.latest --out models/az_v7

  ⚠ V100 是 sm_70：**没有 bf16**，所以本入口恒为 **FP16 + GradScaler**
    （`maybe_autocast` 默认 float16，`_scaler` 在 cuda 上恒建）。SFT 那边在
    A100 上是 BF16 无 scaler，两条链路的精度口径**不同**、别互相套用。
  ⚠ 注意力统一走 `F.scaled_dot_product_attention` 的内置后端。
  ⚠ 没有多卡 RL：`--ddp 1` 默认 0，多卡未验证。
"""
import sys
import os
import math
import time
import queue
import traceback
import argparse
import multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn.functional as F

from src.inference import GoAI
from src.game.go_rules import GoBoard
# RL 采集已于 2026-09-30 去掉 MCTS（吞吐改造）：落子改用 N 步 minimax 推演
# （`src/search/policy_sampler.py`）。`MCTS` **只**为「归档参数的启动提示」保留
# 引用之外的需求而不再导入 —— 引擎本身保留给 webui / cli_play / evaluate /
# eval_elo（见 `src/search/mcts.py`）。
# `temperature_sample` 本模块不直接用，但 `tests/test_rl_ppo_policy.py` 从这里
# 导入它（PPO 的 logp_old 要和采集端逐字一致）⇒ 这个别名是**跨模块契约**，
# 删掉会让该测试 ImportError。autoflake / pyflakes 都看不见跨模块消费者。
from src.search.policy_sampler import (DEFAULT_MIX, sample_move,
                                       temperature_sample as _temperature_sample)
from src.search.light_rollout import FastPolicy, DiverseRolloutPolicy
from src.search.v7_features import is_v7_spatial



# --------------------------------------------------------------------------- #
# P4-1 拆分（task-15）：下列符号 verbatim 迁入 src/selfplay/ 包，此处回绑，
# 保持 `scripts.selfplay_train.X` 与测试 named import 的既有契约。
# 被 monkeypatch 的符号（GoAI / self_play_game / sample_move /
# _auto_select_device / _adapt_kl_coef / _ppo_value_loss / _compute_advantage）
# 仍定义在本文件内 —— 调用方（main / self_play_game / train_epochs /
# _selfplay_worker）未搬家，patch 落点 == 读点，故无需 sys.modules 重定向。
# --------------------------------------------------------------------------- #
from src.selfplay.config import (  # noqa: E402
    ARCHIVED_SEARCH_ARGS,
    _log_archived_search_args,
    _selfplay_kwargs,
)
from src.selfplay.losses import (  # noqa: E402
    _KL_BETA_MAX,
    _KL_BETA_MIN,
    _importance_weight,
    _ppo_policy_loss,
    _standardize_advantage,
)
from src.selfplay.rollout import (  # noqa: E402
    _get_rollout_policy,
    _poll_worker_results,
    _reap_processes,
    _run_parallel_workers,
    _sample_rollout_move,
    augment8,
)
from src.selfplay.trainer import (  # noqa: E402
    _drain_queue_into_buffer,
    _ensure_async_pipeline,
    _finalize_checkpoint,
    _pipeline_has_live_worker,
    _process_game_data,
    _save_checkpoint,
    _shutdown_async_pipeline,
    compute_td_target,
)



# --------------------------------------------------------------------------- #
# 设备辅助函数（与 train_sft.py 保持一致）
# --------------------------------------------------------------------------- #

def _auto_select_device():
    """自动选择最优设备（CUDA > CPU）"""
    if torch.cuda.is_available():
        return 'cuda'
    return 'cpu'


def maybe_autocast(device, dtype=torch.float16):
    """在 CUDA 上开启 autocast"""
    dev = device.split(':')[0] if isinstance(device, str) else str(device)
    if dev == 'cuda' and hasattr(torch, 'amp'):
        try:
            return torch.amp.autocast(dev, dtype=dtype)
        except TypeError:
            return torch.cuda.amp.autocast(enabled=True, dtype=dtype)
    return nullcontext()


from contextlib import nullcontext


# --------------------------------------------------------------------------- #
# 自对弈数据生成
# --------------------------------------------------------------------------- #
def self_play_game(ai, board_size, max_moves, temperature,
                   lookahead_depth=2, lookahead_topk=12, lookahead_width=4,
                   lookahead_temp=0.2, mix=DEFAULT_MIX):
    """一局自对弈（**无 MCTS**：N 步 minimax 推演采样）。返回 (data, score)，
    score = 终局分（黑-白）。

    2026-09-30 的吞吐改造：原来这里是 `MCTS.search(simulations=sims)`，1 卡 910A
    上每手约 48 次前向（`--sims 48`），占 RL 算力的绝大部分。现在每手只做
    「一次根前向 + 每层一次批量推演」（`--lookahead-depth 2` ⇒ 2 次批量调用），
    落子质量介于「纯采样」与「完整搜索」之间。**MCTS 引擎保留**给 webui /
    cli_play / evaluate / eval_olo，那条路一个字没改。

    data 行（**8 元组**，P3-C 契约 + B2 的 logq）：
      (planes, action, logp_old, to_play, mc, v_collect, mask, logq)
      · planes:   (C,n,n) float32，C = `ai.in_channels`（由 checkpoint 的 stem
                  形状推断；现役一切架构都是 12）。
                  **与推演共用同一次特征计算**（走子器把 planes 原样返回），
                  不再像改造前那样「MCTS 算一遍、记样本再算一遍」。
      · action:   本手**实际落子**的动作（采样值，play 拒绝时回退 pass=n²）——
                  行为策略真正执行的动作，logq 的支撑点必须是它
      · logp_old: log π_θold(action)，π_θold = 根 masked policy（**不带温度**）
      · to_play:  执子方 ±1；mc: 手数
      · v_collect: **采集期 value 头的输出**（to_play 视角）= 标准 PPO 的
                  `v_old = V_θ_old(s)`。改造前这里是 MCTS 根价值；TD 目标与
                  PPO value 裁剪的公式一个字没改（`compute_td_target` 把
                  `root_values` 当参数收），只是数据源换成了网络自己的估值 ——
                  这也意味着 bootstrap 不再来自更强的搜索值，value 头成为唯一
                  价值源（无搜索自博弈的固有代价，TD 的终局分混合项仍在）。
      · mask:     合法动作掩码 (n²+1,)：get_legal_moves() 只有 n² 个（**无** pass
                  槽，见 go_rules.py），拼上恒合法的 pass 槽，与网络 logits 同宽
      · logq:     log q(action)，q = 温度作用后的行为分布（推演派生）。**B2 的
                  重要性权重 w = π_θold/q 用它**：q 与 π_θold 不同源（推演价值
                  派生的伪概率不在策略族里），不修正就是有偏的 PPO。

    旧 7 元组（无 logq）与更早的 5 元组都会被 `_process_game_data` 拒收并提示。
    """
    n_actions = board_size * board_size + 1
    board = GoBoard(board_size)
    hists = [[-1, -1, -3], [-1, -1, -3]]   # [黑方, 白方] 最近3手
    passes = 0
    mc = 0
    data = []
    while passes < 2 and mc < max_moves:
        to_play = board.current_player
        legal = board.get_legal_moves()
        if not legal.any():
            board.play(-1)
            passes += 1
            mc += 1
            continue
        # 一次根前向 + 逐层批量推演 → 行为分布 q → 采样。planes/planes 复用：
        # 走子器把根特征原样带回，直接进 buffer。
        s = sample_move(ai, board, hists[0], hists[1], to_play,
                        topk=lookahead_topk, width=lookahead_width,
                        depth=lookahead_depth, lookahead_temp=lookahead_temp,
                        mix=mix, mc=mc)
        mv = s.action
        pmv = -1 if mv == n_actions - 1 else mv
        success = board.play(pmv)
        if not success:
            board.play(-1)
            pmv = -1
        # 实际走的着法才是行为策略「执行」的动作：play 拒绝回退 pass 时，
        # logq 与 logp_old 都要跟着重算 pass（动作与两个 log-prob 必须锚定同一
        # 次采样分布与同一个策略分布）。
        action = n_actions - 1 if pmv < 0 else pmv
        if action != mv:
            # 回退 pass：logq 取 **q**（行为分布），logp_old 取 **π**（不带温度的
            # 根 policy）。两者都必须是同一个动作上的对数概率，且**不能混用**
            # —— 拿 q 当 logp_old 等于把 B2 的重要性权重悄悄退化成 1。
            q_act = float(s.probs[action])
            pi_act = float(s.policy[action])
            logq = float(np.log(q_act)) if q_act > 0 else 0.0
            logp_old = float(np.log(pi_act)) if pi_act > 0 else 0.0
        else:
            logq, logp_old = s.logq, s.logp_old
        data.append((s.planes, int(action), logp_old, to_play, mc,
                     float(s.value), s.mask, logq))
        h = hists[0] if to_play == 1 else hists[1]
        h.pop(0)
        h.append(pmv)
        if pmv >= 0:
            passes = 0
        else:
            passes += 1
        mc += 1
    return data, board.score()



# --------------------------------------------------------------------------- #
# 并行自对弈 worker
# --------------------------------------------------------------------------- #
def _selfplay_worker(gid, model_path, args, result_queue):
    """单个自对弈进程。

    主体包 try/except BaseException：任何异常（模型加载失败 / OOM / board 断言）
    都回传 {'gid', 'error'}，父进程据此立即报错，而不是静默退出让父进程
    result_queue.get() 永久挂起（表现为「训练卡住」）。
    """
    try:
        device = args.device
        if device == 'auto':
            device = _auto_select_device()

        # 每个进程独立加载模型（绕过 GIL）
        if args.onnx_model:
            ai = GoAI(model_path=args.onnx_model, board_size=args.board_size,
                      device='cpu', use_amp=False)
        else:
            ai = GoAI(model_path=model_path, board_size=args.board_size, device=device,
                      use_amp=True, attn_mode='window', attn_window=7)

        game_data, score = self_play_game(
            ai, **_selfplay_kwargs(args, args.board_size))
    except BaseException:
        result_queue.put({'gid': gid, 'error': traceback.format_exc()})
        return
    result_queue.put({'gid': gid, 'data': game_data, 'score': score})



def _compute_advantage(z, v_old):
    """A = z - v_old，再按 minibatch 标准化（D13④ / 路线图 P3-C-c）。

    单独抽出来是为了让「减没减 v_old」这一格可被单测钉住：标准化对**仿射**
    变换不变，z 与 z-常数 只差一个常数会被吸收，但 v_old 逐样本不同 → 减掉
    它是实质性的，写在 train_epochs 内联时没有任何测试能证明它被读了。
    """
    return _standardize_advantage(z.reshape(-1) - v_old.reshape(-1))





def _adapt_kl_coef(beta, kl_obs, kl_target):
    """β 自适应（P3-C-c）：β ← clamp(β·exp((KL_obs - kl_target)/kl_target))。

    KL_obs > target → β↑（收紧），KL_obs < target → β↓（放松），clamp 到
    [_KL_BETA_MIN, _KL_BETA_MAX]。kl_target <= 0 时目标无意义，原样返回
    （防除零；--kl-target 默认 0.01 > 0）。指数先双边夹 ±700 再取 exp：
    (KL_obs-1e-2)/1e-2 可达数千，直接 exp 会溢出告警。
    """
    if kl_target <= 0:
        return float(beta)
    x = max(min((kl_obs - kl_target) / kl_target, 700.0), -700.0)
    return float(min(max(beta * math.exp(x), _KL_BETA_MIN), _KL_BETA_MAX))


def _ppo_value_loss(value, z, v_old, clip_eps):
    """P3-D value 侧：L_v = E[ max( (v_new - z)², (clip(v_new, v_old ± ε) - z)² ) ]。

    路线图 P3-D：`loss_v = F.mse_loss(value, z)`（tanh∈[-1,1] 直接回归 z∈[-1,1]，
    删 BCE 分支 → 消灭 C8 的 RL 侧语义错）＋ **PPO value clipping**，ε 复用
    `--ppo-clip`（不新增参数，D1）、`v_old` = 行内 root_value（= buffer 第 4 列）。

    参数：
      value     (B,) 或 (B,1)  网络当前的价值 v_new（`FCValueHead`——v21 代遗留、
                                  现役已无架构调用方——末层是 tanh，值域 [-1,1]；
                                  现役 `ValueNetwork` 是裸线性输出）
      z         (B,) 或 (B,1)  n-step TD 目标 ∈ [-1,1]（compute_td_target 产出）
      v_old     (B,) 或 (B,1)  **采集时**的 root_value = 行为策略的价值（buffer
                                  常量、停止梯度）。它是信任域的**锚点**
      clip_eps  --ppo-clip（与策略侧同一个 ε）

    返回 (loss, stats)，stats = {'v_mse', 'v_clip_frac'}（detach 后的 float）。

    三处口径选择（路线图未展开，实现固定下来并由 tests/test_rl_ppo_value.py 钉死）：
    1. **max 是逐样本的**，之后才取 mean。批级 max(两个 mean) 会让「一个样本
       越界」被另一个样本的正常损失平均掉，信任域就成了**软**约束；逐样本 max
       才是 PPO 原文的悲观目标（per-sample pessimistic）。
    2. **clip 对称**：`clip(v_new, v_old-ε, v_old+ε)`。z 与 v 都落在 [-1,1]，
       价值头若是 `FCValueHead`（v21 代遗留）则 tanh 有界，ε=0.2 ≈ 值域的 20%
       —— 这个宽度偏大，
       报告里标为规格歧义（路线图没给 value 侧单独的 ε），暂按文档契约复用。
    3. **v_new 绝不回流进优势**：A = standardize(z - v_old) 只依赖采集期的
       （z, v_old）这一对，裁剪后不重算 —— v_new 是「当前网络」的值，进 A 会让
       优势与策略损失互相耦合（P3-C 的 A 公式被 34 个测试钉死，不动）。

    形状/精度：内部一律 reshape(-1) 后升 fp32（与 _ppo_policy_loss 同策），故调用
    方传 (B,1) 或 (B,) 都得到同一个数；autocast 下 value 可能是 fp16/bf16，
    平方差与 clamp 都在 fp32 里做。
    """
    v_new = value.reshape(-1).float()
    z = z.reshape(-1).float()
    v_old = v_old.reshape(-1).float()
    # 信任域：v_new 最多被允许偏离**行为价值** v_old ± ε
    v_clipped = torch.clamp(v_new, v_old - clip_eps, v_old + clip_eps)
    unclipped = (v_new - z) ** 2
    clipped = (v_clipped - z) ** 2
    loss = torch.maximum(unclipped, clipped).mean()
    with torch.no_grad():
        stats = {
            # 未裁剪的纯 MSE：与 loss 的差值就是 clip 的「悲观加价」
            'v_mse': float(unclipped.mean().item()),
            # 越出信任域的样本占比（策略侧 clip_frac 的 value 版；v_mse == loss 时
            # 说明目标都落在信任域内，clip 虽触发但没改变目标函数）
            'v_clip_frac': float((unclipped != clipped).float().mean().item()),
        }
    return loss, stats


def train_epochs(ai, buffer, args, device):
    """在 replay buffer 上训练 PPO 更新 --epochs 轮。返回平均 loss。

    P3-C：策略侧 = 裁剪代理目标 + k1 KL 惩罚（--ppo-clip / --kl-coef /
    --kl-target 三个 P3.0 参数在此真正被消费）；P3-D：value 侧 = MSE +
    PPO value clipping（_ppo_value_loss，ε 复用 --ppo-clip，BCE 分支已删）。
    buffer 行 = 6 元组 (planes, action, logp_old, z, v_old, mask)。

    - A = z - v_old，按 minibatch 标准化（_standardize_advantage）。v_new **不**
      进 A：裁剪后不重算优势（价值回归与策略目标解耦）；
    - 每次 optimizer step 后：β 自适应（窗口均值 KL 朝 --kl-target 走，状态挂
      ai._kl_beta 跨迭代持续，**不**每轮从 --kl-coef 重读），再检查
      running-KL（本轮累计均值）> 2×kl-target → 打印截断日志并 break **本轮**
      剩余 minibatch（外层 epochs 继续）；
    - 统计挂 ai._ppo_stats = {kl, clip_frac, entropy, kl_coef, early_stop,
      steps, v_mse, v_clip_frac, w_mean, w_clip_frac} 供 main() 写 swanlab
      （既有键一个不动；w_* 两个是 B2 新增）。

    N1: 旧卡（如 V100/sm_70）无 BF16，FP16 autocast 配 GradScaler 防下溢；
        CUDA 旧卡 FP16 同样需要。
    C3: optimizer/GradScaler 跨迭代挂在 ai 上复用（保留 Adam 动量），
        LR scheduler 每轮按当前 buffer 大小重建。
    N4: pin_memory 收窄为仅 CUDA（与 train_sft 对齐）。
    """
    if buffer and len(buffer[0]) != 7:
        raise ValueError(
            f"buffer 行应为 7 元组 (planes, action, logp_old, z, v_old, mask, logq)，"
            f"实得 {len(buffer[0])} 元组 —— 6 元组是 2026-09-30 之前的布局（无 logq，"
            f"即去 MCTS 之前），3 元组 (planes, vt, z) 是 PPO 之前的布局，"
            f"请检查采集端是否还是旧 self_play_game")
    model = ai.model
    model.train()

    # P3-C：β 状态挂 ai（与 ai._opt 同生命周期）；--kl-coef 只是初值，
    # 首次创建后不再重读（接线契约 §5.2）
    if getattr(ai, '_kl_beta', None) is None:
        ai._kl_beta = float(getattr(args, 'kl_coef', 0.01))
    beta = float(ai._kl_beta)
    ppo_clip = float(getattr(args, 'ppo_clip', 0.2))
    kl_target = float(getattr(args, 'kl_target', 0.01))
    # B2 权重上限（--importance-weight-max）。w ≡ 1 时（logq 与 logp_old 相等）
    # 退化成改造前的 PPO，所以这个参数**不**改变「行为分布 = 策略」时的行为。
    w_max = float(getattr(args, 'importance_weight_max', 20.0))
    if w_max < 1.0:
        raise ValueError(f'--importance-weight-max 必须 ≥ 1，实得 {w_max}')

    device_prefix = device.split(':')[0] if isinstance(device, str) else str(device)

    # AdamW 参数分组：value head 用独立学习率
    no_decay = ['bias', 'bn', 'Norm']
    value_decay = [p for n, p in model.named_parameters()
                   if 'value' in n and not any(k in n for k in no_decay)]
    value_no_decay = [p for n, p in model.named_parameters()
                     if 'value' in n and any(k in n for k in no_decay)]
    other_decay = [p for n, p in model.named_parameters()
                   if 'value' not in n and not any(k in n for k in no_decay)]
    other_no_decay = [p for n, p in model.named_parameters()
                     if 'value' not in n and any(k in n for k in no_decay)]
    opt_groups = [
        {'params': other_decay, 'lr': args.lr, 'weight_decay': args.weight_decay},
        {'params': other_no_decay, 'lr': args.lr, 'weight_decay': 0.0},
        {'params': value_decay, 'lr': args.lr * args.value_lr_mult,
         'weight_decay': args.weight_decay},
        {'params': value_no_decay, 'lr': args.lr * args.value_lr_mult, 'weight_decay': 0.0},
    ]
    # C3: 首轮创建 optimizer/scaler 并缓存到 ai，后续迭代复用
    if getattr(ai, '_opt', None) is None:
        ai._opt = torch.optim.AdamW(opt_groups)
        if device_prefix == 'cuda':
            if hasattr(torch.amp, 'GradScaler'):
                ai._scaler = torch.amp.GradScaler('cuda', enabled=True)
            else:
                ai._scaler = torch.cuda.amp.GradScaler(enabled=True)
        else:
            ai._scaler = None
    opt = ai._opt
    scaler = getattr(ai, '_scaler', None)

    # Cosine LR Schedule with Warmup（每轮按 buffer 重建）
    n = len(buffer)
    # 梯度累积：accum 个 micro-batch 才做一次 opt.step，有效 step 数相应变少
    accum = max(1, int(getattr(args, 'grad_accum_steps', 1) or 1))
    steps_per_epoch = max(1, n // (args.batch_size * accum))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * 0.10))
    after_warmup = max(1, total_steps - warmup_steps)
    warmup_sched = torch.optim.lr_scheduler.LinearLR(
        opt, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps)
    cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=after_warmup)
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        opt, schedulers=[warmup_sched, cosine_sched], milestones=[warmup_steps])

    losses = []
    if not buffer:
        return 0.0

    # N4: pin_memory 仅 CUDA（对齐 train_sft 的 cuda-only pin 策略）
    pin_mem = device_prefix == 'cuda'

    # G1: 双缓冲 H2D —— 两个预分配 pinned 槽交替使用：槽 A 异步搬运到 device 期间，
    # CPU 侧填充槽 B。覆写某槽前**无条件**等待该槽自己的 CUDA Event——它是「本槽
    # H2D 拷贝已完成」的唯一可靠信号。
    #   · 不能用 current_stream().synchronize()：那会连同计算一起等，重叠收益归零；
    #   · 不能用「计算是否已消费」之类的标志短路：device 张量被 forward/backward
    #     读完后，pinned 源的 H2D 拷贝仍可能在途，短路会导致覆写仍在搬运的源缓冲。
    # 仅动训练循环的数据搬运，不触碰 self-play 数据生成 / 数据集。
    _bs = min(args.batch_size, n) if n > 0 else 0
    _is_v7 = is_v7_spatial(getattr(ai, 'in_channels', 12))
    _slots = []
    if pin_mem and _bs > 0:
        _first = buffer[0][0]
        _spatial = _first[0] if _is_v7 else _first          # V7: (spatial, global)
        _n = int(np.asarray(_spatial).shape[-1])
        _sp_ch = 22 if _is_v7 else 12
        # 动作数取自掩码（buffer 行 index 5）：n²+1 与网络 logits 同宽；
        # 旧版从 vt（index 1）取，vt 已随 PPO 移除
        _acts = int(np.asarray(buffer[0][5]).shape[0])
        for _k in range(2):
            _ev = torch.cuda.Event()
            _ev.record()   # 显式置为已完成，首次复用该槽时等待立即返回
            _slots.append((
                torch.empty((_bs, _sp_ch, _n, _n), dtype=torch.float32, pin_memory=True),
                # V7：global 输入单独一槽 (B,19)。它同样是 buffer 字段、无梯度。
                torch.empty((_bs, 19), dtype=torch.float32, pin_memory=True) if _is_v7
                else None,
                torch.empty((_bs, _acts), dtype=torch.bool, pin_memory=True),
                torch.empty((_bs,), dtype=torch.long, pin_memory=True),
                torch.empty((_bs,), dtype=torch.float32, pin_memory=True),
                torch.empty((_bs, 1), dtype=torch.float32, pin_memory=True),
                torch.empty((_bs, 1), dtype=torch.float32, pin_memory=True),
                # B2：logq 单独一槽（B,）。它是**常量**（buffer 字段、无梯度），
                # 但必须逐样本进 policy loss —— 不能像 z/v_old 那样折进别处。
                torch.empty((_bs,), dtype=torch.float32, pin_memory=True),
                _ev,
            ))
    _slot_i = 0

    accum_counter = 0
    # P3-C/P3-D 统计（本调用累计 → ai._ppo_stats；空 buffer 提前返回时不动旧值）
    stat_kl = stat_clip = stat_ent = 0.0
    stat_vmse = stat_vclip = 0.0
    stat_wmean = stat_wclip = 0.0
    stat_steps = 0
    early_stop_any = False
    for epoch in range(args.epochs):
        opt.zero_grad()  # 每轮开始兜底清零（正常路径 step 后已清，防外部残留）
        # fp16 溢出导致的跳步累计（跨 epoch 累计，不清零）：RL 侧此前**没有任何**
        # 跳步计数，于是「训练是否有效」在 RL 这段完全不可观测 —— 而 SFT 侧有
        # skipped_steps / skip_rate_pct。
        _n_skipped = 0
        # running-KL 逐 PPO epoch 重置：提前中止后下一轮仍有机会在 β 收紧后
        # 跑满整轮（截断是「本轮剩余」，不是整个 train_epochs 调用）
        epoch_kl = 0.0
        epoch_kl_n = 0
        win_kl = 0.0   # 自上次 β 自适应以来的窗口均值
        win_kl_n = 0
        for _ in range(steps_per_epoch * accum):
            idx = np.random.randint(0, n, size=min(args.batch_size, n))
            batch = [buffer[i] for i in idx]
            batch = [b for b in batch if b is not None]
            if not batch:
                continue

            if _slots:
                m = len(batch)
                if _is_v7:
                    sp, sg, sm, sa, sl, sz, sv, ev, sq = _slots[_slot_i]
                else:
                    sp, sm, sa, sl, sz, sv, ev, sq = _slots[_slot_i]
                ev.synchronize()   # 只等本槽 H2D，不阻塞计算
                _pl = [b[0][0] for b in batch] if _is_v7 else [b[0] for b in batch]
                torch.from_numpy(np.stack(_pl)).copy_(sp[:m])
                if _is_v7:
                    torch.from_numpy(np.stack([b[0][1] for b in batch])).copy_(sg[:m])
                torch.from_numpy(np.stack([b[5] for b in batch])).copy_(sm[:m])
                torch.from_numpy(np.asarray([b[1] for b in batch],
                                            dtype=np.int64)).copy_(sa[:m])
                torch.from_numpy(np.asarray([b[2] for b in batch],
                                            dtype=np.float32)).copy_(sl[:m])
                torch.from_numpy(np.asarray([b[3] for b in batch],
                                            dtype=np.float32).reshape(m, 1)).copy_(sz[:m])
                torch.from_numpy(np.asarray([b[4] for b in batch],
                                            dtype=np.float32).reshape(m, 1)).copy_(sv[:m])
                torch.from_numpy(np.asarray([b[6] for b in batch],
                                            dtype=np.float32)).copy_(sq[:m])
                planes = sp[:m].to(device, non_blocking=True)
                if _is_v7:
                    gfeat = sg[:m].to(device, non_blocking=True)
                mask_t = sm[:m].to(device, non_blocking=True)
                action_t = sa[:m].to(device, non_blocking=True)
                logp_old_t = sl[:m].to(device, non_blocking=True)
                z = sz[:m].to(device, non_blocking=True)
                v_old = sv[:m].to(device, non_blocking=True)
                logq_t = sq[:m].to(device, non_blocking=True)
                ev.record()
                _slot_i ^= 1
            else:
                if _is_v7:
                    planes = torch.from_numpy(np.stack([b[0][0] for b in batch])).float()
                    gfeat = torch.from_numpy(np.stack([b[0][1] for b in batch])).float()
                else:
                    planes = torch.from_numpy(np.stack([b[0] for b in batch])).float()
                mask_t = torch.from_numpy(np.stack([b[5] for b in batch]))
                action_t = torch.from_numpy(np.asarray([b[1] for b in batch],
                                                       dtype=np.int64))
                logp_old_t = torch.from_numpy(np.asarray([b[2] for b in batch],
                                                         dtype=np.float32))
                z = torch.from_numpy(np.asarray([b[3] for b in batch],
                                                dtype=np.float32)).unsqueeze(1)
                v_old = torch.from_numpy(np.asarray([b[4] for b in batch],
                                                    dtype=np.float32)).unsqueeze(1)
                logq_t = torch.from_numpy(np.asarray([b[6] for b in batch],
                                                     dtype=np.float32))
                if pin_mem:
                    planes = planes.pin_memory()
                    mask_t = mask_t.pin_memory()
                    action_t = action_t.pin_memory()
                    logp_old_t = logp_old_t.pin_memory()
                    z = z.pin_memory()
                    v_old = v_old.pin_memory()
                    logq_t = logq_t.pin_memory()
                planes = planes.to(device, non_blocking=pin_mem)
                if _is_v7:
                    gfeat = gfeat.to(device, non_blocking=pin_mem)
                mask_t = mask_t.to(device, non_blocking=pin_mem)
                action_t = action_t.to(device, non_blocking=pin_mem)
                logp_old_t = logp_old_t.to(device, non_blocking=pin_mem)
                z = z.to(device, non_blocking=pin_mem)
                v_old = v_old.to(device, non_blocking=pin_mem)
                logq_t = logq_t.to(device, non_blocking=pin_mem)

            with maybe_autocast(device):
                out = model(planes, gfeat) if _is_v7 else model(planes)
                # V7 返回 dict（policy_logits / outcome_logits），12 通道返回
                # (policy, value) 元组。`GoAI._split_model_output` 把两种形态
                # 归一成 (policy_logits, value)，且 V7 的 value 口径转换
                # （P(win)-P(loss)）收在这里。训练侧直接复用推理侧的同一套，
                # 避免散落两处。
                policy, value = GoAI._split_model_output(out)
                # P3-C-c：A = z - v_old，按 minibatch 标准化（std 夹紧防 0 除）
                adv = _compute_advantage(z, v_old)
                loss_pi, ppo = _ppo_policy_loss(
                    policy, mask_t, action_t, logp_old_t, adv, ppo_clip, beta,
                    logq=logq_t, w_max=w_max)
                # P3-D：value 侧 = MSE + PPO value clipping（ε 复用 ppo_clip）
                loss_v, vstat = _ppo_value_loss(value, z, v_old, ppo_clip)
                loss_raw = loss_pi + loss_v

            # 梯度累积：仅 backward，累积满 accum 才 step
            loss = loss_raw / accum if accum > 1 else loss_raw
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            stat_kl += ppo['kl']
            stat_clip += ppo['clip_frac']
            stat_ent += ppo['entropy']
            stat_vmse += vstat['v_mse']
            stat_vclip += vstat['v_clip_frac']
            stat_wmean += ppo['w_mean']
            stat_wclip += ppo['w_clip_frac']
            stat_steps += 1
            epoch_kl += ppo['kl']
            epoch_kl_n += 1
            win_kl += ppo['kl']
            win_kl_n += 1

            accum_counter += 1
            if accum_counter < accum:
                continue

            accum_counter = 0
            # 跳过的步**不许**推进 LR 计划（2026-10-05 补上，与
            # `scripts/train_sft.py` 的 `_real_step` 门控对齐 —— SFT 路径在
            # `91c7d53` 修过这个，RL 路径一直没有）。
            #
            # 为什么：fp16 溢出时 `GradScaler` **内部跳过** `optimizer.step()`，
            # 但对调用方是「成功返回」的。权重一动没动，而无条件
            # `scheduler.step()` 会让 warmup/cosine 在空步上照样前进 ——
            # 真机 SFT 那轮 558 步的 warmup 被 0 次学习消耗掉，等于训练一开始就拿到一个已经退火的 LR。
            #
            # 判据用**缩放值有没有下降**，而不是去扫梯度：`GradScaler` 只在跳步时
            # 降 scale（成功时它只等 `growth_interval` 到才 ×2），而扫 5.5M 个参数
            # 判有限性要在每步的路径上付一次全量 D2H。多卡 RL 当前不用（run.txt
            # 写明 RL 只跑单卡），所以这里不需要 `train_sft.py` 那套跨 rank 归约。
            _scale_before = scaler.get_scale() if scaler is not None else None
            if scaler is not None:
                if args.clip_grad > 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
                scaler.step(opt)
                scaler.update()
                _real_step = not (scaler.get_scale() < _scale_before)
            else:
                if args.clip_grad > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
                opt.step()
                _real_step = True
            if not _real_step:
                # 跳步必须**可观测**，否则 RL 侧的「训练是否有效」无从判断
                # （SFT 侧有 skipped_steps / skip_rate_pct，RL 侧此前一个数都没有）。
                _n_skipped += 1
                if _n_skipped == 1 or _n_skipped % 50 == 0:
                    print(f'[fp16] PPO 第 {_n_skipped} 次跳步（scale '
                          f'{_scale_before:.0f} -> {scaler.get_scale():.0f}）；'
                          f'LR 计划不推进')
            opt.zero_grad()  # 每次 step 后立即清零，防止跨 step 陈旧梯度叠加污染
            if _real_step:
                scheduler.step()
            losses.append(float(loss_raw.item()))

            # ---- P3-C：optimizer step 边界 —— 先 β 自适应，再信任域硬约束 ----
            kl_obs = win_kl / max(win_kl_n, 1)
            win_kl = 0.0
            win_kl_n = 0
            beta = _adapt_kl_coef(beta, kl_obs, kl_target)
            ai._kl_beta = beta
            running_kl = epoch_kl / max(epoch_kl_n, 1)
            if running_kl > 2.0 * kl_target:
                print(f"[ppo] 信任域提前中止：running-KL {running_kl:.6f} > "
                      f"2×kl-target {2.0 * kl_target:.6f}，跳过本轮剩余 minibatch"
                      f"（epoch {epoch + 1}/{args.epochs}，β={beta:g}）", flush=True)
                early_stop_any = True
                break

    # 尾部不足一个累积周期的残留梯度：丢弃（不 step），避免半成品梯度污染权重
    if accum_counter > 0:
        opt.zero_grad()

    # P3-C/P3-D：统计挂 ai 供 main() 写 swanlab（既有键一个不动；P3-D 的两键
    # 目前**不**上报，见 task-p3-d-report.md 的 open item）
    ai._ppo_stats = {
        'kl': stat_kl / max(stat_steps, 1),
        'clip_frac': stat_clip / max(stat_steps, 1),
        'entropy': stat_ent / max(stat_steps, 1),
        'kl_coef': beta,
        'early_stop': early_stop_any,
        'steps': stat_steps,
        'v_mse': stat_vmse / max(stat_steps, 1),
        'v_clip_frac': stat_vclip / max(stat_steps, 1),
        # B2：w 的均值与触顶比例。w_mean ≈ 1 且 w_clip_frac ≈ 0 ⇒ 行为分布与
        # 策略同族、修正形同虚设（正常情况）；w_clip_frac 高 ⇒ 采集在系统性偏离，
        # 该看 --lookahead-mix / --importance-weight-max，而不是加大 --epochs。
        'w_mean': stat_wmean / max(stat_steps, 1),
        'w_clip_frac': stat_wclip / max(stat_steps, 1),
    }

    model.eval()
    ret = sum(losses) / max(len(losses), 1)
    return ret


def main():
    ap = argparse.ArgumentParser(description="AlphaZero 式自对弈无监督训练（50GB 约束优化版）")
    ap.add_argument("--model", type=str, default=None, help="初始权重（如 SFT 预训练）")
    ap.add_argument("--board-size", type=int, default=9)
    ap.add_argument("--iters", type=int, default=5, help="迭代轮数")
    ap.add_argument("--games", type=int, default=4, help="每轮自对弈局数")
    ap.add_argument("--sims", type=int, default=400,
                    help="【已归档】自对弈每步 MCTS 模拟数（RL 去 MCTS，不生效）")
    ap.add_argument("--max-moves", type=int, default=None, help="单局手数上限（默认 3×点数）")
    ap.add_argument("--temperature", type=float, default=1.0,
                    help="落子温度（作用于行为分布 q；ratio 两侧仍是无温度的 π）")
    # ---- N 步 minimax 推演（2026-09-30 去 MCTS 后新增的落子参数）----
    ap.add_argument("--lookahead-depth", type=int, default=2,
                    help="推演层数（0=纯策略采样）。每层一次批量前向")
    ap.add_argument("--lookahead-topk", type=int, default=12,
                    help="每层保留的 top-K 候选（宽度搜索的分支数）")
    ap.add_argument("--lookahead-width", type=int, default=4,
                    help="每个候选再展开的宽度 W（每层 batch≈K×W）")
    ap.add_argument("--lookahead-temp", type=float, default=0.2,
                    help="价值→概率的 τ_v（与 webui hybrid 同一个 0.2）")
    ap.add_argument("--lookahead-mix", type=float, default=DEFAULT_MIX,
                    help="q 里分给根策略的质量（保证满支撑；B2 权重 w=π/q 用它）")
    ap.add_argument("--importance-weight-max", type=float, default=20.0,
                    help="B2 重要性权重 w=π/q 的截断上界（双向：w∈[1/W, W]）。"
                         "1.0 = 不修正（退化成去 MCTS 之前的 PPO）")
    ap.add_argument("--buffer-size", type=int, default=500, help="replay buffer 容量（局数，非样本数）")
    ap.add_argument("--batch-size", type=int, default=256,
                    help="训练 batch")
    ap.add_argument("--epochs", type=int, default=2,
                    help="PPO 更新轮数：每轮迭代把 replay buffer 走几遍 PPO 更新"
                         "（原「每轮迭代训练遍数」；语义改写于 P3.0，"
                         "PPO 裁剪+KL 由 P3-C 接入，value 侧由 P3-D 接入）")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--value-lr-mult", type=float, default=0.5,
                    help="value head 学习率倍率")
    ap.add_argument("--expand-topk", type=int, default=64,
                    help="MCTS 展开候选截断（CPU 推荐 32-64）")
    ap.add_argument("--expand-chunk", type=int, default=0,
                    help="展开期 α-β 界截断块大小（0=关闭）")
    
    # MCTS 质量参数
    ap.add_argument("--c-puct", type=float, default=2.0, help="PUCT 探索系数")
    ap.add_argument("--virtual-loss", type=float, default=8.0, help="虚拟损失系数")
    ap.add_argument("--num-threads", type=int, default=8, help="MCTS 多线程数")
    ap.add_argument("--spec-prefetch", type=int, default=1, choices=[0, 1],
                    help="启用 worker 推测预评估 (0=关闭, 1=开启；C7 默认 1)")
    ap.add_argument("--leaf-ab-depth", type=int, default=2, help="叶内 α-β 深度")
    
    # Phase 1 优化参数
    ap.add_argument("--dynamic-topk", type=int, default=0, choices=[0, 1],
                    help="启用动态 topk (早期8, 中期16, 后期32) (0=关闭, 1=开启)")
    ap.add_argument("--dynamic-virtual-loss", type=int, default=0, choices=[0, 1],
                    help="启用动态 virtual loss (早期2, 中期6, 后期12) (0=关闭, 1=开启)")
    ap.add_argument("--policy-pruning-thresh", type=float, default=0.01,
                    help="策略剪枝阈值 (跳过 prior < thresh 的候选)")
    
    # Playout 随机化
    ap.add_argument("--use-diverse-rollout", type=int, default=0, choices=[0, 1],
                    help="启用多样化 rollout 策略 (4 种温度轮换) (0=关闭, 1=开启)")
    
    # Rollout
    ap.add_argument("--use-rollout", type=int, default=0, choices=[0, 1],
                    help="启用 LightPLS rollout (0=关闭, 1=开启)")
    ap.add_argument("--rollout-lambda", type=float, default=0.25, help="rollout 融合权重")
    ap.add_argument("--rollout-steps", type=int, default=60, help="rollout 最大步数")
    
    # 并行生成
    ap.add_argument("--result-queue-max", type=int, default=100,
                    help="结果队列最大容量")

    # 流式训练
    ap.add_argument("--streaming", type=int, default=0, choices=[0, 1],
                    help="启用流式训练（默认）(0=关闭, 1=开启)")
    ap.add_argument("--no-persist", type=int, default=0, choices=[0, 1],
                    help="不写临时 npz 文件 (0=写入, 1=不写入)")
    
    # DDP
    ap.add_argument("--ddp", type=int, default=0, choices=[0, 1],
                    help="启用 DDP 多卡训练（需 torchrun）(0=关闭, 1=开启)")
    
    # 设备
    ap.add_argument("--device", default="auto",
                    help="设备选择：auto/cuda/cpu")
    
    ap.add_argument("--no-augment", type=int, default=0, choices=[0, 1],
                    help="关闭 8 对称增强 (0=开启, 1=关闭)")
    ap.add_argument("--clip-grad", type=float, default=1.0, help="梯度裁剪范数（0=关闭）")
    ap.add_argument("--grad-accum-steps", type=int, default=1,
                    help="梯度累积 micro-batch 数（1=每批即更新，默认 1 保持现状；"
                         ">1 时等效 batch×N、step÷N，建议同时把 --lr 调高 1.4~2 倍）")
    ap.add_argument("--out", type=str, default="models/az", help="权重输出路径")
    ap.add_argument("--save-every", type=int, default=1, help="每隔几轮保存最佳权重")
    
    # Phase 2: 并行优化参数
    ap.add_argument("--parallel-games", type=int, default=8,
                    help="并行自对弈进程数（建议: CPU cores / 3，24核建议 8）")
    ap.add_argument("--mcts-threads", type=int, default=3,
                    help="每个进程的 MCTS 线程数（建议: cores / parallel_games）")
    ap.add_argument("--onnx-model", type=str, default=None,
                    help="ONNX 模型路径（CPU 推理加速 3-5x）")
    ap.add_argument("--batch-cap", type=int, default=64,
                    help="MCTS 批量展开上限（默认 64）")
    ap.add_argument("--mcts-vector-backup", type=int, default=1, choices=[0, 1],
                    help="MCTS 回传 visit/value_sum 走 numpy 批量更新"
                         "(1=默认，与逐层循环数值等价；0=回退原实现)")
    
    # 异步流水线
    ap.add_argument("--async-pipeline", type=int, default=0, choices=[0, 1],
                    help="启用异步流水线（生成与训练并行，需配合 --games-per-iter）(0=关闭, 1=开启)")
    ap.add_argument("--games-per-iter", type=int, default=10,
                    help="异步模式下每轮迭代生成的局数")
    ap.add_argument("--swanlab", type=int, default=0, choices=[0, 1],
                    help="启用 SwanLab 实验跟踪 (0=关闭, 1=开启)")
    ap.add_argument("--swanlab-api-key", type=str, default="",
                    help="SwanLab API key（可选，未设置则读取 SWANLAB_API_KEY 环境变量）")
    ap.add_argument("--ver", default="rl",
                    help="模型版本号（SwanLab name 后缀）")
    # TD Learning（C+E 混合价值标签）
    ap.add_argument("--td", type=int, default=1, choices=[0, 1],
                    help="TD 价值标签 (0=旧 tanh 软化, 1=开启)")
    ap.add_argument("--td-steps", type=int, default=3,
                    help="TD n-step 前看步数（数据下标空间）")
    ap.add_argument("--td-alpha-init", type=float, default=0.2,
                    help="TD α 调度初值（开局，偏 r_soft）")
    ap.add_argument("--td-alpha-end", type=float, default=0.9,
                    help="TD α 调度终值（残局，偏 v_td）")
    # ---- PPO / KL（路线图 D13）----
    # P3.0 **只声明不消费**；P3-C（策略侧：PPO 裁剪代理目标 + KL 惩罚 + β 自适应
    # + 2×target 提前中止）与 P3-D（value 侧：MSE + PPO value clipping，ε 复用
    # --ppo-clip）已分别接入，三者现在都在损失里真正被消费。精确读法见
    # .superpowers/sdd/2026-09-25-v21-roadmap/task-p3-{c,d}-report.md 的公式一节。
    ap.add_argument("--ppo-clip", type=float, default=0.2,
                    help="PPO 裁剪范围 ε：r=exp(logp_new-logp_old)，代理目标 "
                         "L_pi=-min(r·A, clip(r,1-ε,1+ε)·A)。"
                         "P3-D 的 value clipping 复用同一个 ε，不另设参数")
    ap.add_argument("--kl-coef", type=float, default=0.01,
                    help="KL 惩罚系数 β 的**初值**（不是常数）：L_pi -= β·KL_k1，"
                         "P3-C 另做 β 自适应朝 --kl-target 走，"
                         "自适应状态挂 ai 上（与 optimizer 同生命周期），"
                         "不每轮从本参数重读")
    ap.add_argument("--kl-target", type=float, default=0.01,
                    help="目标 KL。P3-C 两处都读它：① β 自适应的调节目标；"
                         "② 每次更新后 running-KL > 2×本值 时提前中止本轮剩余 "
                         "minibatch（信任域硬约束，2× 是写死的因子，不另设参数）")

    args = ap.parse_args()

    # 搜索参数已随 MCTS 归档：打一行汇总（忽略但留痕）。旧命令行照抄即可继续跑，
    # 但「--sims 48 起得快」这类预期现在不成立 —— 每手只做 depth 次批量前向。
    _log_archived_search_args(args)
    # 单卡：rank 恒为 0、is_main 恒为 True（仅用于 swanlab 日志过滤，无分布式语义）。
    rank = 0
    is_main = True

    # SwanLab 实验跟踪（可选）
    use_swanlab = args.swanlab == 1 or os.environ.get('SWANLAB_API_KEY')
    swanlab_logger = None
    if use_swanlab and is_main:
        # 刻意**不在训练进程内** pip install swanlab：调用点在 torch
        # 已加载之后，此时改动 site-packages 可能破坏后续惰性导入；且 shell/*.sh
        # 在启动 python 之前已装过一次，那次失败的话这里必然也失败，只是白等一轮。
        # 「手动安装没问题」正是这个差别：装在解释器启动前，依赖已就位。
        #
        # 用 find_spec 区分「没装」与「装了但坏」：后者是云端常见坑——swanlab 依赖
        # pydantic>=2，而部分环境常把 pydantic 钉在 1.x，于是
        # `import swanlab` 抛 "cannot import name 'TypeAdapter' from 'pydantic'"。
        # 旧代码把任何 ImportError 都当成「未安装」而误触发自动安装，掩盖了真因。
        _mod = sys.modules.get('swanlab')
        _have = _mod is not None
        if not _have:
            import importlib.util
            try:
                _have = importlib.util.find_spec('swanlab') is not None
            except (ImportError, ValueError):
                _have = False
        if not _have:
            print("[swanlab] 未安装，已跳过跟踪（指标请看 stdout 日志）。"
                  "请在启动训练前安装: pip install swanlab", flush=True)
        else:
            try:
                import swanlab
                # 登录：优先用 --swanlab-api-key，其次环境变量，最后交互式
                api_key = args.swanlab_api_key or os.environ.get('SWANLAB_API_KEY')
                if api_key:
                    swanlab.login(api_key=api_key, save=True)
                    print("[swanlab] API key 已设置，自动登录", flush=True)
                swanlab.init(
                    project="go-ai-rl",
                    name=f"selfplay_{args.ver}",
                    config={
                        "board_size": args.board_size,
                        "iters": args.iters,
                        "sims": args.sims,
                        "parallel_games": args.parallel_games,
                        "mcts_threads": getattr(args, 'mcts_threads', 3),
                        "c_puct": args.c_puct,
                        "virtual_loss": args.virtual_loss,
                        "buffer_size": args.buffer_size,
                        "batch_size": args.batch_size,
                        "epochs": args.epochs,
                        "lr": args.lr,
                        "expand_topk": args.expand_topk,
                        "async_pipeline": args.async_pipeline,
                        "td": args.td,
                        "td_steps": args.td_steps,
                        "td_alpha_init": args.td_alpha_init,
                        "td_alpha_end": args.td_alpha_end,
                        # P3-C：三个 PPO/KL 旋钮（kl_coef 是 β 初值，实际 β 随
                        # 自适应走，逐 iter 见日志 kl_coef…仅以 kl 三键落盘）
                        "ppo_clip": args.ppo_clip,
                        "kl_coef": args.kl_coef,
                        "kl_target": args.kl_target,
                    },
                )
                swanlab_logger = swanlab
                print("[swanlab] 实验跟踪已启用", flush=True)
            except Exception as e:
                print(f"[swanlab] 初始化失败: {e}", flush=True)
                _emsg = str(e)
                if 'pydantic' in _emsg or 'TypeAdapter' in _emsg:
                    print("[swanlab] 疑似 pydantic 版本冲突：swanlab 需要 pydantic>=2，"
                          "而部分环境常钉 pydantic<2。"
                          "请在启动训练前解决版本冲突（如在独立环境装 swanlab），"
                          "不要依赖训练进程内自动安装。", flush=True)

    # 设备选择
    if args.device == "auto":
        device = _auto_select_device()
    else:
        device = args.device
    
    torch.manual_seed(42)
    np.random.seed(42)

    ai = GoAI(model_path=args.model, board_size=args.board_size, device=device,
              use_amp=True, attn_mode="window", attn_window=7)
    
    # 如果指定了 ONNX 模型，切换后端
    if args.onnx_model:
        if is_main:
            print(f"[selfplay] 使用 ONNX 后端: {args.onnx_model}", flush=True)
        ai = GoAI(model_path=args.onnx_model, board_size=args.board_size, 
                  device='cpu', use_amp=False)
    
    # 启用 Phase 1 优化
    if args.dynamic_topk == 0:
        # 暂时不支持禁用，默认启用
        pass
    bs = ai.board_size
    n_actions = bs * bs + 1
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)

    # 最佳权重追踪
    best_loss = float('inf')
    best_path = args.out      # 首次落盘后由 _save_checkpoint 的返回值覆盖
    saved_any = False         # 是否真的存过盘 —— 收尾兜底的条件
    it = 0                    # --iters 0 时 for 循环不执行，收尾兜底仍要用到迭代号

    buffer = []   # [(planes(12,n,n), action, logp_old, z, v_old, mask(n²+1))] P3-C 6 元组
    total_games = 0

    for it in range(1, args.iters + 1):
        t0 = time.perf_counter()

        if is_main:
            print(f"\n[iter {it}/{args.iters}] 开始自对弈...", flush=True)


        # SwanLab 记录迭代开始
        if swanlab_logger is not None:
            swanlab.log({"iter_start": it}, step=it)

        # 检查是否启用异步流水线（块必须在 for it 循环体内逐迭代执行；
        # 旧版此块在循环外只跑一轮且 buffer 不清空，是"共 0 局"的根因之一）
        if args.async_pipeline == 1:
            # 异步模式：生成与训练并行（仅主进程驱动流水线；非主进程等待）
            if is_main:
                print(f"[async] 使用异步流水线模式", flush=True)

                # 每轮迭代按需（重新）构建流水线：上一轮 stop() 已解挂并置位
                # stop_event，同一个对象无法二次 start()
                pipeline = _ensure_async_pipeline(
                    main, args, model_path=args.model, onnx_model=args.onnx_model)

                # 持续收集数据并训练
                for _ in range(args.games_per_iter or 10):
                    # 收集数据（无产出 **且** 无存活 worker 连续 max_stall 次 → 报错；
                    # worker 还活着就继续等，慢启动的 19x19/400 sims 不会被误杀；
                    # 另有绝对无产出上限 max_wait=1800s 兜底「活着却一局都不出」）
                    collected = _drain_queue_into_buffer(
                        pipeline.data_queue, buffer, args, bs, n_actions,
                        alive_fn=lambda: _pipeline_has_live_worker(pipeline))
                    total_games += collected

                    if collected > 0 and is_main:
                        print(f"  收集 {collected} 局，buffer={len(buffer)}", flush=True)

                    # 训练（如果有足够数据）
                    if len(buffer) >= args.batch_size * 5:
                        # P3-C：async 模式的 logp_old 不是「当前策略」的采样分布 ——
                        # worker 用 args.model 在本轮迭代构造时冻结，保存新权重不
                        # 回灌（P3.0 报告 §5.5-5）。PPO 容忍 off-policy 起点，但
                        # ratio 起点≠1、2×KL 可能首步即触发 → 一次性告警，不静默。
                        if not getattr(main, '_ppo_async_warned', False):
                            main._ppo_async_warned = True
                            print("[ppo] 警告：async 流水线下 logp_old 来自冻结的"
                                  "生成策略（off-policy），PPO 信任域与 KL 记账"
                                  "口径退化；建议 --async-pipeline 0", flush=True)
                        avg_loss = train_epochs(ai, buffer, args, device)

                        # 保存最佳
                        if avg_loss < best_loss:
                            best_loss = avg_loss
                            best_path = _save_checkpoint(ai, args, bs, it)
                            saved_any = True
                            print(f"[iter {it}] NEW BEST loss={avg_loss:.4f}", flush=True)

                        # 清空 buffer
                        buffer = []

                # 停止流水线并解挂（下轮迭代由 _ensure_async_pipeline 重新构建）
                _shutdown_async_pipeline(main)
        else:
            # 同步模式：原有逻辑
            if args.parallel_games > 1 and args.ddp == 0:
                    # 多进程并行生成
                    # N2: Linux 下 fork 会复制主进程已初始化的 CUDA 上下文导致挂死，
                    # 显式用 spawn context（Windows 本就是 spawn，无行为变化）
                    ctx = mp.get_context('spawn')
                    result_queue = ctx.Queue(maxsize=args.result_queue_max)
                    processes = [ctx.Process(target=_selfplay_worker,
                                            args=(g, args.model, args, result_queue))
                                 for g in range(args.parallel_games)]

                    def _on_worker_result(result):
                        """单局结果入 buffer。worker 崩溃由 _poll_worker_results 抛。"""
                        nonlocal total_games
                        game_data = result['data']
                        score = result['score']
                        _process_game_data(game_data, score, bs, n_actions, buffer, args)
                        total_games += 1
                        if is_main:
                            print(f"  [game {result['gid']+1}] score={score:+.1f} "
                                  f"moves={len(game_data)} buffer={len(buffer)}", flush=True)

                    # 带 timeout 轮询收集；worker 崩溃立即报错，finally 收尾不泄漏子进程
                    _run_parallel_workers(result_queue, processes, _on_worker_result)
            else:
                # 串行生成
                for g in range(args.games):
                    game_data, score = self_play_game(
                        ai, **_selfplay_kwargs(args, bs))
                    _process_game_data(game_data, score, bs, n_actions, buffer, args)
                    total_games += 1
                    if is_main:
                        print(f"  [iter {it} game {g + 1}] score={score:+.1f} "
                              f"moves={len(game_data)} buffer={len(buffer)}", flush=True)

            # 控制 buffer 大小（50GB 约束）
            max_samples = args.buffer_size * bs * bs * 200
            if len(buffer) > max_samples:
                del buffer[:len(buffer) - max_samples]

            # 训练
            if is_main:
                avg_loss = train_epochs(ai, buffer, args, device)
                dt = time.perf_counter() - t0

                # 只保存最佳权重（节省空间）
                if avg_loss < best_loss:
                    best_loss = avg_loss
                    best_path = _save_checkpoint(ai, args, bs, it)
                    saved_any = True
                    print(f"[iter {it}/{args.iters}] NEW BEST loss={avg_loss:.4f} "
                          f"-> {best_path}", flush=True)

                print(f"[iter {it}/{args.iters}] loss={avg_loss:.4f} buffer={len(buffer)} "
                      f"games={total_games} {dt:.0f}s", flush=True)
                # SwanLab 记录迭代指标
                if swanlab_logger is not None:
                    z_arr = np.asarray([b[3] for b in buffer[:min(len(buffer), 4096)]])
                    swanlab_log = {
                        "iter_loss": avg_loss,
                        "iter_games": total_games,
                        "buffer_size": len(buffer),
                        "iter_time_s": dt,
                        "games_per_iter": collected if 'collected' in locals() else 0,
                        "td/z_mean": float(z_arr.mean()),
                        "td/z_std": float(z_arr.std()),
                        "td/enabled": args.td,
                    }
                    # P3-C：策略侧统计；P3-D：value 侧两键（缺省 ai 上没有
                    # _ppo_stats 时不加键，任何既有键都不动）
                    _ppo_stats = getattr(ai, '_ppo_stats', None)
                    if _ppo_stats:
                        swanlab_log.update({
                            "kl": _ppo_stats["kl"],
                            "clip_frac": _ppo_stats["clip_frac"],
                            "entropy": _ppo_stats["entropy"],
                        })
                        if "v_mse" in _ppo_stats:
                            swanlab_log.update({
                                "v_mse": _ppo_stats["v_mse"],
                                "v_clip_frac": _ppo_stats["v_clip_frac"],
                            })
                        # B2：w 的分布。w_mean≈1 且 w_clip_frac≈0 ⇒ π≈q（修正
                        # 形同虚设）；w_clip_frac 高 ⇒ 采集系统性偏离策略族。
                        if "w_mean" in _ppo_stats:
                            swanlab_log.update({
                                "w_mean": _ppo_stats["w_mean"],
                                "w_clip_frac": _ppo_stats["w_clip_frac"],
                            })
                    swanlab.log(swanlab_log, step=it)

                # 同步模式：每轮训练完成后重置 buffer（训完即清，避免旧局
                # 与新网络视角的 TD 标签混用；与 async 分支清空语义一致）
                buffer.clear()

    if is_main:
        # 兜底：一个权重都没存过（buffer 从未攒到训练阈值）时也必须落一个文件，
        # 否则下面这句「最佳权重」指向磁盘上不存在的东西
        best_path = _finalize_checkpoint(ai, args, bs, it, best_path, saved_any)
        print(f"训练完成。共 {total_games} 局，最佳权重: {best_path}")
        print("用 scripts/eval_elo.py 对比不同迭代权重棋力。")
        # SwanLab 结束
        if swanlab_logger is not None:
            swanlab.log({"total_games": total_games, "final_iter": args.iters}, step=args.iters)
            swanlab.finish()




if __name__ == "__main__":
    main()
