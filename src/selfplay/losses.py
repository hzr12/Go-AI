# -*- coding: utf-8 -*-
"""PPO 策略侧损失 + 优势标准化 + KL 硬边界（P4-1 task-15 拆分）。

verbatim 自 scripts/selfplay_train.py:655-674 / 685-775，逻辑零改动。

`_adapt_kl_coef` / `_ppo_value_loss` / `_compute_advantage` 留守薄壳 ——
它们是被 monkeypatch / 直接 import 的读点所在命名空间。
"""
import math

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# 训练
# --------------------------------------------------------------------------- #
# β 自适应的硬夹紧边界（P3-C-c；路线图只给了更新式，未给边界值 —— 夹紧是防
# exp 溢出的必要护栏，报告里标注为规格歧义，两值经测试钉死方向与生效）
_KL_BETA_MIN = 1e-4
_KL_BETA_MAX = 10.0


def _standardize_advantage(adv, std_eps=1e-6):
    """A 按 minibatch 标准化：(A - mean) / max(std, std_eps)（P3-C-c）。

    std 夹紧防 0 除（全同批次 → 中心化后全 0 → 损失只剩 KL 项，不炸）。
    std 用总体标准差（ddof=0）：样本标准差（ddof=1）在 batch=1 时是 NaN，
    夹紧救不了 NaN。grad_accum>1 时优势标准化按**每个 micro-batch** 独立做
    （数据加载是逐 micro-batch 切的），这是显式取舍，报告里说明。
    """
    return (adv - adv.mean()) / torch.clamp(adv.std(unbiased=False), min=std_eps)



def _importance_weight(logp_old, logq, w_max):
    """B2 重要性权重 w = π_θold(action) / q(action)，双向截断到 [1/w_max, w_max]。

    为什么要它（这是 2026-09-30 去 MCTS 之后才出现的问题）：采集的行为分布 q 是
    「温度 + minimax 推演派生」的，而 PPO 的 ratio 两侧都是 π 族（不带温度）。
    两者**不是同一个分布** —— q 里那份推演派生的伪概率根本不在策略族里。不修正
    就是拿 off-policy 数据做 on-policy 的比值，偏差不报错、只表现为「训练不收敛
    或收敛到奇怪的地方」。

    三个细节，每个都有代价：
      · 用 log 域算（`exp(logp_old - logq)`）而不是先 exp 再除：q 的尾部可以低到
        1e-30，直接除会溢出/下溢成 inf/nan。
      · **双向**截断：w>w_max 说明 q 采了 π 认为极不可能的动作（推演在骗人），
        该降权；w<1/w_max 说明 q 压低了 π 的主峰，同样不可信。下限不截的话，
        「几乎没被采到」的样本会拿到巨大的权重，单个样本就能主导一次更新。
      · 截断而非丢弃：丢掉等于改了有效 batch（还与 buffer 容量、`--epochs`
        的语义耦合）；截断把方差限制住，代价是引入一点偏差 —— 这是重要性采样
        方差-偏差的标准取舍，`--importance-weight-max` 就是这个取舍点。
    """
    logw = logp_old.reshape(-1).float() - logq.reshape(-1).float()
    hi = math.log(float(w_max))
    return torch.exp(logw.clamp(-hi, hi))


def _ppo_policy_loss(logits, mask, action, logp_old, adv, clip_eps, kl_coef,
                     logq=None, w_max=20.0, sync=True):
    """B2 策略侧损失：L = -E[w·min(r·A, clip(r,1±ε)·A)] - β·KL_k1。

    参数：
      logits   (B, A_logits) 网络原始策略 logits（内部升 fp32 再掩码，
                             防 autocast fp16 下 -inf/softmax 精度坑）
      mask     (B, A_logits) bool 合法动作掩码（False处置 -inf → 概率 0）
      action   (B,) long      采集时实际落子的动作
      logp_old (B,)           log π_θold(action)（**不带温度**，buffer 常量 /
                             停止梯度 —— ratio 与 KL 都锚定它）
      adv      (B,)           已标准化优势（_standardize_advantage）
      clip_eps / kl_coef      --ppo-clip / β（当前自适应值，非 argparse 初值）
      logq     (B,) or None   log q(action)（行为分布）。给了就算 B2 权重
      w_max    float          --importance-weight-max（w 的截断上下界倒数）
      sync     bool           B2-perf（2026-11-08）：True（默认）= stats 全部
                             .item() 成 float（旧行为：每统计量一次 D2H sync）。
                             False = stats 里放 **0-d GPU tensor**，由调用方
                             （train_epochs）在 epoch 边界统一 stack 后一次
                             .item() —— 训练热路径每个 micro-batch 从 ~8 次
                             sync 降到 0 次。训练侧恒传 False。

    返回 (loss, stats)，stats = {'kl', 'clip_frac', 'entropy', 'w_mean', 'w_clip_frac'}
    （sync=True 时为 float；False 时为同形状 0-d tensor，**装进 stats 的键不变**）。

     B2（2026-09-30）：surrogate 的**两项都乘 w**，KL **不乘**。
      - 乘 w：surrogate 估的是 E_{q}[w·min(...)]，正是 J(π_θ) 的无偏（截断后有偏）
        估计。w 是常量（buffer 字段、无梯度），乘进 min 内部是对的 —— 不能先
        平均再乘，两个 surrogate 分支的 min 是**逐样本**取的。
      - 不乘 w：KL_k1 = mean(logp_old - logp_new) 是「把当前策略拉回**旧策略**」
        的正则，锚点是 π_θold 而不是行为分布 q。乘上 w 会让它变成「拉回 q」——
        q 里有推演派生的部分，那不是策略，拉回去就是在学一个非策略族的东西。
        这是 B2 相对「两项都乘」的判断依据。
    """
    logits = logits.float()
    mask = mask.to(torch.bool)
    logp_new = F.log_softmax(logits.masked_fill(~mask, float('-inf')), dim=-1)
    logp_new_a = logp_new.gather(1, action.view(-1, 1)).squeeze(1)
    ratio = torch.exp(logp_new_a - logp_old)
    if logq is None:
        w = None
        w_t = torch.ones_like(ratio)
    else:
        w = _importance_weight(logp_old, logq, w_max)
        w_t = w
    surr1 = ratio * adv
    surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv
    loss = -(w_t * torch.min(surr1, surr2)).mean() \
        - kl_coef * (logp_old - logp_new_a).mean()
    with torch.no_grad():
        probs = logp_new.exp()
        # 掩码位置 logp=-inf → 先置 0 再乘（0·(-inf)=NaN），p 本身是 0，熵不受影响
        logp_ent = torch.where(mask, logp_new, torch.zeros_like(logp_new))
        # w_clip_frac 按**截断前**的 logw 判定：截断后 w 恰好**等于**上界/下界，
        # 用 `w > W` 判会永远判不出「被截断」（w == W 不满足 >）。这正是统计量的
        # 语义 —— 「多少样本真的被截断了」，不是「多少样本超过 W」。
        if logq is None:
            logw = torch.zeros_like(ratio)
        else:
            logw = logp_old.reshape(-1).float() - logq.reshape(-1).float()
        hi = math.log(float(w_max))
        if sync:
            stats = {
                'kl': float((logp_old - logp_new_a).mean().item()),
                'clip_frac': float(((ratio < 1.0 - clip_eps)
                                    | (ratio > 1.0 + clip_eps)).float().mean().item()),
                'entropy': float((-(probs * logp_ent).sum(dim=-1).mean()).item()),
                # w 的分布要看得见：w≡1 说明 π≈q（修正形同虚设），w 顶到上界说明
                # 行为分布在系统性偏离策略族 —— 两者都该在日志里出现而不是静默。
                'w_mean': float(w_t.mean().item()),
                'w_clip_frac': float(((logw < -hi) | (logw > hi))
                                     .float().mean().item()),
            }
        else:
            # B2-perf：键与语义不变，值 = 0-d GPU tensor（延后 .item()）。
            # 训练热路径每 micro-batch ~8 次 D2H sync → 0 次，epoch 边界统
            # 一搬。no_grad 下 detach 不改变数值。
            stats = {
                'kl': (logp_old - logp_new_a).mean().detach(),
                'clip_frac': ((ratio < 1.0 - clip_eps)
                              | (ratio > 1.0 + clip_eps)).float().mean().detach(),
                'entropy': (-(probs * logp_ent).sum(dim=-1).mean()).detach(),
                'w_mean': w_t.mean().detach(),
                'w_clip_frac': ((logw < -hi) | (logw > hi))
                               .float().mean().detach(),
            }
    return loss, stats
