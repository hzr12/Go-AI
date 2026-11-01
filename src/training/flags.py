# -*- coding: utf-8 -*-
"""``flags`` —— 训练脚本的**配置常量与旗标校验器**。

原 ``scripts/train_sft.py`` 的模块级常量（V7 形状 / 段 1 权重项 / 溢出告警阈值 /
swanlab 丢弃键 / 评估批上限 / 采样种子 …）与 argparse `type=` 校验器整体搬来，
**零逻辑改动**（字节级搬运，仅导入与文档重排）。

为什么常量集中在这里而不是各自的业务模块：``main()``（仍在薄壳内）与
batches/evalhooks/trainer 三边都要读同一份值（例如 ``V7_BOARD_SIZE`` 同时被
``main`` 与 ``v7_batch_features`` 引用）。若各模块自带一份副本，改一处就会
静默地让两边不一致 —— 单一真相源 + 薄壳 re-export 是唯一不产生分叉的形状。
本模块不 import 包内其它模块，是整条依赖链的根。

"""

import argparse

import torch


# =========================================================================== #
# V7（22 通道 NBT+Transformer）—— 训练结构**唯一**，结构只由 `NBT_TF_CFG` 决定。
#
# 旧 CLI flag（--arch / --backbone-channels / --res-blocks / --policy-layers …）
# **仍然不参与建网**。V7 接管「造特征 + 前向 + 损失」，
# 调度器 / 保存 / 评估共用同一条路。
#
# 段 1 的四个目标（系数见 `KataGoV7Loss`）：policy #1（1.0，行权重恒 1）、
# π_opp #2（0.15，`w['policy_opp']`）、value #3（1.20，三分类 CE）、
# futurepos #11（0.25 已内嵌，`w['futurepos']`）。
#
# **score 系在段 1 不作主目标，权重默认 0，但结构保留。** 依据：81.09% 的 SGF
# 是认输，只有约 18.5% 有数值分差 ⇒ score/scoring/ownership/sb_center 在段 1
# 绝大多数行上是**占位零值**，拿占位零值当回归目标 = 教网络「分差永远是 0」。
# 段 2/3 接上 sidecar 后整表换掉即可，不动网络、不动 loss。
#
# 为什么用**系数**（`KataGoV7Loss(coeff=...)`）而不是行权重 `w` 关这 8 项：
# 12 项里有两个没有行权重可用 —— #7 `score_stdev` 的行权重是 `game_weight`
# （官方 `col25`，本仓恒 1）；#9 `lead` 的 `w['lead']` 键根本不存在，
# `_weighted_mean` 缺键时返回 `ones`（不是 0）⇒ 都关不掉。系数是唯一能一次关全
# 的杠杆，且是 loss 自带的公开入口，不动 `src/networks/**`。
# =========================================================================== #

#: V7 的输入形状（由 `fillRowV7` 决定，**不从棋局重新推算**）。
V7_SPATIAL_CHANNELS = 22

V7_GLOBAL_CHANNELS = 19

V7_BOARD_SIZE = 19

V7_ACTION_SIZE = V7_BOARD_SIZE * V7_BOARD_SIZE + 1      # 362（含 pass）

#: 段 1 的四个主目标（只列出来给人看；真正的权重在 `KataGoV7Loss.coeff` 里）。
V7_STAGE1_TERMS = ('policy', 'policy_opp', 'value', 'futurepos')

#: score 系：段 1 **权重 0**、段 2/3 打开。逐项列出是为了让「哪几项被关掉了」
#: 可被测试逐项断言，而不是靠「总数是 8」这种会随 loss 演进而失效的口径。
V7_STAGE1_SCORE_TERMS = (
    'ownership',        # #4  w_ownership
    'scorebelief_pdf',  # #5  w_score
    'scorebelief_cdf',  # #6  w_score
    'score_stdev',      # #7  **只 game_weight**，见系数表旁注
    'score_mean',       # #8  w_score
    'lead',             # #9  w_lead（**唯一例外**：`w_of` 缺省是 ones）
    'var_time_left',    # #9b **game_weight**（不是 w_lead，见 loss 旁注实测）
    'scoring',          # #10 w_scoring
    'seki',             # #12 自适应系数，见 w_seki
)

def v7_stage1_loss_weights():
    """段 1 的**有效系数覆盖表**：score 系 0，四个主目标沿用 loss 自带值。

    返回的是**完整**的 `coeff` 覆盖（不是只给 0 的那些），这样测试可以断言
    「四个主目标的权重等于 `LOSS_COEFFS` 的原值」—— 如果只覆盖 0 值项，
    主目标被误改成 0.3 这类改动就不会被任何测试看见。
    """
    from src.networks.katago_v7_loss import LOSS_COEFFS
    out = dict(LOSS_COEFFS)
    for k in V7_STAGE1_SCORE_TERMS:
        out[k] = 0.0
    return out

# ---- V7 的特征装配（纯 numpy，可在预取 worker 里跑）------------------------
#
# --------------------------------------------------------------------------- #
# V7 显存预检（2026-10-04 云端 旧多卡环境：batch 3000 ⇒ 64 GB）
# --------------------------------------------------------------------------- #
#: V7 反向时**驻留**的激活，实测值（`saved_tensors_hooks`，B=16、fp32、本机 CPU）。
#: 来源：`tmp` 里的量法 —— 用 `torch.autograd.graph.saved_tensors_hooks` 统计反向
#: 真正被 autograd 存下来的张量字节，这才是决定峰值的那一份。
#: 换算到 fp16（÷2）。
V7_RESIDENT_MB_PER_SAMPLE = {
    # 无 checkpoint：22 层注意力各存一份 (B,H,361,361)
    False: 277.0,
    # block 级 checkpoint：只留 block 输入；本机实测 6.9 MB/样本（40×）
    True: 6.9,
}

#: 有 block checkpoint 时，**重算**单个 block 期间的瞬时峰值（fp16）。
#: 一个 block 含 `num_inner_blocks`=2 个注意力，各 6 块 query 分块 ⇒
#: 2 × (B,4,64,361) fp16 ≈ 0.55 MB/样本。量级远小于驻留量，但决定峰值上界。
V7_TRANSIENT_MB_PER_SAMPLE_FP16 = 1.2

_HAS_FOREACH = hasattr(torch, '_foreach_mul_') and hasattr(torch, '_foreach_add_')

# GradScaler 低于该值即视为「缩放值已被反复压低」，值得告警。
# PyTorch 默认 init_scale=65536；每发生一次溢出就减半。
_OVERFLOW_WARN_SCALE = 1024.0

def _positive_beta(text):
    """`--huber-beta` 的 argparse type：要求严格 > 0。

    为什么必须校验（P4.5-fix）：`beta<=0` 时 `F.smooth_l1_loss` **不报错**——
    `beta=0` 静默退化成纯 L1（`|d|`，拐点消失），`beta<0` 才在**训练跑到第一
    个 batch 的反向**时抛原生 `RuntimeError`（位置在 `compute_*_loss` 里，
    栈里全是训练循环，用户拿不到「是哪个旗写错了」的信息）。改成在解析期就
    用 argparse 的标准错误格式拒掉。
    """
    try:
        value = float(text)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(
            f'--huber-beta 必须 > 0（收到非数值 {text!r}）')
    if not (value > 0.0) or value != value or value == float('inf'):
        raise argparse.ArgumentTypeError(
            f'--huber-beta 必须 > 0（0 会静默退化成 L1，负值会让 '
            f'F.smooth_l1_loss 在训练中途抛 RuntimeError），收到 {text!r}')
    return value

def _at_least_one(text):
    """`--soft-every` 的 argparse type：要求 >= 1 的整数。

    为什么必须校验：`--soft-every 0` 会让 `step % 0` 变成 ZeroDivisionError ——
    报错点落在训练循环里，栈里全是训练代码，看不出是哪个旗写错了。`step % N`
    的语义里 N=0 本来就无意义（没有「第 0 步」以外的可判定边界）。
    """
    try:
        value = int(text)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(
            f'--soft-every 必须是 >= 1 的整数（收到 {text!r}）')
    if value < 1:
        raise argparse.ArgumentTypeError(
            f'--soft-every 必须 >= 1（0 会让 step % N 抛 ZeroDivisionError，'
            f'负数没有「每 N 步一个软批」的意义），收到 {value}')
    return value

#: `build_soft_index.py` 的产物里必须有的键。缺一个就报错而不是当默认值 ——
#: 缺 `idx` 意味着「这批行没有软标签」，缺 `policy` 意味着「软标签是全 0」，
#: 两者都会静默把软 CE 训成 no-op。
SOFT_INDEX_KEYS = ('idx', 'policy')

def resolve_policy_loss_kind(policy_loss, soft_index, v7_packed=False):
    """软标签接入后，**生效**的 policy 损失 kind。

    `soft_ce` 不是又一个旗：它是软标签的**派生**结果。给了 `--soft-index`
    就用软 CE（段 2 的全部意义），没给就原样返回 `--policy-loss`（段 1 的旧路径，
    数值逐位不变）。

    显式 `soft_ce` 却没有软标签来源必须**报错**：`compute_policy_loss`
    拿不到 `soft`/`soft_mask` 会抛 ValueError，但那是训练跑到第一个 batch
    时的栈 —— 这里提前拒掉，错误信息直指 CLI。
    `--policy-loss huber` + `--soft-index` 也报错：huber 分支**完全不看**
    软标签，组合起来等于「以为在蒸馏，其实在回归 one-hot 的概率」。
    """
    # V7 的 stdata 分片把 KataGo 的搜索分布**内建**在行里（`V7PackedDataset`
    # 直接给 `soft` / `soft_opp` / `soft_mask`），不经过 `--soft-index`。
    # 那条 CLI 守卫在这里对段 3 是**误报**：软项真的在算，只是来源不是索引文件。
    have_soft = bool(soft_index) or bool(v7_packed)
    if not have_soft:
        if policy_loss == 'soft_ce':
            raise SystemExit(
                '--policy-loss soft_ce 需要软标签来源：要么 --soft-index，'
                '要么用 V7 的 stdata 分片（--v7 1 + --data data/stdata_v7）。'
                '否则 soft_mask 全 0，软项恒 0 —— 训练照跑但什么也没学到。')
        return policy_loss
    if policy_loss == 'huber':
        raise SystemExit(
            '--policy-loss huber 与软标签互斥：huber 分支不消费软标签，'
            '组合起来会「以为在蒸馏、其实在回归 one-hot 概率」。段 2 请让 '
            '--soft-index 接管（它把 kind 派生为 soft_ce）。')
    return 'soft_ce'

def _soft_kind_for_step(hard_kind, step, soft_every):
    """第 `step` 个 micro-batch 走哪个 policy kind（`--soft-every` 的节奏）。

    `soft_every == 1`（默认）⇒ 每步都走软 CE。`> 1` ⇒ 只有 `step % N == 0` 的
    那些步走软 CE，其余步回退到 `--policy-loss` 的硬目标口径。

    非软步里的软行会按 **one-hot** 训（软项被完全跳过）。这正是 spec §5
    退路表点名的「混合训练 ⇒ index 0 向两种语义折中」，所以默认值是 1，
    且 `>1` 时 main() 会打 warning。
    """
    every = max(1, int(soft_every))
    if every == 1:
        return 'soft_ce'
    return 'soft_ce' if step % every == 0 else hard_kind

# ---- eval 的确定性：固定采样源 + 与训练 RNG 流隔离 + 关闭数据增强 ----
# 修复前两个评估函数都不给 rng，抽样落到**全局** np.random，后果两层：
#   ① 同一份权重、同一份 eval_idx 连跑两次 eval 指标不同（KL/Brier 尤其抖）——
#      「模型变好了」与「这次抽到的变换不一样」分不开；
#   ② 每次 eval 推进全局流 → 训练侧 `rng.shuffle(train_idx)` 与训练 batch 的增强
#      抽样结果取决于「eval 跑过几次、什么时候跑」⇒ **eval 频率会改写训练轨迹**。
# P2.2 用固定种子的独立 Generator + `_isolated_global_rng()` 兜住了这两层。
#
# 但「固定」不等于「正确」：被评估的仍是**随机挑了对称**的验证集，推理时不会出现
# 随机翻转的棋盘。故评估路径一律传 `augment=False` —— **评估零随机**，于是「指标与
# 采样种子无关」才真正成立。连带后果：`EVAL_SAMPLING_SEED` 与 `evaluate_*(...,
# rng=)` 现在**不被消费**（只是透传给 `sample_batch_numpy`），保留是为了既有的契约锁
# 与将来的显式入口；训练侧 `_BatchPrefetcher` 的 `seed=1234` 与它数值相同但互不相干。
# 增强**只在训练侧**发生，见 `tests/test_eval_no_augment.py`。
EVAL_SAMPLING_SEED = 1234

#: eval 前向批大小封顶。eval 指标只按样本数归一、与批大小无关，但 eval 复用
#: 训练的 batch（曾为 5500/6000）⇒ 训练把常驻显存顶到 ~89% 后，eval 前向的
#: 瞬态分配（SDPA workspace /  碎片下的连续大块）直接把峰值顶到 95~96%，
#: 2026-10-06 真机两次贴线。封到 2048：峰值降一个量级，批数变多但 eval 总时长
#: 由特征同步计算主导、几乎不变，指标逐位不变（同样本、同顺序、同 augment=False）。
_EVAL_BATCH_CAP = 2048

#: SwanLab 面板黑名单（2026-10-06 面板瘦身）：这些量**照算**（stdout 的 [step] 行
#: 与诊断时都要用），只是不再逐 step 上报曲线 —— 面板只留「出事时第一时间看」
#: 与「判读必须的基线」两类。删一个键比加一个键容易，先瘦再按需加回。
#:   · 吞吐三兄弟留 `speed_per_card`/`eta_min`，`speed`/`speed_inst`/`elapsed_min`
#:     与其重合；
#:   · 五个分段计时整体退出曲线（stdout 仍有；`t_comp_ms` 只是 CPU 发射时间，
#:     单独读必然误判）；
#:   · `l2_report`/`opt_loss`/`scaler_scale`：bf16 无 scaler、L2 走解耦衰减，
#:     日常恒平；
#:   · `train_top5`/`policy_ce_random`/`value_rmse(_zero)`：基线与近失信号，
#:     stdout/诊断保留，曲线与 top1 高度重合；
#:   · eval 侧只留 top1/kl/brier + `best_eval_acc`，其余（lr/gap/覆盖度）
#:     进 stdout 的 [eval] 行。
_SWANLAB_DROP_KEYS = frozenset({
    'l2_report', 'opt_loss', 'speed', 'speed_inst', 'elapsed_min',
    'scaler_scale', 't_data_ms', 't_comp_ms', 't_save_ms', 't_eval_ms',
    't_data_max_ms', 'train_top5', 'policy_ce_random',
    'value_rmse', 'value_rmse_zero',
    'eval_top5', 'eval_top10', 'eval_lr', 'eval_gap_to_best',
    'eval_n', 'eval_batches', 'eval_truncated',
    'final_kl', 'final_brier', 'final_batches', 'final_truncated',
})

#: 段位权重表（逐项 loss 曲线按它过滤：权重为 0 的项是**设计上的平线**，
#: 13 条里通常只剩 4 条主目标 —— 平线进 `run/loss_coef/*` 的解释，不进曲线）。
_SWANLAB_V7_WEIGHTS = v7_stage1_loss_weights()

# ---- P4.6：fused AdamW 的设备策略与回退（全模块唯一构造入口）------------------
# D1：不加 `--fused` 旗标 —— 选择由设备驱动的代码级默认决定，不读环境变量、不接 CLI。
_FUSED_OK_BACKENDS = frozenset({'cuda'})
