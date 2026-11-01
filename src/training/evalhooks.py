# -*- coding: utf-8 -*-
"""``evalhooks`` —— 评估路径的**无状态辅助件**。

原 ``scripts/train_sft.py`` 的 ``_eval_rng`` / ``_isolated_global_rng`` /
``_eval_batch_budget`` / ``_apply_channels_last_`` / ``_to_nhwc`` /
``_eval_ref_target`` 整体搬来，**零逻辑改动**。

为什么 ``evaluate_top1`` / ``evaluate_metrics`` / ``evaluate_metrics_v7`` **不**
在这里：

* ``tests/test_eval_coverage.py`` 断言 ``scripts/train_sft.py`` 里恰有 1 个顶层
  ``evaluate_top1`` FunctionDef、且全壳 0 次调用 —— 只能留在薄壳；
* ``tests/test_train_sft_v7.py::test_eval_v7_survives_amp_low_precision_input``
  在**壳模块对象**上打桩：``_tsf.maybe_autocast = _fake``，然后直接调用
  ``evaluate_metrics_v7(...)``。函数在哪个模块定义、就从哪个模块的全局取
  ``maybe_autocast``；一旦搬进本模块，桩落在壳上、读点在本模块，用例必然失效。
  两个指标函数因此留在薄壳（它们读壳内全局 ``maybe_autocast``），
  ``evaluate_top1`` 同理。

本模块仍是壳内可见名（由薄壳 re-export）。

依赖方向：``flags`` + ``batches`` + ``trainer`` → ``evalhooks``（末端，无环）。

"""

from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F

from .batches import (
    _dense_move_target,
    _dihedral_batch_torch,
    v7_batch_sync,
    v7_to_device,
)
from .flags import (
    EVAL_SAMPLING_SEED,
    _EVAL_BATCH_CAP,
    V7_ACTION_SIZE,
)
from .trainer import maybe_autocast


def _eval_rng() -> np.random.Generator:
    """评估用的随机源：每次调用返回**全新**的、由 `EVAL_SAMPLING_SEED` 播种的 Generator。

    「全新」是复现的前提：同一个 Generator 连抽两次会前进，两次 eval 就会在**开启增强**
    时拿到不同的变换向量。

    注意：评估现在固定传 `augment=False`（评估零随机），所以这个 Generator 事实上
    **不会被消费** —— 它只是被原样透传给 `sample_batch_numpy`。保留这条链路的理由：
    `tests/test_eval_determinism.py` 的「eval 传下去的 rng 由 `EVAL_SAMPLING_SEED` 播种」
    是一条既有契约锁；且将来若评估要重新开启某种抽样（例如按棋局分层抽样），显式
    `rng=` 就是那条入口，不需要再改函数签名。
    """
    return np.random.default_rng(EVAL_SAMPLING_SEED)

@contextmanager
def _isolated_global_rng():
    """上下文期间对全局随机流（numpy + torch CPU）的改动在退出时全部还原。

    eval 侧的随机性已经走独立的 `rng`，这里是第二道防线：任何仍会碰到全局随机源的
    路径（老调用点、将来新增的增强、第三方库内部的 `np.random` 调用）都不会把状态推进
    出去，训练轨迹因此与「eval 跑过几次」无关。torch 侧同理 —— eval 走
    `inference_mode` + `model.eval()`，本不该消耗任何 torch 随机，一并存取只为把这条
    性质钉住（见 `tests/test_eval_determinism.py`）。

    还原放在 `finally`：eval 中途 OOM 抛错也不该顺手改掉训练的随机流。
    """
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    try:
        yield
    finally:
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)

def _eval_batch_budget(n_samples, bs, max_batches):
    """验证集批数预算：返回 (n_batches, truncated)。

    `max_batches` 为 None 或 <= 0 时**不截断**（跑满整个验证集）；否则只跑前
    `max_batches` 批。`truncated` 表示确实因上限少跑了批 —— 调用方靠它把
    「这次评估只覆盖了验证集的一部分」显式写进返回值/日志，而不是让读日志的人
    误以为指标来自全量验证集。

    两个评估函数共用本函数，避免上限语义在两处漂移。
    """
    total = (n_samples + bs - 1) // bs
    if max_batches is None or max_batches <= 0:
        return total, False
    return min(total, max_batches), total > max_batches

def _apply_channels_last_(model, backend='cuda'):
    """就地把所有 **4D** 权重（Conv2d.kernel）转成 NHWC，返回转换个数。

    失败的**每一条路**都会抛出去，由调用方降级 —— helper 内部不吞异常
    （吞掉的话调用方会以为转换成功、继续把输入也转成 NHWC ⇒ 权重 NCHW +
    输入 NHWC 错配）。调用方拿到异常就把 ``use_channels_last`` 置回 False。

    为什么用 ``param.data = param.data.contiguous(memory_format=channels_last)``
    而不是 ``model.to(memory_format=channels_last)``
    --------------------------------------------------------------
    直接在 4D 卷积核上做 NHWC stride 转换（``.contiguous`` 在 CUDA/CPU 上均有效），
    并把结果写回 ``param.data`` 而非新建 Parameter，是为了保住 optimizer
    已经持有的引用 —— 否则这个 flag 一开，优化器就管不到卷积核了（会静默变成
    「卷积核不更新」，比崩溃更难查）。
    """
    n = 0
    for mod in model.modules():
        for name, param in list(mod.named_parameters(recurse=False)):
            if param.dim() == 4 and param.numel() > 0:
                param.data = param.data.contiguous(memory_format=torch.channels_last)
                n += 1
    return n

def _to_nhwc(t):
    """把 4D 输入张量转成 NHWC（**按张量所在设备**自动选后端），非 4D 原样返回。

    后端由 ``t.device.type`` 判定，不靠调用方传 —— 调用点在训练/评估热循环里
    （5 处），多传一个 backend 参数等于给每处都留一个传错的机会，而「权重用
    A 转换、输入用 B 转换」正是这次要根治的错。

    与 `_apply_channels_last_` 同一套判据：统一走 PyTorch 原生
    ``torch.channels_last`` 转换（CUDA/CPU 均有效）。

    ⚠ 输入与权重必须用同一套转换：权重转了、输入没转（或反过来）会让每次
    卷积白搬一次布局 —— 那等于 flag 没开。调用方只在权重转换**成功**后才置
    ``use_channels_last=True``（见 main），所以这里抛异常必须冒到训练层，
    不能静默跳过（静默跳过 = 权重 NHWC + 输入 NCHW，正是最坏组合）。
    """
    if t.dim() != 4:
        return t
    return t.to(memory_format=torch.channels_last)

def _eval_ref_target(lbl, moves, action_size, *, device, dtype):
    """eval 的参考分布：**有软标签用软标签，没有就退回真实着法的 one-hot**。

    `soft_mask` 的语义（`src/data/dataset.py:_build_labels` 与
    `src/data/v7_packed_dataset.py` 都是这个约定）就是「本行有没有软标签」，
    全 0 表示一行都没有。本仓对「board 级 V7 没有内建软标签」这件事**已有**注释
    与训练侧守卫（见 `resolve_policy_loss_kind` 上方、以及 `_soft_on` 那段）：
    `data/*full.npz` + 不给 `--soft-index` ⇒ `soft_row` 从未挂载 ⇒
    `_build_labels` 返回**全 0** 的 `soft`/`soft_mask`。

    但 eval 侧此前无条件读 `lbl['soft']`，守卫不覆盖它 ⇒
    `argmax(全0) = 0` ⇒ top1/5/10 退化成「模型是否预测 index 0」、KL 恒 0。
    真机 2026-10-07 实测就是这个形状：top1 0.0006 → 0.0002 越训越低，而随机基线
    top10 ≈ 2.76%、实测 0.49%；brier 却在正常改善（它读 `lbl['outcome']`）。
    影响面不止指标 —— `--early-stop-metric` 默认就是 top1，`best_eval_acc` 也读它。

    12 通道版 `evaluate_metrics` 一直以真实着法 `move_t` 为参考（见它的 top-k 段），
    所以这里不是引入新语义，而是让 V7 版在软标签缺席时**回到**那条既有语义；
    有软标签时行为逐字不变。
    """
    soft = torch.as_tensor(np.asarray(lbl['soft'])[:, :int(action_size)],
                           device=device, dtype=dtype)
    hard = _dense_move_target(moves, action_size).to(device=device, dtype=dtype)
    mask = lbl.get('soft_mask')
    if mask is None:
        return hard
    m = torch.as_tensor(np.asarray(mask), device=device,
                        dtype=dtype).reshape(-1, 1)
    return soft * m + hard * (1.0 - m)
