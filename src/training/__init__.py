# -*- coding: utf-8 -*-
"""src.training —— 训练层（issue #1 Phase 2 迁包）。

``loss``：V7 的 12 项 loss 装配（原 ``src/networks/katago_v7_loss.py``，
字节级搬家，零逻辑改动）。旧路径保留为兼容 facade。

``flags`` / ``batches`` / ``trainer`` / ``evalhooks``：``scripts/train_sft.py``
（原 5641 行单体）的机械拆分，由该薄壳 re-export 后供全仓使用。

**本文件刻意不导入这四个模块**，只保留 ``loss``。

``flags`` 不能在这里导入 —— 会成环，且已实测报错：

    ImportError: cannot import name 'LOSS_COEFFS' from partially initialized
    module 'src.networks.katago_v7_loss'

链条：``src.networks.katago_v7_loss``（兼容 facade）→ ``from src.training import
loss`` → 本 ``__init__`` → ``flags`` → 模块级 ``_SWANLAB_V7_WEIGHTS =
v7_stage1_loss_weights()`` → 该函数体内 ``from src.networks.katago_v7_loss import
LOSS_COEFFS`` → 而 ``katago_v7_loss`` 正是那个尚未初始化完的模块。
（``_SWANLAB_V7_WEIGHTS`` 的模块级求值来自原脚本 L1535，属**零逻辑改动**的搬家
结果，不能改成惰性。）

``batches`` / ``trainer`` / ``evalhooks`` 同样不在此导入，理由是别把「脚本层」
变成共享 ``src`` 包的导入期依赖：``batches`` 需要 ``from scripts.build_dataset
import build``（原脚本的模块级导入，供 ``load_from_path`` 用），一旦在此 import，
**任何** ``from src.networks.katago_v7_loss import ...`` 都会顺带拉起
``scripts.*``。

因此四个模块由 ``scripts/train_sft.py`` 显式导入；``import src.training`` 下的同名
子模块（``flags`` / ``batches`` / ``trainer`` / ``evalhooks``）仍可独立使用，
包内互相引用一律走相对导入（``from .flags import ...``）。
"""

from src.training.loss import (
    LOSS_COEFFS,
    POLICY_SOFT_WEIGHT,
    SCORE_DISTR_BIN_OFFSET,
    SCORE_DISTR_BINS,
    SCORE_DISTR_MID,
    SEKI_ADAPT_DEN,
    SEKI_ADAPT_NUM,
    SEKI_EMA_MOMENTUM,
    SEKI_SIGN_CHANNELS,
    SEKI_TOTAL_CHANNELS,
    SCORE_STDEV_TARGET_FLOOR,
    W_WEIGHT_CEILING,
    W_WEIGHT_DEFAULT,
    KataGoV7Loss,
    _resolve_probe,
    _weighted_mean,
    build_score_distr_target,
    huber,
    policy_dense_from_sparse,
    seki_targets_from_plane,
)

__all__ = [
    'LOSS_COEFFS',
    'POLICY_SOFT_WEIGHT',
    'SCORE_DISTR_BIN_OFFSET',
    'SCORE_DISTR_BINS',
    'SCORE_DISTR_MID',
    'SCORE_STDEV_TARGET_FLOOR',
    'SEKI_ADAPT_DEN',
    'SEKI_ADAPT_NUM',
    'SEKI_EMA_MOMENTUM',
    'SEKI_SIGN_CHANNELS',
    'SEKI_TOTAL_CHANNELS',
    'W_WEIGHT_CEILING',
    'W_WEIGHT_DEFAULT',
    'KataGoV7Loss',
    '_resolve_probe',
    '_weighted_mean',
    'build_score_distr_target',
    'huber',
    'policy_dense_from_sparse',
    'seki_targets_from_plane',
]
