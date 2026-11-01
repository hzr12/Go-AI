# -*- coding: utf-8 -*-
"""src.training —— 训练层（issue #1 Phase 2 迁包）。

``loss``：V7 的 12 项 loss 装配（原 ``src/networks/katago_v7_loss.py``，
字节级搬家，零逻辑改动）。旧路径保留为兼容 facade。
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
