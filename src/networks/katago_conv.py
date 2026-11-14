"""经典 regular-convolution trunk（``b15c192``），可导出为 KataGo ``.bin``。

结构对齐官方 ``model_pytorch.py::ResBlock`` / ``KataConvAndGPool``：

    ordinary: preNorm → ReLU → conv1(C→C) → midNorm → ReLU → conv2(C→C) → +x
    gpool:    preNorm → ReLU ─┬→ conv1(C→C-G) ───────────────┐
                              └→ conv1g(C→G) → norm → ReLU   │
                                   → KataGPool(3G) → linear_g(3G→C-G) ┘
              → midNorm → ReLU → conv2(C-G→C) → +x

``b15c192`` 的 15 个块里第 7、12 个（1-based）是 gpool 块，C=192，G=64。
norm 用 fixup 风格：只有 ``beta``（pre / gpool / trunk tip），mid norm 另有
初始为 0 的 ``gamma``，前向为 ``x·(γ+1)+β`` —— 导出成 BatchNorm 时
``scale=γ+1``，与官方 ``gamma_weight_decay_center_1`` 口径一致。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.networks.katago_v7 import (
    GAIN_SILU,
    SCALE_GLOBAL_LINEAR,
    SCALE_INIT_CONV,
    NBT_TF_CFG,
    PolicyHead,
    ValueHead,
    _ScaledConv2d,
    _ScaledLinear,
    gpool_policy,
)

#: 官方 ``b15c192``（KataGo ``modelconfigs.py``）的 trunk 参数；头沿用 V7 的
#: P=48 / G=48 / V=96 / W=96，便于与当前 NBT 模型直接对比。
KATAGO_CONV_CFG = dict(NBT_TF_CFG)
KATAGO_CONV_CFG.update({
    'arch': 'conv',
    'trunk_channels': 192,
    'mid_channels': 192,
    'trunk_gpool_channels': 64,
    'num_blocks': 15,
    # 0-based；官方 1-based 的 7、12。
    'gpool_block_indices': (6, 11),
})
# params_* 锚点是 b10 NBT 的实测值，对 conv 网不成立，删掉防止误读
for _k in [k for k in list(KATAGO_CONV_CFG) if k.startswith('params_')]:
    del KATAGO_CONV_CFG[_k]


class FixupNormAct(nn.Module):
    """fixup 归一化 + ReLU：``relu(x·(γ+1)+β)``（无 γ 时 ``relu(x+β)``）。

    ``γ`` 只用于 mid norm，初始为 0；这样初始有效 scale 恒为 1，权重衰减也
    会把 γ 拉回 0（官方 ``gamma_weight_decay_center_1``）。
    """

    def __init__(self, channels, use_gamma=False):
        super().__init__()
        self.channels = int(channels)
        self.gamma = nn.Parameter(torch.zeros(channels)) if use_gamma else None
        self.beta = nn.Parameter(torch.zeros(channels))

    def initialize(self):
        if self.gamma is not None:
            nn.init.zeros_(self.gamma)
        nn.init.zeros_(self.beta)
        return self

    def forward(self, x):
        if self.gamma is not None:
            x = x * (1.0 + self.gamma.view(1, -1, 1, 1))
        return F.relu(x + self.beta.view(1, -1, 1, 1))


class OrdinaryBlock(nn.Module):
    """官方 ``ResidualBlock``（``c_gpool=None``）。

    ``pre_gamma``：pre-norm 是否带 γ（官方 released 模型的 pre-norm 经过
    gwdc1 训练有 γ；自训 fixup 缺省无）。
    """

    def __init__(self, channels, mid_channels, pre_gamma=False):
        super().__init__()
        self.normact1 = FixupNormAct(channels, use_gamma=pre_gamma)
        self.conv1 = _ScaledConv2d(channels, mid_channels, 3, padding=1, bias=False)
        self.normact2 = FixupNormAct(mid_channels, use_gamma=True)
        self.conv2 = _ScaledConv2d(mid_channels, channels, 3, padding=1, bias=False)

    def initialize(self, fixup_scale):
        self.normact1.initialize()
        self.conv1.initialize(scale=fixup_scale, gain=GAIN_SILU)
        self.normact2.initialize()
        # 官方把残差分支最后一层零初始化，整网初始等于输入投影。
        nn.init.zeros_(self.conv2.weight)

    def forward(self, x, mask=None):
        y = self.conv1(self.normact1(x))
        y = self.conv2(self.normact2(y))
        return x + y


class GpoolBlock(nn.Module):
    """官方 ``GlobalPoolingResidualBlock``（``c_gpool`` 非空）。"""

    def __init__(self, channels, mid_channels, gpool_channels,
                 pre_gamma=False, gpool_gamma=False):
        super().__init__()
        mid_r = mid_channels - gpool_channels
        self.mid_r = mid_r

        self.normact1 = FixupNormAct(channels, use_gamma=pre_gamma)
        self.conv1 = _ScaledConv2d(channels, mid_r, 3, padding=1, bias=False)
        self.conv1g = _ScaledConv2d(channels, gpool_channels, 3, padding=1,
                                    bias=False)
        self.normact_g = FixupNormAct(gpool_channels, use_gamma=gpool_gamma)
        self.linear_g = _ScaledLinear(3 * gpool_channels, mid_r, bias=False)
        self.normact2 = FixupNormAct(mid_r, use_gamma=True)
        self.conv2 = _ScaledConv2d(mid_r, channels, 3, padding=1, bias=False)

    def initialize(self, fixup_scale):
        self.normact1.initialize()
        # 官方 KataConvAndGPool：r 支 0.8·scale，g 支与 linear_g 走 √scale·√0.6，
        # 使两支方差相加为 1。
        self.conv1.initialize(scale=fixup_scale * 0.8, gain=GAIN_SILU)
        g_scale = math.sqrt(fixup_scale) * math.sqrt(0.6)
        self.conv1g.initialize(scale=g_scale, gain=GAIN_SILU)
        self.normact_g.initialize()
        self.linear_g.initialize(scale=g_scale, gain=GAIN_SILU)
        self.normact2.initialize()
        nn.init.zeros_(self.conv2.weight)

    def forward(self, x, mask=None):
        a = self.normact1(x)
        r = self.conv1(a)
        g = self.normact_g(self.conv1g(a))
        pooled = gpool_policy(g, mask=mask).flatten(1)  # (B, 3G)
        r = r + self.linear_g(pooled).view(-1, self.mid_r, 1, 1)
        y = self.conv2(self.normact2(r))
        return x + y


class KatagoConvNet(nn.Module):
    """``b15c192`` 整网；输入/输出与 ``NbtTfNet`` 完全一致。"""

    REQUIRES_GLOBAL_FEATURES = True

    def __init__(self, cfg=None, attn_dropout=None):
        super().__init__()
        c = dict(KATAGO_CONV_CFG)
        if cfg:
            c.update(cfg)
        self.cfg = c
        C = int(c['trunk_channels'])
        M = int(c['mid_channels'])
        G = int(c['trunk_gpool_channels'])
        gpool_idx = set(int(i) for i in c['gpool_block_indices'])
        if len(gpool_idx) > int(c['num_blocks']):
            raise ValueError('gpool_block_indices 超出 num_blocks')

        self.stem = _ScaledConv2d(c['in_channels'], C, 3, padding=1, bias=False)
        self.global_fc = _ScaledLinear(c['global_channels'], C, bias=False)
        # γ 条件承载（ktbin 导入官方 released 模型时打开；自训缺省全 False）
        pre_gamma = bool(c.get('trunk_pre_gamma', False))
        gpool_gamma = bool(c.get('trunk_gpool_gamma', False))
        self.blocks = nn.ModuleList([
            GpoolBlock(C, M, G, pre_gamma=pre_gamma, gpool_gamma=gpool_gamma)
            if i in gpool_idx else OrdinaryBlock(C, M, pre_gamma=pre_gamma)
            for i in range(int(c['num_blocks']))
        ])
        self.norm_trunkfinal = FixupNormAct(
            C, use_gamma=bool(c.get('trunk_final_gamma', False)))

        # 官方 V7 头（positional 签名）；score-belief 已并入 ValueHead
        self.policy_head = PolicyHead(C, c['policy_channels'],
                                      c['gpool_channels'], c)
        self.value_head = ValueHead(C, c['value_channels'], c['value_hidden'], c)

    def initialize(self):
        self.stem.initialize(scale=SCALE_INIT_CONV, gain=GAIN_SILU)
        self.global_fc.initialize(scale=SCALE_GLOBAL_LINEAR, gain=GAIN_SILU)
        fixup_scale = 1.0 / math.sqrt(len(self.blocks))
        for blk in self.blocks:
            blk.initialize(fixup_scale)
        self.norm_trunkfinal.initialize()
        self.policy_head.initialize()
        self.value_head.initialize()
        return self

    def trunk(self, spatial, global_features, board_mask=None):
        x = self.stem(spatial)
        g = self.global_fc(global_features).reshape(
            -1, self.cfg['trunk_channels'], 1, 1)
        x = x + g
        for blk in self.blocks:
            x = blk(x, mask=board_mask)
        return self.norm_trunkfinal(x)

    def forward(self, spatial, global_features, board_mask=None):
        # 官方约定（Model.forward）：mask = spatial 第 0 通道。未显式传入时
        # 自行派生，与 NbtTfNet 行为一致。
        if board_mask is None:
            board_mask = spatial[:, 0:1]
        t = self.trunk(spatial, global_features, board_mask)
        out = {'policy_logits': self.policy_head(t, board_mask)}
        vout = self.value_head(t, board_mask, input_global=global_features)
        out.update({k: v for k, v in vout.items() if k != 'value_pooled'})
        return out

    def ownership(self, out):
        return torch.tanh(out['ownership_pretanh'])


def build_katago_conv_net(*, board_size=19, cfg=None):
    """建 ``b15c192`` 并跑 ``initialize()``（与 NBT 构建器同约定）。"""
    c = dict(cfg or {})
    c.setdefault('board_size', int(board_size))
    return KatagoConvNet(cfg=c).initialize()
