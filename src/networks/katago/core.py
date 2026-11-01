"""V7 常量表（`NBT_TF_CFG` / value 头输出解释倍率）与官方初始化机制
（`init_weights` / `compute_gain` / `_trunc_normal_`）及 `_Scaled*` 层。

从 `src/networks/katago_v7.py`（1031 行单体）按内聚拆出；包布局与旧路径
facade 的关系见 `src/networks/katago/__init__.py` 与 facade docstring。
"""

import math

import torch
import torch.nn as nn


# --------------------------------------------------------------------------- #
# 配置：官方 b10c384h6nbttflrs（modelconfigs.py:1637）+ 参数量锚点。
# params_* 是 tests/test_katago_v7_budget.py 钉死的官方实测值：
#   每 block 1,034,112 = p侧 74,112 + attn 2×147,840 + ffn 2×295,104 + q侧 74,112
#   总计 = stem 76,032 + global 7,296 + 10 块 10,341,120 + trunkfinal 384
#          + policy 51,408 + value 100,261 = 10,576,501
# --------------------------------------------------------------------------- #
NBT_TF_CFG = {
    'in_channels': 22,
    'global_channels': 19,
    'board_size': 19,
    'trunk_channels': 384,
    'nbt_mid': 192,
    'num_heads': 6,
    'ffn_hidden': 512,
    'num_blocks': 10,
    'num_gpool_blocks': 0,
    'num_inner_blocks': 2,
    'attn_impl': 'nbt',
    # gau_* 是旧实验的遗留键，b10 路径不使用；保留只为不破坏读它的消费方
    'gau_positions': None,
    'gau_first_nbt': 0,
    'gau_last_nbt': 0,
    'gau_hidden': 512,
    'policy_channels': 48,
    'gpool_channels': 48,
    'policy_outputs': 6,
    'value_channels': 96,
    'value_hidden': 96,
    'seki_classes': 4,
    'futurepos_channels': 2,
    'extra_score_distr_radius': 60,
    'score_distr_components': 8,
    'attn_dropout': 0.0,
    # ---- 参数量锚点（官方 b10c384h6nbttflrs 实测）----
    'params_stem': 76_032,
    'params_global': 7_296,
    'params_block_nbt': 1_034_112,
    'params_blocks_total': 10_341_120,
    'params_trunkfinal': 384,
    'params_policy_head': 51_408,
    'params_value_head': 100_261,
    'params_total': 10_576_501,
}

OFF_BOARD_LOGIT = -5000.0
GAIN_SILU = math.sqrt(2.0)
SCALE_INIT_CONV = 0.8
SCALE_GLOBAL_LINEAR = 0.6
ROPE_INIT_MIN = 1.0 / 50.0
ROPE_INIT_MAX = 1.0

# 官方 init_weights 的 std 修正系数（model_pytorch.py:119）
_STD_CORRECTION = 0.87962566103423978

# ---- value 头输出的解释倍率（保留旧契约；net 输出 raw，倍率在消费侧乘）----
# 注意：SCORE_STDEV_SOFTPLUS_BETA 实值 1.0（katago_v7_loss.py:38 的 0.05 注释已弃用）
SCORE_STDEV_SOFTPLUS_BETA = 1.0
SCORE_MEAN_MULTIPLIER = 20.0
SCORE_STDEV_MULTIPLIER = 20.0
LEAD_MULTIPLIER = 20.0
VARIANCE_TIME_MULTIPLIER = 40.0
SHORTTERM_WINLOSS_ERROR_MULTIPLIER = 0.25
SHORTTERM_SCORE_ERROR_MULTIPLIER = 30.0


# --------------------------------------------------------------------------- #
# 初始化
# --------------------------------------------------------------------------- #
def _trunc_normal_(tensor, std):
    """±3σ 截断（_ScaledLinear/_ScaledConv2d 的 HEAD 时代初始化语义；官方路径用 init_weights ±2σ）。"""
    with torch.no_grad():
        nn.init.trunc_normal_(tensor, mean=0.0, std=std, a=-3.0 * std, b=3.0 * std)


def compute_gain(activation):
    """官方 compute_gain（model_pytorch.py:102）：silu=√2（官方注释：理论应
    √2.8108，为兼容保持 √2）。"""
    gain = {
        'silu': math.sqrt(2.0),
        'relu': math.sqrt(2.0),
        'identity': 1.0,
        'linear': 1.0,
    }
    return gain.get(str(activation), 1.0)


def init_weights(tensor, activation, scale, fan_tensor=None):
    """官方 init_weights（model_pytorch.py:119）。

    std = (scale·gain/√fan_in) / 0.87962566103423978，trunc ±2σ；
    std<1e-10 时直接置零（normactconvq 的 conv 就是走这条置零）。
    fan_in：conv 取 tensor[0].numel()（=in·kh·kw），linear 取 tensor[0].numel()
    （=in_features）——两种通吃；bias 用 fan_tensor 传入对应 weight。
    """
    with torch.no_grad():
        gain = compute_gain(activation)
        fan_in = fan_tensor[0].numel() if fan_tensor is not None else tensor[0].numel()
        target_std = scale * gain / math.sqrt(fan_in)
        std = target_std / _STD_CORRECTION
        if std < 1e-10:
            tensor.fill_(0.0)
        else:
            nn.init.trunc_normal_(tensor, mean=0.0, std=std, a=-2.0 * std, b=2.0 * std)
    return tensor


class _ScaledLinear(nn.Linear):
    def initialize(self, scale=1.0, gain=GAIN_SILU):
        std = scale * gain / math.sqrt(self.in_features)
        _trunc_normal_(self.weight, std)
        if self.bias is not None:
            nn.init.zeros_(self.bias)
        return self


class _ScaledConv2d(nn.Conv2d):
    def initialize(self, scale=1.0, gain=GAIN_SILU):
        if scale == 0.0:
            nn.init.zeros_(self.weight)
            if self.bias is not None:
                nn.init.zeros_(self.bias)
            return self
        std = scale * gain / math.sqrt(self.in_channels * self.kernel_size[0] * self.kernel_size[1])
        _trunc_normal_(self.weight, std)
        if self.bias is not None:
            nn.init.zeros_(self.bias)
        return self
