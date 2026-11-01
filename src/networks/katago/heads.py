"""V7 输出层：官方 gpool、两输出头（`PolicyHead`/`ValueHead`）与旧版
`ScorebeliefHead`/`BiasMaskLike`。

本模块同时是旧路径 `src.networks.katago_v7` 的 `sys.modules` 重定向目标
（原理见该 facade docstring）：`SCORE_STDEV_SOFTPLUS_BETA` 的读点
`ValueHead.forward` 在本模块，patch 必须落在这里。core/blocks 的全部历史名字
在模块级再导出（无环）；`NbtTfNet`/`build_katago_v7_net` 因 net→heads 依赖
不能被 heads 模块级导入，由模块级 `__getattr__`（PEP 562）惰性转发到
`net.py`。"""

import math
import re  # noqa: F401  —— 历史模块全局保真（原单体顶层名字）

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.networks.backbone import RMSNorm  # noqa: F401  —— 历史模块全局保真

from src.networks.katago.core import (
    LEAD_MULTIPLIER,
    SCORE_MEAN_MULTIPLIER,
    SCORE_STDEV_MULTIPLIER,
    SCORE_STDEV_SOFTPLUS_BETA,
    VARIANCE_TIME_MULTIPLIER,
    init_weights,
)
from src.networks.katago.core import (  # 以下为 facade 历史面保真（本模块不直接使用）
    GAIN_SILU,  # noqa: F401
    NBT_TF_CFG,  # noqa: F401
    OFF_BOARD_LOGIT,  # noqa: F401
    ROPE_INIT_MAX,  # noqa: F401
    ROPE_INIT_MIN,  # noqa: F401
    SCALE_GLOBAL_LINEAR,  # noqa: F401
    SCALE_INIT_CONV,  # noqa: F401
    SHORTTERM_SCORE_ERROR_MULTIPLIER,  # noqa: F401
    SHORTTERM_WINLOSS_ERROR_MULTIPLIER,  # noqa: F401
    _STD_CORRECTION,  # noqa: F401
    _ScaledConv2d,  # noqa: F401
    _ScaledLinear,  # noqa: F401
    _trunc_normal_,  # noqa: F401
    compute_gain,  # noqa: F401
)
from src.networks.katago.blocks import (  # 以下为 facade 历史面保真（本模块不直接使用）
    NestedBottleneckTransformerBlock,  # noqa: F401
    Nbt2TransformerBlock,  # noqa: F401
    NormActConv,  # noqa: F401
    NormMask,  # noqa: F401
    TransformerAttentionBlock,  # noqa: F401
    TransformerFFNBlock,  # noqa: F401
)


# --------------------------------------------------------------------------- #
# 官方 gpool
# --------------------------------------------------------------------------- #
def kata_gpool(x, mask=None, mask_sum_hw=None, value_mode=False):
    """官方 KataGPool / KataValueHeadGPool（model_pytorch.py:509/:538）。

    - fp32 计算防 fp16 溢出；返回 **(B, 3C)** 二维。
    - offset = √mask_sum_hw − 14（19 路盘时 √361−14=5）。
    - policy 模式：cat(mean, mean·(offset/10), max(x+(mask−1)))；
      max 段先把 off-board 单元减 1，保证不会盖过棋盘上的值。
    - value 模式第三段：mean·(offset²/100 − 0.1)。
    """
    b, c, h, w = x.shape
    xf = x.float()
    if mask is None:
        sum_hw_f = float(h * w)
        mask_f = None
    else:
        mask_f = mask.float()
        if mask_sum_hw is None:
            sum_hw_f = mask_f.sum(dim=(2, 3), keepdim=True)           # (B,1,1,1)
        else:
            sum_hw_f = mask_sum_hw.float()
        sum_hw_f = sum_hw_f.flatten().view(-1, 1)                     # (B,1)

    mean = xf.sum(dim=(2, 3)) / sum_hw_f                              # (B,C)
    if mask is None:
        offset = torch.tensor(math.sqrt(h * w) - 14.0, device=xf.device, dtype=xf.dtype)
        scaled = mean * (offset / 10.0)
        if value_mode:
            third = mean * (offset * offset / 100.0 - 0.1)
        else:
            third = xf.view(b, c, -1).amax(dim=2)
    else:
        offset_b = sum_hw_f.flatten().sqrt() - 14.0
        scaled = mean * (offset_b.view(-1, 1) / 10.0)
        if value_mode:
            third = mean * (offset_b.view(-1, 1) * offset_b.view(-1, 1) / 100.0 - 0.1)
        else:
            third = (xf + (mask_f - 1.0)).view(b, c, -1).amax(dim=2)
    return torch.cat((mean, scaled, third), dim=1)


def gpool_policy(x, mask=None, mask_sum_hw=None):
    return kata_gpool(x, mask, mask_sum_hw, value_mode=False)


def gpool_value(x, mask=None, mask_sum_hw=None):
    return kata_gpool(x, mask, mask_sum_hw, value_mode=True)


# --------------------------------------------------------------------------- #
# 官方两输出头
# --------------------------------------------------------------------------- #
class BiasMask(nn.Module):
    """官方 BiasMask（model_pytorch.py:178-207）：仅 beta，forward=(x+beta)·mask。"""

    def __init__(self, channels):
        super().__init__()
        self.beta = nn.Parameter(torch.zeros(1, int(channels), 1, 1))

    def forward(self, x, mask=None):
        out = x + self.beta
        if mask is not None:
            out = out * mask
        return out


class BiasMaskLike(nn.Module):
    """旧版偏置存根（仅 ScorebeliefHead 在用；beta 形状 (1,C,1,1)，不乘 mask）。"""

    def __init__(self, channels):
        super().__init__()
        self.beta = nn.Parameter(torch.zeros(1, int(channels), 1, 1))

    def forward(self, x):
        return x + self.beta


class PolicyHead(nn.Module):
    """官方 PolicyHead（model_pytorch.py:2703），输出 **(N, 6, HW+1)**。

    - pass 分支：gpool(3·c_g1) → linear_pass(bias=True) → act_pass →
      linear_pass2 → (N,6)，由 cat 追加到空间 logits 后面（HW 位=pass）；
    - 主分支：conv1p + linear_g(pooled) 广播 → bias2(·mask) → act → conv2p；
    - off-board：`outp − (1−mask)·5000`（即加 OFF_BOARD_LOGIT·(1−mask)）；
    - initialize：conv1p 0.8 / conv1g 1.0 / linear_g 0.6 / linear_pass 1.0
      (+bias 0.2) / linear_pass2 0.3 / conv2p 0.3，全部照官方。
    """

    def __init__(self, c_in, c_p1, c_g1, config, activation='silu'):
        super().__init__()
        self.config = config
        self.activation = activation
        version = int(config.get('version', 17))
        if version <= 11:
            self.num_policy_outputs = 4
        elif version <= 15:
            self.num_policy_outputs = 6
        elif version <= 16:
            self.num_policy_outputs = 8
        else:
            self.num_policy_outputs = 8 if config.get('predict_q_values') else 6

        self.conv1p = nn.Conv2d(c_in, c_p1, 1, bias=False)
        self.conv1g = nn.Conv2d(c_in, c_g1, 1, bias=False)
        self.biasg = BiasMask(c_g1)
        self.actg = nn.SiLU() if activation == 'silu' else nn.ReLU()
        self.linear_g = nn.Linear(3 * c_g1, c_p1, bias=False)
        if version > 14:
            self.linear_pass = nn.Linear(3 * c_g1, c_p1, bias=True)
            self.act_pass = nn.SiLU() if activation == 'silu' else nn.ReLU()
        else:
            self.linear_pass = None
        self.linear_pass2 = nn.Linear(c_p1, self.num_policy_outputs, bias=False)
        self.bias2 = BiasMask(c_p1)
        self.act2 = nn.SiLU() if activation == 'silu' else nn.ReLU()
        self.conv2p = nn.Conv2d(c_p1, self.num_policy_outputs, 1, bias=False)

    def initialize(self):
        init_weights(self.conv1p.weight, self.activation, 0.8)
        init_weights(self.conv1g.weight, self.activation, 1.0)
        init_weights(self.linear_g.weight, self.activation, 0.6)
        if self.linear_pass is not None:
            init_weights(self.linear_pass.weight, self.activation, 1.0)
            init_weights(self.linear_pass.bias, self.activation, 0.2,
                         fan_tensor=self.linear_pass.weight)
        init_weights(self.linear_pass2.weight, 'identity', 0.3)
        init_weights(self.conv2p.weight, 'identity', 0.3)

    def forward(self, x, mask=None, mask_sum_hw=None, mask_sum=0.0):
        outp = self.conv1p(x)
        outg = self.conv1g(x)
        outg = self.biasg(outg, mask=mask)
        outg = self.actg(outg)
        pooled = kata_gpool(outg, mask, mask_sum_hw, value_mode=False)  # (B,3·c_g1)
        if self.linear_pass is not None:
            outpass = self.linear_pass2(self.act_pass(self.linear_pass(pooled)))
        else:
            outpass = None
        outg = self.linear_g(pooled).unsqueeze(-1).unsqueeze(-1)        # (B,c_p1,1,1)
        outp = outp + outg
        outp = self.bias2(outp, mask=mask)
        outp = self.act2(outp)
        outp = self.conv2p(outp)
        if mask is not None:
            outp = outp + (1.0 - mask) * OFF_BOARD_LOGIT
        b, _c, h, w = outp.shape
        logits = outp.view(b, self.num_policy_outputs, h * w)
        if outpass is not None:
            logits = torch.cat((logits, outpass.unsqueeze(-1)), dim=2)
        return logits


class ValueHead(nn.Module):
    """官方 ValueHead（model_pytorch.py:2827），score-belief 并入本头。

    返回 dict（本项目训练/推理侧既有契约），键与旧版兼容：
    value / td_value / ownership_pretanh / scoring / futurepos / seki /
    miscvalue / moremiscvalue / scorebelief_logits / value_pooled。
    全部 raw 输出（倍率解释留在 loss/推理侧）。

    score-belief（官方）：s2 宽度 c_sv2 作用在 842 个 bin 上，
    mid = 361 + extra_radius(60) = 421；三个**非持久** buffer：
    offset=[i−mid+0.5]、offset_bias=0.05·offset、parity=0.5−((i−mid)%2)；
    混合输出 logsumexp(log_softmax(outsv3,dim=1)+outsmix, dim=2) → (B,842)。
    """

    def __init__(self, c_in, c_v1, c_v2, config, activation='silu'):
        super().__init__()
        self.config = config
        self.activation = activation
        self.pos_len = int(config.get('board_size', 19))
        extra = int(config.get('extra_score_distr_radius', 60))
        self.scorebelief_mid = self.pos_len * self.pos_len + extra
        self.num_score_belief_bins = 2 * self.scorebelief_mid
        num_scorebeliefs = int(config.get('score_distr_components', 8))
        c_sv2 = int(config.get('score_belief_head_size', c_v2))
        pooled_dim = 3 * c_v1

        self.conv1 = nn.Conv2d(c_in, c_v1, 1, bias=False)
        self.bias1 = BiasMask(c_v1)
        self.act1 = nn.SiLU() if activation == 'silu' else nn.ReLU()
        self.linear2 = nn.Linear(pooled_dim, c_v2, bias=True)
        self.act2 = nn.SiLU() if activation == 'silu' else nn.ReLU()
        self.linear_valuehead = nn.Linear(c_v2, 3, bias=True)
        self.linear_miscvaluehead = nn.Linear(c_v2, 10, bias=True)
        self.linear_moremiscvaluehead = nn.Linear(c_v2, 8, bias=True)
        self.conv_ownership = nn.Conv2d(c_v1, 1, 1, bias=False)
        self.conv_scoring = nn.Conv2d(c_v1, 1, 1, bias=False)
        self.conv_futurepos = nn.Conv2d(c_in, 2, 1, bias=False)
        self.conv_seki = nn.Conv2d(c_in, 4, 1, bias=False)
        # ---- score-belief（官方结构）----
        self.linear_s2 = nn.Linear(pooled_dim, c_sv2, bias=True)
        self.linear_s2off = nn.Linear(1, c_sv2, bias=False)
        self.linear_s2par = nn.Linear(1, c_sv2, bias=False)
        self.linear_s3 = nn.Linear(c_sv2, num_scorebeliefs, bias=True)
        self.linear_smix = nn.Linear(pooled_dim, num_scorebeliefs, bias=True)

        mid = self.scorebelief_mid
        bins = self.num_score_belief_bins
        idx = torch.arange(bins, dtype=torch.float32) - mid + 0.5
        self.register_buffer('score_belief_offset_vector', idx, persistent=False)
        self.register_buffer('score_belief_offset_bias_vector', 0.05 * idx,
                             persistent=False)
        self.register_buffer(
            'score_belief_parity_vector',
            0.5 - torch.remainder(torch.arange(bins, dtype=torch.float32) - mid, 2.0),
            persistent=False)

    def initialize(self):
        init_weights(self.conv1.weight, self.activation, 1.0)
        init_weights(self.linear2.weight, self.activation, 1.0)
        init_weights(self.linear2.bias, self.activation, 0.2, fan_tensor=self.linear2.weight)
        init_weights(self.linear_valuehead.weight, 'identity', 1.0)
        init_weights(self.linear_valuehead.bias, 'identity', 0.2,
                     fan_tensor=self.linear_valuehead.weight)
        init_weights(self.linear_miscvaluehead.weight, 'identity', 1.0)
        init_weights(self.linear_miscvaluehead.bias, 'identity', 0.2,
                     fan_tensor=self.linear_miscvaluehead.weight)
        init_weights(self.linear_moremiscvaluehead.weight, 'identity', 1.0)
        init_weights(self.linear_moremiscvaluehead.bias, 'identity', 0.2,
                     fan_tensor=self.linear_moremiscvaluehead.weight)
        for conv in (self.conv_ownership, self.conv_scoring,
                     self.conv_futurepos, self.conv_seki):
            init_weights(conv.weight, 'identity', 0.2)
        init_weights(self.linear_s2.weight, self.activation, 1.0)
        init_weights(self.linear_s2.bias, self.activation, 1.0, fan_tensor=self.linear_s2.weight)
        init_weights(self.linear_s2off.weight, self.activation, 1.0)
        init_weights(self.linear_s2par.weight, self.activation, 1.0)
        init_weights(self.linear_s3.weight, 'identity', 0.5)
        init_weights(self.linear_s3.bias, 'identity', 0.5 * 0.2, fan_tensor=self.linear_s3.weight)
        init_weights(self.linear_smix.weight, 'identity', 1.0)
        init_weights(self.linear_smix.bias, 'identity', 0.2, fan_tensor=self.linear_smix.weight)

    def forward(self, x, mask=None, mask_sum_hw=None, mask_sum=0.0,
                input_global=None):
        outv1 = self.conv1(x)
        outv1 = self.bias1(outv1, mask=mask)
        outv1 = self.act1(outv1)
        pooled = kata_gpool(outv1, mask, mask_sum_hw, value_mode=True)  # (B,3·c_v1)
        outv2 = self.act2(self.linear2(pooled))

        out = {
            'value': self.linear_valuehead(outv2),
            'ownership_pretanh': self.conv_ownership(outv1),
            'scoring': self.conv_scoring(outv1),
            'futurepos': self.conv_futurepos(x),
            'seki': self.conv_seki(x),
            'miscvalue': self.linear_miscvaluehead(outv2),
            'moremiscvalue': self.linear_moremiscvaluehead(outv2),
        }
        out['td_value'] = out['value']
        # ---- 项目输出契约（旧名别名 + misc 解释，loss/推理按这些键消费）----
        # 官方 ValueHead 是 raw 输出；倍率解释沿用 HEAD 时代的约定：
        # score_mean=20·misc[:,0]、score_stdev=20·softplus(misc[:,1],β=1)、
        # lead=20·misc[:,2]、var_time_left=40·softplus(misc[:,3])。
        # （常量见文件头部，与 src/data/katago_export.py 的导出注释一致。）
        out['outcome_logits'] = out['value']          # loss #3 三分类 CE 消费
        out['seki_logits'] = out['seki']              # 旧契约名（loss #10 消费）
        sf = out['miscvalue'].float()
        out['score_mean'] = SCORE_MEAN_MULTIPLIER * sf[:, 0]
        out['score_stdev'] = SCORE_STDEV_MULTIPLIER * F.softplus(
            sf[:, 1], beta=SCORE_STDEV_SOFTPLUS_BETA)
        out['lead'] = LEAD_MULTIPLIER * sf[:, 2]
        out['var_time_left'] = VARIANCE_TIME_MULTIPLIER * F.softplus(sf[:, 3])
        if mask is not None:
            out['ownership_pretanh'] = out['ownership_pretanh'] * mask
            out['scoring'] = out['scoring'] * mask
            out['futurepos'] = out['futurepos'] * mask
            out['seki'] = out['seki'] * mask

        # ---- score-belief（官方混合分布）----
        c_sv2 = self.linear_s2.out_features
        sv2 = self.linear_s2(pooled).view(-1, 1, c_sv2)                  # (B,1,c_sv2)
        off = self.linear_s2off(
            self.score_belief_offset_bias_vector.view(1, -1, 1))         # (B,842,c_sv2)
        if input_global is not None:
            parity_in = input_global[:, -1:].float()                     # (B,1)
            par = self.linear_s2par(
                (self.score_belief_parity_vector.view(1, -1) * parity_in)
                .view(-1, self.num_score_belief_bins, 1))
        else:
            par = self.linear_s2par(
                self.score_belief_parity_vector.view(1, -1, 1) * 0.0)
        outsv2 = sv2 + off + par                                         # (B,842,c_sv2)
        outsv3 = self.linear_s3(self.act2(outsv2))                       # (B,842,nb)
        outsmix = F.log_softmax(self.linear_smix(pooled), dim=1)         # (B,nb)
        out['scorebelief_logits'] = torch.logsumexp(
            F.log_softmax(outsv3, dim=1)
            + outsmix.view(-1, 1, outsv3.shape[2]), dim=2)               # (B,842)
        out['value_pooled'] = pooled
        return out


class ScorebeliefHead(nn.Module):
    """旧版独立 score-belief 头（仅 src/networks/katago_conv.py 的 b15 路径在用；
    官方 V7 结构里 score-belief 并入 ValueHead，这里仅为兼容保留）。"""

    def __init__(self, v_hidden, config):
        super().__init__()
        sbv2 = 96
        self.linear1 = nn.Linear(config['global_channels'], sbv2, bias=False)
        self.linear2 = nn.Linear(sbv2, config['value_channels'], bias=False)
        self.bias2 = BiasMaskLike(config['value_channels'])
        self.act2 = nn.SiLU()
        self.linear3 = nn.Linear(config['value_channels'], sbv2, bias=False)
        self.linear4 = nn.Linear(sbv2, config['score_distr_components'], bias=False)

    def initialize(self):
        nn.init.kaiming_uniform_(self.linear1.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.linear2.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.linear3.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.linear4.weight, a=math.sqrt(5))

    def forward(self, value_pooled, global_features):
        g = global_features
        if g.dim() == 2:
            g = g
        else:
            g = g.reshape(g.shape[0], -1)
        h = self.linear1(g)
        h = self.linear2(h)
        h = self.bias2(h.reshape(-1, h.shape[1], 1, 1)).reshape(h.shape[0], h.shape[1])
        h = self.act2(h)
        h = self.linear3(h)
        h = self.linear4(h)
        return h


# --------------------------------------------------------------------------- #
# facade 兼容机制（本模块是旧路径 src.networks.katago_v7 的重定向目标；
# 非模型逻辑，原理见 src/networks/katago_v7.py docstring）
# --------------------------------------------------------------------------- #
#: heads 不能模块级导入 net（net 依赖 heads），这两个名字按需惰性转发。
_FACADE_LAZY_NET_NAMES = ('NbtTfNet', 'build_katago_v7_net')


def __getattr__(name):
    if name in _FACADE_LAZY_NET_NAMES:
        from src.networks.katago import net as _net

        value = getattr(_net, name)
        globals()[name] = value  # 首次访问后缓存，后续走普通查找
        return value
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


def __dir__():
    return sorted(set(globals()) | set(_FACADE_LAZY_NET_NAMES))
