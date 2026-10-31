"""KataGo b10c384h6nbttflrs 官方结构逐位对齐的 NBT+Transformer 网络。

本文件是 V7 主干的**唯一权威实现**。模块树与官方
`KataGo/python/katago/train/model_pytorch.py` 一一对应，`state_dict()` 键名
与官方构建的 284 键完全一致（10,576,501 参数）：

    NbtTfNet
    ├── conv_spatial            Conv2d(22→384, 3×3, same, bias=False)
    ├── linear_global           Linear(19→384, bias=False)
    ├── blocks.N (×10)          NestedBottleneckTransformerBlock（返回残差）
    │   ├── normactconvp        NormActConv(384→192, fixup_use_gamma=False)
    │   │   ├── norm.beta       (1,384,1,1)   ← 官方 p 侧**无 gamma**
    │   │   └── conv.weight     (192,384,1,1)
    │   ├── blockstack          ModuleList：偶数位 attn、奇数位 ffn
    │   │   ├── .0/.2           TransformerAttentionBlock（norm1/q/k/v/out_proj/rope_freqs）
    │   │   └── .1/.3           TransformerFFNBlock（ffn_linear1/_gate/2 + norm）
    │   └── normactconvq        NormActConv(192→384, fixup_use_gamma=True)
    │       ├── norm.{beta,gamma} (1,192,1,1) ← 官方 q 侧有 gamma，forward 用 (γ+1)
    │       └── conv.weight     (384,192,1,1)
    ├── norm_trunkfinal         NormMask(384, 仅 beta) → SiLU（两步，官方顺序）
    ├── policy_head             PolicyHead  输出 (N,6,HW+1)，含 pass 通道
    └── value_head              ValueHead   score-belief 并入本头，输出 (B,842)

与旧实现（inner.* 融合块 + fson 语义）的差别及旧 ckpt
`models/d_v7_a100.pth` 的迁移映射，见 `NbtTfNet._migrate_state_dict_`。

语义对齐要点（全部对照官方源码核实过）：
- fixup norm：beta 恒有、gamma 仅 q 侧；forward 是 `x·(gamma+1)+beta`，
  **不是** fson 的 `x·gamma+beta`；输出乘棋盘 mask。
- mask 取 `spatial[:, 0:1]`（第 0 通道即棋盘 mask，官方 Model.forward 约定）。
- 官方 gpool 数学（fp32 计算）：policy 段 = [mean, mean·(√A−14)/10,
  max(x+mask−1)]；value 段第三项 = mean·((√A−14)²/100 − 0.1)。
- 官方 RoPE：`angles = col·freq[...,0] + row·freq[...,1]`（freq0 配**列**），
  旋转对 (2j, 2j+1)，q/k 同旋转，off-board key 用加性 −inf mask。
- attention/ffn 子块的 `initialize()` 官方就是 `pass`（Linear 保持 torch
  默认 init）；fixup 只缩放 conv 的 std，`1/√num_blocks` 为**常数**作用于
  全部块，normactconvq 的 conv 置零（scale=0）。
- activation 沿用 **silu**（官方有合法变体 b10c384h6nbttflrs-silu；plain
  官方默认是 relu，导出 .bin 时 activation 字段随我们写 silu）。
"""
import math
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.networks.backbone import RMSNorm, _sdpa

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
    """±3σ 截断（仅 legacy MHSA 段沿用 HEAD 语义；官方路径用 init_weights ±2σ）。"""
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


# --------------------------------------------------------------------------- #
# 官方 fixup 归一化三明治
# --------------------------------------------------------------------------- #
class NormMask(nn.Module):
    """官方 NormMask 的 fixup 分支（model_pytorch.py:366-460）。

    - beta 恒有，形状 **(1,C,1,1)**；
    - gamma 仅 fixup_use_gamma=True 时存在（b10 只有 normactconvq 有），
      forward 语义是 **x·(gamma+1)+beta**（gamma_weight_decay_center_1=True：
      gamma 初始化 0、权重衰减朝 0 拉，等效「1+γ」偏离恒等）；
      fson 旧语义（x·gamma+beta）不在此实现；
    - 输出乘棋盘 mask（off-board 置 0）。
    """

    def __init__(self, channels, fixup_use_gamma=False):
        super().__init__()
        self.fixup_use_gamma = bool(fixup_use_gamma)
        self.beta = nn.Parameter(torch.zeros(1, int(channels), 1, 1))
        if self.fixup_use_gamma:
            self.gamma = nn.Parameter(torch.zeros(1, int(channels), 1, 1))
        self.scale = None  # 官方 set_scale 存根；fixup 分支不使用

    def set_scale(self, scale):
        self.scale = scale

    def forward(self, x, mask=None, **_ignored):
        if self.fixup_use_gamma:
            out = torch.addcmul(self.beta, x, self.gamma + 1.0)
        else:
            out = x + self.beta
        if mask is not None:
            out = out * mask
        return out


class NormActConv(nn.Module):
    """官方 norm→act→conv 三明治（model_pytorch.py:628，fixup 分支）。"""

    def __init__(self, c_in, c_out, activation='silu', fixup_use_gamma=False):
        super().__init__()
        self.activation = activation
        self.norm = NormMask(c_in, fixup_use_gamma=fixup_use_gamma)
        self.act = nn.SiLU() if activation == 'silu' else nn.ReLU()
        self.conv = nn.Conv2d(c_in, c_out, 1, padding='same', bias=False)

    def initialize(self, scale, norm_scale=None):
        self.norm.set_scale(norm_scale)
        init_weights(self.conv.weight, self.activation, scale)

    def forward(self, x, mask=None, **_ignored):
        out = self.norm(x, mask=mask)
        out = self.act(out)
        return self.conv(out)


# --------------------------------------------------------------------------- #
# 官方 transformer 内块
# --------------------------------------------------------------------------- #
class TransformerAttentionBlock(nn.Module):
    """官方 TransformerAttentionBlock（model_pytorch.py:2055+），b10 路径。

    - q/k/v/out_proj：Linear(c→H·d, bias=False)（无 fused_qkv；b10
      kv_heads==heads==6，无 GQA 展开）；
    - norm1：RMSNorm(eps=1e-6)，**注册名必须是 norm1**（官方键）；
    - learnable_rope：rope_freqs (Hkv, d/2, 2)，官方 exp(uniform(log 1/50,
      log 1))·(±1 随机符号) 初始化，**无 rope_theta**；
    - 无 qk_norm / inline_registers / gab（b10 配置均关闭）；
    - off-board key 用加性 −inf mask；
    - initialize() 官方就是 pass（Linear 保持 torch 默认 init）。
    """

    def __init__(self, name, c_main, config, activation, pos_len,
                 num_heads, kv_heads, q_head_dim, value_head_dim):
        super().__init__()
        self.name = name
        self.num_heads = int(num_heads)
        self.kv_heads = int(kv_heads)
        self.q_head_dim = int(q_head_dim)
        self.value_head_dim = int(value_head_dim)
        self.pos_len = int(pos_len)
        self.q_proj = nn.Linear(c_main, self.num_heads * self.q_head_dim, bias=False)
        self.k_proj = nn.Linear(c_main, self.kv_heads * self.q_head_dim, bias=False)
        self.v_proj = nn.Linear(c_main, self.kv_heads * self.value_head_dim, bias=False)
        self.out_proj = nn.Linear(self.num_heads * self.value_head_dim, c_main, bias=False)
        self.norm1 = RMSNorm(c_main, eps=1e-6)
        self.learnable_rope = bool(config.get('learnable_rope', False))
        if self.learnable_rope:
            num_pairs = self.q_head_dim // 2
            init_freqs = torch.exp(
                torch.empty(self.kv_heads, num_pairs, 2).uniform_(
                    math.log(ROPE_INIT_MIN), math.log(ROPE_INIT_MAX))
            ) * (torch.randint(0, 2, (self.kv_heads, num_pairs, 2)) * 2 - 1).float()
            self.rope_freqs = nn.Parameter(init_freqs)

    def initialize(self, *args, **kwargs):
        pass  # 官方如此

    def _rope_cos_sin(self, seq_len, device, dtype):
        """官方 compute_learnable_rope_cos_sin：angles = col·f0 + row·f1。

        （freq0 配 x=列、freq1 配 y=行；与官方 desc.cpp 对拍过的约定，
        HEAD 旧 RoPE2D.forward 代码同此——迁移 rope_freqs 无需轴交换。）
        """
        s_idx = torch.arange(seq_len, device=device, dtype=torch.float32)
        s_y = torch.div(s_idx, self.pos_len, rounding_mode='floor')  # 行
        s_x = s_idx - s_y * self.pos_len                             # 列
        freqs = self.rope_freqs.float()                              # (Hkv,P,2)
        angles = s_x.view(-1, 1, 1) * freqs[None, :, :, 0] \
            + s_y.view(-1, 1, 1) * freqs[None, :, :, 1]              # (S,Hkv,P)
        return angles.cos().to(dtype), angles.sin().to(dtype)

    def _apply_rope(self, x, cos, sin, n_rep):
        """旋转对 (2j, 2j+1)：out=(x0·cos−x1·sin, x0·sin+x1·cos)。x: (B,S,H,qd)。"""
        if n_rep > 1:
            cos = cos.repeat_interleave(n_rep, dim=1)
            sin = sin.repeat_interleave(n_rep, dim=1)
        cos = cos.unsqueeze(0)   # (1,S,H,P)
        sin = sin.unsqueeze(0)
        x0 = x[..., 0::2]
        x1 = x[..., 1::2]
        return torch.stack((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1).flatten(-2)

    def forward(self, x_in, mask=None, **_ignored):
        b, c, h, w = x_in.shape
        s = h * w
        x_in = x_in.reshape(b, c, s).permute(0, 2, 1)                 # (B,S,C)
        x_norm = self.norm1(x_in)
        q = self.q_proj(x_norm).view(b, s, self.num_heads, self.q_head_dim)
        k = self.k_proj(x_norm).view(b, s, self.kv_heads, self.q_head_dim)
        v = self.v_proj(x_norm).view(b, s, self.kv_heads, self.value_head_dim)
        n_rep = self.num_heads // self.kv_heads
        if self.learnable_rope:
            cos, sin = self._rope_cos_sin(s, x_in.device, q.dtype)
            q = self._apply_rope(q, cos, sin, n_rep)
            k = self._apply_rope(k, cos, sin, 1)
        if n_rep > 1:
            k = k.repeat_interleave(n_rep, dim=2)
            v = v.repeat_interleave(n_rep, dim=2)
        q = q.permute(0, 2, 1, 3)                                     # (B,H,S,d)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)
        attn_mask = None
        if mask is not None:
            m_flat = mask.reshape(b, 1, 1, s)
            attn_mask = torch.zeros((b, 1, 1, s), dtype=q.dtype, device=q.device)
            attn_mask.masked_fill_(m_flat == 0, float('-inf'))
        ctx = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, scale=1.0 / math.sqrt(self.q_head_dim))
        ctx = ctx.permute(0, 2, 1, 3).reshape(b, s, self.num_heads * self.value_head_dim)
        ctx = self.out_proj(ctx)
        return ctx.permute(0, 2, 1).reshape(b, c, h, w)


class TransformerFFNBlock(nn.Module):
    """官方 TransformerFFNBlock（model_pytorch.py:2564）：SwiGLU + RMSNorm。

    `initialize()` 官方就是 pass。
    """

    def __init__(self, name, c_main, ffn_channels, activation='silu'):
        super().__init__()
        self.name = name
        self.ffn_linear1 = nn.Linear(c_main, ffn_channels, bias=False)
        self.ffn_linear_gate = nn.Linear(c_main, ffn_channels, bias=False)
        self.ffn_linear2 = nn.Linear(ffn_channels, c_main, bias=False)
        self.ffn_act = nn.SiLU() if activation == 'silu' else nn.ReLU()
        self.norm = RMSNorm(c_main, eps=1e-6)

    def initialize(self, *args, **kwargs):
        pass  # 官方如此

    def forward(self, x_in, **_ignored):
        b, c, h, w = x_in.shape
        s = h * w
        x = x_in.reshape(b, c, s).permute(0, 2, 1)                    # (B,S,C)
        x = self.norm(x)
        x = self.ffn_linear2(self.ffn_act(self.ffn_linear_gate(x)) * self.ffn_linear1(x))
        return x.permute(0, 2, 1).reshape(b, c, h, w)


class NestedBottleneckTransformerBlock(nn.Module):
    """官方 NestedBottleneckTransformerBlock（model_pytorch.py:1942+）。

    normactconvp → [attn, ffn] × internal_length（各自残差）→ normactconvq。
    本 block 返回**残差**（调用方 `x = x + block(out)`，官方 Model.forward 约定）。
    initialize(fixup_scale)：p 侧与 stack 内块用 pow(fixup_scale,
    1/(1+internal_length))，q 侧 scale=0.0（conv 置零）——全部照官方。
    """

    def __init__(self, name, internal_length, c_main, c_mid, config, activation,
                 pos_len, use_swiglu=True, use_rope=True):
        super().__init__()
        if not use_swiglu:
            raise ValueError('b10c384h6nbttflrs 固定 use_swiglu=True')
        self.name = name
        self.internal_length = int(internal_length)
        self.normactconvp = NormActConv(c_main, c_mid, activation, fixup_use_gamma=False)
        # 注意：stack 内块工作在 c_mid 宽度上，head-dim 默认值按 c_mid 算
        # （官方 b10：192/6=32，rope_freqs (6,16,2)；用 c_main(384) 算会得 64）
        num_heads = int(config.get('transformer_heads', c_mid // 32))
        kv_heads = int(config.get('transformer_kv_heads', num_heads))
        q_head_dim = int(config.get('attention_query_head_dim', c_mid // num_heads))
        value_head_dim = int(config.get('attention_value_head_dim', q_head_dim))
        ffn_channels = int(config.get('transformer_ffn_channels', 4 * c_main))
        learnable_rope = bool(config.get('learnable_rope', False)) and use_rope
        block_cfg = dict(config)
        block_cfg['learnable_rope'] = learnable_rope
        self.blockstack = nn.ModuleList()
        for i in range(self.internal_length):
            self.blockstack.append(TransformerAttentionBlock(
                f'{name}.blockstack.attn{i + 1}', c_mid, block_cfg, activation,
                pos_len, num_heads, kv_heads, q_head_dim, value_head_dim))
            self.blockstack.append(TransformerFFNBlock(
                f'{name}.blockstack.ffn{i + 1}', c_mid, ffn_channels, activation))
        self.normactconvq = NormActConv(c_mid, c_main, activation, fixup_use_gamma=True)

    def initialize(self, fixup_scale):
        inner_scale = pow(fixup_scale, 1.0 / (1.0 + self.internal_length))
        self.normactconvp.initialize(inner_scale)
        for block in self.blockstack:
            block.initialize(inner_scale)
        self.normactconvq.initialize(0.0)

    def forward(self, x, mask=None, **_ignored):
        out = self.normactconvp(x, mask=mask)
        for block in self.blockstack:
            out = out + block(out, mask=mask)
        out = self.normactconvq(out, mask=mask)
        return out


#: 旧名别名（tests/test_rmsnorm_fp16_overflow 等引用；签名已随官方结构更新）
Nbt2TransformerBlock = NestedBottleneckTransformerBlock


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
# legacy 段：HEAD 时代的 RoPE2D + MHSA（原样保留）
# --------------------------------------------------------------------------- #
# scripts/train_sft.py 与 tests/test_mhsa_qkv_fusion / test_sdpa_scale_consistency
# 仍 import 本文件的 MHSA；官方 b10 路径不使用这两个类（NbtTfNet 用上面的
# TransformerAttentionBlock）。代码与 HEAD 逐字一致，仅修正 RoPE2D docstring
# 里的公式笔误（forward 代码才是真语义）。
class RoPE2D(nn.Module):
    """2D 可学习旋转位置编码。

    参数形状 ``(H, head_dim//2, 2)``：逐**头**、逐**旋转对**、逐**坐标轴**一个
    频率。棋盘上第 ``(r, c)`` 个 token 的第 ``j`` 个旋转对的角度是

        angle = freq[h, j, 0] · c + freq[h, j, 1] · r

    （**freq0 配列、freq1 配行** —— 与官方 desc.cpp computeRopeCosSin 一致；
    早期版本类 docstring 写反成 freq0·r+freq1·c，是笔误，forward 代码为准。）

    于是 ``q``/``k`` 的第 ``(2j, 2j+1)`` 两个分量被这个角度旋转。注意力分数
    只依赖 ``q·k``，而该内积对 ``(r,c)`` 的依赖化为**相对位移**的函数 ——
    这正是 RoPE 的平移等变性。

    频率初值 ``exp(uniform(log 1/50, log 1))``：最长波长跨约 50 格、最短约 1 格。
    """

    def __init__(self, num_heads, head_dim):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError('head_dim 必须为偶数（旋转按 (2j, 2j+1) 成对）')
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.num_pairs = self.head_dim // 2
        self.freq = nn.Parameter(torch.empty(self.num_heads, self.num_pairs, 2))

    def initialize(self):
        log_min, log_max = math.log(ROPE_INIT_MIN), math.log(ROPE_INIT_MAX)
        with torch.no_grad():
            vals = torch.exp(torch.empty(self.num_heads, self.num_pairs, 2)
                             .uniform_(log_min, log_max))
            self.freq.copy_(vals * torch.tensor([1.0, -1.0])
                            .expand_as(vals).contiguous())
        return self

    @staticmethod
    def _rotate(x, cos, sin):
        """把 ``x`` 的相邻分量对按 ``(cos, sin)`` 旋转。"""
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos),
                           dim=-1).flatten(-2)

    def forward(self, x, pos):
        """x: ``(B, Hh, N, head_dim)``；``pos``: ``(B, N, 2)`` 整数，**``(行, 列)``**。

         ``freq[..., 0]`` 乘的是**列**，``freq[..., 1]`` 乘的是**行** ——
        与 ``pos`` 的 ``(行, 列)`` 顺序**相反**，这不是笔误。

        官方 ``desc.cpp`` 的 ``TransformerAttentionDesc::computeRopeCosSin``：

            float freqX = ropeFreqs[(h * numPairs + p) * 2 + 0];
            float freqY = ropeFreqs[(h * numPairs + p) * 2 + 1];
            ...
                float angle = (float)x * freqX + (float)y * freqY;

        即 **第 0 个频率配 x（列）、第 1 个配 y（行）**。而 ``desc.cpp`` 里紧邻的
        注释说「前 numPairsPerDim 对是 height、接着是 width」—— 那句描述的是
        **非learnable（固定 theta）分支**，其 ``emb = cat([y*freqs, x*freqs])``
        顺序与 learnable 分支**相反**。照那句注释写 learnable 分支就会写反。
        """
        b, _, n, d = x.shape
        if d != self.head_dim:
            raise ValueError(f'head_dim 不符：传入 {d}，本层 {self.head_dim}')
        pos = pos.to(device=x.device, dtype=x.dtype).reshape(b, n, 2)
        row = pos[:, None, :, 0:1]                     # y
        col = pos[:, None, :, 1:2]                     # x
        f = self.freq.to(x.dtype)                      # (Hh, pairs, 2)
        ang = (f[None, :, :, 0].unsqueeze(2) * col     # freqX * x
               + f[None, :, :, 1].unsqueeze(2) * row)  # freqY * y
        return self._rotate(x, ang.cos(), ang.sin())


class MHSA(nn.Module):
    """多头自注意力，``head_dim = dim / num_heads``（legacy，原样保留）。

    ``scale`` 由 ``_sdpa`` 透传给 SDPA（``q`` 不预乘）。

    **q/k/v 合成（训练侧优化）**：内部只存一个 ``qkv`` 权重（一次 GEMM），但
    ``state_dict()`` 仍以 ``q/k/v`` 三个键对外暴露。因此：
      - 旧 checkpoint（``attn.q/k/v.weight``）可直接 ``load_state_dict``；
      - ``katago_export.py`` 读的三个键不变，导出的 .bin.gz 与合成前**逐字节相同**；
      - ``named_parameters()`` 的键是 ``qkv``，``state_dict()`` 的键是 ``q/k/v``。
    """

    def __init__(self, dim, num_heads, attn_dropout=0.0):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f'dim {dim} 必须被 num_heads {num_heads} 整除'
                             f'（head_dim 要落在主流 kernel 的支持集 {{16,32,64}}）')
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.qkv = _ScaledLinear(self.dim, 3 * self.dim, bias=False)
        self.out = _ScaledLinear(self.dim, self.dim, bias=False)
        self.rope = RoPE2D(self.num_heads, self.head_dim)
        self.attn_dropout = float(attn_dropout)

    def initialize(self, scale=1.0, gain=GAIN_SILU):
        std = scale * gain / math.sqrt(self.dim)
        with torch.no_grad():
            for i, _name in enumerate(('q', 'k', 'v')):
                _trunc_normal_(self.qkv.weight[i * self.dim:(i + 1) * self.dim], std)
        self.out.initialize(scale=scale, gain=gain)
        self.rope.initialize()
        return self

    def _heads(self, t):
        """``(B,N,C)`` → ``(B,Hh,N,head_dim)``。"""
        b, n, _ = t.shape
        return t.reshape(b, n, self.num_heads, self.head_dim) \
                .permute(0, 2, 1, 3).contiguous()

    def forward(self, t, pos):
        """``t``: ``(B, N, C)`` token 序列；``pos``: ``(B, N, 2)`` 行列坐标。"""
        b, n, c = t.shape
        qkv = self.qkv(t)
        q = self._heads(qkv[..., :c])
        k = self._heads(qkv[..., c:2 * c])
        v = self._heads(qkv[..., 2 * c:])
        q = self.rope(q, pos)
        k = self.rope(k, pos)
        ctx = _sdpa(q, k, v, dropout_p=self.attn_dropout, scale=self.scale)
        return self.out(ctx.permute(0, 2, 1, 3).reshape(b, n, c))

    # ---- state_dict 兼容：内部 qkv，对外 q/k/v ---------------------------- #
    def _split_qkv(self, fused):
        """``(3*dim, dim)`` → 三个 ``(dim, dim)``（view，不拷贝）。"""
        d = self.dim
        return fused[:d], fused[d:2 * d], fused[2 * d:3 * d]

    def state_dict(self, *args, **kwargs):
        """对外吐字典时把 ``qkv.weight`` 展开成三个 ``q/k/v.weight``。

        ⚠ 两个坑，都是真机 Linux / torch 2.1.0 上踩出来的：
        1. **不能用** ``register_state_dict_post_hook``：torch ≥2.2 才有；
        2. **也不能只覆写** ``_save_to_state_dict``：``nn.Module.state_dict``
           先父模块再递归子模块，pop 不到键。
        只能在 ``state_dict()`` 这一层整体收口。
        """
        destination = super().state_dict(*args, **kwargs)
        prefix = kwargs.get('prefix')
        if prefix is None:
            prefix = args[1] if len(args) > 1 else ''
        key = prefix + 'qkv.weight'
        if key not in destination:
            return destination
        fused = destination.pop(key)
        for name, part in zip(('q', 'k', 'v'), self._split_qkv(fused)):
            destination[prefix + name + '.weight'] = part.detach().clone()
        return destination

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """反向：见到旧的 ``q/k/v`` 三键就拼回 ``qkv`` 再交父类加载。"""
        parts = [state_dict.get(prefix + n + '.weight') for n in ('q', 'k', 'v')]
        qkv_key = prefix + 'qkv.weight'
        if qkv_key not in state_dict and all(p is not None for p in parts):
            state_dict[qkv_key] = torch.cat([p.detach() for p in parts], dim=0)
            for n in ('q', 'k', 'v'):
                state_dict.pop(prefix + n + '.weight', None)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


# --------------------------------------------------------------------------- #
# 主网络：官方 b10c384h6nbttflrs 等构实现
# --------------------------------------------------------------------------- #
class NbtTfNet(nn.Module):
    """官方 b10c384h6nbttflrs 等构网络（V7：22 空间 + 19 全局特征）。

    - mask = spatial[:, 0:1]（官方 Model.forward 约定；board_mask 可显式覆盖）；
    - trunk 后 norm_trunkfinal → SiLU 两步（官方顺序）；
    - heads 在 `torch.autocast('cuda', enabled=False)` 内 fp32 调用（官方语义）；
    - `_load_from_state_dict` 在 prefix=='' 时先跑 `_migrate_state_dict_`，
      把旧 ckpt（inner.* 融合块 + fson 语义）**原地**翻译成官方键。
    """

    REQUIRES_GLOBAL_FEATURES = True

    def __init__(self, cfg=None, attn_dropout=None):
        super().__init__()
        self.cfg = dict(NBT_TF_CFG)
        if cfg:
            self.cfg.update(cfg)
        c = self.cfg
        self.in_channels = c['in_channels']
        self.global_channels = c['global_channels']
        self.trunk_channels = c['trunk_channels']
        self.board_size = c['board_size']
        # b10 官方 attention 无 dropout；此值仅为签名兼容保留
        self.attn_dropout = float(attn_dropout) if attn_dropout is not None \
            else float(c.get('attn_dropout', 0.0))

        self.conv_spatial = nn.Conv2d(self.in_channels, self.trunk_channels, 3,
                                      padding='same', bias=False)
        self.linear_global = nn.Linear(self.global_channels, self.trunk_channels,
                                       bias=False)

        config = dict(c)
        config.update({
            'norm_kind': 'fixup',
            'version': 17,
            'predict_q_values': False,
            'transformer_heads': c['num_heads'],
            'transformer_kv_heads': c['num_heads'],
            'transformer_ffn_channels': c['ffn_hidden'],
            'learnable_rope': True,
        })
        self._block_config = config

        self.blocks = nn.ModuleList()
        for i in range(c['num_blocks']):
            self.blocks.append(NestedBottleneckTransformerBlock(
                name=f'block{i + 1}',
                internal_length=c['num_inner_blocks'],
                c_main=self.trunk_channels,
                c_mid=c['nbt_mid'],
                config=config,
                activation='silu',
                pos_len=self.board_size,
                use_swiglu=True,
                use_rope=True,
            ))

        self.norm_trunkfinal = NormMask(self.trunk_channels, fixup_use_gamma=False)
        self.act_trunkfinal = nn.SiLU()
        self.policy_head = PolicyHead(self.trunk_channels, c['policy_channels'],
                                      c['gpool_channels'], config, 'silu')
        self.value_head = ValueHead(self.trunk_channels, c['value_channels'],
                                    c['value_hidden'], config, 'silu')

    def initialize(self):
        """官方 Model.initialize（model_pytorch.py:3656，fixup 分支）。"""
        init_weights(self.conv_spatial.weight, 'silu', 0.8)
        init_weights(self.linear_global.weight, 'silu', 0.6)
        fixup_scale = 1.0 / math.sqrt(len(self.blocks))   # 常数作用所有块
        for block in self.blocks:
            block.initialize(fixup_scale)
        self.policy_head.initialize()
        self.value_head.initialize()
        return self

    def forward(self, spatial, global_features, board_mask=None):
        b, _c, h, w = spatial.shape
        if board_mask is None:
            mask = spatial[:, 0:1]
        else:
            mask = board_mask.reshape(b, 1, h, w)
        mask_sum_hw = mask.sum(dim=(2, 3), keepdim=True)              # (B,1,1,1)

        x = self.conv_spatial(spatial) \
            + self.linear_global(global_features).unsqueeze(-1).unsqueeze(-1)
        for block in self.blocks:
            x = x + block(x, mask=mask)
        x = self.norm_trunkfinal(x, mask=mask)
        x = self.act_trunkfinal(x)

        with torch.autocast('cuda', enabled=False):
            xf = x.float()
            mf = mask.float()
            msum = mask_sum_hw.float()
            policy_logits = self.policy_head(xf, mf, msum, 0.0)
            vout = self.value_head(xf, mf, msum, 0.0, global_features.float())
        vout = dict(vout)
        vout['policy_logits'] = policy_logits
        return vout

    def ownership(self, out):
        return torch.tanh(out['ownership_pretanh'])

    # ------------------------------------------------------------------ #
    # 旧 ckpt → 官方键迁移
    # ------------------------------------------------------------------ #
    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        if prefix == '':
            self._migrate_state_dict_(state_dict)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def _migrate_state_dict_(self, sd):
        """旧 ckpt（inner.* 融合块 + fson 语义）→ 官方键名，**原地**改写 sd。

        torch 会把**同一个 dict 对象**依次传给所有子模块的
        `_load_from_state_dict`，所以在根上一次性完成全部翻译，子模块拿到的
        就是官方键。被消费的旧键一律 pop（不留 unexpected）；无官方对应的键
        DROP 并打印报告（fson 的 γ 乘子、旧 6 头 value scores 等）。

        预期结果：missing 仅 4 键 = value_head.linear_miscvaluehead.{weight,bias}
        + value_head.linear_moremiscvaluehead.{weight,bias}（1,746 参数新初始化），
        unexpected = 0。
        """
        official = set(dict(self.named_parameters()).keys()) \
            | set(dict(self.named_buffers()).keys())

        def reshape4(t):
            return t.reshape(1, -1, 1, 1)

        dropped = []
        n_moved = 0

        def move(old, new, fn=None):
            nonlocal n_moved
            if old in sd:
                v = sd.pop(old)
                sd[new] = fn(v) if fn is not None else v
                n_moved += 1
                return True
            return False

        def drop(old, why):
            if old in sd:
                sd.pop(old)
                dropped.append(f'{old} —— {why}')

        # 1) 输入层
        move('stem.weight', 'conv_spatial.weight')
        move('global_fc.weight', 'linear_global.weight')
        # 2) trunkfinal：官方 fixup 无 gamma（fson 乘子语义无对应，DROP）
        move('norm_trunkfinal.beta', 'norm_trunkfinal.beta', reshape4)
        drop('norm_trunkfinal.gamma', '官方 trunkfinal 无 gamma（fson 乘子）')
        # 3) blocks
        for key in [k for k in list(sd.keys()) if k.startswith('blocks.')]:
            m = re.match(r'blocks\.(\d+)\.(.*)', key)
            if m is None:
                continue
            n, rest = m.group(1), m.group(2)
            # 官方布局键（新训练的 checkpoint）原样保留，不做任何翻译。
            if rest.startswith(('blockstack.', 'normactconvp.', 'normactconvq.')):
                continue
            if rest.startswith('normact.'):
                if rest == 'normact.beta':
                    move(key, f'blocks.{n}.normactconvp.norm.beta', reshape4)
                else:  # normact.gamma
                    drop(key, '官方 normactconvp 无 gamma（fson 乘子）')
            elif rest == 'conv_p.weight':
                move(key, f'blocks.{n}.normactconvp.conv.weight')
            elif rest == 'conv_q.weight':
                move(key, f'blocks.{n}.normactconvq.conv.weight')
            elif rest.startswith('normact_mid.'):
                if rest == 'normact_mid.beta':
                    move(key, f'blocks.{n}.normactconvq.norm.beta', reshape4)
                else:  # normact_mid.gamma：fson 乘子 γ → 官方 1+γ ⇒ γ_off = γ−1
                    move(key, f'blocks.{n}.normactconvq.norm.gamma',
                         lambda t: ((t.float() - 1.0).to(t.dtype)).reshape(1, -1, 1, 1))
            elif rest.startswith('inner.'):
                mm = re.match(r'inner\.(\d+)\.(.*)', rest)
                if mm is None:
                    drop(key, '未知 inner 子键')
                    continue
                j, sub = int(mm.group(1)), mm.group(2)
                base = f'blocks.{n}.blockstack'
                if sub.startswith('attn.'):
                    sub2 = sub[len('attn.'):]
                    if sub2.startswith('rope.'):
                        # 旧 freq0·col+freq1·row == 官方约定（轴序一致，直接搬）
                        move(key, f'{base}.{2 * j}.rope_freqs')
                    elif sub2 in ('q.weight', 'k.weight', 'v.weight', 'out.weight'):
                        name = sub2.split('.')[0]
                        move(key, f'{base}.{2 * j}.{name}_proj.weight')
                    else:
                        drop(key, '未知 attn 子键')
                elif sub == 'norm_attn.weight':
                    move(key, f'{base}.{2 * j}.norm1.weight')
                elif sub == 'norm_ffn.weight':
                    move(key, f'{base}.{2 * j + 1}.norm.weight')
                elif sub.startswith('ffn.'):
                    sub2 = sub[len('ffn.'):]
                    tgt = {'up.weight': 'ffn_linear1.weight',
                           'gate.weight': 'ffn_linear_gate.weight',
                           'down.weight': 'ffn_linear2.weight'}.get(sub2)
                    if tgt is not None:
                        move(key, f'{base}.{2 * j + 1}.{tgt}')
                    else:
                        drop(key, '未知 ffn 子键')
                else:
                    drop(key, '未知 inner 子键')
            else:
                drop(key, '未知 block 子键')
        # 4) policy_head（9 键 1:1 换名）
        move('policy_head.conv.weight', 'policy_head.conv1p.weight')
        move('policy_head.conv_g.weight', 'policy_head.conv1g.weight')
        move('policy_head.normact_g.beta', 'policy_head.biasg.beta', reshape4)
        move('policy_head.fuse.weight', 'policy_head.linear_g.weight')
        move('policy_head.pass_fc1.weight', 'policy_head.linear_pass.weight')
        move('policy_head.pass_fc1.bias', 'policy_head.linear_pass.bias')
        move('policy_head.pass_fc2.weight', 'policy_head.linear_pass2.weight')
        move('policy_head.normact.beta', 'policy_head.bias2.beta', reshape4)
        move('policy_head.out.weight', 'policy_head.conv2p.weight')
        # 5) value_head
        move('value_head.conv.weight', 'value_head.conv1.weight')
        move('value_head.normact.beta', 'value_head.bias1.beta', reshape4)
        move('value_head.fc.weight', 'value_head.linear2.weight')
        move('value_head.fc.bias', 'value_head.linear2.bias')
        move('value_head.outcome.weight', 'value_head.linear_valuehead.weight')
        move('value_head.outcome.bias', 'value_head.linear_valuehead.bias')
        move('value_head.ownership.weight', 'value_head.conv_ownership.weight')
        move('value_head.scoring.weight', 'value_head.conv_scoring.weight')
        move('value_head.futurepos.weight', 'value_head.conv_futurepos.weight')
        move('value_head.seki.weight', 'value_head.conv_seki.weight')
        drop('value_head.scores.weight', '旧 6 头输出，官方为 misc(10)+moremisc(8)，无对应')
        drop('value_head.scores.bias', '旧 6 头输出，官方为 misc(10)+moremisc(8)，无对应')
        # 6) scorebelief_head → 并入 value_head
        move('scorebelief_head.fc_pooled.weight', 'value_head.linear_s2.weight')
        move('scorebelief_head.fc_pooled.bias', 'value_head.linear_s2.bias')
        move('scorebelief_head.fc_coord.weight', 'value_head.linear_s2off.weight')
        move('scorebelief_head.fc_parity.weight', 'value_head.linear_s2par.weight')
        move('scorebelief_head.fc_comp.weight', 'value_head.linear_s3.weight')
        move('scorebelief_head.fc_comp.bias', 'value_head.linear_s3.bias')
        move('scorebelief_head.fc_mix.weight', 'value_head.linear_smix.weight')
        move('scorebelief_head.fc_mix.bias', 'value_head.linear_smix.bias')
        drop('scorebelief_head.bin_coord', '官方为非持久 buffer，forward 自算')
        drop('scorebelief_head.bin_parity', '官方为非持久 buffer，forward 自算')
        # 7) 其他
        drop('_pos_grid', '官方在 forward 内由 arange 计算位置')
        # 8) 兜底：任何剩余的非官方键一律 DROP（含已官方化 ckpt 的杂物）
        for key in [k for k in list(sd.keys()) if k not in official]:
            dropped.append(f'{key} —— 无官方对应')
            sd.pop(key)

        # 官方新增的头（旧 ckpt 无）——用模块自身初始化值填充，避免 strict 加载报 missing
        for k in ['value_head.linear_miscvaluehead.weight',
                  'value_head.linear_miscvaluehead.bias',
                  'value_head.linear_moremiscvaluehead.weight',
                  'value_head.linear_moremiscvaluehead.bias']:
            if k not in sd:
                try:
                    p = dict(self.named_parameters())[k]
                    sd[k] = p.detach().clone()
                except Exception:
                    pass

        if n_moved or dropped:
            print(f'[katago_v7] 旧 checkpoint 迁移：改写 {n_moved} 键、'
                  f'丢弃 {len(dropped)} 键：')
            for line in dropped:
                print(f'[katago_v7]   drop: {line}')


def build_katago_v7_net(*, board_size=19, attn_dropout=None, cfg=None):
    """构建官方 b10c384h6nbttflrs 等构网络并做官方 initialize。

    - `attn_dropout` 仅为签名兼容保留（b10 官方 attention 无 dropout）；
    - `board_size` 改变 score-belief bin 数与 rope pos_len，参数量不变；
    - `cfg` 覆盖 NBT_TF_CFG 的键（仅供测试/实验）；
    - 注意 scripts/train_sft.py 有自己的同名 wrapper（返回 (model, cfg) 元组）。
    """
    c = dict(cfg or {})
    c.setdefault('board_size', int(board_size))
    net = NbtTfNet(cfg=c, attn_dropout=attn_dropout)
    return net.initialize()
