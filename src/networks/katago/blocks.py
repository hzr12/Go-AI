"""官方 fixup 归一化三明治（`NormMask`/`NormActConv`）、官方 transformer 内块
（attention / SwiGLU ffn）与 NBT 容器块（`NestedBottleneckTransformerBlock`，
含旧名别名 `Nbt2TransformerBlock`）。"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.networks.backbone import RMSNorm

from src.networks.katago.core import ROPE_INIT_MAX, ROPE_INIT_MIN, init_weights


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


class RMSNormMaskSpatial(nn.Module):
    """官方 `RMSNormMask(spatial=True)`（model_pytorch.py:204-278）的空间分支。

    数学（官方逐字）::

        mean_sq = Σ(x²·mask) / (c_in·mask_sum + eps)      # 每样本一个标量
        rms     = sqrt(mean_sq + eps)
        out     = x / rms
        return  (out·gamma.view(1,-1,1,1) + beta.view(1,-1,1,1)) · mask

    官方 released `b10c384h6nbttflrs` 的 trunk final 正是这一层（.bin 里
    `trunkNormKind=1` + spatial RMSNormDesc，gamma/beta 均已训练）。参数形状
    与官方一致为一维 `(c_in,)`，`state_dict` 键 = `gamma` / `beta`（官方键）。
    eps 固定 1e-6（官方 RMSNormMask 硬编码）。
    """

    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.c_in = int(channels)
        self.eps = float(eps)
        self.gamma = nn.Parameter(torch.ones(self.c_in))
        self.beta = nn.Parameter(torch.zeros(self.c_in))

    def forward(self, x, mask=None, mask_sum_hw=None):
        n, c, h, w = x.shape
        if mask is None:
            mask = torch.ones_like(x[:, :1])
            mask_sum_hw = mask.new_full((n, 1, 1, 1), float(h * w))
        if mask_sum_hw is None:
            mask_sum_hw = mask.float().sum(dim=(2, 3), keepdim=True)
        xf = x.float()
        mean_sq = (xf * xf * mask.float()).sum(dim=(1, 2, 3), keepdim=True) \
            / (self.c_in * mask_sum_hw.float() + self.eps)
        rms = torch.sqrt(mean_sq + self.eps)
        out = xf / rms
        out = out * self.gamma.view(1, -1, 1, 1) + self.beta.view(1, -1, 1, 1)
        return (out * mask.float()).to(x.dtype)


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
        旧 inner.* 实现的 forward 代码同此——迁移 rope_freqs 无需轴交换。）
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
                 pos_len, use_swiglu=True, use_rope=True,
                 normactconvp_fixup_gamma=False):
        super().__init__()
        if not use_swiglu:
            raise ValueError('b10c384h6nbttflrs 固定 use_swiglu=True')
        self.name = name
        self.internal_length = int(internal_length)
        # p 侧 gamma：官方 released_{b10} 的 pre-BN 带真实逐通道 scale（fixup
        # 训练态无 gamma，但**等构再训练/官方等效表示**要求 γ_p 可承载那组
        # scale —— gamma_weight_decay_center_1 约定 forward = x·(γ+1)+β，
        # γ 初始化 0 = 恒等）。默认 False 保持与旧 checkpoint 逐键兼容。
        self.normactconvp = NormActConv(c_main, c_mid, activation,
                                        fixup_use_gamma=bool(normactconvp_fixup_gamma))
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
        # p 侧 γ（若启用）：官方 γ_gwdc1 约定 = 初始 0（恒等），权重衰减不拉走；
        # forward 语义 = x·(γ+1)+β。q 侧 γ 已由 NormMask(fixup_use_gamma=True)
        # 置 0，无需再动。
        if self.normactconvp.norm.fixup_use_gamma:
            nn.init.zeros_(self.normactconvp.norm.gamma)

    def forward(self, x, mask=None, **_ignored):
        out = self.normactconvp(x, mask=mask)
        for block in self.blockstack:
            out = out + block(out, mask=mask)
        out = self.normactconvq(out, mask=mask)
        return out


#: 旧名别名（tests/test_rmsnorm_fp16_overflow 等引用；签名已随官方结构更新）
Nbt2TransformerBlock = NestedBottleneckTransformerBlock
