"""官方 TransformerAttentionBlock：SDPA scale = 1/√q_head_dim 恰好施加一次

背景（2026-10-03 parity 排查）
--------------------------------
用官方 b10c384 权重逐位对拍时，V7 的 value 输出与 KataGo 引擎差约 300 倍，
根因是注意力的 scale 被施加了**两次**（q 预乘 1/√head_dim，SDPA 内部再乘
一次 ⇒ logits 小 √head_dim 倍，softmax 被压平）。

现在的官方实现（src/networks/katago_v7.py ``TransformerAttentionBlock.forward``）
把 scale 以 ``scale=1.0 / math.sqrt(q_head_dim)`` 一次性传给
``F.scaled_dot_product_attention``，调用侧不预乘。本文件用手写 reference
attention（softmax(QKᵀ/√q_head_dim) + V；RMSNorm / 2D-RoPE / −inf 键屏蔽
全部现场独立重推导，只复用模块权重）对拍钉死这条不变量：

  1. 无 mask：模块输出 == 手写 reference（fp32，容差 1e-4）；
  2. 部分 off-board mask：加性 −inf 键屏蔽路径同判；
  3. 反向对照：scale 施加两次的「错误参考」必须**不**相等 ——
     「恰好一次」不是碰巧。

小输入即可：board 3×3、c_mid=192、6 头 ⇒ q_head_dim = 192/6 = 32。
"""
import math
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.networks.katago_v7 import TransformerAttentionBlock  # noqa: E402

B, C, BOARD = 2, 192, 3
HEADS, HEAD_DIM = 6, 32          # c_mid 192 / 6 头 = q_head_dim 32
SCALE = 1.0 / math.sqrt(HEAD_DIM)


def _block():
    torch.manual_seed(7)
    return TransformerAttentionBlock(
        'sdpa_probe', C, {'learnable_rope': True}, 'silu',
        pos_len=BOARD, num_heads=HEADS, kv_heads=HEADS,
        q_head_dim=HEAD_DIM, value_head_dim=HEAD_DIM).eval()


def _inputs(mask_holes=()):
    g = torch.Generator().manual_seed(1234)
    x = torch.randn(B, C, BOARD, BOARD, generator=g)
    mask = torch.ones(B, 1, BOARD, BOARD)
    for b, r, c in mask_holes:
        mask[b, 0, r, c] = 0.0
    return x, mask


def _reference(block, x, mask, extra_scale=1.0):
    """手写 reference attention：独立重推导 norm/rope/投影/scale/softmax。

    只复用模块的**权重**（q/k/v/out_proj、norm1.weight、rope_freqs），
    数学现场重写 —— 否则就验不住 forward 本身。
    """
    b, c, h, w = x.shape
    s = h * w
    x2 = x.reshape(b, c, s).permute(0, 2, 1)                       # (B,S,C)
    rms = (x2.pow(2).mean(-1, keepdim=True) + block.norm1.eps).rsqrt()
    xn = x2 * rms * block.norm1.weight
    q = block.q_proj(xn).view(b, s, HEADS, HEAD_DIM)
    k = block.k_proj(xn).view(b, s, HEADS, HEAD_DIM)
    v = block.v_proj(xn).view(b, s, HEADS, HEAD_DIM)

    # 2D RoPE：angles = col·freq[...,0] + row·freq[...,1]，旋转对 (2j, 2j+1)
    freqs = block.rope_freqs.float()                               # (H,P,2)
    idx = torch.arange(s, dtype=torch.float32)
    col = (idx % BOARD).view(-1, 1, 1)                             # x
    row = torch.div(idx, BOARD, rounding_mode='floor').view(-1, 1, 1)  # y
    ang = col * freqs[None, :, :, 0] + row * freqs[None, :, :, 1]  # (S,H,P)
    cos, sin = ang.cos()[None], ang.sin()[None]                    # (1,S,H,P)

    def rope(t):
        t0, t1 = t[..., 0::2], t[..., 1::2]
        return torch.stack((t0 * cos - t1 * sin, t0 * sin + t1 * cos),
                           dim=-1).flatten(-2)

    q = rope(q).permute(0, 2, 1, 3)                                # (B,H,S,D)
    k = rope(k).permute(0, 2, 1, 3)
    v = v.permute(0, 2, 1, 3)

    logits = q @ k.transpose(-2, -1)
    if mask is not None:
        logits = logits.masked_fill(mask.reshape(b, 1, 1, s) == 0,
                                    float('-inf'))
    attn = (logits * (SCALE * extra_scale)).softmax(dim=-1)
    ctx = attn @ v                                                 # (B,H,S,D)
    ctx = ctx.permute(0, 2, 1, 3).reshape(b, s, HEADS * HEAD_DIM)
    return block.out_proj(ctx).permute(0, 2, 1).reshape(b, c, h, w)


def test_sdpa_matches_reference_attention_fp32():
    """无 mask：SDPA(scale=1/√32) 与手写 reference 一致（fp32，容差 1e-4）。"""
    block, (x, _mask) = _block(), _inputs()
    with torch.no_grad():
        got = block(x)
        ref = _reference(block, x, None)
    assert got.shape == ref.shape == (B, C, BOARD, BOARD)
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)


def test_sdpa_matches_reference_with_offboard_mask():
    """部分 off-board：加性 −inf 键屏蔽与 reference 的 masked_fill 同判。"""
    holes = ((0, 0, 0), (0, 2, 2), (1, 1, 1))
    block, (x, mask) = _block(), _inputs(holes)
    assert bool((mask == 0).any()), '前提：mask 确实挖了洞'
    with torch.no_grad():
        got = block(x, mask=mask)
        ref = _reference(block, x, mask)
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)


def test_scale_is_applied_exactly_once():
    """反向对照：scale 施加两次的错误参考必须与真实输出**不**一致。"""
    block, (x, _mask) = _block(), _inputs()
    with torch.no_grad():
        got = block(x)
        once = _reference(block, x, None, extra_scale=1.0)
        twice = _reference(block, x, None, extra_scale=SCALE)
    torch.testing.assert_close(got, once, rtol=1e-4, atol=1e-4)
    assert not torch.allclose(got, twice, rtol=1e-2, atol=1e-2), \
        '1/√q_head_dim 疑似被施加了两次'
