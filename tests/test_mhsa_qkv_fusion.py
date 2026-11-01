"""官方 blockstack 注意力：q/k/v/out_proj 分离投影，全网无融合 qkv

背景
----
官方 b10c384h6nbttflrs 的注意力只存在于 ``TransformerAttentionBlock``：
q/k/v/out_proj 四个独立 ``Linear``（全部 bias=False）+ 块内自足的
``rope_freqs`` 参数。HEAD 时代训练侧的融合 qkv（单个 ``Linear(3d, d)``
一次 GEMM）实现已从 src/networks/katago_v7.py 删除。

本文件钉住官方结构的三条契约（破坏任何一条，症状都是「导出 .bin 缺键 /
引擎加载失败」这类离现场很远的故障）：

  1. 全网 ``state_dict()`` / ``named_parameters()`` 不含任何 ``qkv`` 键；
  2. 每个内层注意力块恰有 4 个投影矩阵 —— 键形
     ``blocks.N.blockstack.{2i}.{q,k,v,out}_proj.weight``，共
     10 block × 2 inner × 4 = 80 个；奇数位是 FFN 块（SwiGLU 三 Linear）；
  3. 参数总量不变：``NBT_TF_CFG['params_total']`` = 10,576,501。
"""

import torch

from src.networks.backbone import RMSNorm
from src.networks.katago_v7 import (
    NBT_TF_CFG,
    TransformerAttentionBlock,
    TransformerFFNBlock,
    build_katago_v7_net,
)

N_BLOCKS = NBT_TF_CFG['num_blocks']        # 10
INNER = NBT_TF_CFG['num_inner_blocks']     # 2


# --------------------------------------------------------------------------- #
# 1. 全网无融合 qkv
# --------------------------------------------------------------------------- #
def test_no_fused_qkv_anywhere():
    """state_dict 与 named_parameters 一律无 qkv 键（融合 qkv 已删除）。"""
    net = build_katago_v7_net()
    assert not [k for k in net.state_dict() if 'qkv' in k]
    assert not [n for n, _ in net.named_parameters() if 'qkv' in n]


# --------------------------------------------------------------------------- #
# 2. 官方布局：偶数位 attn（4 投影）、奇数位 ffn（SwiGLU）
# --------------------------------------------------------------------------- #
def test_every_inner_attention_has_four_split_projections():
    """每内层注意力块 4 个投影矩阵；总数 = N_BLOCKS × INNER × 4 = 80。"""
    net = build_katago_v7_net()
    sd = net.state_dict()

    proj = [k for k in sd
            if any(k.endswith('.%s_proj.weight' % p)
                   for p in ('q', 'k', 'v', 'out'))]
    assert len(proj) == N_BLOCKS * INNER * 4, len(proj)
    assert len(proj) == 80, len(proj)

    for n in range(N_BLOCKS):
        for j in range(INNER):
            attn_i, ffn_i = 2 * j, 2 * j + 1
            for p in ('q', 'k', 'v', 'out'):
                key = 'blocks.%d.blockstack.%d.%s_proj.weight' % (n, attn_i, p)
                assert key in sd, key
            for ffn_key in ('ffn_linear1.weight', 'ffn_linear_gate.weight',
                            'ffn_linear2.weight', 'norm.weight'):
                key = 'blocks.%d.blockstack.%d.%s' % (n, ffn_i, ffn_key)
                assert key in sd, key


def test_attention_block_shapes():
    """q/k/v/out_proj 形状 = 官方 b10：6 头 × q_head_dim 32（192/6=32）。"""
    net = build_katago_v7_net()
    stack = net.blocks[0].blockstack
    assert isinstance(stack[0], TransformerAttentionBlock)
    assert isinstance(stack[1], TransformerFFNBlock)
    attn = stack[0]
    assert (attn.num_heads, attn.kv_heads) == (6, 6)
    assert attn.q_head_dim == attn.value_head_dim == 32

    c_mid = NBT_TF_CFG['nbt_mid']              # 192
    assert attn.q_proj.in_features == attn.k_proj.in_features == c_mid
    assert attn.q_proj.out_features == attn.k_proj.out_features == 6 * 32
    assert attn.v_proj.out_features == attn.out_proj.in_features == 6 * 32
    assert attn.out_proj.out_features == c_mid
    for proj in (attn.q_proj, attn.k_proj, attn.v_proj, attn.out_proj):
        assert proj.bias is None, '官方投影全部 bias=False'
    assert isinstance(attn.norm1, RMSNorm)
    assert attn.rope_freqs.shape == (6, 16, 2)


# --------------------------------------------------------------------------- #
# 3. 参数量锚点 + state_dict 可回载（resume 依赖）
# --------------------------------------------------------------------------- #
def test_param_total_anchor_unchanged():
    """参数总量 = 官方 b10c384h6nbttflrs 锚点 10,576,501。"""
    net = build_katago_v7_net()
    n = sum(p.numel() for p in net.parameters())
    assert n == NBT_TF_CFG['params_total'], \
        '%d != %d' % (n, NBT_TF_CFG['params_total'])


def test_state_dict_roundtrip_strict():
    """state_dict 克隆 → 全新网 strict=True 加载，逐位一致。"""
    src = build_katago_v7_net()
    clone = {k: (v.clone() if torch.is_tensor(v) else v)
             for k, v in src.state_dict().items()}
    dst = build_katago_v7_net()
    dst.load_state_dict(clone, strict=True)
    out = dst.state_dict()
    for k, v in clone.items():
        assert torch.equal(out[k], v), k


# --------------------------------------------------------------------------- #
# 4. 训练信号流进全部投影与 rope_freqs（模块级小输入）
# --------------------------------------------------------------------------- #
def test_gradients_reach_every_projection():
    """q/k/v/out_proj + rope_freqs + norm1 必须都拿到非零梯度。"""
    torch.manual_seed(0)
    attn = TransformerAttentionBlock(
        'grad_probe', NBT_TF_CFG['nbt_mid'], {'learnable_rope': True}, 'silu',
        pos_len=3, num_heads=6, kv_heads=6, q_head_dim=32, value_head_dim=32)
    x = torch.randn(2, NBT_TF_CFG['nbt_mid'], 3, 3)
    mask = torch.ones(2, 1, 3, 3)
    attn(x, mask=mask).pow(2).mean().backward()

    for proj in (attn.q_proj, attn.k_proj, attn.v_proj, attn.out_proj):
        assert proj.weight.grad is not None, proj
        assert proj.weight.grad.abs().sum().item() > 0, proj
    assert attn.rope_freqs.grad is not None
    assert attn.rope_freqs.grad.abs().sum().item() > 0
    assert attn.norm1.weight.grad is not None
    assert attn.norm1.weight.grad.abs().sum().item() > 0
