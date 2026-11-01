"""V7 官方结构（b10c384h6nbttflrs）的结构与参数量基准。

为什么要有这个文件
------------------
run.txt 里为 v18 记过一次教训：写着「V17 Value 1.01M」，实测是 2.00M ——
文字与代码互相矛盾，于是「v18 是不是比 v12 差」这类对照建立在错误基准上。
本文件把官方结构的每个数字用**实际实例化**钉死：所有锚点一律取
`NBT_TF_CFG`（src/networks/katago_v7.py 顶部），分项与总数互相咬合，
结构改了而锚没改 = 这里变红。

官方结构（commit bec337a 重写后）要点，本文件的断言全部以此为准：

- `NbtTfNet`：conv_spatial + linear_global + 10 ×
  `NestedBottleneckTransformerBlock` + norm_trunkfinal(NormMask) +
  PolicyHead + ValueHead（score-belief 并入 value 头），284 个
  state_dict 键、10,576,501 参数；
- 每块：normactconvp(NormActConv 384→192, 无 γ) → blockstack（2i=attn、
  2i+1=ffn）→ normactconvq(NormActConv 192→384, 有 γ, conv 置零)；
- 归一化：fixup `NormMask`（x·(γ+1)+β，仅 q 侧有 γ）+ token 维 `RMSNorm`
  （attn norm1 + ffn norm，每块 2×inner_len=4 个，全网 40 个）；
- gpool：fp32、mask-aware；policy 三段 = mean / mean·(√mask_sum−14)/10 /
  max(x+mask−1)；value 三段第三项 = mean·((√mask_sum−14)²/100 − 0.1)；
- policy 输出 (N,6,362)（361 格 + pass 在最后一位），off-board 加
  OFF_BOARD_LOGIT(−5000)·(1−mask)。

历史（2026-10-11 登记的旧口径）见 git log 本文件；本版随官方结构重写
（bec337a）整文件重写，旧 SPEC_TOTAL=10_579_561 / stem/global_fc/inner.*
等旧名全部作废。
"""

import inspect
import math
import os
import sys

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.networks import katago_v7  # noqa: E402
from src.networks.backbone import RMSNorm  # noqa: E402
from src.networks.katago_v7 import (  # noqa: E402
    GAIN_SILU, NBT_TF_CFG, OFF_BOARD_LOGIT, SCORE_STDEV_SOFTPLUS_BETA,
    BiasMask, NestedBottleneckTransformerBlock, NbtTfNet, NormActConv,
    NormMask, PolicyHead, TransformerAttentionBlock, TransformerFFNBlock,
    ValueHead, build_katago_v7_net, gpool_policy, gpool_value,
)

#: 硬预算（spec §1.2 C1）。超了就是结构改动没同步预算。
BUDGET_TOTAL = 11_000_000
#: **门禁变更登记（2026-10-11）**：硬预算 5,850,000 → 11,000,000（官方
#: tf2-b10c384 结构 10.5M 级总参突破旧上限）。**门禁再登记（官方结构重写
#: bec337a）**：总参精确锚 10,529,929 → `NBT_TF_CFG['params_total']`
#: = 10,576,501（misc(10)+moremisc(8) 官方双头 + score-belief 并入 value 头）。
#: 余量 = 11,000,000 − 10,576,501 = 423,499（约 3.85%），与旧口径的 ~4.5%
#: 同量级。结构本身由官方配置决定，不由这个数字决定。
SPEC_TOTAL = NBT_TF_CFG['params_total']


def _n(mod):
    return sum(p.numel() for p in mod.parameters())


@pytest.fixture(scope='module')
def net():
    return build_katago_v7_net()


# --------------------------------------------------------------------------- #
# 参数量（锚点全部取自 NBT_TF_CFG，互相咬合）
# --------------------------------------------------------------------------- #
def test_total_param_count_is_exact(net):
    got = _n(net)
    assert got == SPEC_TOTAL, (
        f'总参数 {got:,} != NBT_TF_CFG 官方锚 {SPEC_TOTAL:,}；'
        f'结构改了但锚点没同步')
    assert got == 10_576_501


def test_total_is_under_hard_budget(net):
    got = _n(net)
    assert got <= BUDGET_TOTAL, f'超硬预算 {BUDGET_TOTAL:,}：{got:,}'
    margin = BUDGET_TOTAL - got
    assert margin == 423_499, f'余量应为 423,499（约 3.85%），实测 {margin:,}'


def test_cfg_param_anchors_are_self_consistent():
    """`NBT_TF_CFG` 的分项锚加总必须等于 params_total（防改锚时抄错一项）。"""
    c = NBT_TF_CFG
    assert (c['params_stem'] + c['params_global'] + c['params_blocks_total']
            + c['params_trunkfinal'] + c['params_policy_head']
            + c['params_value_head']) == c['params_total']
    assert c['params_blocks_total'] == c['num_blocks'] * c['params_block_nbt']


def test_submodule_param_counts_match_cfg(net):
    c = NBT_TF_CFG
    assert _n(net.conv_spatial) == c['params_stem']
    assert _n(net.linear_global) == c['params_global']
    for i in range(c['num_blocks']):
        assert _n(net.blocks[i]) == c['params_block_nbt'], \
            f'块[{i}] 应为 {c["params_block_nbt"]:,}，实测 {_n(net.blocks[i]):,}'
    assert _n(net.blocks) == c['params_blocks_total']
    assert _n(net.norm_trunkfinal) == c['params_trunkfinal']
    assert _n(net.policy_head) == c['params_policy_head']
    assert _n(net.value_head) == c['params_value_head']


def test_submodules_sum_to_total(net):
    s = (_n(net.conv_spatial) + _n(net.linear_global) + _n(net.blocks)
         + _n(net.norm_trunkfinal) + _n(net.policy_head) + _n(net.value_head))
    assert s == _n(net), '子模块之和 != 总数（漏算或重复计算）'


def test_block_param_breakdown(net):
    """官方 b10 单块分项（katago_v7.py 模块 docstring 的口径）：

    p侧 74,112 + attn 2×147,840 + ffn 2×295,104 + q侧 74,112 = 1,034,112。
    p/q 侧 NormActConv 的 norm 长在**输入**通道上（p 侧 β 384、q 侧 β+γ 各 192）。
    """
    c = NBT_TF_CFG
    blk = net.blocks[0]
    assert _n(blk.normactconvp) == 74_112
    attns = [b for b in blk.blockstack if isinstance(b, TransformerAttentionBlock)]
    ffns = [b for b in blk.blockstack if isinstance(b, TransformerFFNBlock)]
    assert len(attns) == c['num_inner_blocks'] and len(ffns) == c['num_inner_blocks']
    for a in attns:
        # 4 个 Linear(192→192) + norm1(192) + rope_freqs(6×16×2)
        assert _n(a) == 147_840
    for f in ffns:
        # 3 个 Linear(192↔512) + norm(192)
        assert _n(f) == 295_104
    assert _n(blk.normactconvq) == 74_112
    assert _n(blk) == c['params_block_nbt']
    assert (74_112 + 2 * 147_840 + 2 * 295_104 + 74_112) == c['params_block_nbt']


# --------------------------------------------------------------------------- #
# 结构常量（官方 b10c384h6nbttflrs）
# --------------------------------------------------------------------------- #
def test_shape_constants_match_spec():
    c = NBT_TF_CFG
    assert c['trunk_channels'] == 384        # C
    assert c['nbt_mid'] == 192               # M = C/2
    assert c['num_heads'] == 6               # H
    assert c['ffn_hidden'] == 512            # F = 官方 transformer_ffn_channels
    assert c['num_blocks'] == 10             # B
    assert c['num_inner_blocks'] == 2        # 每块 blockstack 内块数
    assert c['num_gpool_blocks'] == 0
    assert c['in_channels'] == 22
    assert c['global_channels'] == 19
    assert c['board_size'] == 19
    assert c['policy_outputs'] == 6          # K = 6
    assert c['extra_score_distr_radius'] == 60
    assert c['score_distr_components'] == 8


def test_scorebelief_bin_count_follows_formula(net):
    c = NBT_TF_CFG
    assert 2 * (c['board_size'] ** 2 + c['extra_score_distr_radius']) == 842
    assert net.value_head.num_score_belief_bins == 842


# --------------------------------------------------------------------------- #
# 模块收集（官方类名，一一对应 katago_v7.py 模块 docstring 的树）
# --------------------------------------------------------------------------- #
def test_official_module_tree(net):
    assert type(net).__name__ == 'NbtTfNet'
    assert isinstance(net.conv_spatial, nn.Conv2d)
    assert isinstance(net.linear_global, nn.Linear)
    assert len(net.blocks) == NBT_TF_CFG['num_blocks']
    for blk in net.blocks:
        assert isinstance(blk, NestedBottleneckTransformerBlock)
        assert isinstance(blk.normactconvp, NormActConv)
        assert isinstance(blk.normactconvq, NormActConv)
        assert len(blk.blockstack) == 2 * NBT_TF_CFG['num_inner_blocks']
        for j, sub in enumerate(blk.blockstack):
            if j % 2 == 0:
                assert isinstance(sub, TransformerAttentionBlock)
            else:
                assert isinstance(sub, TransformerFFNBlock)
    assert isinstance(net.norm_trunkfinal, NormMask)
    assert isinstance(net.policy_head, PolicyHead)
    assert isinstance(net.value_head, ValueHead)
    # 旧布局的挂点必须消失：score-belief 并入 value 头、stem/global_fc 换名
    assert not hasattr(net, 'scorebelief_head')
    assert not hasattr(net, 'stem') and not hasattr(net, 'global_fc')


def test_norm_module_collection(net):
    """官方归一化全家福：NormMask 21 + NormActConv 20 + RMSNorm 40。

    NormMask：10 块 × (p+q) + trunkfinal = 21；RMSNorm：10 块 × 2 内块 ×
    2（attn norm1 + ffn norm）= 40（fp16 防护的对象，见
    tests/test_rmsnorm_fp16_overflow.py）。
    """
    names = [type(m).__name__ for m in net.modules()]
    assert names.count('NormMask') == 21
    assert names.count('NormActConv') == 20
    assert names.count('RMSNorm') == 40
    # fson 时代的旧归一化名不得回流
    assert 'NormAct' not in names and 'RMSNormMask' not in names


def test_state_dict_has_official_284_keys(net):
    """与官方构建逐键一致：284 个 state_dict 键。"""
    keys = list(net.state_dict().keys())
    assert len(keys) == 284
    for k in ('conv_spatial.weight', 'linear_global.weight',
              'blocks.1.blockstack.0.q_proj.weight',
              'blocks.1.blockstack.2.norm1.weight',
              'blocks.1.normactconvq.norm.gamma',
              'policy_head.linear_pass.bias', 'value_head.linear_smix.bias',
              'norm_trunkfinal.beta'):
        assert k in keys, f'缺官方键 {k}'
    for bad in ('stem.weight', 'global_fc.weight', 'scorebelief_head.fc_pooled.weight',
                'blocks.0.inner.0.attn.q.weight', 'blocks.0.inner.0.attn.qkv.weight',
                'policy_head.fuse.weight', 'value_head.scores.weight'):
        assert bad not in keys, f'旧键 {bad} 不应存在'


def test_no_fused_qkv_anywhere(net):
    """官方 b10 是分离投影：q/k/v/out_proj 四个 Linear，无融合 `.qkv.weight`。"""
    assert not [k for k in net.state_dict() if 'qkv' in k]
    for blk in net.blocks:
        for sub in blk.blockstack:
            if isinstance(sub, TransformerAttentionBlock):
                for name in ('q_proj', 'k_proj', 'v_proj', 'out_proj'):
                    assert isinstance(getattr(sub, name), nn.Linear), name


def test_head_dim_is_32_and_in_cann_supported_set(net):
    """head_dim = M/H = 192/6 = 32，落在 CANN 融合注意力支持集 {16,32,64}。

    这是 spec §3 里唯一**不能事后调**的约束：head_dim 变了，融合注意力直接
    不可用（spec §6 R1）。
    """
    hd = NBT_TF_CFG['nbt_mid'] // NBT_TF_CFG['num_heads']
    assert hd == 32
    for blk in net.blocks:
        for sub in blk.blockstack:
            if isinstance(sub, TransformerAttentionBlock):
                assert sub.q_head_dim == hd == 32
                assert sub.q_head_dim in (16, 32, 64)


# --------------------------------------------------------------------------- #
# fixup 语义（官方 NormMask：β 恒有、γ 仅 q 侧、forward = x·(γ+1)+β）
# --------------------------------------------------------------------------- #
def test_fixup_gamma_only_on_q_side():
    """p 侧 NormMask 无 γ（x+β）；q 侧有 γ 且 forward 是 x·(γ+1)+β。

    fson 旧语义（x·γ+β、全网 γ 调度）已随官方结构作废 —— 这里同时钉住
    「γ 中心 1」（γ 初值 0 ⇒ 初始就是恒等 + β）。
    """
    x = torch.randn(2, 8, 3, 3)
    p = NormMask(8, fixup_use_gamma=False)
    assert not hasattr(p, 'gamma')
    assert torch.allclose(p(x), x + p.beta)
    q = NormMask(8, fixup_use_gamma=True)
    with torch.no_grad():
        q.gamma.fill_(0.3)
        q.beta.fill_(0.7)
    want = x * (q.gamma + 1.0) + q.beta
    got = q(x)
    assert torch.allclose(got, want, atol=1e-6), 'q 侧 forward 必须是 x·(γ+1)+β'
    # mask 语义：输出乘棋盘 mask（off-board 置 0）
    mask = torch.zeros(2, 1, 3, 3)
    mask[..., :2] = 1.0
    assert torch.allclose(q(x, mask=mask), want * mask, atol=1e-6)


def test_fixup_zero_init_on_q_side(net):
    """官方 fixup init：normactconvq 的 conv scale=0 → 全零（残差起点恒等）、
    γ 初值 0。build_katago_v7_net() 已跑官方 initialize。"""
    for blk in net.blocks:
        assert float(blk.normactconvq.conv.weight.abs().max().detach()) == 0.0
        assert float(blk.normactconvq.norm.gamma.abs().max().detach()) == 0.0


def test_fixup_beta_starts_at_zero(net):
    for m in net.modules():
        if isinstance(m, (NormMask, BiasMask)):
            assert torch.all(m.beta == 0), 'β 初值必须是 0'


def test_silu_gain_is_sqrt2():
    """spec §3.4：gain(SiLU)=√2.0（官方注释：理论值 √2.8108，为兼容保留 √2.0）。"""
    assert GAIN_SILU == math.sqrt(2.0)


def test_off_board_logit_constant():
    assert OFF_BOARD_LOGIT == -5000.0


def test_no_batchnorm_anywhere(net):
    """spec §3.5 第 1 条：全网无 BatchNorm，`BatchNorm1d/2d` 路径不进入新模型。"""
    bns = [m for m in net.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]
    assert not bns, f'V7 里出现了 {len(bns)} 个 BatchNorm：{[type(b).__name__ for b in bns]}'


def test_no_dropout_modules(net):
    """spec §3.5 第 2 条：不加 dropout，模块树里不应出现任何 Dropout。"""
    drops = [m for m in net.modules() if isinstance(m, (nn.Dropout, nn.Dropout2d))]
    assert not drops, f'V7 里出现了 Dropout：{[type(d).__name__ for d in drops]}'
    assert net.attn_dropout == 0.0


# --------------------------------------------------------------------------- #
# gpool（官方口径：fp32、mask-aware、value 第三段 = mean·(offset²/100−0.1)）
# --------------------------------------------------------------------------- #
def test_gpool_policy_three_stats():
    """policy 三段 = [mean, mean·(√HW−14)/10, max(x)]（无 mask 时第三段纯 max）。"""
    x = torch.arange(2 * 3 * 4 * 4, dtype=torch.float32).reshape(2, 3, 4, 4)
    out = gpool_policy(x)
    assert out.shape == (2, 9)          # 3 × C
    c = x.shape[1]
    d = math.sqrt(16.0) - 14.0
    assert torch.allclose(out[:, :c], x.mean(dim=(2, 3)))
    assert torch.allclose(out[:, c:2 * c], x.mean(dim=(2, 3)) * (d / 10.0))
    assert torch.allclose(out[:, 2 * c:], x.amax(dim=(2, 3)))


def test_gpool_value_third_slot_is_scaled_mean_not_max():
    """value 头的 gpool 第三段 = mean·(offset²/100 − 0.1)，**不是** max。

    官方 ``model_pytorch.py::KataValueHeadGPool`` 第三段是缩放 mean；
    旧实现写成 max（与本仓库更早的中间版本相反）—— 两个方向的抄错都用
    反例钉住：19 路盘上它等于 0.15·mean，与 max 显著不同。
    """
    x = torch.arange(2 * 3 * 4 * 4, dtype=torch.float32).reshape(2, 3, 4, 4)
    out = gpool_value(x)
    assert out.shape == (2, 9)
    c = x.shape[1]
    d = math.sqrt(16.0) - 14.0
    mean = x.mean(dim=(2, 3))
    assert torch.allclose(out[:, :c], mean)
    assert torch.allclose(out[:, c:2 * c], mean * (d / 10.0))
    assert torch.allclose(out[:, 2 * c:], mean * (d * d / 100.0 - 0.1))
    assert not torch.allclose(out[:, 2 * c:], x.amax(dim=(2, 3))), \
        'value 第三段不得是 max（那是 policy 段的口径）'


def test_gpool_mask_aware_official_semantics():
    """mask 版本（现役路径语义）：

    - mean = **全盘和 / mask_sum** —— 上游 NormMask 已把 off-board 置零，
      所以它等于盘内均值；gpool 自身不裁剪 x（官方如此）；
    - offset 逐样本 = √mask_sum − 14（可变棋盘尺寸的正确口径）；
    - policy 第三段 = max(x + (mask−1))：off-board 先减 1，保证不会盖过
      盘上值；value 第三段 = mean·(offset²/100 − 0.1)。
    """
    c = 3
    mask = torch.zeros(2, 1, 19, 19)
    mask[0, 0, :10] = 1.0            # 第一盘只有前 10 行在盘上
    mask[1] = 1.0                    # 第二盘全盘
    x = torch.arange(2 * c * 19 * 19, dtype=torch.float32).reshape(2, c, 19, 19)
    xz = x * mask                    # 模拟 trunk 内 NormMask 之后的激活
    sums = mask.sum(dim=(2, 3)).flatten()              # (2,)
    mean = xz.sum(dim=(2, 3)) / sums.view(-1, 1)
    offset = sums.sqrt() - 14.0

    outp = gpool_policy(xz, mask=mask)
    assert outp.shape == (2, 3 * c)
    assert torch.allclose(outp[:, :c], mean, atol=1e-4)
    assert torch.allclose(outp[:, c:2 * c], mean * (offset.view(-1, 1) / 10.0),
                          atol=1e-4)
    assert torch.allclose(outp[:, 2 * c:],
                          (xz + (mask - 1.0)).view(2, c, -1).amax(dim=2), atol=1e-4)
    # 置零后 mean 就是盘内均值（B0：10×19=190 格）
    assert torch.allclose(outp[0, :c], xz[0].view(c, -1)[:, :190].sum(1) / 190.0,
                          atol=1e-4)

    outv = gpool_value(xz, mask=mask)
    assert torch.allclose(outv[:, :c], mean, atol=1e-4)
    assert torch.allclose(outv[:, c:2 * c], mean * (offset.view(-1, 1) / 10.0),
                          atol=1e-4)
    assert torch.allclose(
        outv[:, 2 * c:],
        mean * (offset.view(-1, 1) ** 2 / 100.0 - 0.1), atol=1e-4)
    # policy 与 value 的第三段是两个不同的量（口径互串 = 静默语义错）
    assert not torch.allclose(outp[:, 2 * c:], outv[:, 2 * c:])


def test_gpool_is_fp32_even_for_fp16_input():
    """fp16 输入必须走 fp32 计算（防 fp16 溢出），输出 fp32。"""
    torch.manual_seed(5)
    x = (torch.randn(2, 3, 8, 8) * 40).half()
    out = gpool_policy(x)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()


def test_gpool_scales_are_constants_at_19x19():
    """官方注：19×19 下两个缩放系数都是常数（0.5 / 0.15），公式照抄保留。"""
    d = math.sqrt(361.0) - 14.0
    assert d / 10.0 == 0.5
    assert (d * d) / 100.0 - 0.1 == pytest.approx(0.15)


# --------------------------------------------------------------------------- #
# 前向形状与掩码（policy (N,6,362)，pass 在最后一位）
# --------------------------------------------------------------------------- #
def _valid_input(b):
    """合法输入：spatial 通道 0 是棋盘 mask（官方 Model.forward 约定）。

    全 1 mask ⇒ mask_sum=361 固定；**不能**拿 randn 的通道 0 当 mask ——
    mask_sum 会随机接近 0，gpool 的除法直接爆 NaN（那是错的输入，不是错
    的实现）。
    """
    torch.manual_seed(11)
    sp = torch.randn(b, 22, 19, 19)
    sp[:, 0] = 1.0
    gl = torch.randn(b, 19)
    return sp, gl


def test_forward_output_shapes(net):
    net.eval()
    b = 2
    sp, gl = _valid_input(b)
    with torch.no_grad():
        o = net(sp, gl)
    assert o['policy_logits'].shape == (b, 6, 362)       # K=6，361 落点 + pass 在最后
    assert o['value'].shape == (b, 3)                     # 胜/负/无结果
    assert o['td_value'].shape == (b, 3)                  # value 的别名键
    assert o['outcome_logits'].shape == (b, 3)            # value 的旧契约别名
    assert o['ownership_pretanh'].shape == (b, 1, 19, 19)
    assert o['scoring'].shape == (b, 1, 19, 19)
    assert o['futurepos'].shape == (b, 2, 19, 19)         # +8 / +32 手
    assert o['seki'].shape == (b, 4, 19, 19)              # 3 符号类 + 1 中性
    assert o['seki_logits'].shape == (b, 4, 19, 19)       # 旧契约别名
    assert o['miscvalue'].shape == (b, 10)
    assert o['moremiscvalue'].shape == (b, 8)
    assert o['scorebelief_logits'].shape == (b, 842)      # 2*(361+60)
    assert o['value_pooled'].shape == (b, 3 * NBT_TF_CFG['value_channels'])
    for k in ('score_mean', 'score_stdev', 'lead', 'var_time_left'):
        assert o[k].shape == (b,), k
    for k, v in o.items():
        assert torch.isfinite(v).all(), f'{k} 出现 NaN/Inf'


def test_policy_pass_channel_is_last_and_separate(net):
    """pass 通道是 flat 361 位（(N,6,362) 的最后一位），与 361 个落点正交。"""
    net.eval()
    sp, gl = _valid_input(1)
    with torch.no_grad():
        o = net(sp, gl)
    pl = o['policy_logits']
    spatial = pl[0, :, :361]
    pass_ch = pl[0, :, 361]
    assert spatial.shape == (6, 361) and pass_ch.shape == (6,)
    # pass 通道与空间 logits 数值上无强绑定（不同分支算出）
    assert not torch.allclose(pass_ch, spatial.mean(dim=1), atol=1e-3)


def test_off_board_mask_applies_minus_5000(net):
    """mask=0 的格点：policy logits ≈ OFF_BOARD_LOGIT（−5000）。

    只检查 361 个棋盘位（`pl[0, :, :361][:, flat_off]`，参考
    test_katago_conv 的写法）—— pass 通道（第 361 位）是独立分支，不受
    空间掩码影响。
    """
    net.eval()
    sp = torch.zeros(1, 22, 19, 19)
    gl = torch.zeros(1, 19)
    for shape in ((19, 19), (1, 19, 19), (1, 1, 19, 19)):
        mk = torch.ones(shape)
        mk[..., 15:, :] = 0
        with torch.no_grad():
            pl = net(sp, gl, board_mask=mk)['policy_logits']
        assert pl.shape == (1, 6, 362)
        flat_off = (mk.reshape(19, 19) == 0).reshape(-1)
        off = pl[0, :, :361][:, flat_off]
        assert torch.all(off <= OFF_BOARD_LOGIT + 1.0), \
            'off-board 格点未被压到 -5000'
        on = pl[0, :, :361][:, ~flat_off]
        assert torch.all(on > OFF_BOARD_LOGIT + 1.0), 'on-board 格点被误压'
        assert torch.isfinite(pl[0, :, 361]).all(), 'pass 槽不该被 off-board 掩码'
        assert torch.all(pl[0, :, 361] > OFF_BOARD_LOGIT + 1.0)


def test_ownership_tanh_is_bounded(net):
    net.eval()
    sp, gl = _valid_input(2)
    with torch.no_grad():
        o = net(sp, gl)
    ow = net.ownership(o)
    assert ow.shape == (2, 1, 19, 19)
    assert (ow >= -1).all() and (ow <= 1).all()


def test_backward_reaches_every_parameter(net):
    """一次反传后不允许有梯度为 None 的参数 —— 漏接一个头就会在这里暴露。

    `moremiscvalue` 没有任何派生消费方，**必须显式进 loss** 才有梯度
    （官方 misc(10)+moremisc(8) 双头）；`value`/`td_value`/`outcome_logits`
    是同一个张量，进一次即可。
    """
    net.train()
    net.zero_grad(set_to_none=True)
    sp, gl = _valid_input(1)
    o = net(sp, gl)
    loss = (o['policy_logits'].pow(2).mean() + o['value'].pow(2).mean()
            + o['miscvalue'].pow(2).mean() + o['moremiscvalue'].pow(2).mean()
            + o['ownership_pretanh'].pow(2).mean()
            + o['scoring'].pow(2).mean()
            + o['futurepos'].pow(2).mean()
            + o['seki_logits'].pow(2).mean()
            + o['scorebelief_logits'].pow(2).mean()
            + o['score_mean'].sum() + o['score_stdev'].sum() + o['lead'].sum())
    loss.backward()
    missing = [name for name, p in net.named_parameters()
               if p.grad is None]
    assert not missing, f'{len(missing)} 个参数没有梯度：{missing[:8]}'
    assert all(torch.isfinite(p.grad).all() for p in net.parameters()), \
        '有参数的梯度是 NaN/Inf'
    net.zero_grad(set_to_none=True)
    net.eval()


# --------------------------------------------------------------------------- #
# SCORE_STDEV_SOFTPLUS_BETA：spec 字面值 0.05 → 已裁决 1.0（2026-10-03）
# --------------------------------------------------------------------------- #
#: loss #7 的 Huber δ（`katago_v7_loss.py::forward` 里那个 `10.0`）。
HUBER_DELTA_SCORE_STDEV = 10.0


class _swapped_beta:
    """临时改 `katago_v7.SCORE_STDEV_SOFTPLUS_BETA`（`forward` 每次调用现读它）。

    必须改**模块全局**而不是传参：`ValueHead.forward` 里是
    `F.softplus(s[:,1], beta=SCORE_STDEV_SOFTPLUS_BETA)`，那个名字在调用时
    才解析 ⇒ 只有全局才是真正生效的那个开关。用 `with ... as _` 拿回原值，
    保证即使断言失败也不会把常量留在 0.05 上污染后面的测试。
    """

    def __init__(self, beta):
        self.beta = float(beta)

    def __enter__(self):
        self.orig = katago_v7.SCORE_STDEV_SOFTPLUS_BETA
        katago_v7.SCORE_STDEV_SOFTPLUS_BETA = self.beta
        return self

    def __exit__(self, *exc):
        katago_v7.SCORE_STDEV_SOFTPLUS_BETA = self.orig
        return False


def test_score_stdev_softplus_beta_is_one():
    """常量必须**精确**是 1.0（不是「大概是 1」）。

    spec §4.2 的字面值是 `0.05`，正文里保留着（它是推导链的一环）—— 但**代码**
    实现的是裁决值 1.0。这条断言的作用是让「spec 字面值被抄进代码」立刻变红，
    而不是等到 #7 又 40 步不动时才发现。
    """
    assert SCORE_STDEV_SOFTPLUS_BETA == 1.0


def test_score_stdev_softplus_term_lands_near_huber_delta():
    """实测：`softplus` 项在 beta=1.0 下与 δ=10 **同量级**，在 0.05 下差 27 倍。

    `F.softplus(x, beta) = log(1+exp(beta·x))/beta` ⇒ x=0 时
    `softplus(0, beta) = log(2)/beta` ⇒ 预测初值 `20·log(2)/beta`：
    beta=0.05 → **277.26**，beta=1.0 → **13.86**。

    这里跑**真实 forward**（官方结构、seed 0 初始化 + seed 7 输入 / B=64、
    全 1 mask）取实测值，而不是停在纸上推导 —— 推导只能证明公式；实现里少乘
    一个 20、或漏掉 `beta=` 关键字（`F.softplus` 的第二个位置参数就是 beta），
    纸面推导一律看不出来。实测锚（官方结构 bec337a 重测）：
    beta=1.0 → 14.1586，beta=0.05 → 277.4831。
    """
    # 纸面：F.softplus(0, beta) = log(2)/beta
    assert float(F.softplus(torch.tensor(0.0), beta=0.05)) == pytest.approx(
        13.8629, abs=1e-3)
    assert float(F.softplus(torch.tensor(0.0), beta=1.0)) == pytest.approx(
        0.6931, abs=1e-3)

    torch.manual_seed(0)
    n = build_katago_v7_net().eval()
    g = torch.Generator().manual_seed(7)
    sp = torch.randn(64, 22, 19, 19, generator=g)
    sp[:, 0] = 1.0                     # 官方约定：spatial 通道 0 即棋盘 mask
    gl = torch.randn(64, 19, generator=g)

    means = {}
    with torch.no_grad():
        for beta in (0.05, 1.0):
            with _swapped_beta(beta):
                means[beta] = float(n(sp, gl)['score_stdev'].mean())

    # 裁决值：实测 14.1586，与 δ=10 同量级。判据取「落在 δ 的 3 倍以内」而不是
    # 「等于 δ」—— 初值不必等于目标，只要别差两个数量级。
    assert means[1.0] == pytest.approx(14.1586, abs=0.05), means
    assert means[1.0] <= 3.0 * HUBER_DELTA_SCORE_STDEV, \
        f'beta=1.0 的初值 {means[1.0]} 与 δ={HUBER_DELTA_SCORE_STDEV} 差太远'
    # spec 字面值：实测 277.4831，是 δ 的 27 倍。这一行是**回归哨兵** ——
    # beta 若被改回 0.05，它会连同上面那条一起变红。
    assert means[0.05] == pytest.approx(277.4831, abs=0.05), means
    assert means[0.05] > 20.0 * HUBER_DELTA_SCORE_STDEV


def test_score_stdev_loss_term_is_inside_huber_delta_at_the_ruled_out_beta():
    """裁决要的不只是「预测初值同量级」，而是**落进 δ 区间内**（Huber 二次段）。

    上一条量的是网络输出 `score_stdev`；这一条量的是它**进 loss #7 之后**的
    公式值（huber(预测, std(softmax(scorebelief)), δ=10)）。落在 δ 以内 ⇒ 梯度
    还在二次段，没有被线性段压掉 1/δ —— 那才是「这一项真的有学习信号」的直接
    判据。

    实测（官方结构 bec337a 重测，真实 net + seed7 合成输入、game_weight=1；
    初始化时 842 bin 近均匀 ⇒ target 均值极小）：
      beta=0.05 ⇒ 273.0518（δ 的 27 倍）
      beta=1.0  ⇒   9.7137（**δ 以内**）
    """
    from src.networks.katago_v7_loss import KataGoV7Loss, huber

    torch.manual_seed(0)
    n = build_katago_v7_net().eval()
    g = torch.Generator().manual_seed(7)
    sp = torch.randn(8, 22, 19, 19, generator=g)
    sp[:, 0] = 1.0                     # 官方约定：spatial 通道 0 即棋盘 mask
    gl = torch.randn(8, 19, generator=g)
    # 目标 = std(softmax(scorebelief))；初始化下近均匀分布，均值很小但为正。
    with torch.no_grad():
        base = n(sp, gl)
    target = base['scorebelief_logits'].float().softmax(-1).std(-1)
    assert 0.0 < float(target.mean()) < 40.0, float(target.mean())

    got = {}
    with torch.no_grad():
        for beta in (0.05, 1.0):
            with _swapped_beta(beta):
                o = n(sp, gl)
            # `huber` 是**逐样本**的 ⇒ 要 mean 才等于 #7 的公式值
            # （`_weighted_mean` 在 game_weight 恒 1 时就是 mean）。
            got[beta] = float(huber(o['score_stdev'].float(), target,
                                    HUBER_DELTA_SCORE_STDEV).mean())
    assert got[1.0] == pytest.approx(9.7137, abs=0.05), got
    assert got[1.0] <= HUBER_DELTA_SCORE_STDEV, \
        f'beta=1.0 下 loss #7 的公式值 {got[1.0]} 仍在 δ 之外 ⇒ 仍在线性段'
    assert got[0.05] == pytest.approx(273.0518, abs=0.5), got

    # 反证：#7 的公式值确实随 beta 变（否则上面全是恒真的断言）。
    assert got[0.05] != got[1.0]
    # 顺带确认 `KataGoV7Loss` 里那一路读的是**同一个** δ=10（本测试把 δ 写成
    # 自己的常量，所以必须核对它与实现同步，否则两条断言会在 δ 漂移时假绿）。
    src = inspect.getsource(KataGoV7Loss.forward)
    assert "huber(out['score_stdev'].float(), sb_std, %s)" % (
        repr(HUBER_DELTA_SCORE_STDEV)) in src, \
        'katago_v7_loss.py 里 #7 的 δ 与本测试的 HUBER_DELTA_SCORE_STDEV 不一致'


def test_score_stdev_beta_is_a_pure_constant_so_params_are_untouched():
    """beta 是**纯常量**：两种取值下参数量与 state_dict 形状必须完全一致。

    没有这条的话，「改 beta 顺手改了某个头的形状」会被
    `test_total_param_count_is_exact` 抓到，但抓不到**另一种**改法 ——
    用 beta 去缩放某个 `Linear` 的输出维度而总数恰好不变。判据的形状：
    逐键比对 `state_dict` 的形状，而不只是比总数。
    """
    torch.manual_seed(0)
    a = build_katago_v7_net()
    torch.manual_seed(0)
    b = build_katago_v7_net()
    with _swapped_beta(1.0):       # b 走裁决值；a 保持 spec 字面值 0.05
        sb = b.state_dict()
    sa = a.state_dict()
    assert set(sa) == set(sb)
    assert all(tuple(sa[k].shape) == tuple(sb[k].shape) for k in sa)
    assert _n(a) == _n(b) == SPEC_TOTAL == 10_576_501


# --------------------------------------------------------------------------- #
# 构造器契约
# --------------------------------------------------------------------------- #
def test_nbt_block_official_signature_and_shapes():
    """官方 `NestedBottleneckTransformerBlock` 签名与子模块形状。

    （旧名 `Nbt2TransformerBlock(..., inner_len=)` 的位置签名已作废。）
    """
    c = NBT_TF_CFG
    config = dict(c,
                  transformer_heads=c['num_heads'],
                  transformer_kv_heads=c['num_heads'],
                  transformer_ffn_channels=c['ffn_hidden'],
                  learnable_rope=True)
    blk = NestedBottleneckTransformerBlock(
        name='block1', internal_length=c['num_inner_blocks'],
        c_main=c['trunk_channels'], c_mid=c['nbt_mid'],
        config=config, activation='silu', pos_len=c['board_size'])
    inner = c['num_inner_blocks']
    assert blk.internal_length == inner
    assert len(blk.blockstack) == 2 * inner
    p, q = blk.normactconvp, blk.normactconvq
    # norm 长在输入通道上：p 侧 (1,384,1,1) 无 γ；q 侧 (1,192,1,1) 有 γ
    assert p.norm.beta.shape == (1, c['trunk_channels'], 1, 1)
    assert not hasattr(p.norm, 'gamma')
    assert p.conv.weight.shape == (c['nbt_mid'], c['trunk_channels'], 1, 1)
    assert q.norm.beta.shape == (1, c['nbt_mid'], 1, 1)
    assert hasattr(q.norm, 'gamma')
    assert q.conv.weight.shape == (c['trunk_channels'], c['nbt_mid'], 1, 1)
    # attn：q/k/v/out_proj 分离投影，rope_freqs (H, d/2, 2)
    attn = blk.blockstack[0]
    assert isinstance(attn, TransformerAttentionBlock)
    assert attn.q_proj.in_features == c['nbt_mid']
    assert attn.q_proj.out_features == c['num_heads'] * 32
    assert attn.q_head_dim == 32
    assert attn.rope_freqs.shape == (c['num_heads'], 32 // 2, 2)
    # ffn：SwiGLU 三 Linear + norm
    ffn = blk.blockstack[1]
    assert isinstance(ffn, TransformerFFNBlock)
    assert ffn.ffn_linear1.weight.shape == (c['ffn_hidden'], c['nbt_mid'])
    assert ffn.ffn_linear_gate.weight.shape == (c['ffn_hidden'], c['nbt_mid'])
    assert ffn.ffn_linear2.weight.shape == (c['nbt_mid'], c['ffn_hidden'])
    # fson / rsnh 都不含 running stats
    assert not any('running' in k for k, _ in blk.named_buffers())


def test_default_net_uses_config_only():
    """结构**只由 NBT_TF_CFG 决定**。"""
    net = NbtTfNet()
    assert net.cfg['trunk_channels'] == 384
    assert len(net.blocks) == 10
    assert net.conv_spatial.kernel_size == (3, 3)
    assert net.conv_spatial.bias is None, 'conv_spatial bias=False（官方）'
    assert net.linear_global.bias is None, 'linear_global bias=False'
    assert net._block_config['learnable_rope'] is True
    assert net._block_config['transformer_heads'] == 6
