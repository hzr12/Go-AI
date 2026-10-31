"""b15c192（SE/gpool ResNet，``katago_conv``）的结构与契约测试。

为什么要有这个文件
------------------
``katago_conv.py`` 是在 ``katago_v7.py`` 官方结构重写**之后**适配的第二架构
（目标：新增 b15c192 作为 SE 模型提供训练）。它复用 V7 的头（``PolicyHead`` /
``ValueHead``）与 gpool 数学，只在 trunk 上换成官方 ``b15c192`` 的 15 块
ResNet（第 7、12 块为 GlobalPooling 块，0-based 索引 6、11）。

本文件钉住四件事：

1. **参数量锚**：全网 9,945,269（trunk 192 / mid 192 / gpool 64，头沿用 V7 的
   P=48 / G=48 / V=96 / W=96）。改动结构而不改锚 = 测试红 = 强制同步。
2. **块布局**：15 块、gpool 块位置 (6, 11)、其余 13 块为普通 ResNet 块。
3. **输出契约**：与 NBT 网完全一致的 10 个输出键与形状 —— 这是 ``--arch``
   能互换训练的前提（loss / 数据管道不看架构名）。
4. **mask 语义**：off-board 格点的 policy 被压到 ``OFF_BOARD_LOGIT``、
   ownership / scoring 平面在 mask 外为 0（mask 从 ``spatial[:, 0:1]``
   贯通 gpool 与两个头）。
"""

import math
import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.networks import katago_conv  # noqa: E402
from src.networks.katago_v7 import OFF_BOARD_LOGIT, PolicyHead, ValueHead  # noqa: E402
from src.networks.katago_conv import (  # noqa: E402
    GpoolBlock,
    KatagoConvNet,
    KATAGO_CONV_CFG,
    OrdinaryBlock,
    build_katago_conv_net,
)

#: 参数量锚（见模块 docstring）。重算方式：结构改动后跑
#: ``sum(p.numel() for p in net.parameters())`` 并人工核对分项。
PARAMS_TOTAL = 9_945_269
#: 官方 b15c192 的 trunk 参数（0-based gpool 块索引）。
GPOOL_INDICES = (6, 11)
NUM_BLOCKS = 15


# --------------------------------------------------------------------------- #
# 配置锚
# --------------------------------------------------------------------------- #
def test_cfg_anchors():
    assert KATAGO_CONV_CFG['arch'] == 'conv'
    assert KATAGO_CONV_CFG['trunk_channels'] == 192
    assert KATAGO_CONV_CFG['mid_channels'] == 192
    assert KATAGO_CONV_CFG['trunk_gpool_channels'] == 64
    assert KATAGO_CONV_CFG['num_blocks'] == NUM_BLOCKS
    assert tuple(KATAGO_CONV_CFG['gpool_block_indices']) == GPOOL_INDICES
    # b15 与 b10 共享输入/头配置
    assert KATAGO_CONV_CFG['in_channels'] == 22
    assert KATAGO_CONV_CFG['global_channels'] == 19
    assert KATAGO_CONV_CFG['policy_channels'] == 48
    assert KATAGO_CONV_CFG['gpool_channels'] == 48
    assert KATAGO_CONV_CFG['value_channels'] == 96
    assert KATAGO_CONV_CFG['value_hidden'] == 96
    # params_* 锚是 b10 NBT 专用的，conv 配置里不得携带（防误读）
    assert not [k for k in KATAGO_CONV_CFG if k.startswith('params_')]


def test_build_and_param_anchor():
    net = build_katago_conv_net()
    assert isinstance(net, KatagoConvNet)
    total = sum(p.numel() for p in net.parameters())
    assert total == PARAMS_TOTAL, (
        f'参数量 {total:,} != 锚 {PARAMS_TOTAL:,} —— 结构改动未同步锚点')


def test_block_layout():
    net = build_katago_conv_net()
    assert len(net.blocks) == NUM_BLOCKS
    for i, blk in enumerate(net.blocks):
        if i in GPOOL_INDICES:
            assert isinstance(blk, GpoolBlock), f'blocks[{i}] 应为 GpoolBlock'
        else:
            assert isinstance(blk, OrdinaryBlock), f'blocks[{i}] 应为普通块'


def test_heads_reuse_v7_classes():
    """conv 网复用 V7 的官方头（同一类实例），score-belief 内置于 value_head。"""
    net = build_katago_conv_net()
    assert isinstance(net.policy_head, PolicyHead)
    assert isinstance(net.value_head, ValueHead)
    assert not hasattr(net, 'scorebelief_head')


# --------------------------------------------------------------------------- #
# 前向契约（与 NBT 网一致，loss/数据管道可互换）
# --------------------------------------------------------------------------- #
def _forward_outputs(net, b=2):
    torch.manual_seed(0)
    sp = torch.randn(b, 22, 19, 19)
    sp[:, 0] = 1.0
    gl = torch.randn(b, 19)
    net.eval()
    with torch.no_grad():
        return net(sp, gl)


def test_output_contract_matches_nbt():
    out = _forward_outputs(build_katago_conv_net())
    assert set(out) == {
        'policy_logits', 'value', 'td_value', 'ownership_pretanh', 'scoring',
        'futurepos', 'seki', 'miscvalue', 'moremiscvalue', 'scorebelief_logits',
        # ValueHead 输出契约层派生键（loss/推理按这些键消费，见 katago_v7_loss）：
        'outcome_logits', 'seki_logits',            # 旧契约别名
        'score_mean', 'score_stdev', 'lead', 'var_time_left'}  # misc 解释
    assert out['policy_logits'].shape == (2, 6, 362)   # HW+1 含 pass
    assert out['value'].shape == (2, 3)
    assert out['td_value'].shape == (2, 3)
    assert out['outcome_logits'].shape == (2, 3)
    assert out['ownership_pretanh'].shape == (2, 1, 19, 19)
    assert out['scoring'].shape == (2, 1, 19, 19)
    assert out['futurepos'].shape == (2, 2, 19, 19)
    assert out['seki'].shape == (2, 4, 19, 19)
    assert out['seki_logits'].shape == (2, 4, 19, 19)
    assert out['miscvalue'].shape == (2, 10)
    assert out['moremiscvalue'].shape == (2, 8)
    assert out['scorebelief_logits'].shape == (2, 842)  # 2*(361+60)
    for k in ('score_mean', 'score_stdev', 'lead', 'var_time_left'):
        assert out[k].shape == (2,), k
    for v in out.values():
        assert torch.isfinite(v).all()


def test_mask_semantics_off_board():
    """mask=0 的格点：policy ≈ OFF_BOARD_LOGIT，ownership/scoring 平面为 0。"""
    torch.manual_seed(1)
    sp = torch.randn(1, 22, 19, 19)
    mask = torch.zeros(1, 1, 19, 19)
    mask[:, :, :10, :] = 1.0          # 下半盘置为 off-board
    sp[:, 0] = mask[:, 0]
    gl = torch.randn(1, 19)
    net = build_katago_conv_net()
    net.eval()
    with torch.no_grad():
        out = net(sp, gl)
    pl = out['policy_logits']         # (1,6,362)
    mask2d = mask[0, 0]               # (19,19)
    flat_off = (mask2d == 0).reshape(-1)
    off = pl[0, :, :361][:, flat_off]  # 只取棋盘 361 格，排除 pass 通道
    assert torch.all(off <= OFF_BOARD_LOGIT + 1.0), 'off-board 格点未被压到 -5000'
    assert out['ownership_pretanh'][0, 0][mask2d == 0].abs().max() == 0
    assert out['scoring'][0, 0][mask2d == 0].abs().max() == 0


def test_backward_flows():
    torch.manual_seed(2)
    net = build_katago_conv_net()
    sp = torch.randn(2, 22, 19, 19)
    sp[:, 0] = 1.0
    gl = torch.randn(2, 19)
    out = net(sp, gl)
    loss = (out['policy_logits'].logsumexp(dim=-1).mean()
            + out['value'].pow(2).mean()
            + out['ownership_pretanh'].pow(2).mean())
    loss.backward()
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    assert len(grads) > 0
    for g in grads:
        assert torch.isfinite(g).all(), '梯度出现 NaN/Inf'


# --------------------------------------------------------------------------- #
# 训练入口路由（scripts.train_sft.build_net_by_arch）
# --------------------------------------------------------------------------- #
def test_train_router_arch_dispatch():
    from scripts.train_sft import build_net_by_arch
    m_nbt, c_nbt = build_net_by_arch(arch='nbt')
    assert type(m_nbt).__name__ == 'NbtTfNet'
    assert c_nbt['trunk_channels'] == 384
    m_conv, c_conv = build_net_by_arch(arch='conv')
    assert isinstance(m_conv, KatagoConvNet)
    assert c_conv['arch'] == 'conv'
    # 旧 CLI 归档值一律等价 nbt
    m_old, _ = build_net_by_arch(arch='resnet')
    assert type(m_old).__name__ == 'NbtTfNet'
    with pytest.raises(ValueError):
        build_net_by_arch(arch='nope')
