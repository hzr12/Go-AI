# -*- coding: utf-8 -*-
"""KataGo ``.bin.gz`` 权重的**独立**读写与 pth 双向转换（2026-11-07 重写）。

定位
--------------------------------------------------------------------
- **零 KataGo 依赖**：格式字节知识全部来自 ``src/formats``（读出端已被官方
  ``official.bin.gz`` 逐字节 round-trip 验证）；本模块只做
  「gzip 容器 / IR ↔ NbtTfNet state_dict」的翻译，运行期不 import
  ``katago/`` 下任何包，也不需要任何 fmt 工具。
- **官方 hash 保真**：对官方 released ``b10c384h6nbttflrs``（modelVersion 17），
  ``official.bin.gz → pth → bin.gz`` 必须 SHA256 逐位还原。两道机制：
    1. 载荷 = IR 写出端 ``ModelDesc.write``（官方字节序，round-trip 全绿）；
    2. 容器 = gzip 信封复用：导入时把**原始 deflate 段 + 头 + 尾**存进
       ``GzipEnvelope``；导出时如果 payload 逐字节未变（先解析回读校验），
       写出 = 头 + 原流 + 尾 ⇒ 必然与源文件逐字节一致。全标准库实现。
- **语义忠实**：官方权重灌回 ``NbtTfNet``（cfg 变体
  ``nbt_p_gamma=True、trunk_final_norm='rms_spatial'``）后，前向数学与官方
  ``model_pytorch.py`` 逐条对齐（fixup γ+1、spatial RMSNorm tip、SwiGLU、
  RoPE：官方 ``angles = col·f0 + row·f1``）。

模块 API
--------------------------------------------------------------------
    from src.data import ktbin
    # 官方 bin → pth（含 cfg + gzip 信封）
    ktbin.bin_to_pth('official.bin.gz', 'official.pth')
    # pth → 官方 bin.gz（hash 保真）
    ktbin.pth_to_bin('official.pth', 'out.bin.gz')

pth 盒子格式（``bin_to_pth`` 产出 / ``pth_to_bin`` 消费）
--------------------------------------------------------------------
::

    {
      'format': 'ktbin/1',
      'model':  {官方 295 键 state_dict（含官方块名 model.*）},
      'cfg':    {网络构建 cfg（含 nbt_p_gamma / trunk_final_norm 变体键）},
      'bin': {
        'model_version': 17,
        'name': 'b10c384h6nbttflrs',
        'multipliers': {7 个 TextFloat},
        'gzip': {'header': bytes, 'deflate': bytes, 'trailer': bytes} 或 None,
        'payload_sha256': ...   # 导入时的 payload 摘要（校验用，非必需）
      }
    }
"""
from __future__ import annotations

import hashlib
import os
import struct
import subprocess
import sys
import zlib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.data.katago_bin import (  # noqa: E402  (IR facade，已逐字节验证)
    ActivationDesc,
    BatchNormDesc,
    Block,
    ConvDesc,
    GlobalPoolingResidualBlockDesc,
    MatBiasDesc,
    MatMulDesc,
    ModelDesc,
    NestedBottleneckDesc,
    PolicyHeadDesc,
    ResidualBlockDesc,
    RMSNormDesc,
    TextFloat,
    TrunkDesc,
    TransformerAttentionDesc,
    TransformerFFNDesc,
    TransformerRMSNormDesc,
    ValueHeadDesc,
    parse_model,
    serialize_model,
)

__all__ = [
    'KtBinError',
    'GzipEnvelope',
    'load_bin',
    'bin_to_pth',
    'pth_to_bin',
    'export_pth_to_bin',
    'import_bin_to_pth',
    'model_to_state_conv',
    'state_to_model_conv',
    'OFFICIAL_MODEL_NAME',
]

GZIP_MAGIC = b'\x1f\x8b'

#: 官方 released 模型名（round-trip/hash 校验的活体基准）
OFFICIAL_MODEL_NAME = 'b10c384h6nbttflrs'

_PTH_FORMAT = 'ktbin/1'


class KtBinError(RuntimeError):
    """ktbin 链路的任何失败：结构 / 数组 / 一致性。响亮失败，绝不静默。"""


def _check(cond: bool, what: str) -> None:
    if not cond:
        raise KtBinError(what)


def _f32(arr: Any) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(arr, dtype=np.float32))


# --------------------------------------------------------------------------- #
# 1. gzip 容器信封
# --------------------------------------------------------------------------- #
class GzipEnvelope:
    """gzip 容器的无损表示（头 / deflate 流 / 尾）。

    只支持官方写盘器产出的形态：``FNAME=1、其余 flag=0``（gzip CLI 默认会
    带原名；``.bin.gz`` 的官方文件即此）。其他 flags 组合直接报错——不猜。
    """

    __slots__ = ('header', 'deflate', 'trailer', 'payload')

    def __init__(self, header: bytes, deflate: bytes, trailer: bytes,
                 payload: bytes = None):
        _check(header[:2] == GZIP_MAGIC,
               f'gzip magic 不对：{header[:2].hex()!r}')
        _check(len(trailer) == 8, 'gzip 尾部（CRC+ISIZE）应为 8 字节')
        self.header = bytes(header)
        self.deflate = bytes(deflate)
        self.trailer = bytes(trailer)
        #: inflated 载荷（.bin 直读时 = 原文件字节；gzip 时由 parse 填充）
        self.payload = None if payload is None else bytes(payload)

    # -- 解析 --------------------------------------------------------------- #
    @classmethod
    def parse(cls, data: bytes) -> 'GzipEnvelope':
        """从完整容器字节解出信封，并做 CRC/ISIZE 校验。"""
        _check(len(data) >= 18, 'gzip 文件不到 18 字节（连头带尾都没有）')
        flags = data[2]
        _check(flags == 0b0000_1000,
               f'gzip flags=0b{flags:08b} 不受支持：本模块只处理 FNAME=1 的'
               '官方导出形态（不猜测其它组合）')
        i = 10
        if flags & 8:  # FNAME
            i = data.index(b'\x00', i) + 1
        header = bytes(data[:i])
        payload = kt_gunzip(data[i:-8])
        trailer = bytes(data[-8:])
        crc, isize = struct.unpack('<II', trailer)
        _check(len(payload) % (1 << 32) == isize,
               f'ISIZE={isize} 与实际 {len(payload) % (1 << 32)} 不符（容器损坏）')
        _check(zlib.crc32(payload) & 0xFFFFFFFF == crc,
               f'CRC32 校验失败（容器损坏）：算得 {zlib.crc32(payload) & 0xFFFFFFFF:08x}'
               f' vs 文件 {crc:08x}')
        return cls(header, data[i:-8], trailer, payload)

    # -- 写出 --------------------------------------------------------------- #
    def container_bytes(self) -> bytes:
        """头 + 原 deflate 流 + 尾 = 源文件的逐字节拷贝（payload 未变时）。"""
        return self.header + self.deflate + self.trailer

    @classmethod
    def for_payload(cls, payload: bytes, fname: str = 'model.bin',
                    mtime: int = 0) -> 'GzipEnvelope':
        """为新 payload 合成官方风格容器（GNU gzip 复现压缩）。"""
        stream = _gzip_deflate(payload)
        header = GZIP_MAGIC + b'\x08' + b'\x08' + struct.pack('<I', int(mtime)) \
            + b'\x00' + b'\x03' + fname.encode('ascii') + b'\x00'
        trailer = struct.pack('<II', zlib.crc32(payload) & 0xFFFFFFFF,
                              len(payload) % (1 << 32))
        return cls(header, stream, trailer)


def kt_gunzip(deflate_stream: bytes) -> bytes:
    """raw-deflate 解压（RFC1951）。zlib 标准库，零三方依赖。"""
    d = zlib.decompressobj(-15)
    return d.decompress(deflate_stream) + d.flush()


def _gzip_deflate(payload: bytes) -> bytes:
    """用 GNU gzip 的默认级别重压 payload → deflate 裸流。

    实验事实（本机实测，tests 钉住）：GNU gzip 默认级别的 deflate 流与官方
    容器里的流**逐字节相同**（zlib 任何版本+参数都做不到）。唯一随之变化的
    头字段是 MTIME —— 由 ``GzipEnvelope.for_payload`` 置 0 固定。
    """
    gz = os.environ.get('KTBIN_GZIP')
    if gz is None:
        for cand in (r'C:\Program Files\Git\usr\bin\gzip.exe',
                     r'C:\Program Files (x86)\Git\usr\bin\gzip.exe',
                     '/usr/bin/gzip', '/bin/gzip'):
            if os.path.isfile(cand):
                gz = cand
                break
    if gz is None:
        # 无 GNU gzip：退回 zlib 级别 9。payload / CRC / ISIZE 永远正确，
        # 仅容器字节可能与 GNU gzip 不同（官方引擎不在乎容器字节差异）。
        c = zlib.compressobj(9, zlib.DEFLATED, -15)
        return c.compress(payload) + c.flush()
    import shutil
    import tempfile
    d = tempfile.mkdtemp(prefix='ktbin-')
    try:
        stem = os.path.join(d, 'm.bin')
        with open(stem, 'wb') as f:
            f.write(payload)
        r = subprocess.run([gz, '-c', stem], capture_output=True)
        _check(r.returncode == 0, f'gzip 重压失败：{r.stderr!r}')
        out = r.stdout
        _check(out[:2] == GZIP_MAGIC, 'gzip 输出不是 gzip 容器')
        i = 10
        if out[2] & 8:
            i = out.index(b'\x00', i) + 1
        return out[i:-8]
    finally:
        shutil.rmtree(d, ignore_errors=True)


# --------------------------------------------------------------------------- #
# 2. IR → state_dict（官方 .bin 灌回 NbtTfNet）
# --------------------------------------------------------------------------- #
def _torch(t: Any) -> 'torch.Tensor':  # noqa: F821 —— 延迟 import（见下）
    import torch
    return torch.from_numpy(np.ascontiguousarray(t, dtype=np.float32))


def _read_first_conv(desc: ModelDesc) -> Dict[str, Any]:
    """initial conv/matmul → 我们的键。官方 `model.conv_spatial` / `model.linear_global`。"""
    return {
        'conv_spatial.weight': _torch(desc.trunk.initial_conv.to_torch_weight()),
        'linear_global.weight': _torch(desc.trunk.initial_matmul.to_torch_weight()),
    }


def _read_attn(a: TransformerAttentionDesc, nd: str) -> Dict[str, Any]:
    """官方 attn 块 → `blocks.{n}.blockstack.{2j}`（a.name 是 `model.blocks.…`）。"""
    tag = a.name.rsplit('blockstack', 1)[-1]          # e.g. ".0"
    sd: Dict[str, Any] = {
        f'{nd}.blockstack{tag}.norm1.weight': _torch(a.pre_ln.weight),
        f'{nd}.blockstack{tag}.q_proj.weight': _torch(a.q_proj.to_torch_weight()),
        f'{nd}.blockstack{tag}.k_proj.weight': _torch(a.k_proj.to_torch_weight()),
        f'{nd}.blockstack{tag}.v_proj.weight': _torch(a.v_proj.to_torch_weight()),
        f'{nd}.blockstack{tag}.out_proj.weight': _torch(a.out_proj.to_torch_weight()),
    }
    if a.use_rope and a.learnable_rope:
        sd[f'{nd}.blockstack{tag}.rope_freqs'] = _torch(
            np.asarray(a.rope_freqs, dtype=np.float32).reshape(
                a.rope_num_kv_heads, a.rope_num_pairs, 2))
    return sd


def _read_ffn(f: TransformerFFNDesc, nd: str) -> Dict[str, Any]:
    tag = f.name.rsplit('blockstack', 1)[-1]
    sd = {f'{nd}.blockstack{tag}.norm.weight': _torch(f.pre_ln.weight)}
    _check(f.use_swiglu, f'{f.name}: 官方 b10 一律 SwiGLU，非 swiglu IR 无法回灌')
    for k, m in (('ffn_linear1', f.linear1),
                 ('ffn_linear_gate', f.linear_gate),
                 ('ffn_linear2', f.linear2)):
        sd[f'{nd}.blockstack{tag}.{k}.weight'] = _torch(m.to_torch_weight())
    return sd


def _read_activation_act(desc: ActivationDesc, name_key: str) -> str:
    """官方 ActivationDesc → 我们的激活字符串；只支持 SILU/RELU（b10 一律 SILU）。"""
    if desc.activation_name == 'ACTIVATION_SILU':
        return 'silu'
    if desc.activation_name == 'ACTIVATION_RELU':
        return 'relu'
    raise KtBinError(f'{name_key}: 未知激活 {desc.activation_name}')


def _pad_head_placeholders(desc: ModelDesc, state: Dict[str, Any],
                           cfg: Dict[str, Any]) -> None:
    """把 4 个「官方文件窄 / 训练网络宽」的头张量填足全宽（零占位）。

    官方 .bin 只装 2 个 policy 输出与 6 路 sv3（=misc 前 4 + moremisc 前 2），
    训练网络是 6 / 10+8。导出侧按**前 K 行**取值（沿用旧导出器
    ``katago_export.py`` 的约定：前 2 行 = π / π_opp）；导入侧在前 K 行写
    真实官方权重、其余行零占位——strict-load 成立，且前向的前 2 个 policy
    通道与前 6 路 score 输出与官方**逐位一致**。
    """
    import torch
    p = desc.policy_head
    kp = int(p.policy_out_channels)                 # 文件宽（2）
    fp = int(cfg.get('policy_outputs', 6))          # 训练网络全宽（6）
    if fp != kp:
        for key in ('policy_head.conv2p.weight', 'policy_head.linear_pass2.weight'):
            t = torch.as_tensor(np.asarray(state[key], dtype=np.float32))
            full = torch.zeros((fp,) + tuple(t.shape[1:]), dtype=torch.float32)
            full[:kp] = t[:kp]
            state[key] = full
    v2dim = int(state['value_head.linear2.weight'].shape[0])
    rows = {'linear_miscvaluehead': (4, 10), 'linear_moremiscvaluehead': (2, 8)}
    for split, (k, f) in rows.items():
        wkey = f'value_head.{split}.weight'
        bkey = f'value_head.{split}.bias'
        got_w = torch.as_tensor(np.asarray(state[wkey], dtype=np.float32))
        full_w = torch.zeros((f, v2dim), dtype=torch.float32)
        full_w[:k] = got_w[:k]
        state[wkey] = full_w
        got_b = torch.as_tensor(np.asarray(state[bkey], dtype=np.float32))
        full_b = torch.zeros(f, dtype=torch.float32)
        full_b[:k] = got_b[:k]
        state[bkey] = full_b
    # score-belief / 辅助空间头：.bin 不含 → 零占位（形状取自 cfg）
    shapes = _zero_shapes(cfg)
    for key in ('value_head.linear_s2.weight', 'value_head.linear_s2.bias',
                'value_head.linear_s2off.weight', 'value_head.linear_s2par.weight',
                'value_head.linear_s3.weight', 'value_head.linear_s3.bias',
                'value_head.linear_smix.weight', 'value_head.linear_smix.bias',
                'value_head.conv_scoring.weight', 'value_head.conv_futurepos.weight',
                'value_head.conv_seki.weight'):
        state[key] = torch.zeros(shapes[key], dtype=torch.float32)


def _zero_shapes(cfg: Dict[str, Any]) -> Dict[str, tuple]:
    """等构网络中 11 个「.bin 不含」键的形状（从 cfg 推导，不拍死）。"""
    c_v1 = int(cfg.get('value_channels', 96))
    c_v2 = int(cfg.get('value_hidden', 96))
    c_trunk = int(cfg['trunk_channels'])
    nb = int(cfg.get('score_distr_components', 8))
    c_in = int(cfg['in_channels'])
    return {
        'value_head.linear_s2.weight': (c_v2, 3 * c_v1),
        'value_head.linear_s2.bias': (c_v2,),
        'value_head.linear_s2off.weight': (c_v2, 1),
        'value_head.linear_s2par.weight': (c_v2, 1),
        'value_head.linear_s3.weight': (nb, c_v2),
        'value_head.linear_s3.bias': (nb,),
        'value_head.linear_smix.weight': (nb, 3 * c_v1),
        'value_head.linear_smix.bias': (nb,),
        'value_head.conv_scoring.weight': (1, c_v1, 1, 1),
        'value_head.conv_futurepos.weight': (2, c_trunk, 1, 1),
        'value_head.conv_seki.weight': (4, c_trunk, 1, 1),
    }


def _read_nbt_block(blk: Block, cfg: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """官方 nested_bottleneck_block → 我们 `blocks.N`（NBT + 4 内块）。

    返回 (sd, meta)：meta['p_has_scale'] = 官方 p 侧 BN 是否带 scale（决定
    cfg['nbt_p_gamma']）。
    """
    import torch
    d: NestedBottleneckDesc = blk.desc  # type: ignore[assignment]
    name = d.name                                     # e.g. model.blocks.0
    idx = name.rsplit('.', 1)[-1]
    # 我们 state_dict 用 blocks.{i}（0-based）；官方文件从 0 开始
    n = int(idx)
    nd = f'blocks.{n}'
    sd: Dict[str, Any] = {}

    p_has_scale = bool(d.pre_bn.has_scale)

    # p 侧：官方 scale 阵列 -> γ_p = scale−1（γ_gwdc1 语义）。
    # **条件承载**：无 scale 的 fixup 源不造 γ_p 键 ⇒ 导出端 hasScale=False
    # 字节忠实还原源文件（否则会凭空多出 scale=1 数组）。
    if p_has_scale:
        gamma_p = _gamma_from_scale(d.pre_bn.scale)
        sd[f'{nd}.normactconvp.norm.gamma'] = torch.from_numpy(
            gamma_p.reshape(1, -1, 1, 1)).clone()
    sd[f'{nd}.normactconvp.norm.beta'] = torch.from_numpy(
        _f32(d.pre_bn.bias.reshape(-1))).reshape(1, -1, 1, 1).clone()
    # identity mean/var 必须逐元素精确（官方写出端是 torch.zeros /
    # (1.0-1e-20)*ones → fp32 恰为 0.0/1.0）；写成 allclose 会放过偏差值
    # 然后在导出侧被替成精确 0/1，破坏字节往返。
    if not bool(np.all(d.pre_bn.mean == 0)) or not bool(np.all(d.pre_bn.variance == 1)):
        raise KtBinError(f'{d.pre_bn.name}: 非 identity mean/var 的 fixup 块')
    sd[f'{nd}.normactconvp.conv.weight'] = _torch(d.pre_conv.to_torch_weight())

    for sub in d.blocks:
        if sub.kind == 'transformer_attention_block':
            sd.update(_read_attn(sub.desc, nd))  # type: ignore[arg-type]
        elif sub.kind == 'transformer_ffn_block':
            sd.update(_read_ffn(sub.desc, nd))   # type: ignore[arg-type]
        else:
            raise KtBinError(f'{name}: 意外的内块 {sub.kind}')

    # q 侧：官方 q BN scale = γ_q + 1（train 变体）或恒 1（纯 fixup）
    if d.post_bn.has_scale:
        gamma_q = _gamma_from_scale(d.post_bn.scale)
        sd[f'{nd}.normactconvq.norm.gamma'] = torch.from_numpy(
            gamma_q.reshape(1, -1, 1, 1)).clone()
    else:
        sd[f'{nd}.normactconvq.norm.gamma'] = torch.zeros(1, int(d.post_bn.num_channels), 1, 1)
    sd[f'{nd}.normactconvq.norm.beta'] = torch.from_numpy(
        _f32(d.post_bn.bias.reshape(-1))).reshape(1, -1, 1, 1).clone()
    if not bool(np.all(d.post_bn.mean == 0)) or not bool(np.all(d.post_bn.variance == 1)):
        raise KtBinError(f'{d.post_bn.name}: 非 identity mean/var')
    sd[f'{nd}.normactconvq.conv.weight'] = _torch(d.post_conv.to_torch_weight())
    meta = {'p_has_scale': p_has_scale}
    return sd, meta


def model_to_state(
    desc: ModelDesc,
    board_size: int = 19,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """官方 IR → (state_dict, cfg)。

    cfg 的两个变体键**跟随源文件实际形态**（官方 released 均为 True）：
      * ``nbt_p_gamma``＝任一块 p 侧带 scale。True ⇒ γ_p 键存在（γ=scale−1，
        fp64 承载）；False ⇒ 键不存在、导出端 hasScale=False 字节忠实还原；
      * ``trunk_final_norm``＝'rms_spatial'（trunkNormKind=1 + spatial
        RMSNormDesc，官方 b10c384h6nbttflrs）或 'fixup'（tip 仅 β）。
    """
    t = desc.trunk

    # ---- 官方激活名＝全网络同一激活（官方 Model 是全局 activation）-----------
    acts = set()
    for blk in t.blocks:
        if isinstance(blk.desc, NestedBottleneckDesc):
            acts.add(blk.desc.pre_activation.activation_name)
            acts.add(blk.desc.post_activation.activation_name)
    _check(len(acts) == 1, f'块激活不一致：{acts}（官方 Model 全局单一激活）')
    act_name = next(iter(acts))
    activation = {'ACTIVATION_SILU': 'silu', 'ACTIVATION_RELU': 'relu'}[act_name]
    _check(activation == 'silu', f'目前等构网络仅支持 silu，IR 是 {act_name}')

    import torch
    state: Dict[str, Any] = {}
    state.update(_read_first_conv(desc))

    nbt_p_gamma_any = False
    for blk in t.blocks:
        if blk.kind != 'nested_bottleneck_block':
            raise KtBinError(f'官方 trunk 第 {blk.kind} 块：等构网络只收 nested_bottleneck')
        blk_sd, meta = _read_nbt_block(blk, {})
        state.update(blk_sd)
        nbt_p_gamma_any = nbt_p_gamma_any or meta['p_has_scale']
    # ---- trunk final -------------------------------------------------------
    if t.trunk_norm_kind == 1:  # RMSNorm
        tip = t.trunk_tip_rmsnorm
        _check(tip.spatial, f'{tip.name}: 官方 b10 tip 是 spatial RMSNorm；'
                            '非 spatial 变体不在等构范围内')
        state['norm_trunkfinal.gamma'] = torch.from_numpy(
            _f32(tip.gamma.reshape(-1))).clone()
        state['norm_trunkfinal.beta'] = torch.from_numpy(
            _f32(tip.beta.reshape(-1))).clone()
        trunk_final_norm = 'rms_spatial'
    else:
        tip = t.trunk_tip_bn
        state['norm_trunkfinal.beta'] = torch.from_numpy(
            _f32(tip.bias.reshape(-1))).reshape(1, -1, 1, 1).clone()
        trunk_final_norm = 'fixup'

    # ---- policy head --------------------------------------------------------
    p = desc.policy_head
    _check(p.policy_out_channels == 2,
           f'policyOutChannels={p.policy_out_channels}（等构网络恒 2 通道）')
    state['policy_head.conv1p.weight'] = _torch(p.p1_conv.to_torch_weight())
    state['policy_head.conv1g.weight'] = _torch(p.g1_conv.to_torch_weight())
    state['policy_head.biasg.beta'] = torch.from_numpy(
        _f32(p.g1_bn.bias.reshape(-1))).reshape(1, -1, 1, 1).clone()
    state['policy_head.linear_g.weight'] = _torch(p.gpool_to_bias_mul.to_torch_weight())
    state['policy_head.bias2.beta'] = torch.from_numpy(
        _f32(p.p1_bn.bias.reshape(-1))).reshape(1, -1, 1, 1).clone()
    state['policy_head.conv2p.weight'] = _torch(p.p2_conv.to_torch_weight())
    state['policy_head.linear_pass.weight'] = _torch(p.gpool_to_pass_mul.to_torch_weight())
    state['policy_head.linear_pass.bias'] = torch.from_numpy(
        _f32(p.gpool_to_pass_bias.weights.reshape(-1))).clone()
    state['policy_head.linear_pass2.weight'] = _torch(p.gpool_to_pass_mul2.to_torch_weight())

    # ---- value head ----------------------------------------------------------
    v = desc.value_head
    state['value_head.conv1.weight'] = _torch(v.v1_conv.to_torch_weight())
    state['value_head.bias1.beta'] = torch.from_numpy(
        _f32(v.v1_bn.bias.reshape(-1))).reshape(1, -1, 1, 1).clone()
    state['value_head.linear2.weight'] = _torch(v.v2_mul.to_torch_weight())
    state['value_head.linear2.bias'] = torch.from_numpy(
        _f32(v.v2_bias.weights.reshape(-1))).clone()
    state['value_head.linear_valuehead.weight'] = _torch(v.v3_mul.to_torch_weight())
    state['value_head.linear_valuehead.bias'] = torch.from_numpy(
        _f32(v.v3_bias.weights.reshape(-1))).clone()
    # sv3 = 官方 misc[0:4] + moremisc[0:2]（官方导出器逐字：export_model_pytorch.py:822-830）
    state['value_head.linear_miscvaluehead.weight'] = _torch(
        v.sv3_mul.to_torch_weight()[:4])
    state['value_head.linear_miscvaluehead.bias'] = torch.from_numpy(
        _f32(v.sv3_bias.weights.reshape(-1)[:4])).clone()
    state['value_head.linear_moremiscvaluehead.weight'] = _torch(
        v.sv3_mul.to_torch_weight()[4:])
    state['value_head.linear_moremiscvaluehead.bias'] = torch.from_numpy(
        _f32(v.sv3_bias.weights.reshape(-1)[4:])).clone()
    state['value_head.conv_ownership.weight'] = _torch(v.v_ownership_conv.to_torch_weight())

    _pad_head_placeholders(desc, state, {
        'policy_outputs': 6, 'trunk_channels': t.trunk_num_channels,
        'in_channels': desc.num_input_channels,
        'value_channels': v.v1_conv.out_channels,
        'value_hidden': v.v2_mul.out_channels,
        'score_distr_components': 8,
    })

    cfg: Dict[str, Any] = {
        'in_channels': desc.num_input_channels,
        'global_channels': desc.num_input_global_channels,
        'trunk_channels': t.trunk_num_channels,
        'nbt_mid': t.mid_num_channels,
        'num_blocks': t.num_blocks,
        'num_inner_blocks': len(next(b for b in t.blocks
                                     if isinstance(b.desc, NestedBottleneckDesc)).desc.blocks) // 2,
        'nbt_p_gamma': nbt_p_gamma_any,  # γ_p 条件承载：跟随源文件 p 侧形态
        'trunk_final_norm': trunk_final_norm,
        'activation': activation,
        'policy_outputs': 6,
        'value_channels': v.v1_conv.out_channels,
        'value_hidden': v.v2_mul.out_channels,
        'score_distr_components': 8,
    }
    # 从结构推导的辅助超参（heads/blocks 内部形状都以 state_dict 校验为准，
    # cfg 只供构建时读：heads 用 c_mid/num_heads 反推）
    a0 = next(b for b in next(b for b in t.blocks
                              if isinstance(b.desc, NestedBottleneckDesc)).desc.blocks
              if b.kind == 'transformer_attention_block').desc
    cfg['num_heads'] = a0.num_heads
    f0 = next(b for b in next(b for b in t.blocks
                              if isinstance(b.desc, NestedBottleneckDesc)).desc.blocks
              if b.kind == 'transformer_ffn_block').desc
    cfg['ffn_hidden'] = f0.ffn_channels
    cfg['board_size'] = int(board_size)
    return state, cfg


# --------------------------------------------------------------------------- #
# 3. state_dict → IR（导出官方字节序）
# --------------------------------------------------------------------------- #
def _activation_from_state(state: Dict[str, Any], cfg: Dict[str, Any]) -> int:
    """我们 cfg 的 activation 字符串 → 官方枚举值（SILU=3 / RELU=1）。"""
    returned = str(cfg.get('activation', 'silu'))
    if returned == 'silu':
        return 3
    if returned == 'relu':
        return 1
    raise KtBinError(f'未知 activation：{returned!r}')


def _bn_identity(name: str, channels: int, scale: Optional[np.ndarray],
                 beta: np.ndarray) -> BatchNormDesc:
    """官方等效 BN：mean=0/var=1/scale=给定（或 1.0 缺省）/bias=β。

    ``scale is None`` ⇒ has_scale=False（head 三处的官方口径）。
    """
    c = int(channels)
    if scale is None:
        return BatchNormDesc(
            name=name, num_channels=c, epsilon=TextFloat('1e-20'),
            has_scale=False, has_bias=True,
            mean=np.zeros(c, np.float32), variance=np.ones(c, np.float32),
            scale=np.ones(c, np.float32), bias=_f32(beta.reshape(-1)))
    return BatchNormDesc(
        name=name, num_channels=c, epsilon=TextFloat('1e-20'),
        has_scale=True, has_bias=True,
        mean=np.zeros(c, np.float32), variance=np.ones(c, np.float32),
        scale=_f32(scale.reshape(-1)), bias=_f32(beta.reshape(-1)))


def _gamma_plus_one(g: Any) -> np.ndarray:
    """γ（训练侧 forward=x·(γ+1)+β）→ 官方文件 scale=γ+1。

    fp64 做加法、**最后一次性** cast fp32：对 fp64 γ（官方模型导入路径）
    精确和 s 本身是 fp32 值 ⇒ cast 回原值，位级无损；对 fp32 γ（自训
    checkpoint）等价官方导出器的单次 fp32 舍入。
    """
    return (np.asarray(g, dtype=np.float64).reshape(-1) + 1.0).astype(np.float32)


def _gamma_from_scale(scale: Any) -> np.ndarray:
    """官方文件 scale → 训练侧 γ（γ=scale−1）。

    **必须用 float64 做减法**：官方 scale 有大量落在 Sterbenz 精确域
    [0.5,2] 之外的值（实测 0.46 / 2.95e-7 / 2.6e-6 …），fp32 的
    ``scale−1`` 会先丢精度，导出侧 ``γ+1`` 再舍一次 → 双重舍入差 1 ULP
    （首个全量对拍实验的 971 字节 diff 全部来自这里）。fp64 下
    ``s−1`` 精确（53 位尾 MAN），导出侧 ``(γ64+1)→fp32`` 单次舍入
    回到**原 fp32 值**（精确和本身可表示）⇒ 位级无损往返。
    """
    return (np.asarray(scale, dtype=np.float64).reshape(-1) - 1.0)


def _conv(name: str, w: Any) -> ConvDesc:
    import numpy as _np
    arr = _np.asarray(w)
    _check(arr.ndim == 4, f'{name}: conv 权重应为 (oc,ic,y,x)，实得 {arr.shape}')
    return ConvDesc.from_torch_weight(name, _np.ascontiguousarray(arr))


def _mm(name: str, w: Any) -> MatMulDesc:
    import numpy as _np
    arr = _np.asarray(w)
    _check(arr.ndim == 2, f'{name}: matmul 权重应为 (out,in)，实得 {arr.shape}')
    # 必须经 from_torch_weight 转置成文件序 (ic,oc)；直接赋 weights 会把
    # torch 序原样落盘（首个发现的 diff 就在 model.linear_global）。
    return MatMulDesc.from_torch_weight(name, _np.ascontiguousarray(arr))


def _rope(name: str, freqs: Any) -> np.ndarray:
    arr = np.asarray(freqs, dtype=np.float32)
    _check(arr.ndim == 3 and arr.shape[2] == 2,
           f'{name}: rope_freqs 应为 (kv_heads, pairs, 2)，实得 {arr.shape}')
    return _f32(arr)


def _make_trunk(state: Dict[str, Any], cfg: Dict[str, Any],
                model_version: int) -> TrunkDesc:
    C = int(cfg['trunk_channels'])
    M = int(cfg['nbt_mid'])
    H = int(cfg['num_heads'])
    NB = int(cfg['num_blocks'])
    INNER = int(cfg['num_inner_blocks'])
    activation = _activation_from_state(state, cfg)
    gpool_ch = int(cfg.get('gpool_channels', 48))
    assert C == 384 and M == 192, '等构网络固定 b10 形态（384/192）'
    QD = M // H

    blocks: List[Block] = []
    for bi in range(NB):
        pb = f'blocks.{bi}'
        # p 侧 BN：cfg['nbt_p_gamma']=True ⇒ 一直写 scale=γ+1
        if cfg.get('nbt_p_gamma', False):
            p_scale = _gamma_plus_one(state[f'{pb}.normactconvp.norm.gamma'])
        else:
            p_scale = None
        pre_bn = _bn_identity(f'model.blocks.{bi}.normactconvp.norm', C,
                              p_scale, state[f'{pb}.normactconvp.norm.beta'])
        pre_act = ActivationDesc(name=f'model.blocks.{bi}.normactconvp.act',
                                 activation=activation)
        pre_conv = _conv(f'model.blocks.{bi}.normactconvp.conv',
                         state[f'{pb}.normactconvp.conv.weight'])
        units: List[Block] = []
        for ui in range(INNER):
            ab = f'{pb}.blockstack.{2 * ui}'
            units.append(Block(
                kind='transformer_attention_block',
                desc=TransformerAttentionDesc(
                    name=f'model.blocks.{bi}.blockstack.{2 * ui}',
                    num_heads=H, num_kv_heads=H,
                    q_head_dim=QD, v_head_dim=QD,
                    use_rope=True, learnable_rope=True,
                    pre_ln=TransformerRMSNormDesc(
                        name=f'model.blocks.{bi}.blockstack.{2 * ui}.norm1',
                        num_channels=M, epsilon=TextFloat('1e-06'),
                        weight=_f32(state[f'{ab}.norm1.weight'].reshape(-1))),
                    q_proj=_mm(f'model.blocks.{bi}.blockstack.{2 * ui}.q_proj',
                               state[f'{ab}.q_proj.weight']),
                    k_proj=_mm(f'model.blocks.{bi}.blockstack.{2 * ui}.k_proj',
                               state[f'{ab}.k_proj.weight']),
                    v_proj=_mm(f'model.blocks.{bi}.blockstack.{2 * ui}.v_proj',
                               state[f'{ab}.v_proj.weight']),
                    out_proj=_mm(f'model.blocks.{bi}.blockstack.{2 * ui}.out_proj',
                                 state[f'{ab}.out_proj.weight']),
                    rope_freqs_name=f'model.blocks.{bi}.blockstack.{2 * ui}.rope_freqs',
                    rope_num_kv_heads=H, rope_num_pairs=QD // 2,
                    rope_freqs=_rope(f'{ab}.rope_freqs', state[f'{ab}.rope_freqs']),
                )))
            fb = f'{pb}.blockstack.{2 * ui + 1}'
            units.append(Block(
                kind='transformer_ffn_block',
                desc=TransformerFFNDesc(
                    name=f'model.blocks.{bi}.blockstack.{2 * ui + 1}',
                    num_channels=M,
                    ffn_channels=int(cfg['ffn_hidden']),
                    use_swiglu=True,
                    pre_ln=TransformerRMSNormDesc(
                        name=f'model.blocks.{bi}.blockstack.{2 * ui + 1}.norm',
                        num_channels=M, epsilon=TextFloat('1e-06'),
                        weight=_f32(state[f'{fb}.norm.weight'].reshape(-1))),
                    linear1=_mm(f'model.blocks.{bi}.blockstack.{2 * ui + 1}.ffn_linear1',
                                state[f'{fb}.ffn_linear1.weight']),
                    linear2=MatMulDesc('', 0, 0, np.zeros(0, np.float32)),
                    linear_gate=MatMulDesc('', 0, 0, np.zeros(0, np.float32)),
                )))
            # 上面 linear2/gate 占位，下面补真实值（字段顺序：linear1, gate, linear2）
            units[-1].desc.linear2 = _mm(  # type: ignore[union-attr]
                f'model.blocks.{bi}.blockstack.{2 * ui + 1}.ffn_linear2',
                state[f'{fb}.ffn_linear2.weight'])
            units[-1].desc.linear_gate = _mm(  # type: ignore[union-attr]
                f'model.blocks.{bi}.blockstack.{2 * ui + 1}.ffn_linear_gate',
                state[f'{fb}.ffn_linear_gate.weight'])

        blocks.append(Block(
            kind='nested_bottleneck_block',
            desc=NestedBottleneckDesc(
                name=f'model.blocks.{bi}',
                num_blocks=len(units),
                pre_bn=pre_bn,
                pre_activation=pre_act,
                pre_conv=pre_conv,
                blocks=units,
                post_bn=_bn_identity(
                    f'model.blocks.{bi}.normactconvq.norm', M,
                    _gamma_plus_one(state[f'{pb}.normactconvq.norm.gamma']),
                    state[f'{pb}.normactconvq.norm.beta']),
                post_activation=ActivationDesc(
                    name=f'model.blocks.{bi}.normactconvq.act',
                    activation=activation),
                post_conv=_conv(f'model.blocks.{bi}.normactconvq.conv',
                                state[f'{pb}.normactconvq.conv.weight']),
            )))

    # trunk tip 跟随 cfg（缺省 fixup＝网络默认形态；官方 released 走 rms_spatial）
    tip_norm = cfg.get('trunk_final_norm', 'fixup')
    if tip_norm == 'rms_spatial':
        trunk_norm_kind = 1
        tip_bn = BatchNormDesc(
            'unused_trunk_tip_bn', 0, TextFloat.of(1.0), False, False,
            np.zeros(0, np.float32), np.zeros(0, np.float32),
            np.zeros(0, np.float32), np.zeros(0, np.float32))
        tip_rms = RMSNormDesc(
            name='model.norm_trunkfinal',
            num_channels=C,
            epsilon=TextFloat('1e-06'),   # 官方 str(1e-6)='1e-06'（补零）
            spatial=True,
            cgroup_size=0,
            gamma=_f32(state['norm_trunkfinal.gamma'].reshape(-1)),
            beta=_f32(state['norm_trunkfinal.beta'].reshape(-1)),
        )
    else:
        trunk_norm_kind = 0
        # fixup tip = NormMask 仅 β：hasScale=False + mean=0/var=1 + bias
        tip_bn = _bn_identity('model.norm_trunkfinal', C, None,
                              state['norm_trunkfinal.beta'])
        tip_rms = RMSNormDesc(
            'unused_trunk_tip_rmsnorm', 0, TextFloat.of(1.0), False, 0,
            np.zeros(0, np.float32), np.zeros(0, np.float32))

    return TrunkDesc(
        name='trunk',
        num_blocks=NB,
        trunk_num_channels=C,
        mid_num_channels=M,
        regular_num_channels=M - gpool_ch,
        dilated_num_channels=gpool_ch,
        gpool_num_channels=gpool_ch,
        trunk_norm_kind=trunk_norm_kind,
        trunk_options=(0, 0, 0, 0, 0),
        initial_conv=_conv('model.conv_spatial', state['conv_spatial.weight']),
        initial_matmul=_mm('model.linear_global', state['linear_global.weight']),
        blocks=blocks,
        trunk_tip_bn=tip_bn,
        trunk_tip_rmsnorm=tip_rms,
        trunk_tip_activation=ActivationDesc(
            name='model.act_trunkfinal',
            activation=activation),
        sgf_metadata_encoder=None,
    )


def _make_policy_head(state: Dict[str, Any], cfg: Dict[str, Any]) -> PolicyHeadDesc:
    P = int(cfg.get('policy_channels', 48))
    G = int(cfg.get('gpool_channels', 48))
    activation = _activation_from_state(state, cfg)
    # .bin 只装 2 个 policy 通道（π / π_opp，旧导出器同一约定）；训练网络的
    # conv2p/linear_pass2 是 6 行，这里取前 2 行。
    kp = 2
    return PolicyHeadDesc(
        name='model.policy_head',
        policy_out_channels=kp,
        policy_options=(0, 0, 0),
        p1_conv=_conv('model.policy_head.conv1p', state['policy_head.conv1p.weight']),
        g1_conv=_conv('model.policy_head.conv1g', state['policy_head.conv1g.weight']),
        g1_bn=_bn_identity('model.policy_head.biasg', G, None,
                           state['policy_head.biasg.beta']),
        g1_activation=ActivationDesc(name='model.policy_head.actg', activation=activation),
        gpool_to_bias_mul=_mm('model.policy_head.linear_g',
                              state['policy_head.linear_g.weight']),
        p1_bn=_bn_identity('model.policy_head.bias2', P, None,
                           state['policy_head.bias2.beta']),
        p1_activation=ActivationDesc(name='model.policy_head.act2', activation=activation),
        p2_conv=_conv('model.policy_head.conv2p',
                      np.asarray(state['policy_head.conv2p.weight'])[:kp]),
        gpool_to_pass_mul=_mm('model.policy_head.linear_pass',
                              state['policy_head.linear_pass.weight']),
        gpool_to_pass_bias=MatBiasDesc(name='model.policy_head.linear_pass_bias',
                                       num_channels=state['policy_head.linear_pass.bias'].shape[-1],
                                       weights=_f32(state['policy_head.linear_pass.bias'])),
        pass_activation=ActivationDesc(name='model.policy_head.act_pass',
                                       activation=activation),
        gpool_to_pass_mul2=_mm('model.policy_head.linear_pass2',
                               np.asarray(state['policy_head.linear_pass2.weight'])[:kp]),
    )


def _make_value_head(state: Dict[str, Any], cfg: Dict[str, Any]) -> ValueHeadDesc:
    V = int(cfg.get('value_channels', 96))
    activation = _activation_from_state(state, cfg)
    return ValueHeadDesc(
        name='model.value_head',
        value_options=(0, 0, 0),
        v1_conv=_conv('model.value_head.conv1', state['value_head.conv1.weight']),
        v1_bn=_bn_identity('model.value_head.bias1', V, None,
                           state['value_head.bias1.beta']),
        v1_activation=ActivationDesc(name='model.value_head.act1', activation=activation),
        v2_mul=_mm('model.value_head.linear2', state['value_head.linear2.weight']),
        v2_bias=MatBiasDesc(name='model.value_head.bias2',
                            num_channels=int(cfg.get('value_hidden', 96)),
                            weights=_f32(state['value_head.linear2.bias'])),
        v2_activation=ActivationDesc(name='model.value_head.act2', activation=activation),
        # sv3 = misc 前 4 行 + moremisc 前 2 行（官方导出器逐字：
        # export_model_pytorch.py:822-830）；训练网络是全宽 10/8，这里取前 K 行。
        v3_mul=_mm('model.value_head.linear_valuehead',
                   state['value_head.linear_valuehead.weight']),
        v3_bias=MatBiasDesc(name='model.value_head.bias_valuehead', num_channels=3,
                            weights=_f32(state['value_head.linear_valuehead.bias'])),
        sv3_mul=_mm('model.value_head.linear_miscvaluehead',
                    np.concatenate([
                        np.asarray(state['value_head.linear_miscvaluehead.weight'])[:4],
                        np.asarray(state['value_head.linear_moremiscvaluehead.weight'])[:2],
                    ], axis=0)),
        sv3_bias=MatBiasDesc(name='model.value_head.bias_miscvaluehead', num_channels=6,
                             weights=_f32(np.concatenate(
                                 [np.asarray(state['value_head.linear_miscvaluehead.bias'])[:4],
                                  np.asarray(state['value_head.linear_moremiscvaluehead.bias'])[:2]],
                                 axis=0))),
        v_ownership_conv=_conv('model.value_head.conv_ownership',
                               state['value_head.conv_ownership.weight']),
    )


#: 官方 modelVersion（"introduced transformers"；policyOutChannels 可 2/4）
MODEL_VERSION = 17


def state_to_model(state: Dict[str, Any], cfg: Dict[str, Any],
                   model_version: int = MODEL_VERSION,
                   name: str = OFFICIAL_MODEL_NAME,
                   multipliers: Optional[Dict[str, str]] = None) -> ModelDesc:
    """我们 state_dict+cfg → 官方 IR（``ModelDesc``）。

    ``multipliers``：7 个后处理倍率（TextFloat 文本）；缺省写官方默认
    （20/20/20/20/40/0.25/150）。注意 v17 的 shortterm_score 官方全集=150。
    """
    return ModelDesc(
        name=name,
        sha256='',
        model_version=model_version,
        num_input_channels=int(cfg['in_channels']),
        num_input_global_channels=int(cfg['global_channels']),
        td_score_multiplier=TextFloat((multipliers or {}).get('td_score_multiplier', '20.0')),
        score_mean_multiplier=TextFloat((multipliers or {}).get('score_mean_multiplier', '20.0')),
        score_stdev_multiplier=TextFloat((multipliers or {}).get('score_stdev_multiplier', '20.0')),
        lead_multiplier=TextFloat((multipliers or {}).get('lead_multiplier', '20.0')),
        variance_time_multiplier=TextFloat((multipliers or {}).get('variance_time_multiplier', '40.0')),
        shortterm_value_error_multiplier=TextFloat(
            (multipliers or {}).get('shortterm_value_error_multiplier', '0.25')),
        shortterm_score_error_multiplier=TextFloat(
            (multipliers or {}).get('shortterm_score_error_multiplier', '150.0')),
        meta_encoder_version=0,
        prefer_pass_alive_under_suicide_rules=False,
        prefer_exclude_territory_adjacent_to_atari=False,
        model_options=(0, 0, 0, 0, 0),
        trunk=_make_trunk(state, cfg, model_version),
        policy_head=_make_policy_head(state, cfg),
        value_head=_make_value_head(state, cfg),
    )


# --------------------------------------------------------------------------- #
# 3b. conv trunk 变体（b15c192 等 ResBlock/gpool，modelVersion ≤ 16）
# --------------------------------------------------------------------------- #
def _is_conv_model(desc: ModelDesc) -> bool:
    """v17 NBT 之外、块种类 ⊆ {ordinary, gpool} ⇒ conv trunk 变体。"""
    if desc.model_version >= 17:
        return False
    return {b.kind for b in desc.trunk.blocks} <= {'ordinary_block', 'gpool_block'}


def _read_resnorm(bn: BatchNormDesc, what: str
                  ) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """fixup BN（官方 write_bn 口径：mean=0/var=1 精确）→ (γ|None, β)。

    scale 存在 ⇒ γ=scale−1（fp64 机制，γ_gwdc1 语义）；mean/var **逐元素**
    精确校验（官方写出端就是 0/1，放偏差值会破坏字节往返）。
    """
    if not bool(np.all(bn.mean == 0)) or not bool(np.all(bn.variance == 1)):
        raise KtBinError(f'{what}: 非 identity mean/var（真实 running-stats BN 不在支持范围）')
    beta = _f32(bn.bias.reshape(-1))
    if bn.has_scale:
        return _gamma_from_scale(bn.scale), beta
    return None, beta


def model_to_state_conv(
    desc: ModelDesc,
    board_size: int = 19,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """官方 conv trunk .bin → KatagoConvNet (state_dict, cfg)。

    γ 条件承载（跟随源文件形态，与 v17 的 ``nbt_p_gamma`` 同哲学）：
      * ``trunk_pre_gamma``  ＝块 pre-norm（normact1）带 scale；
      * ``trunk_gpool_gamma``＝gpool 块 gpool norm 带 scale；
      * ``trunk_final_gamma``＝trunk tip 带 scale；
      * mid norm（normact2）γ 是网络结构必需（use_gamma=True），无条件造键
        （源无 scale ⇒ γ=0）。
    """
    import torch
    _check(_is_conv_model(desc),
           f'modelVersion {desc.model_version}：块种类不是 ordinary/gpool 残差 trunk')
    t = desc.trunk
    C = int(t.trunk_num_channels)
    Gt = int(t.gpool_num_channels)

    # ---- 官方 Model 全局单一激活 ------------------------------------------
    acts = set()
    for blk in t.blocks:
        acts.add(blk.desc.pre_activation.activation_name)   # type: ignore[union-attr]
        acts.add(blk.desc.mid_activation.activation_name)   # type: ignore[union-attr]
    acts.add(t.trunk_tip_activation.activation_name)
    p = desc.policy_head
    v = desc.value_head
    for a in (p.g1_activation, p.p1_activation, p.pass_activation,
              v.v1_activation, v.v2_activation):
        acts.add(a.activation_name)
    _check(len(acts) == 1, f'激活不一致：{acts}（官方 Model 全局单一激活）')
    activation = {'ACTIVATION_SILU': 'silu', 'ACTIVATION_RELU': 'relu'}[next(iter(acts))]

    state: Dict[str, Any] = {}
    state['stem.weight'] = _torch(t.initial_conv.to_torch_weight())
    state['global_fc.weight'] = _torch(t.initial_matmul.to_torch_weight())

    gpool_idx: list = []
    pre_gamma_any = False
    gpool_gamma_any = False
    for bi, blk in enumerate(t.blocks):
        d = blk.desc
        n = f'blocks.{bi}'
        if blk.kind == 'gpool_block':
            _check(isinstance(d, GlobalPoolingResidualBlockDesc), f'{d.name}: gpool 块类型不符')
            gpool_idx.append(bi)
            gg: GlobalPoolingResidualBlockDesc = d
            g_gamma, g_beta = _read_resnorm(gg.gpool_bn, gg.gpool_bn.name)
            if g_gamma is not None:
                gpool_gamma_any = True
                state[f'{n}.normact_g.gamma'] = torch.from_numpy(
                    g_gamma.reshape(-1)).clone()
            state[f'{n}.normact_g.beta'] = torch.from_numpy(
                g_beta.reshape(-1)).clone()
            state[f'{n}.conv1g.weight'] = _torch(gg.gpool_conv.to_torch_weight())
            state[f'{n}.linear_g.weight'] = _torch(gg.gpool_to_bias_mul.to_torch_weight())
        else:
            _check(isinstance(d, ResidualBlockDesc), f'{d.name}: ordinary 块类型不符')
        gamma1, beta1 = _read_resnorm(d.pre_bn, f'{d.name}.normactconv1.norm')
        if gamma1 is not None:
            pre_gamma_any = True
            state[f'{n}.normact1.gamma'] = torch.from_numpy(
                gamma1.reshape(-1)).clone()
        state[f'{n}.normact1.beta'] = torch.from_numpy(
            beta1.reshape(-1)).clone()
        state[f'{n}.conv1.weight'] = _torch(d.regular_conv.to_torch_weight())
        # mid γ：结构必需，无条件造键（源无 scale ⇒ γ=0）
        gamma2, beta2 = _read_resnorm(d.mid_bn, f'{d.name}.normactconv2.norm')
        mid_c = int(d.mid_bn.num_channels)
        gamma2_arr = gamma2 if gamma2 is not None else np.zeros(mid_c, np.float32)
        state[f'{n}.normact2.gamma'] = torch.from_numpy(
            gamma2_arr.reshape(-1)).clone()
        state[f'{n}.normact2.beta'] = torch.from_numpy(
            beta2.reshape(-1)).clone()
        state[f'{n}.conv2.weight'] = _torch(d.final_conv.to_torch_weight())

    # ---- trunk tip（conv 网络只支持 fixup BN；γ 条件承载）-------------------
    _check(int(t.trunk_norm_kind) == 0,
           f'trunkNormKind={t.trunk_norm_kind}：conv 网络只支持 fixup tip（0）')
    tip = t.trunk_tip_bn
    tip_gamma, tip_beta = _read_resnorm(tip, tip.name)
    tip_gamma_any = tip_gamma is not None
    if tip_gamma is not None:
        state['norm_trunkfinal.gamma'] = torch.from_numpy(
            tip_gamma.reshape(-1)).clone()
    state['norm_trunkfinal.beta'] = torch.from_numpy(
        tip_beta.reshape(-1)).clone()

    # ---- policy head（与 v17 读取同构：头 BN 只取 bias）---------------------
    _check(p.policy_out_channels == 2,
           f'policyOutChannels={p.policy_out_channels}（conv 分支恒 2 通道）')
    state['policy_head.conv1p.weight'] = _torch(p.p1_conv.to_torch_weight())
    state['policy_head.conv1g.weight'] = _torch(p.g1_conv.to_torch_weight())
    state['policy_head.biasg.beta'] = torch.from_numpy(
        _f32(p.g1_bn.bias.reshape(-1))).reshape(1, -1, 1, 1).clone()
    state['policy_head.linear_g.weight'] = _torch(p.gpool_to_bias_mul.to_torch_weight())
    state['policy_head.bias2.beta'] = torch.from_numpy(
        _f32(p.p1_bn.bias.reshape(-1))).reshape(1, -1, 1, 1).clone()
    state['policy_head.conv2p.weight'] = _torch(p.p2_conv.to_torch_weight())
    state['policy_head.linear_pass.weight'] = _torch(p.gpool_to_pass_mul.to_torch_weight())
    state['policy_head.linear_pass.bias'] = torch.from_numpy(
        _f32(p.gpool_to_pass_bias.weights.reshape(-1))).clone()
    state['policy_head.linear_pass2.weight'] = _torch(p.gpool_to_pass_mul2.to_torch_weight())

    # ---- value head ----------------------------------------------------------
    state['value_head.conv1.weight'] = _torch(v.v1_conv.to_torch_weight())
    state['value_head.bias1.beta'] = torch.from_numpy(
        _f32(v.v1_bn.bias.reshape(-1))).reshape(1, -1, 1, 1).clone()
    state['value_head.linear2.weight'] = _torch(v.v2_mul.to_torch_weight())
    state['value_head.linear2.bias'] = torch.from_numpy(
        _f32(v.v2_bias.weights.reshape(-1))).clone()
    state['value_head.linear_valuehead.weight'] = _torch(v.v3_mul.to_torch_weight())
    state['value_head.linear_valuehead.bias'] = torch.from_numpy(
        _f32(v.v3_bias.weights.reshape(-1))).clone()
    # sv3 = 官方 misc[0:4] + moremisc[0:2]（v15 写盘器同款拆分）
    state['value_head.linear_miscvaluehead.weight'] = _torch(
        v.sv3_mul.to_torch_weight()[:4])
    state['value_head.linear_miscvaluehead.bias'] = torch.from_numpy(
        _f32(v.sv3_bias.weights.reshape(-1)[:4])).clone()
    state['value_head.linear_moremiscvaluehead.weight'] = _torch(
        v.sv3_mul.to_torch_weight()[4:])
    state['value_head.linear_moremiscvaluehead.bias'] = torch.from_numpy(
        _f32(v.sv3_bias.weights.reshape(-1)[4:])).clone()
    state['value_head.conv_ownership.weight'] = _torch(v.v_ownership_conv.to_torch_weight())

    _pad_head_placeholders(desc, state, {
        'policy_outputs': 6, 'trunk_channels': C,
        'in_channels': desc.num_input_channels,
        'value_channels': v.v1_conv.out_channels,
        'value_hidden': v.v2_mul.out_channels,
        'score_distr_components': 8,
    })

    cfg: Dict[str, Any] = {
        'arch': 'conv',
        'in_channels': desc.num_input_channels,
        'global_channels': desc.num_input_global_channels,
        'trunk_channels': C,
        'mid_channels': int(t.mid_num_channels),
        'trunk_gpool_channels': Gt,
        'num_blocks': int(t.num_blocks),
        'gpool_block_indices': tuple(gpool_idx),
        'trunk_pre_gamma': pre_gamma_any,      # γ 条件承载：跟随源文件形态
        'trunk_gpool_gamma': gpool_gamma_any,
        'trunk_final_gamma': tip_gamma_any,
        'activation': activation,
        'policy_channels': int(p.p1_conv.out_channels),
        'gpool_channels': int(p.g1_conv.out_channels),
        'policy_outputs': 6,
        'value_channels': int(v.v1_conv.out_channels),
        'value_hidden': int(v.v2_mul.out_channels),
        'score_distr_components': 8,
        'board_size': int(board_size),
    }
    return state, cfg


def _make_trunk_conv(state: Dict[str, Any], cfg: Dict[str, Any],
                     activation: int) -> TrunkDesc:
    """conv state_dict+cfg → TrunkDesc（官方 write_trunk 的 v15 口径）。"""
    C = int(cfg['trunk_channels'])
    M = int(cfg['mid_channels'])
    G = int(cfg['trunk_gpool_channels'])
    NB = int(cfg['num_blocks'])
    gpool_set = set(int(i) for i in cfg.get('gpool_block_indices', ()))
    blocks: list = []
    for bi in range(NB):
        n = f'blocks.{bi}'
        pre_scale = (_gamma_plus_one(state[f'{n}.normact1.gamma'])
                     if f'{n}.normact1.gamma' in state else None)
        pre_bn = _bn_identity(f'model.blocks.{bi}.normactconv1.norm', C, pre_scale,
                              state[f'{n}.normact1.beta'])
        pre_act = ActivationDesc(name=f'model.blocks.{bi}.normactconv1.act',
                                 activation=activation)
        # mid BN 通道数＝conv1 输出（普通块 M、gpool 块 M−G）
        mid_c = int(np.asarray(state[f'{n}.conv1.weight']).shape[0])
        mid_bn = _bn_identity(f'model.blocks.{bi}.normactconv2.norm', mid_c,
                              _gamma_plus_one(state[f'{n}.normact2.gamma']),
                              state[f'{n}.normact2.beta'])
        mid_act = ActivationDesc(name=f'model.blocks.{bi}.normactconv2.act',
                                 activation=activation)
        final_conv = _conv(f'model.blocks.{bi}.normactconv2.conv',
                           state[f'{n}.conv2.weight'])
        if bi in gpool_set:
            g_scale = (_gamma_plus_one(state[f'{n}.normact_g.gamma'])
                       if f'{n}.normact_g.gamma' in state else None)
            blocks.append(Block(
                kind='gpool_block',
                desc=GlobalPoolingResidualBlockDesc(
                    name=f'model.blocks.{bi}',
                    pre_bn=pre_bn,
                    pre_activation=pre_act,
                    regular_conv=_conv(f'model.blocks.{bi}.normactconv1.convpool.conv1r',
                                       state[f'{n}.conv1.weight']),
                    gpool_conv=_conv(f'model.blocks.{bi}.normactconv1.convpool.conv1g',
                                     state[f'{n}.conv1g.weight']),
                    gpool_bn=_bn_identity(f'model.blocks.{bi}.normactconv1.convpool.normg',
                                          G, g_scale, state[f'{n}.normact_g.beta']),
                    gpool_activation=ActivationDesc(
                        name=f'model.blocks.{bi}.normactconv1.convpool.actg',
                        activation=activation),
                    gpool_to_bias_mul=_mm(
                        f'model.blocks.{bi}.normactconv1.convpool.linear_g',
                        state[f'{n}.linear_g.weight']),
                    mid_bn=mid_bn,
                    mid_activation=mid_act,
                    final_conv=final_conv,
                )))
        else:
            blocks.append(Block(
                kind='ordinary_block',
                desc=ResidualBlockDesc(
                    name=f'model.blocks.{bi}',
                    pre_bn=pre_bn,
                    pre_activation=pre_act,
                    regular_conv=_conv(f'model.blocks.{bi}.normactconv1.conv',
                                       state[f'{n}.conv1.weight']),
                    mid_bn=mid_bn,
                    mid_activation=mid_act,
                    final_conv=final_conv,
                )))
    # fixup tip：γ 条件承载（与 model_to_state_conv 对称）
    tip_scale = (_gamma_plus_one(state['norm_trunkfinal.gamma'])
                 if 'norm_trunkfinal.gamma' in state else None)
    tip_bn = _bn_identity('model.norm_trunkfinal', C, tip_scale,
                          state['norm_trunkfinal.beta'])
    return TrunkDesc(
        name='trunk',
        num_blocks=NB,
        trunk_num_channels=C,
        mid_num_channels=M,
        regular_num_channels=M - G,
        dilated_num_channels=G,
        gpool_num_channels=G,
        trunk_norm_kind=0,
        trunk_options=(0, 0, 0, 0, 0),
        initial_conv=_conv('model.conv_spatial', state['stem.weight']),
        initial_matmul=_mm('model.linear_global', state['global_fc.weight']),
        blocks=blocks,
        trunk_tip_bn=tip_bn,
        trunk_tip_rmsnorm=RMSNormDesc(
            'unused_trunk_tip_rmsnorm', 0, TextFloat.of(1.0), False, 0,
            np.zeros(0, np.float32), np.zeros(0, np.float32)),
        trunk_tip_activation=ActivationDesc(
            name='model.act_trunkfinal', activation=activation),
        sgf_metadata_encoder=None,
    )


#: conv 变体缺省（官方 b15c192 是 v15；multipliers 沿用官方默认）
CONV_MODEL_VERSION = 15
CONV_MODEL_NAME = 'b15c192'


def state_to_model_conv(state: Dict[str, Any], cfg: Dict[str, Any],
                        model_version: int = CONV_MODEL_VERSION,
                        name: str = CONV_MODEL_NAME,
                        multipliers: Optional[Dict[str, str]] = None) -> ModelDesc:
    """conv state_dict+cfg → 官方 IR（``ModelDesc``，v15 无 options/dummies）。"""
    activation = _activation_from_state(state, cfg)
    m = multipliers or {}
    return ModelDesc(
        name=name,
        sha256='',
        model_version=int(model_version),
        num_input_channels=int(cfg['in_channels']),
        num_input_global_channels=int(cfg['global_channels']),
        td_score_multiplier=TextFloat(m.get('td_score_multiplier', '20.0')),
        score_mean_multiplier=TextFloat(m.get('score_mean_multiplier', '20.0')),
        score_stdev_multiplier=TextFloat(m.get('score_stdev_multiplier', '20.0')),
        lead_multiplier=TextFloat(m.get('lead_multiplier', '20.0')),
        variance_time_multiplier=TextFloat(m.get('variance_time_multiplier', '40.0')),
        shortterm_value_error_multiplier=TextFloat(
            m.get('shortterm_value_error_multiplier', '0.25')),
        shortterm_score_error_multiplier=TextFloat(
            m.get('shortterm_score_error_multiplier', '150.0')),
        meta_encoder_version=0,
        prefer_pass_alive_under_suicide_rules=False,
        prefer_exclude_territory_adjacent_to_atari=False,
        model_options=(0, 0, 0, 0, 0),
        trunk=_make_trunk_conv(state, cfg, activation),
        policy_head=_make_policy_head(state, cfg),
        value_head=_make_value_head(state, cfg),
    )


def _conv_cfg_from_state(state: Dict[str, Any]) -> Dict[str, Any]:
    """裸 conv state_dict（无 ktbin 盒子）→ cfg（全部从形状推导）。

    供 ``pth_to_bin`` 的裸 pth 路径：键名（stem./global_fc./blocks.N.）即
    KatagoConvNet 的结构，激活缺省 relu（b15c192 口径）。
    """

    def shp(k: str) -> tuple:
        return tuple(np.asarray(state[k]).shape)

    _check('stem.weight' in state and 'global_fc.weight' in state,
           '裸 pth 缺 stem.weight/global_fc.weight：无法识别为 conv 网络')
    c_in, C = int(shp('stem.weight')[1]), int(shp('stem.weight')[0])
    g_in = int(shp('global_fc.weight')[1])
    nbs = [int(k.split('.')[1]) for k in state
           if k.startswith('blocks.') and k.endswith('.conv2.weight')]
    _check(nbs, '裸 pth 无 blocks.N.conv2.weight 键')
    nb = max(nbs) + 1
    gpool_idx = tuple(i for i in range(nb)
                      if f'blocks.{i}.conv1g.weight' in state
                      and f'blocks.{i}.normact_g.beta' in state)
    mid = C
    for i in range(nb):
        if i not in gpool_idx:
            mid = int(shp(f'blocks.{i}.conv1.weight')[0])
            break
    gt = int(shp(f'blocks.{gpool_idx[0]}.conv1g.weight')[0]) if gpool_idx else 0
    # γ 条件承载的一致性（结构上要么全有要么全无）
    pre_keys = [f'blocks.{i}.normact1.gamma' in state for i in range(nb)]
    _check(len(set(pre_keys)) == 1, 'normact1.gamma 键跨块不一致')
    _check(all(f'blocks.{i}.normact2.gamma' in state for i in range(nb)),
           'normact2.gamma 缺失（mid γ 是结构必需）')
    gk = [f'blocks.{i}.normact_g.gamma' in state for i in gpool_idx]
    _check(len(set(gk)) <= 1, 'normact_g.gamma 键跨 gpool 块不一致')
    return {
        'arch': 'conv',
        'in_channels': c_in,
        'global_channels': g_in,
        'trunk_channels': C,
        'mid_channels': mid,
        'trunk_gpool_channels': gt,
        'num_blocks': nb,
        'gpool_block_indices': gpool_idx,
        'trunk_pre_gamma': all(pre_keys),
        'trunk_gpool_gamma': all(gk) if gk else False,
        'trunk_final_gamma': 'norm_trunkfinal.gamma' in state,
        'activation': 'relu',
        'policy_channels': int(shp('policy_head.conv1p.weight')[0]),
        'gpool_channels': int(shp('policy_head.conv1g.weight')[0]),
        'policy_outputs': int(shp('policy_head.conv2p.weight')[0]),
        'value_channels': int(shp('value_head.conv1.weight')[0]),
        'value_hidden': int(shp('value_head.linear2.weight')[0]),
        'score_distr_components': int(shp('value_head.linear_s3.weight')[0]),
        'board_size': 19,
    }


# --------------------------------------------------------------------------- #
# 4. pth 盒子 / 顶层 API
# --------------------------------------------------------------------------- #
def None_or_deflate(raw: bytes) -> bytes:  # noqa: N802 —— 顶层可读性
    """.bin 输入也需要信封成串：给 payload 合成一段合法 deflate。"""
    c = zlib.compressobj(9, zlib.DEFLATED, -15)
    return c.compress(raw) + c.flush()


def load_bin(path: str) -> Tuple[ModelDesc, GzipEnvelope]:
    """官方 .bin / .bin.gz → (IR, 信封)。信封记录原容器全部字节段。

    ``env.payload`` 是动态属性（不在 __slots__）：gzip 时=解出载荷，
    .bin 时=原文件字节。导入方据此校验/导出方据此判断能否复用容器。
    """
    with open(path, 'rb') as f:
        raw = f.read()
    if raw[:2] == GZIP_MAGIC:
        env = GzipEnvelope.parse(raw)
        env.payload = kt_gunzip(env.deflate)
        model = parse_model(env.payload)
        return model, env
    model = parse_model(raw)
    env = GzipEnvelope(
        header=GZIP_MAGIC + bytes([8, 0]) + struct.pack('<I', 0) + bytes([0, 3]),
        deflate=None_or_deflate(raw),
        trailer=struct.pack('<II', zlib.crc32(raw) & 0xFFFFFFFF,
                            len(raw) % (1 << 32)),
    )
    env.payload = raw
    return model, env


def raw_is_gzip(path: str) -> bool:
    with open(path, 'rb') as f:
        return f.read(2) == GZIP_MAGIC


def _payload_of(model: ModelDesc) -> bytes:
    """IR → 官方字节 payload（无损写出端）。"""
    return serialize_model(model)


def _torch_load(path: str) -> Any:
    import torch
    return torch.load(path, map_location='cpu', weights_only=False)


# --------------------------------------------------------------------------- #
# bin ↔ pth（顶层 API）
# --------------------------------------------------------------------------- #
def bin_to_pth(bin_path: str, out_pth: str, *, board_size: int = 19) -> Dict[str, Any]:
    """官方 .bin(.gz) → 我们的 pth 盒子（含 gzip 信封 + cfg）。

    盒子里的 ``model`` 是**官方 295 键 state_dict**（NbtTfNet 用盒内 cfg 构建
    后 strict-load：missing=unexpected=∅）。γ/β 已按官方语义换算
    （γ=scale−1；RMSNorm tip 一维 γ/β）。
    """
    import torch
    model, env = load_bin(bin_path)
    if _is_conv_model(model):
        state, cfg = model_to_state_conv(model, board_size=board_size)
    else:
        state, cfg = model_to_state(model, board_size=board_size)
    is_gz = raw_is_gzip(bin_path)
    box: Dict[str, Any] = {
        'format': _PTH_FORMAT,
        'model': state,
        'cfg': cfg,
        'bin': {
            'model_version': int(model.model_version),
            'name': model.name,
            'multipliers': {
                'td_score_multiplier': model.td_score_multiplier.text,
                'score_mean_multiplier': model.score_mean_multiplier.text,
                'score_stdev_multiplier': model.score_stdev_multiplier.text,
                'lead_multiplier': model.lead_multiplier.text,
                'variance_time_multiplier': model.variance_time_multiplier.text,
                'shortterm_value_error_multiplier':
                    model.shortterm_value_error_multiplier.text,
                'shortterm_score_error_multiplier':
                    model.shortterm_score_error_multiplier.text,
            },
            'meta_encoder_version': int(model.meta_encoder_version),
            'prefer_pass_alive_under_suicide_rules':
                bool(model.prefer_pass_alive_under_suicide_rules),
            'prefer_exclude_territory_adjacent_to_atari':
                bool(model.prefer_exclude_territory_adjacent_to_atari),
            'model_options': [int(v) for v in model.model_options],
            'trunk_options': [int(v) for v in model.trunk.trunk_options],
            'policy_options': [int(v) for v in model.policy_head.policy_options],
            'value_options': [int(v) for v in model.value_head.value_options],
            'gzip': ({'header': env.header, 'deflate': env.deflate,
                      'trailer': env.trailer} if is_gz else None),
            'payload_sha256': hashlib.sha256(env.payload).hexdigest(),
        },
    }
    torch.save(box, out_pth)
    return box


def _envelope_from_box(bin_meta: Dict[str, Any]) -> Optional[GzipEnvelope]:
    gh = bin_meta.get('gzip')
    if not gh:
        return None
    return GzipEnvelope(gh['header'], gh['deflate'], gh['trailer'])


def pth_to_bin(pth_path: str, out_path: str, *,
               verify_roundtrip: bool = True) -> Dict[str, Any]:
    """pth 盒子 → 官方 `.bin(.gz)`。

    - `.gz` 后缀：``bin.gzip`` 信封存在**且** payload 与导入时逐字节一致
      ⇒ 写 = 头 + 原 deflate 流 + 尾（对官方模型 = SHA256 逐位还原）；
      否则合成新容器（GNU gzip 复现压缩，mtime=0）。
    - 非 `.gz`：直接写 payload（.bin）。
    - ``verify_roundtrip=True``：写后立即回读做容器 CRC/ISIZE + 载荷 byte-diff。
    """
    obj = _torch_load(pth_path)
    if isinstance(obj, dict) and obj.get('format') == _PTH_FORMAT:
        state = obj['model']
        cfg = obj.get('cfg', {})
        bin_meta = obj.get('bin', {})
    else:
        # 裸 state_dict（无盒子）：按键名识别 conv 网络，cfg 从形状推导
        state = obj
        if isinstance(obj, dict) and isinstance(obj.get('state_dict'), dict):
            state = obj['state_dict']
        _check(isinstance(state, dict) and bool(state),
               f'{pth_path}: 不认识的 pth 结构（既非 ktbin/1 盒子也非 state_dict）')
        cfg = _conv_cfg_from_state(state)
        bin_meta = {}
    if str(cfg.get('arch', '')) == 'conv':
        model = state_to_model_conv(
            state, cfg,
            model_version=int(bin_meta.get('model_version', CONV_MODEL_VERSION)),
            name=str(bin_meta.get('name', CONV_MODEL_NAME)),
            multipliers=bin_meta.get('multipliers'))
    else:
        model = state_to_model(
            state, cfg,
            model_version=int(bin_meta.get('model_version', MODEL_VERSION)),
            name=str(bin_meta.get('name', OFFICIAL_MODEL_NAME)),
            multipliers=bin_meta.get('multipliers'))
    payload = _payload_of(model)

    container_reused = False
    if out_path.lower().endswith('.gz'):
        env0 = _envelope_from_box(bin_meta)
        reuse = False
        if env0 is not None:
            reuse = (kt_gunzip(env0.deflate) == payload)
        if reuse:
            out_bytes = env0.container_bytes()
            container_reused = True
        else:
            out_bytes = GzipEnvelope.for_payload(
                payload, fname='model.bin').container_bytes()
        _write_bytes(out_path, out_bytes)
    else:
        _write_bytes(out_path, payload)

    if verify_roundtrip:
        _verify_written(out_path, payload)
    info = {'out': out_path,
            'payload_sha256': hashlib.sha256(payload).hexdigest(),
            'container_reused': container_reused}
    with open(out_path, 'rb') as f:
        info['file_sha256'] = hashlib.sha256(f.read()).hexdigest()
    return info


def _write_bytes(path: str, data: bytes) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, 'wb') as f:
        f.write(data)


def _verify_written(out_path: str, expect_payload: bytes) -> None:
    """写后回读：容器层（CRC/ISIZE）+ 载荷层（byte-diff——官方 hash 承诺
    建立在**字节**一致上，不是等价类）。"""
    with open(out_path, 'rb') as f:
        raw = f.read()
    if raw[:2] == GZIP_MAGIC:
        env = GzipEnvelope.parse(raw)
        got = kt_gunzip(env.deflate)
    else:
        got = raw
    _check(got == expect_payload,
           f'回读不一致：{out_path} 的 payload 与刚写进去的不同'
           f'（{len(got)} vs {len(expect_payload)} 字节）')


def export_pth_to_bin(pth_path: str, out_path: str, **kw: Any) -> Dict[str, Any]:
    """别名：``pth_to_bin``。"""
    return pth_to_bin(pth_path, out_path, **kw)


def import_bin_to_pth(bin_path: str, out_pth: str, **kw: Any) -> Dict[str, Any]:
    """别名：``bin_to_pth``。"""
    return bin_to_pth(bin_path, out_pth, **kw)
