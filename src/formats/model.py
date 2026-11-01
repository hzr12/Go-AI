"""trunk / policy / value / `ModelDesc` —— 整个网络的顶层结构。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from src.formats.binio import (
    _EMPTY_F32,
    _Reader,
    _Writer,
    ModelFormatError,
    TextFloat,
    UnsupportedModelVersionError,
    check_name_valid,
)
from src.formats.header import (
    ACTIVATION_RELU,
    LATEST_MODEL_VERSION,
    NUM_INPUT_META_CHANNELS,
    OLDEST_MODEL_VERSION,
    TRUNK_NORM_KIND_RMSNORM,
    TRUNK_NORM_KIND_STANDARD,
)
from src.formats.descriptors import (
    ActivationDesc,
    BatchNormDesc,
    ConvDesc,
    MatBiasDesc,
    MatMulDesc,
    RMSNormDesc,
)
from src.formats.blocks import (
    Block,
    GlobalPoolingResidualBlockDesc,
    ResidualBlockDesc,
    _unused_bn,
    _unused_rmsnorm,
    read_block_stack,
)

# ---------------------------------------------------------------------------
# trunk / heads / model
# ---------------------------------------------------------------------------


@dataclass
class SGFMetadataEncoderDesc:
    """`SGFMetadataEncoderDesc`（`desc.h:347-371`）。

    只在 `meta_encoder_version > 0` 时存在（`desc.cpp:1731`）。写入端把 feature mask
    折进第一个 matmul（`export_model_pytorch.py:667`），所以文件里看不出 mask。
    """

    name: str
    num_input_meta_channels: int
    mul1: MatMulDesc
    bias1: MatBiasDesc
    act1: ActivationDesc
    mul2: MatMulDesc
    bias2: MatBiasDesc
    act2: ActivationDesc
    mul3: MatMulDesc

    @property
    def num_parameters(self) -> int:
        return (
            self.mul1.num_parameters
            + self.bias1.num_parameters
            + self.mul2.num_parameters
            + self.bias2.num_parameters
            + self.mul3.num_parameters
        )

    @property
    def num_file_floats(self) -> int:
        return (
            self.mul1.num_file_floats
            + self.bias1.num_file_floats
            + self.mul2.num_file_floats
            + self.bias2.num_file_floats
            + self.mul3.num_file_floats
        )

    @classmethod
    def read(cls, r: _Reader, model_version: int, meta_encoder_version: int) -> "SGFMetadataEncoderDesc":
        name = r.token()
        num_input_meta_channels = r.integer(f"{name}: numInputMetaChannels")
        # `desc.cpp:1584-1588`
        expected = NUM_INPUT_META_CHANNELS.get(meta_encoder_version)
        if expected is None:
            raise UnsupportedModelVersionError(
                f"{name}: metaEncoderVersion {meta_encoder_version} is not implemented"
            )
        if num_input_meta_channels != expected:
            raise ModelFormatError(
                f"{name}: number of in channels ({num_input_meta_channels}) did not match "
                f"expected ({expected})"
            )

        mul1 = MatMulDesc.read(r)
        bias1 = MatBiasDesc.read(r)
        act1 = ActivationDesc.read(r, model_version)
        mul2 = MatMulDesc.read(r)
        bias2 = MatBiasDesc.read(r)
        act2 = ActivationDesc.read(r, model_version)
        mul3 = MatMulDesc.read(r)

        # `desc.cpp:1601-1618`
        if mul1.out_channels != bias1.num_channels:
            raise ModelFormatError(
                f"{name}: mul1.outChannels ({mul1.out_channels}) != "
                f"bias1.numChannels ({bias1.num_channels})"
            )
        if mul2.in_channels != mul1.out_channels:
            raise ModelFormatError(
                f"{name}: mul2.inChannels ({mul2.in_channels}) != mul1.outChannels ({mul1.out_channels})"
            )
        if mul2.out_channels != bias2.num_channels:
            raise ModelFormatError(
                f"{name}: mul2.outChannels ({mul2.out_channels}) != "
                f"bias2.numChannels ({bias2.num_channels})"
            )
        if mul2.out_channels != mul3.in_channels:
            raise ModelFormatError(
                f"{name}: mul2.outChannels ({mul2.out_channels}) != mul3.inChannels ({mul3.in_channels})"
            )
        return cls(name, num_input_meta_channels, mul1, bias1, act1, mul2, bias2, act2, mul3)

    def write(self, w: _Writer, model_version: int) -> None:
        w.token(self.name)
        w.token(self.num_input_meta_channels)
        self.mul1.write(w)
        self.bias1.write(w)
        self.act1.write(w, model_version)
        self.mul2.write(w)
        self.bias2.write(w)
        self.act2.write(w, model_version)
        self.mul3.write(w)


@dataclass
class TrunkDesc:
    """`TrunkDesc`（`desc.h:380-421`）。

     坑 #9 / #11：通道数共 6 个（numBlocks 之后），第 4 个是源码里标 `//unused` 的
    `dilated_num_channels`，但它在文件里，必须原样往返。写入端填 `c_gpool`
    （`export_model_pytorch.py:682`），第 3 个 `regular_num_channels` 填 `c_mid - c_gpool`。

     `trunk_norm_kind` 决定 trunk tip 是 `BatchNormDesc` 还是 `RMSNormDesc`
    （`desc.cpp:1752-1765`），两者在文件里互斥。
    """

    name: str
    num_blocks: int
    trunk_num_channels: int
    mid_num_channels: int
    regular_num_channels: int
    dilated_num_channels: int
    gpool_num_channels: int
    trunk_norm_kind: int
    trunk_options: Tuple[int, ...]
    initial_conv: ConvDesc
    initial_matmul: MatMulDesc
    blocks: List[Block]
    trunk_tip_activation: ActivationDesc
    trunk_tip_bn: BatchNormDesc
    trunk_tip_rmsnorm: RMSNormDesc
    sgf_metadata_encoder: Optional[SGFMetadataEncoderDesc] = None

    @property
    def num_parameters(self) -> int:
        total = self.initial_conv.num_parameters + self.initial_matmul.num_parameters
        if self.sgf_metadata_encoder is not None:
            total += self.sgf_metadata_encoder.num_parameters
        total += sum(b.num_parameters for b in self.blocks)
        # 没用上的那个 tip norm 权重数组是空的，两个都加也安全（`desc.cpp:1907`）
        total += self.trunk_tip_bn.num_parameters + self.trunk_tip_rmsnorm.num_parameters
        return total

    @property
    def num_file_floats(self) -> int:
        total = self.initial_conv.num_file_floats + self.initial_matmul.num_file_floats
        if self.sgf_metadata_encoder is not None:
            total += self.sgf_metadata_encoder.num_file_floats
        total += sum(b.num_file_floats for b in self.blocks)
        total += self.trunk_tip_bn.num_file_floats + self.trunk_tip_rmsnorm.num_file_floats
        return total

    @property
    def spatial_conv_depth(self) -> float:
        """只算普通 / gpool 残差块的卷积深度，transformer 与 nested 容器不计
        （对应 `desc.cpp` 的 `iterConvLayers` 语义）。"""
        total = self.initial_conv.spatial_conv_depth
        for b in self.blocks:
            if isinstance(b.desc, ResidualBlockDesc):
                total += (
                    b.desc.regular_conv.spatial_conv_depth
                    + b.desc.final_conv.spatial_conv_depth
                )
            elif isinstance(b.desc, GlobalPoolingResidualBlockDesc):
                total += (
                    b.desc.regular_conv.spatial_conv_depth
                    + b.desc.final_conv.spatial_conv_depth
                )
        return total

    def has_any_transformer_blocks(self) -> bool:
        return any(_block_has_transformer(b) for b in self.blocks)

    def has_any_nested_bottleneck_blocks(self) -> bool:
        return any(b.kind == "nested_bottleneck_block" for b in self.blocks)

    @classmethod
    def read(cls, r: _Reader, model_version: int, meta_encoder_version: int) -> "TrunkDesc":
        name = r.token()
        num_blocks = r.integer(f"{name}: numBlocks")
        trunk_num_channels = r.integer(f"{name}: trunkNumChannels")
        mid_num_channels = r.integer(f"{name}: midNumChannels")
        regular_num_channels = r.integer(f"{name}: regularNumChannels")
        dilated_num_channels = r.integer(f"{name}: dilatedNumChannels")
        gpool_num_channels = r.integer(f"{name}: gpoolNumChannels")

        trunk_norm_kind = TRUNK_NORM_KIND_STANDARD
        trunk_options: Tuple[int, ...] = ()
        if model_version >= 15:
            # `desc.cpp:1685-1702`
            trunk_norm_kind = r.integer(f"{name}: trunkNormKind")
            labels = "BCDEF"
            options = []
            for label in labels:
                val = r.integer(f"{name}: trunk option {label}")
                if val != 0:
                    raise ModelFormatError(
                        f"{name}: unknown/unsupported trunk option {label}: {val}"
                    )
                options.append(val)
            trunk_options = tuple(options)
            if trunk_norm_kind not in (TRUNK_NORM_KIND_STANDARD, TRUNK_NORM_KIND_RMSNORM):
                raise ModelFormatError(
                    f"{name}: unknown or unsupported trunk norm kind: {trunk_norm_kind}"
                )

        # `desc.cpp:1706-1711`
        if num_blocks < 1:
            raise ModelFormatError(f"{name}: trunk num blocks must be positive")
        if (
            trunk_num_channels <= 0
            or mid_num_channels <= 0
            or regular_num_channels <= 0
            or gpool_num_channels <= 0
        ):
            raise ModelFormatError(f"{name}: all numbers of channels must be positive")

        initial_conv = ConvDesc.read(r)
        if initial_conv.out_channels != trunk_num_channels:
            raise ModelFormatError(
                f"{name}: initialConv.outChannels ({initial_conv.out_channels}) != "
                f"trunkNumChannels ({trunk_num_channels})"
            )
        initial_matmul = MatMulDesc.read(r)
        if initial_matmul.out_channels != trunk_num_channels:
            raise ModelFormatError(
                f"{name}: initialMatMul.outChannels ({initial_matmul.out_channels}) != "
                f"trunkNumChannels ({trunk_num_channels})"
            )

        sgf_metadata_encoder: Optional[SGFMetadataEncoderDesc] = None
        if meta_encoder_version > 0:
            sgf_metadata_encoder = SGFMetadataEncoderDesc.read(
                r, model_version, meta_encoder_version
            )
            expected_meta = NUM_INPUT_META_CHANNELS[meta_encoder_version]
            if expected_meta != sgf_metadata_encoder.mul1.in_channels:
                raise ModelFormatError(
                    f"{name}: sgfMetadataEncoder.mul1.inChannels "
                    f"({sgf_metadata_encoder.mul1.in_channels}) != numInputMetaChannels "
                    f"({expected_meta})"
                )
            if sgf_metadata_encoder.mul3.out_channels != trunk_num_channels:
                raise ModelFormatError(
                    f"{name}: sgfMetadataEncoder.mul3.outChannels "
                    f"({sgf_metadata_encoder.mul3.out_channels}) != trunkNumChannels "
                    f"({trunk_num_channels})"
                )

        blocks = read_block_stack(r, model_version, name, num_blocks, trunk_num_channels)

        if trunk_norm_kind == TRUNK_NORM_KIND_STANDARD:
            trunk_tip_bn = BatchNormDesc.read(r)
            trunk_tip_rmsnorm = _unused_rmsnorm()
            if trunk_tip_bn.num_channels != trunk_num_channels:
                raise ModelFormatError(
                    f"{name}: trunkTipBN.numChannels ({trunk_tip_bn.num_channels}) != "
                    f"trunkNumChannels ({trunk_num_channels})"
                )
        else:
            trunk_tip_bn = _unused_bn()
            trunk_tip_rmsnorm = RMSNormDesc.read(r)
            if trunk_tip_rmsnorm.num_channels != trunk_num_channels:
                raise ModelFormatError(
                    f"{name}: trunkTipRMSNorm.numChannels ({trunk_tip_rmsnorm.num_channels}) != "
                    f"trunkNumChannels ({trunk_num_channels})"
                )

        trunk_tip_activation = ActivationDesc.read(r, model_version)

        return cls(
            name=name,
            num_blocks=num_blocks,
            trunk_num_channels=trunk_num_channels,
            mid_num_channels=mid_num_channels,
            regular_num_channels=regular_num_channels,
            dilated_num_channels=dilated_num_channels,
            gpool_num_channels=gpool_num_channels,
            trunk_norm_kind=trunk_norm_kind,
            trunk_options=trunk_options,
            initial_conv=initial_conv,
            initial_matmul=initial_matmul,
            blocks=blocks,
            trunk_tip_activation=trunk_tip_activation,
            trunk_tip_bn=trunk_tip_bn,
            trunk_tip_rmsnorm=trunk_tip_rmsnorm,
            sgf_metadata_encoder=sgf_metadata_encoder,
        )

    def write(self, w: _Writer, model_version: int, meta_encoder_version: int) -> None:
        w.token(self.name)
        w.token(self.num_blocks)
        w.token(self.trunk_num_channels)
        w.token(self.mid_num_channels)
        w.token(self.regular_num_channels)
        w.token(self.dilated_num_channels)
        w.token(self.gpool_num_channels)
        if model_version >= 15:
            w.token(self.trunk_norm_kind)
            for val in self.trunk_options:
                w.token(val)
        self.initial_conv.write(w)
        self.initial_matmul.write(w)
        if meta_encoder_version > 0:
            if self.sgf_metadata_encoder is None:
                raise ModelFormatError(
                    f"{self.name}: metaEncoderVersion is {meta_encoder_version} but there is "
                    "no sgf_metadata_encoder"
                )
            self.sgf_metadata_encoder.write(w, model_version)
        for b in self.blocks:
            b.write(w, model_version)
        if self.trunk_norm_kind == TRUNK_NORM_KIND_STANDARD:
            self.trunk_tip_bn.write(w)
        else:
            self.trunk_tip_rmsnorm.write(w)
        self.trunk_tip_activation.write(w, model_version)


def _block_has_transformer(block: Block) -> bool:
    """复刻 `blocksContainTransformerRecursive`（`desc.cpp:2736+`）。"""
    if block.kind in ("transformer_attention_block", "transformer_ffn_block"):
        return True
    if block.kind == "nested_bottleneck_block":
        return any(_block_has_transformer(b) for b in block.desc.blocks)  # type: ignore[union-attr]
    return False


@dataclass
class PolicyHeadDesc:
    """`PolicyHeadDesc`（`desc.h:423-457`）。

     坑 #9：`gpool_to_pass_bias` / `pass_activation` / `gpool_to_pass_mul2` 只在
    `model_version >= 15` 时在文件里（`desc.cpp:2096-2105`）。v<15 时 C++ 构造默认对象，
    我们也放"未使用"的空对象，且不写。
    """

    name: str
    policy_out_channels: int
    policy_options: Tuple[int, ...]
    p1_conv: ConvDesc
    g1_conv: ConvDesc
    g1_bn: BatchNormDesc
    g1_activation: ActivationDesc
    gpool_to_bias_mul: MatMulDesc
    p1_bn: BatchNormDesc
    p1_activation: ActivationDesc
    p2_conv: ConvDesc
    gpool_to_pass_mul: MatMulDesc
    gpool_to_pass_bias: MatBiasDesc
    pass_activation: ActivationDesc
    gpool_to_pass_mul2: MatMulDesc

    @property
    def num_parameters(self) -> int:
        return (
            self.p1_conv.num_parameters
            + self.g1_conv.num_parameters
            + self.g1_bn.num_parameters
            + self.gpool_to_bias_mul.num_parameters
            + self.p1_bn.num_parameters
            + self.p2_conv.num_parameters
            + self.gpool_to_pass_mul.num_parameters
            + self.gpool_to_pass_bias.num_parameters
            + self.gpool_to_pass_mul2.num_parameters
        )

    @property
    def num_file_floats(self) -> int:
        return (
            self.p1_conv.num_file_floats
            + self.g1_conv.num_file_floats
            + self.g1_bn.num_file_floats
            + self.gpool_to_bias_mul.num_file_floats
            + self.p1_bn.num_file_floats
            + self.p2_conv.num_file_floats
            + self.gpool_to_pass_mul.num_file_floats
            + self.gpool_to_pass_bias.num_file_floats
            + self.gpool_to_pass_mul2.num_file_floats
        )

    @classmethod
    def read(cls, r: _Reader, model_version: int) -> "PolicyHeadDesc":
        name = r.token()

        # `desc.cpp:2060-2073`
        if model_version >= 17:
            policy_out_channels = r.integer(f"{name}: policyOutChannels")
            if policy_out_channels not in (2, 4):
                raise ModelFormatError(
                    f"{name}: policy head got invalid policyOutChannels {policy_out_channels}"
                )
        elif model_version == 16:
            policy_out_channels = 4
        elif model_version >= 12:
            policy_out_channels = 2
        else:
            policy_out_channels = 1

        policy_options: Tuple[int, ...] = ()
        if model_version >= 17:
            # `desc.cpp:2076-2084`
            options = []
            for label in "ABC":
                val = r.integer(f"{name}: policy option {label}")
                if val != 0:
                    raise ModelFormatError(
                        f"{name}: unknown/unsupported policy option {label}: {val}"
                    )
                options.append(val)
            policy_options = tuple(options)

        p1_conv = ConvDesc.read(r)
        g1_conv = ConvDesc.read(r)
        g1_bn = BatchNormDesc.read(r)
        g1_activation = ActivationDesc.read(r, model_version)
        gpool_to_bias_mul = MatMulDesc.read(r)
        p1_bn = BatchNormDesc.read(r)
        p1_activation = ActivationDesc.read(r, model_version)
        p2_conv = ConvDesc.read(r)
        gpool_to_pass_mul = MatMulDesc.read(r)
        if model_version >= 15:
            gpool_to_pass_bias = MatBiasDesc.read(r)
            pass_activation = ActivationDesc.read(r, model_version)
            gpool_to_pass_mul2 = MatMulDesc.read(r)
        else:
            gpool_to_pass_bias = MatBiasDesc("unused_gpool_to_pass_bias", 0, _EMPTY_F32)
            pass_activation = ActivationDesc("unused_pass_activation", ACTIVATION_RELU)
            gpool_to_pass_mul2 = MatMulDesc("unused_gpool_to_pass_mul2", 0, 0, _EMPTY_F32)

        # `desc.cpp:2110-2156`
        if p1_conv.out_channels != p1_bn.num_channels:
            raise ModelFormatError(
                f"{name}: p1Conv.outChannels ({p1_conv.out_channels}) != "
                f"p1BN.numChannels ({p1_bn.num_channels})"
            )
        if g1_conv.out_channels != g1_bn.num_channels:
            raise ModelFormatError(
                f"{name}: g1Conv.outChannels ({g1_conv.out_channels}) != "
                f"g1BN.numChannels ({g1_bn.num_channels})"
            )
        if gpool_to_bias_mul.in_channels != g1_bn.num_channels * 3:
            raise ModelFormatError(
                f"{name}: gpoolToBiasMul.inChannels ({gpool_to_bias_mul.in_channels}) != "
                f"g1BN.numChannels*3 ({g1_bn.num_channels * 3})"
            )
        if gpool_to_bias_mul.out_channels != p1_bn.num_channels:
            raise ModelFormatError(
                f"{name}: gpoolToBiasMul.outChannels ({gpool_to_bias_mul.out_channels}) != "
                f"p1BN.numChannels ({p1_bn.num_channels})"
            )
        if p2_conv.in_channels != p1_bn.num_channels:
            raise ModelFormatError(
                f"{name}: p2Conv.inChannels ({p2_conv.in_channels}) != "
                f"p1BN.numChannels ({p1_bn.num_channels})"
            )
        if gpool_to_pass_mul.in_channels != g1_bn.num_channels * 3:
            raise ModelFormatError(
                f"{name}: gpoolToPassMul.inChannels ({gpool_to_pass_mul.in_channels}) != "
                f"g1BN.numChannels*3 ({g1_bn.num_channels * 3})"
            )
        if p2_conv.out_channels != policy_out_channels:
            raise ModelFormatError(
                f"{name}: p2Conv.outChannels ({p2_conv.out_channels}) != {policy_out_channels}"
            )
        if model_version >= 15:
            if gpool_to_pass_mul.out_channels != gpool_to_pass_bias.num_channels:
                raise ModelFormatError(
                    f"{name}: gpoolToPassMul.outChannels ({gpool_to_pass_mul.out_channels}) != "
                    f"gpoolToPassBias.numChannels ({gpool_to_pass_bias.num_channels})"
                )
            if gpool_to_pass_mul.out_channels != gpool_to_pass_mul2.in_channels:
                raise ModelFormatError(
                    f"{name}: gpoolToPassMul.outChannels ({gpool_to_pass_mul.out_channels}) != "
                    f"gpoolToPassMul2.inChannels ({gpool_to_pass_mul2.in_channels})"
                )
            if gpool_to_pass_mul.out_channels != p1_conv.out_channels:
                raise ModelFormatError(
                    f"{name}: gpoolToPassMul.outChannels ({gpool_to_pass_mul.out_channels}) != "
                    f"p1Conv.outChannels ({p1_conv.out_channels})"
                )
            if gpool_to_pass_mul2.out_channels != policy_out_channels:
                raise ModelFormatError(
                    f"{name}: gpoolToPassMul2.outChannels ({gpool_to_pass_mul2.out_channels}) "
                    f"!= {policy_out_channels}"
                )
        else:
            if gpool_to_pass_mul.out_channels != policy_out_channels:
                raise ModelFormatError(
                    f"{name}: gpoolToPassMul.outChannels ({gpool_to_pass_mul.out_channels}) "
                    f"!= {policy_out_channels}"
                )

        return cls(
            name=name,
            policy_out_channels=policy_out_channels,
            policy_options=policy_options,
            p1_conv=p1_conv,
            g1_conv=g1_conv,
            g1_bn=g1_bn,
            g1_activation=g1_activation,
            gpool_to_bias_mul=gpool_to_bias_mul,
            p1_bn=p1_bn,
            p1_activation=p1_activation,
            p2_conv=p2_conv,
            gpool_to_pass_mul=gpool_to_pass_mul,
            gpool_to_pass_bias=gpool_to_pass_bias,
            pass_activation=pass_activation,
            gpool_to_pass_mul2=gpool_to_pass_mul2,
        )

    def write(self, w: _Writer, model_version: int) -> None:
        w.token(self.name)
        if model_version >= 17:
            w.token(self.policy_out_channels)
            for val in self.policy_options:
                w.token(val)
        self.p1_conv.write(w)
        self.g1_conv.write(w)
        self.g1_bn.write(w)
        self.g1_activation.write(w, model_version)
        self.gpool_to_bias_mul.write(w)
        self.p1_bn.write(w)
        self.p1_activation.write(w, model_version)
        self.p2_conv.write(w)
        self.gpool_to_pass_mul.write(w)
        if model_version >= 15:
            self.gpool_to_pass_bias.write(w)
            self.pass_activation.write(w, model_version)
            self.gpool_to_pass_mul2.write(w)


@dataclass
class ValueHeadDesc:
    """`ValueHeadDesc`（`desc.h:459-491`）。

     `sv3_mul` / `sv3_bias` 的宽度是版本决定的：v>=9 -> 6，v8 -> 4，v>=4 -> 2，更早 -> 1
    （`desc.cpp:2307-2330`）。宽度**不在文件里**，由 `model_version` 推导。
    """

    name: str
    value_options: Tuple[int, ...]
    v1_conv: ConvDesc
    v1_bn: BatchNormDesc
    v1_activation: ActivationDesc
    v2_mul: MatMulDesc
    v2_bias: MatBiasDesc
    v2_activation: ActivationDesc
    v3_mul: MatMulDesc
    v3_bias: MatBiasDesc
    sv3_mul: MatMulDesc
    sv3_bias: MatBiasDesc
    v_ownership_conv: ConvDesc

    @property
    def num_parameters(self) -> int:
        return (
            self.v1_conv.num_parameters
            + self.v1_bn.num_parameters
            + self.v2_mul.num_parameters
            + self.v2_bias.num_parameters
            + self.v3_mul.num_parameters
            + self.v3_bias.num_parameters
            + self.sv3_mul.num_parameters
            + self.sv3_bias.num_parameters
            + self.v_ownership_conv.num_parameters
        )

    @property
    def num_file_floats(self) -> int:
        return (
            self.v1_conv.num_file_floats
            + self.v1_bn.num_file_floats
            + self.v2_mul.num_file_floats
            + self.v2_bias.num_file_floats
            + self.v3_mul.num_file_floats
            + self.v3_bias.num_file_floats
            + self.sv3_mul.num_file_floats
            + self.sv3_bias.num_file_floats
            + self.v_ownership_conv.num_file_floats
        )

    @staticmethod
    def expected_score_value_channels(model_version: int) -> int:
        """`desc.cpp:2307-2330` 那张版本表。"""
        if model_version >= 9:
            return 6
        if model_version >= 8:
            return 4
        if model_version >= 4:
            return 2
        return 1

    @classmethod
    def read(cls, r: _Reader, model_version: int) -> "ValueHeadDesc":
        name = r.token()

        value_options: Tuple[int, ...] = ()
        if model_version >= 17:
            # `desc.cpp:2252-2260`
            options = []
            for label in "ABC":
                val = r.integer(f"{name}: value option {label}")
                if val != 0:
                    raise ModelFormatError(
                        f"{name}: unknown/unsupported value option {label}: {val}"
                    )
                options.append(val)
            value_options = tuple(options)

        v1_conv = ConvDesc.read(r)
        v1_bn = BatchNormDesc.read(r)
        v1_activation = ActivationDesc.read(r, model_version)
        v2_mul = MatMulDesc.read(r)
        v2_bias = MatBiasDesc.read(r)
        v2_activation = ActivationDesc.read(r, model_version)
        v3_mul = MatMulDesc.read(r)
        v3_bias = MatBiasDesc.read(r)
        sv3_mul = MatMulDesc.read(r)
        sv3_bias = MatBiasDesc.read(r)
        v_ownership_conv = ConvDesc.read(r)

        # `desc.cpp:2279-2339`
        if v1_conv.out_channels != v1_bn.num_channels:
            raise ModelFormatError(
                f"{name}: v1Conv.outChannels ({v1_conv.out_channels}) != "
                f"v1BN.numChannels ({v1_bn.num_channels})"
            )
        if v2_mul.in_channels != v1_bn.num_channels * 3:
            raise ModelFormatError(
                f"{name}: v2Mul.inChannels ({v2_mul.in_channels}) != "
                f"v1BN.numChannels*3 ({v1_bn.num_channels * 3})"
            )
        if v2_mul.out_channels != v2_bias.num_channels:
            raise ModelFormatError(
                f"{name}: v2Mul.outChannels ({v2_mul.out_channels}) != "
                f"v2Bias.numChannels ({v2_bias.num_channels})"
            )
        if v2_mul.out_channels != v3_mul.in_channels:
            raise ModelFormatError(
                f"{name}: v2Mul.outChannels ({v2_mul.out_channels}) != "
                f"v3Mul.inChannels ({v3_mul.in_channels})"
            )
        if v3_mul.out_channels != 3:
            raise ModelFormatError(f"{name}: v3Mul.outChannels ({v3_mul.out_channels}) != 3")
        if v3_bias.num_channels != 3:
            raise ModelFormatError(f"{name}: v3Bias.numChannels ({v3_bias.num_channels}) != 3")
        if sv3_mul.in_channels != v2_mul.out_channels:
            raise ModelFormatError(
                f"{name}: sv3Mul.inChannels ({sv3_mul.in_channels}) != "
                f"v2Mul.outChannels ({v2_mul.out_channels})"
            )
        expected_misc = cls.expected_score_value_channels(model_version)
        if sv3_mul.out_channels != expected_misc or sv3_bias.num_channels != expected_misc:
            raise ModelFormatError(
                f"{name}: sv3Mul/sv3Bias channels ({sv3_mul.out_channels}/"
                f"{sv3_bias.num_channels}) != {expected_misc} for model version {model_version}"
            )
        if v_ownership_conv.in_channels != v1_conv.out_channels:
            raise ModelFormatError(
                f"{name}: vOwnershipConv.inChannels ({v_ownership_conv.in_channels}) != "
                f"v1Conv.outChannels ({v1_conv.out_channels})"
            )
        if v_ownership_conv.out_channels != 1:
            raise ModelFormatError(
                f"{name}: vOwnershipConv.outChannels ({v_ownership_conv.out_channels}) != 1"
            )

        return cls(
            name=name,
            value_options=value_options,
            v1_conv=v1_conv,
            v1_bn=v1_bn,
            v1_activation=v1_activation,
            v2_mul=v2_mul,
            v2_bias=v2_bias,
            v2_activation=v2_activation,
            v3_mul=v3_mul,
            v3_bias=v3_bias,
            sv3_mul=sv3_mul,
            sv3_bias=sv3_bias,
            v_ownership_conv=v_ownership_conv,
        )

    def write(self, w: _Writer, model_version: int) -> None:
        w.token(self.name)
        if model_version >= 17:
            for val in self.value_options:
                w.token(val)
        self.v1_conv.write(w)
        self.v1_bn.write(w)
        self.v1_activation.write(w, model_version)
        self.v2_mul.write(w)
        self.v2_bias.write(w)
        self.v2_activation.write(w, model_version)
        self.v3_mul.write(w)
        self.v3_bias.write(w)
        self.sv3_mul.write(w)
        self.sv3_bias.write(w)
        self.v_ownership_conv.write(w)


@dataclass
class ModelDesc:
    """`ModelDesc`（`desc.h:508-597`）—— 整个 `.bin.gz`。

     坑 #10：`sha256` **不是文件的一部分**，是 loader 算出来传进来的
    （`desc.cpp:2467`）。所以它有字段、但不序列化；解析器也不从文件读它。

    后面 4 个 `num_*_channels` 是从 head 推导出来的（`desc.cpp:2608-2611`），
    存在属性里而不是字段 —— 文件里没有它们。
    """

    name: str
    sha256: str
    model_version: int
    num_input_channels: int
    num_input_global_channels: int
    td_score_multiplier: TextFloat
    score_mean_multiplier: TextFloat
    score_stdev_multiplier: TextFloat
    lead_multiplier: TextFloat
    variance_time_multiplier: TextFloat
    shortterm_value_error_multiplier: TextFloat
    shortterm_score_error_multiplier: TextFloat
    meta_encoder_version: int
    prefer_pass_alive_under_suicide_rules: bool
    prefer_exclude_territory_adjacent_to_atari: bool
    model_options: Tuple[int, ...]
    trunk: TrunkDesc
    policy_head: PolicyHeadDesc
    value_head: ValueHeadDesc

    # -- 派生属性（`desc.cpp:2608-2611`） --------------------------------

    @property
    def num_input_meta_channels(self) -> int:
        return NUM_INPUT_META_CHANNELS.get(self.meta_encoder_version, 0)

    @property
    def num_policy_channels(self) -> int:
        return self.policy_head.policy_out_channels

    @property
    def num_value_channels(self) -> int:
        return self.value_head.v3_mul.out_channels

    @property
    def num_score_value_channels(self) -> int:
        return self.value_head.sv3_mul.out_channels

    @property
    def num_ownership_channels(self) -> int:
        return self.value_head.v_ownership_conv.out_channels

    @property
    def num_parameters(self) -> int:
        """复刻 `ModelDesc::getNumParameters`（`desc.cpp:2703-2707`）。"""
        return self.trunk.num_parameters + self.policy_head.num_parameters + self.value_head.num_parameters

    @property
    def num_file_floats(self) -> int:
        return self.trunk.num_file_floats + self.policy_head.num_file_floats + self.value_head.num_file_floats

    @property
    def trunk_spatial_conv_depth(self) -> float:
        return self.trunk.spatial_conv_depth

    def has_any_transformer_blocks(self) -> bool:
        return self.trunk.has_any_transformer_blocks()

    def has_any_nested_bottleneck_blocks(self) -> bool:
        return self.trunk.has_any_nested_bottleneck_blocks()

    def get_short_info_string(self) -> str:
        """复刻 `getShortInfoString`（`desc.cpp:2719-2728`）。

        这是官方日志里 `Model name: b10c384h6nbttflrs (nbt transformer, 10545753 params)`
        那个括号内容的来源。
        """
        is_transformer = self.has_any_transformer_blocks()
        is_nbt = self.has_any_nested_bottleneck_blocks()
        if is_nbt:
            kind = "nbt transformer" if is_transformer else "nbt convnet"
        else:
            kind = "transformer" if is_transformer else "convnet"
        return f"{kind}, {self.num_parameters} params"

    # -- 读 -------------------------------------------------------------

    @classmethod
    def read(cls, r: _Reader, sha256: str = "") -> "ModelDesc":
        name = r.token()
        model_version = r.integer("model version")

        check_name_valid(name)
        # `desc.cpp:2474-2479`
        if model_version < 0:
            raise UnsupportedModelVersionError(
                f"This neural net has an invalid version ({model_version}); you probably "
                "specified the wrong file."
            )
        if model_version < OLDEST_MODEL_VERSION:
            raise UnsupportedModelVersionError(
                "This neural net is from an extremely old version of KataGo and is no "
                f"longer supported by the engine. Model version: {model_version}"
            )
        if model_version > LATEST_MODEL_VERSION:
            raise UnsupportedModelVersionError(
                "This neural net requires a newer KataGo version. Obtain a newer KataGo at "
                f"https://github.com/lightvector/KataGo. Model version: {model_version}"
            )

        num_input_channels = r.integer(f"{name}: numInputChannels")
        if num_input_channels <= 0:
            raise ModelFormatError(f"{name}: model numInputChannels must be positive")
        num_input_global_channels = r.integer(f"{name}: numInputGlobalChannels")
        if num_input_global_channels <= 0:
            raise ModelFormatError(f"{name}: model numInputGlobalChannels must be positive")

        # v>=13: 7 个 double（`desc.cpp:2493-2529`）。v<13 时用默认值，不在文件里。
        mult_names = (
            ("tdScoreMultiplier", "td_score_multiplier"),
            ("scoreMeanMultiplier", "score_mean_multiplier"),
            ("scoreStdevMultiplier", "score_stdev_multiplier"),
            ("leadMultiplier", "lead_multiplier"),
            ("varianceTimeMultiplier", "variance_time_multiplier"),
            ("shorttermValueErrorMultiplier", "shortterm_value_error_multiplier"),
            ("shorttermScoreErrorMultiplier", "shortterm_score_error_multiplier"),
        )
        mults: List[TextFloat] = []
        if model_version >= 13:
            for label, _ in mult_names:
                tf = r.text_float(f"{name}: model {label}")
                if not (tf.value > 0) or not np.isfinite(tf.value):
                    raise ModelFormatError(f"{name}: model {label} must be positive")
                mults.append(tf)
        else:
            # `ModelPostProcessParams()` 的默认值（`desc.cpp:2432` 附近）
            mults = [TextFloat(x) for x in _DEFAULT_POST_PROCESS_MULTIPLIERS]

        # v>=15（`desc.cpp:2534-2596`）
        meta_encoder_version = 0
        prefer_pass_alive = False
        prefer_exclude_territory = False
        model_options: Tuple[int, ...] = ()
        if model_version >= 15:
            meta_encoder_version = r.integer(f"{name}: metaEncoderVersion")
            if meta_encoder_version < 0:
                raise ModelFormatError(
                    f"{name}: model metaEncoderVersion unexpected value: {meta_encoder_version}"
                )
            if meta_encoder_version not in NUM_INPUT_META_CHANNELS:
                raise UnsupportedModelVersionError(
                    f"{name}: model metaEncoderVersion not implemented, you may need a "
                    f"newer KataGo version, value was: {meta_encoder_version}"
                )
            prefer_pass_alive = _read_strict_bool(r, f"{name}: preferPassAliveUnderSuicideRules")
            prefer_exclude_territory = _read_strict_bool(
                r, f"{name}: preferExcludeTerritoryAdjacentToAtari"
            )
            options = []
            for label in "DEFGH":
                val = r.integer(f"{name}: model option {label}")
                if val != 0:
                    raise ModelFormatError(
                        f"{name}: unknown/unsupported model option {label}: {val}"
                    )
                options.append(val)
            model_options = tuple(options)

        trunk = TrunkDesc.read(r, model_version, meta_encoder_version)
        policy_head = PolicyHeadDesc.read(r, model_version)
        value_head = ValueHeadDesc.read(r, model_version)

        # `desc.cpp:2616-2646`
        if num_input_channels != trunk.initial_conv.in_channels:
            raise ModelFormatError(
                f"{name}: numInputChannels ({num_input_channels}) != "
                f"trunk.initialConv.inChannels ({trunk.initial_conv.in_channels})"
            )
        if num_input_global_channels != trunk.initial_matmul.in_channels:
            raise ModelFormatError(
                f"{name}: numInputGlobalChannels ({num_input_global_channels}) != "
                f"trunk.initialMatMul.inChannels ({trunk.initial_matmul.in_channels})"
            )
        if trunk.trunk_num_channels != policy_head.p1_conv.in_channels:
            raise ModelFormatError(
                f"{name}: trunk.trunkNumChannels ({trunk.trunk_num_channels}) != "
                f"policyHead.p1Conv.inChannels ({policy_head.p1_conv.in_channels})"
            )
        if trunk.trunk_num_channels != policy_head.g1_conv.in_channels:
            raise ModelFormatError(
                f"{name}: trunk.trunkNumChannels ({trunk.trunk_num_channels}) != "
                f"policyHead.g1Conv.inChannels ({policy_head.g1_conv.in_channels})"
            )
        if trunk.trunk_num_channels != value_head.v1_conv.in_channels:
            raise ModelFormatError(
                f"{name}: trunk.trunkNumChannels ({trunk.trunk_num_channels}) != "
                f"valueHead.v1Conv.inChannels ({value_head.v1_conv.in_channels})"
            )

        return cls(
            name=name,
            sha256=sha256,
            model_version=model_version,
            num_input_channels=num_input_channels,
            num_input_global_channels=num_input_global_channels,
            td_score_multiplier=mults[0],
            score_mean_multiplier=mults[1],
            score_stdev_multiplier=mults[2],
            lead_multiplier=mults[3],
            variance_time_multiplier=mults[4],
            shortterm_value_error_multiplier=mults[5],
            shortterm_score_error_multiplier=mults[6],
            meta_encoder_version=meta_encoder_version,
            prefer_pass_alive_under_suicide_rules=prefer_pass_alive,
            prefer_exclude_territory_adjacent_to_atari=prefer_exclude_territory,
            model_options=model_options,
            trunk=trunk,
            policy_head=policy_head,
            value_head=value_head,
        )

    # -- 写 -------------------------------------------------------------

    def write(self, w: _Writer) -> None:
        w.token(self.name)
        w.token(self.model_version)
        w.token(self.num_input_channels)
        w.token(self.num_input_global_channels)
        if self.model_version >= 13:
            w.token(self.td_score_multiplier.text)
            w.token(self.score_mean_multiplier.text)
            w.token(self.score_stdev_multiplier.text)
            w.token(self.lead_multiplier.text)
            w.token(self.variance_time_multiplier.text)
            w.token(self.shortterm_value_error_multiplier.text)
            w.token(self.shortterm_score_error_multiplier.text)
        if self.model_version >= 15:
            w.token(self.meta_encoder_version)
            w.token(1 if self.prefer_pass_alive_under_suicide_rules else 0)
            w.token(1 if self.prefer_exclude_territory_adjacent_to_atari else 0)
            for val in self.model_options:
                w.token(val)
        self.trunk.write(w, self.model_version, self.meta_encoder_version)
        self.policy_head.write(w, self.model_version)
        self.value_head.write(w, self.model_version)


#: `ModelPostProcessParams()` 默认值，只在 model_version < 13 时用（那时不在文件里）
_DEFAULT_POST_PROCESS_MULTIPLIERS = ("20.0", "20.0", "20.0", "20.0", "40.0", "0.25", "30.0")


def _read_strict_bool(r: _Reader, what: str) -> bool:
    """`desc.cpp:2557-2574`：这两个标志**只接受 0 或 1**，其它值直接抛错。"""
    val = r.integer(what)
    if val == 0:
        return False
    if val == 1:
        return True
    raise ModelFormatError(f"{what}: unexpected value: {val}")
