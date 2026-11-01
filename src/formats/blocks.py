"""块级描述符：残差块 / 全局池化残差块 / 嵌套瓶颈块，及 tag 分派的 `read_block`。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Union

from src.formats.binio import (
    _EMPTY_F32,
    _Reader,
    _Writer,
    ModelFormatError,
    TextFloat,
    UnsupportedBlockKindError,
)
from src.formats.descriptors import (
    ActivationDesc,
    BatchNormDesc,
    ConvDesc,
    MatMulDesc,
    RMSNormDesc,
    TransformerAttentionDesc,
    TransformerFFNDesc,
)

# ---------------------------------------------------------------------------
# 块
# ---------------------------------------------------------------------------


@dataclass
class ResidualBlockDesc:
    """`ResidualBlockDesc`（`desc.h:137-163`）= `ordinary_block`。

    文件里**没有** tag（tag 由调用方 `parseResidualBlockStack` 读），所以
    `write` 只写自己；tag 由 `Block.write` 补。
    """

    name: str
    pre_bn: BatchNormDesc
    pre_activation: ActivationDesc
    regular_conv: ConvDesc
    mid_bn: BatchNormDesc
    mid_activation: ActivationDesc
    final_conv: ConvDesc

    @property
    def num_parameters(self) -> int:
        return (
            self.pre_bn.num_parameters
            + self.regular_conv.num_parameters
            + self.mid_bn.num_parameters
            + self.final_conv.num_parameters
        )

    @property
    def num_file_floats(self) -> int:
        return (
            self.pre_bn.num_file_floats
            + self.regular_conv.num_file_floats
            + self.mid_bn.num_file_floats
            + self.final_conv.num_file_floats
        )

    @classmethod
    def read(cls, r: _Reader, model_version: int) -> "ResidualBlockDesc":
        name = r.token()
        pre_bn = BatchNormDesc.read(r)
        pre_activation = ActivationDesc.read(r, model_version)
        regular_conv = ConvDesc.read(r)
        mid_bn = BatchNormDesc.read(r)
        mid_activation = ActivationDesc.read(r, model_version)
        final_conv = ConvDesc.read(r)
        # `desc.cpp:580-591`
        if pre_bn.num_channels != regular_conv.in_channels:
            raise ModelFormatError(
                f"{name}: preBN.numChannels ({pre_bn.num_channels}) != "
                f"regularConv.inChannels ({regular_conv.in_channels})"
            )
        if mid_bn.num_channels != regular_conv.out_channels:
            raise ModelFormatError(
                f"{name}: midBN.numChannels ({mid_bn.num_channels}) != "
                f"regularConv.outChannels ({regular_conv.out_channels})"
            )
        if mid_bn.num_channels != final_conv.in_channels:
            raise ModelFormatError(
                f"{name}: midBN.numChannels ({mid_bn.num_channels}) != "
                f"finalConv.inChannels ({final_conv.in_channels})"
            )
        return cls(name, pre_bn, pre_activation, regular_conv, mid_bn, mid_activation, final_conv)

    def write(self, w: _Writer, model_version: int) -> None:
        w.token(self.name)
        self.pre_bn.write(w)
        self.pre_activation.write(w, model_version)
        self.regular_conv.write(w)
        self.mid_bn.write(w)
        self.mid_activation.write(w, model_version)
        self.final_conv.write(w)


@dataclass
class GlobalPoolingResidualBlockDesc:
    """`GlobalPoolingResidualBlockDesc`（`desc.h:165-196`）= `gpool_block`。"""

    name: str
    pre_bn: BatchNormDesc
    pre_activation: ActivationDesc
    regular_conv: ConvDesc
    gpool_conv: ConvDesc
    gpool_bn: BatchNormDesc
    gpool_activation: ActivationDesc
    gpool_to_bias_mul: MatMulDesc
    mid_bn: BatchNormDesc
    mid_activation: ActivationDesc
    final_conv: ConvDesc

    @property
    def num_parameters(self) -> int:
        return (
            self.pre_bn.num_parameters
            + self.regular_conv.num_parameters
            + self.gpool_conv.num_parameters
            + self.gpool_bn.num_parameters
            + self.gpool_to_bias_mul.num_parameters
            + self.mid_bn.num_parameters
            + self.final_conv.num_parameters
        )

    @property
    def num_file_floats(self) -> int:
        return (
            self.pre_bn.num_file_floats
            + self.regular_conv.num_file_floats
            + self.gpool_conv.num_file_floats
            + self.gpool_bn.num_file_floats
            + self.gpool_to_bias_mul.num_file_floats
            + self.mid_bn.num_file_floats
            + self.final_conv.num_file_floats
        )

    @classmethod
    def read(cls, r: _Reader, model_version: int) -> "GlobalPoolingResidualBlockDesc":
        name = r.token()
        pre_bn = BatchNormDesc.read(r)
        pre_activation = ActivationDesc.read(r, model_version)
        regular_conv = ConvDesc.read(r)
        gpool_conv = ConvDesc.read(r)
        gpool_bn = BatchNormDesc.read(r)
        gpool_activation = ActivationDesc.read(r, model_version)
        gpool_to_bias_mul = MatMulDesc.read(r)
        mid_bn = BatchNormDesc.read(r)
        mid_activation = ActivationDesc.read(r, model_version)
        final_conv = ConvDesc.read(r)

        # `desc.cpp:670-700`
        if pre_bn.num_channels != regular_conv.in_channels:
            raise ModelFormatError(
                f"{name}: preBN.numChannels ({pre_bn.num_channels}) != "
                f"regularConv.inChannels ({regular_conv.in_channels})"
            )
        if pre_bn.num_channels != gpool_conv.in_channels:
            raise ModelFormatError(
                f"{name}: preBN.numChannels ({pre_bn.num_channels}) != "
                f"gpoolConv.inChannels ({gpool_conv.in_channels})"
            )
        if gpool_bn.num_channels != gpool_conv.out_channels:
            raise ModelFormatError(
                f"{name}: gpoolBN.numChannels ({gpool_bn.num_channels}) != "
                f"gpoolConv.outChannels ({gpool_conv.out_channels})"
            )
        if gpool_bn.num_channels * 3 != gpool_to_bias_mul.in_channels:
            raise ModelFormatError(
                f"{name}: gpoolBN.numChannels * 3 ({gpool_bn.num_channels * 3}) != "
                f"gpoolToBiasMul.inChannels ({gpool_to_bias_mul.in_channels})"
            )
        if mid_bn.num_channels != regular_conv.out_channels:
            raise ModelFormatError(
                f"{name}: midBN.numChannels ({mid_bn.num_channels}) != "
                f"regularConv.outChannels ({regular_conv.out_channels})"
            )
        if mid_bn.num_channels != gpool_to_bias_mul.out_channels:
            raise ModelFormatError(
                f"{name}: midBN.numChannels ({mid_bn.num_channels}) != "
                f"gpoolToBiasMul.outChannels ({gpool_to_bias_mul.out_channels})"
            )
        if mid_bn.num_channels != final_conv.in_channels:
            raise ModelFormatError(
                f"{name}: midBN.numChannels ({mid_bn.num_channels}) != "
                f"finalConv.inChannels ({final_conv.in_channels})"
            )
        return cls(
            name,
            pre_bn,
            pre_activation,
            regular_conv,
            gpool_conv,
            gpool_bn,
            gpool_activation,
            gpool_to_bias_mul,
            mid_bn,
            mid_activation,
            final_conv,
        )

    def write(self, w: _Writer, model_version: int) -> None:
        w.token(self.name)
        self.pre_bn.write(w)
        self.pre_activation.write(w, model_version)
        self.regular_conv.write(w)
        self.gpool_conv.write(w)
        self.gpool_bn.write(w)
        self.gpool_activation.write(w, model_version)
        self.gpool_to_bias_mul.write(w)
        self.mid_bn.write(w)
        self.mid_activation.write(w, model_version)
        self.final_conv.write(w)


@dataclass
class NestedBottleneckDesc:
    """`NestedBottleneckResidualBlockDesc`（`desc.h:198-232`）= `nested_bottleneck_block`。

     坑 #8：**递归**。`blocks` 里每个子块自己还带 tag（`desc.cpp:799`）。
    """

    name: str
    num_blocks: int
    pre_bn: BatchNormDesc
    pre_activation: ActivationDesc
    pre_conv: ConvDesc
    blocks: List["Block"]
    post_bn: BatchNormDesc
    post_activation: ActivationDesc
    post_conv: ConvDesc

    @property
    def num_parameters(self) -> int:
        return (
            self.pre_bn.num_parameters
            + self.pre_conv.num_parameters
            + sum(b.num_parameters for b in self.blocks)
            + self.post_bn.num_parameters
            + self.post_conv.num_parameters
        )

    @property
    def num_file_floats(self) -> int:
        return (
            self.pre_bn.num_file_floats
            + self.pre_conv.num_file_floats
            + sum(b.num_file_floats for b in self.blocks)
            + self.post_bn.num_file_floats
            + self.post_conv.num_file_floats
        )

    @classmethod
    def read(cls, r: _Reader, model_version: int) -> "NestedBottleneckDesc":
        name = r.token()
        num_blocks = r.integer(f"{name}: numBlocks")
        if num_blocks < 1:
            raise ModelFormatError(
                f"{name}: nested bottleneck res block num blocks must be positive"
            )

        pre_bn = BatchNormDesc.read(r)
        pre_activation = ActivationDesc.read(r, model_version)
        pre_conv = ConvDesc.read(r)

        # `desc.cpp:799`：注意传的是 preConv.outChannels 作为子块的 trunkNumChannels
        blocks = read_block_stack(r, model_version, name, num_blocks, pre_conv.out_channels)

        post_bn = BatchNormDesc.read(r)
        post_activation = ActivationDesc.read(r, model_version)
        post_conv = ConvDesc.read(r)

        # `desc.cpp:805-816`
        if pre_bn.num_channels != pre_conv.in_channels:
            raise ModelFormatError(
                f"{name}: preBN.numChannels ({pre_bn.num_channels}) != "
                f"preConv.inChannels ({pre_conv.in_channels})"
            )
        if post_bn.num_channels != pre_conv.out_channels:
            raise ModelFormatError(
                f"{name}: postBN.numChannels ({post_bn.num_channels}) != "
                f"preConv.outChannels ({pre_conv.out_channels})"
            )
        if post_bn.num_channels != post_conv.in_channels:
            raise ModelFormatError(
                f"{name}: postBN.numChannels ({post_bn.num_channels}) != "
                f"postConv.inChannels ({post_conv.in_channels})"
            )
        return cls(
            name,
            num_blocks,
            pre_bn,
            pre_activation,
            pre_conv,
            blocks,
            post_bn,
            post_activation,
            post_conv,
        )

    def write(self, w: _Writer, model_version: int) -> None:
        w.token(self.name)
        w.token(self.num_blocks)
        self.pre_bn.write(w)
        self.pre_activation.write(w, model_version)
        self.pre_conv.write(w)
        if len(self.blocks) != self.num_blocks:
            raise ModelFormatError(
                f"{self.name}: numBlocks says {self.num_blocks} but {len(self.blocks)} "
                "child blocks are present"
            )
        for b in self.blocks:
            b.write(w, model_version)
        self.post_bn.write(w)
        self.post_activation.write(w, model_version)
        self.post_conv.write(w)


_AnyBlockDesc = Union[
    ResidualBlockDesc,
    GlobalPoolingResidualBlockDesc,
    NestedBottleneckDesc,
    TransformerAttentionDesc,
    TransformerFFNDesc,
]


@dataclass
class Block:
    """块栈里的一项：**tag + 载荷**。

    tag 必须显式存着，因为 `parseResidualBlockStack`（`desc.cpp:1455-1459`）是先读
    tag 再按 tag 分派，序列化时也要先写 tag。未知 tag 直接抛
    `UnsupportedBlockKindError`（`desc.cpp:1558-1559`）。
    """

    kind: str
    desc: _AnyBlockDesc

    @property
    def num_parameters(self) -> int:
        return self.desc.num_parameters

    @property
    def num_file_floats(self) -> int:
        return self.desc.num_file_floats

    def write(self, w: _Writer, model_version: int) -> None:
        w.token(self.kind)
        self.desc.write(w, model_version)  # type: ignore[union-attr]


def read_block(
    r: _Reader,
    model_version: int,
    parent_name: str,
    trunk_num_channels: int,
) -> Block:
    """读**一个**块：先读 tag 字符串，再按 tag 分派（`desc.cpp:1455-1559`）。

    这里刻意写成和 `parseResidualBlockStack` 一样的 if/elif 链，而不是查表 + 动态调用 ——
    一是形状一模一样、方便逐行对照官方源码，二是每个分支各自绑定局部变量，
    类型收窄干净（mypy 不用一串 ignore）。
    """
    kind = r.token()

    if kind == "ordinary_block":
        ordinary = ResidualBlockDesc.read(r, model_version)
        if ordinary.pre_bn.num_channels != trunk_num_channels:
            raise _trunk_mismatch(
                parent_name, ordinary.name, f"preBN.numChannels ({ordinary.pre_bn.num_channels})",
                trunk_num_channels,
            )
        if ordinary.final_conv.out_channels != trunk_num_channels:
            raise _trunk_mismatch(
                parent_name, ordinary.name,
                f"finalConv.outChannels ({ordinary.final_conv.out_channels})", trunk_num_channels,
            )
        return Block(kind, ordinary)

    if kind == "gpool_block":
        gpool = GlobalPoolingResidualBlockDesc.read(r, model_version)
        if gpool.pre_bn.num_channels != trunk_num_channels:
            raise _trunk_mismatch(
                parent_name, gpool.name, f"preBN.numChannels ({gpool.pre_bn.num_channels})",
                trunk_num_channels,
            )
        if gpool.final_conv.out_channels != trunk_num_channels:
            raise _trunk_mismatch(
                parent_name, gpool.name,
                f"finalConv.outChannels ({gpool.final_conv.out_channels})", trunk_num_channels,
            )
        return Block(kind, gpool)

    if kind == "nested_bottleneck_block":
        nested = NestedBottleneckDesc.read(r, model_version)
        if nested.pre_bn.num_channels != trunk_num_channels:
            raise _trunk_mismatch(
                parent_name, nested.name, f"preBN.numChannels ({nested.pre_bn.num_channels})",
                trunk_num_channels,
            )
        if nested.post_conv.out_channels != trunk_num_channels:
            raise _trunk_mismatch(
                parent_name, nested.name,
                f"postConv.outChannels ({nested.post_conv.out_channels})", trunk_num_channels,
            )
        return Block(kind, nested)

    if kind == "transformer_attention_block":
        # transformer 块不带 modelVersion：它们内部没有 ActivationLayerDesc
        attn = TransformerAttentionDesc.read(r)
        if attn.q_proj.in_channels != trunk_num_channels:
            raise _trunk_mismatch(
                parent_name, attn.name, f"qProj.inChannels ({attn.q_proj.in_channels})",
                trunk_num_channels,
            )
        if attn.out_proj.out_channels != trunk_num_channels:
            raise _trunk_mismatch(
                parent_name, attn.name,
                f"outProj.outChannels ({attn.out_proj.out_channels})", trunk_num_channels,
            )
        return Block(kind, attn)

    if kind == "transformer_ffn_block":
        ffn = TransformerFFNDesc.read(r)
        if ffn.num_channels != trunk_num_channels:
            raise _trunk_mismatch(
                parent_name, ffn.name, f"numChannels ({ffn.num_channels})", trunk_num_channels,
            )
        return Block(kind, ffn)

    # `desc.cpp:1558-1559`：未知 tag 直接抛，绝不猜
    raise UnsupportedBlockKindError(f"{parent_name}: found unknown block kind: {kind}")


def _trunk_mismatch(
    parent_name: str, block_name: str, detail: str, trunk_num_channels: int
) -> ModelFormatError:
    return ModelFormatError(
        f"{parent_name}: {block_name}: {detail} != trunkNumChannels ({trunk_num_channels})"
    )


def _unused_bn() -> BatchNormDesc:
    """trunk tip 是 RMSNorm 时，BatchNormDesc 在文件里不存在 —— 造一个"空"的占位。

    它带 `num_channels == 0` 和四个空数组，所以 `num_parameters` / `num_file_floats`
    都是 0，`TrunkDesc.getNumParameters` 那种"两个都加起来也安全"的写法仍然成立
    （`desc.cpp:1907`）。
    """
    return BatchNormDesc(
        "unused_trunk_tip_bn", 0, TextFloat.of(1.0), False, False,
        _EMPTY_F32, _EMPTY_F32, _EMPTY_F32, _EMPTY_F32,
    )


def _unused_rmsnorm() -> RMSNormDesc:
    """trunk tip 是 BatchNorm 时，RMSNormLayerDesc 的占位（同样全空）。"""
    return RMSNormDesc(
        "unused_trunk_tip_rmsnorm", 0, TextFloat.of(1.0), False, 0, _EMPTY_F32, _EMPTY_F32
    )


def read_block_stack(
    r: _Reader, model_version: int, parent_name: str, num_blocks: int, trunk_num_channels: int
) -> List[Block]:
    """`parseResidualBlockStack`（`desc.cpp:1446-1564`）。"""
    return [
        read_block(r, model_version, parent_name, trunk_num_channels) for _ in range(num_blocks)
    ]
