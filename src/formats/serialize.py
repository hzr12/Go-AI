"""顶层 API：gzip 识别、文件读写、参数统计、层清单、round-trip diff 与 CLI。"""

from __future__ import annotations

import argparse
import gzip
import hashlib
from dataclasses import dataclass
from typing import Any, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from src.formats.binio import (
    _Reader,
    _Writer,
    ModelFormatError,
    UnsupportedModelVersionError,
)
from src.formats.header import TRUNK_NORM_KIND_STANDARD
from src.formats.descriptors import (
    ActivationDesc,
    BatchNormDesc,
    ConvDesc,
    MatBiasDesc,
    MatMulDesc,
    RMSNormDesc,
    TransformerAttentionDesc,
    TransformerFFNDesc,
    TransformerRMSNormDesc,
)
from src.formats.blocks import (
    Block,
    GlobalPoolingResidualBlockDesc,
    NestedBottleneckDesc,
    ResidualBlockDesc,
)
from src.formats.model import ModelDesc

# ---------------------------------------------------------------------------
# 顶层 API
# ---------------------------------------------------------------------------


def maybe_gunzip(data: bytes) -> bytes:
    """`.bin` 与 `.bin.gz` 一视同仁（gzip magic `\\x1f\\x8b`）。"""
    if data[:2] == b"\x1f\x8b":
        return gzip.decompress(data)
    return data


def read_model_bytes(data: bytes, sha256: str = "") -> Tuple[ModelDesc, int]:
    """解析（自动 gunzip），返回 `(ModelDesc, 消耗的字节数)`。

     **消耗的字节数通常是 `len - 1`**：文件最后一个字节是最后一个 `@BIN@` 块的
    尾随 `\\n`，C++ 与我们都不消费它（坑 #1）。这个返回值就是给 round-trip diff 用的。
    """
    raw = maybe_gunzip(data)
    digest = sha256 or hashlib.sha256(raw).hexdigest()
    r = _Reader(raw)
    model = ModelDesc.read(r, digest)
    return model, r.pos


def parse_model(data: bytes) -> ModelDesc:
    """只要模型，不要消耗字节数。"""
    return read_model_bytes(data)[0]


def serialize_model(model: ModelDesc) -> bytes:
    """反向序列化。`parse_model(serialize_model(m))` 必须与 `m` 等价，
    且 `serialize_model(parse_model(x)) == x` 对任何合法 `x` 成立。"""
    w = _Writer()
    model.write(w)
    return w.value()


def load_model_file(path: str) -> ModelDesc:
    """读 `.bin` / `.bin.gz`（`ModelDesc::loadFromFileMaybeGZipped` 的 Python 版）。"""
    with open(path, "rb") as f:
        return parse_model(f.read())


def save_model_file(model: ModelDesc, path: str) -> None:
    """写 `.bin` / `.bin.gz`（后缀是 `.gz` 就压缩；压缩后不可字节级比较，用 roundtrip）。"""
    payload = serialize_model(model)
    if path.lower().endswith(".gz"):
        # mtime=0 让同样内容产出同样字节，便于测试
        payload = gzip.compress(payload, mtime=0)
    with open(path, "wb") as f:
        f.write(payload)


def count_parameters(model: ModelDesc) -> int:
    """KataGo `getNumParameters` 口径（ BN 只数 scale+bias，不数 mean+variance）。"""
    return model.num_parameters


def count_file_floats(model: ModelDesc) -> int:
    """文件里 float32 的**总个数**。

    与 `count_parameters` 的差 = 所有 BN 的 `2 * num_channels`（mean + variance）
    —— 这两个是 running stats，官方日志的 `params` 不算它们。
    """
    return model.num_file_floats


def _iter_float_arrays(obj: Any) -> Iterator[np.ndarray]:
    """结构化遍历 IR 里**每一个**非空 float 数组（含 `rope_freqs` 这种没有独立层的）。

     不能靠 `iter_layers`：那个只吐叶子"层"，attention 块本身不是叶子，
    它的 `rope_freqs` 就漏掉了。本函数按 dataclass 字段递归，与序列化器看到的完全一致。

     坑 #18：这里的顺序是**dataclass 字段声明顺序**，**不是落盘顺序**
    （`TransformerFFNDesc` 是 `linear1, linear2, linear_gate` vs 落盘的
    `linear1, linear_gate, linear2`）。所以本函数只可用于**顺序无关**的统计。
    要真实落盘顺序请用 `_Writer.floats` 探针。
    """
    if isinstance(obj, np.ndarray):
        if obj.size:
            yield obj
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_float_arrays(item)
        return
    fields = getattr(obj, "__dataclass_fields__", None)
    if fields is None:
        return
    for fname in fields:
        if fname in ("name", "kind"):
            continue
        yield from _iter_float_arrays(getattr(obj, fname))


def count_subnormals(model: ModelDesc) -> int:
    """文件里有多少个 fp32 次正规数（`abs(x)` 非零但 `< FLT_MIN`）。

     KataGo 读的时候会**把它们冲成 0**（`desc.cpp:89-90`），我们为了 round-trip
    保留原值。这个数字告诉你"如果要做数值等价性比对，需要额外容忍多少差异"。

    实测 `kata1-tf2-b10c384-s2941M-d5872M.bin.gz`：**444,703 / 10,557,657 = 4.21%**，
    而且高度集中在 transformer FFN 的 `linear1` / `linear_gate` / `linear2`
    （个别块高达 37%），是 weight decay 之后死掉的 FFN 通道。
    """
    tiny = np.float32(np.finfo(np.float32).tiny)
    total = 0
    for arr in _iter_float_arrays(model):
        a = np.abs(arr)
        total += int(np.count_nonzero((a > 0) & (a < tiny)))
    return total


# ---------------------------------------------------------------------------
# 层清单（inspect 用）
# ---------------------------------------------------------------------------


def iter_layers(model: ModelDesc) -> Iterator[Tuple[str, str, Any]]:
    """深度优先遍历所有叶子层，产出 `(路径, 层类型名, 层对象)`。

    路径沿用官方命名习惯（`model.blocks.0.blockstack.1.q_proj`），便于和
    `export_model_pytorch.py` / TensorRT 日志对照。
    """

    def emit(path: str, layer: Any) -> Iterator[Tuple[str, str, Any]]:
        yield path, type(layer).__name__, layer

    def blocks(prefix: str, block: Block) -> Iterator[Tuple[str, str, Any]]:
        d = block.desc
        dname = d.name
        if isinstance(d, NestedBottleneckDesc):
            yield from emit(f"{prefix}.norm", d.pre_bn)
            yield from emit(f"{prefix}.act", d.pre_activation)
            yield from emit(f"{prefix}.conv", d.pre_conv)
            for i, sub in enumerate(d.blocks):
                yield from blocks(f"{prefix}.blockstack.{i}", sub)
            yield from emit(f"{prefix}.postnorm", d.post_bn)
            yield from emit(f"{prefix}.postact", d.post_activation)
            yield from emit(f"{prefix}.postconv", d.post_conv)
        elif isinstance(d, TransformerAttentionDesc):
            yield from emit(f"{prefix}.norm1", d.pre_ln)
            yield from emit(f"{prefix}.q_proj", d.q_proj)
            yield from emit(f"{prefix}.k_proj", d.k_proj)
            yield from emit(f"{prefix}.v_proj", d.v_proj)
            yield from emit(f"{prefix}.out_proj", d.out_proj)
        elif isinstance(d, TransformerFFNDesc):
            yield from emit(f"{prefix}.norm", d.pre_ln)
            yield from emit(f"{prefix}.ffn_linear1", d.linear1)
            if d.use_swiglu:
                yield from emit(f"{prefix}.ffn_linear_gate", d.linear_gate)
            yield from emit(f"{prefix}.ffn_linear2", d.linear2)
        elif isinstance(d, ResidualBlockDesc):
            yield from emit(f"{prefix}.normactconv1.norm", d.pre_bn)
            yield from emit(f"{prefix}.normactconv1.act", d.pre_activation)
            yield from emit(f"{prefix}.normactconv1.conv", d.regular_conv)
            yield from emit(f"{prefix}.normactconv2.norm", d.mid_bn)
            yield from emit(f"{prefix}.normactconv2.act", d.mid_activation)
            yield from emit(f"{prefix}.normactconv2.conv", d.final_conv)
        elif isinstance(d, GlobalPoolingResidualBlockDesc):
            yield from emit(f"{prefix}.normactconv1.norm", d.pre_bn)
            yield from emit(f"{prefix}.normactconv1.act", d.pre_activation)
            yield from emit(f"{prefix}.normactconv1.conv", d.regular_conv)
            yield from emit(f"{prefix}.normactconv1.convpool.conv1g", d.gpool_conv)
            yield from emit(f"{prefix}.normactconv1.convpool.normg", d.gpool_bn)
            yield from emit(f"{prefix}.normactconv1.convpool.actg", d.gpool_activation)
            yield from emit(f"{prefix}.normactconv1.convpool.linear_g", d.gpool_to_bias_mul)
            yield from emit(f"{prefix}.normactconv2.norm", d.mid_bn)
            yield from emit(f"{prefix}.normactconv2.act", d.mid_activation)
            yield from emit(f"{prefix}.normactconv2.conv", d.final_conv)
        else:  # pragma: no cover - read_block 保证了种类封闭
            raise ModelFormatError(f"unknown block payload {dname}")

    t = model.trunk
    yield from emit("model.conv_spatial", t.initial_conv)
    yield from emit("model.linear_global", t.initial_matmul)
    if t.sgf_metadata_encoder is not None:
        e = t.sgf_metadata_encoder
        yield from emit(f"{e.name}.mul1", e.mul1)
        yield from emit(f"{e.name}.bias1", e.bias1)
        yield from emit(f"{e.name}.act1", e.act1)
        yield from emit(f"{e.name}.mul2", e.mul2)
        yield from emit(f"{e.name}.bias2", e.bias2)
        yield from emit(f"{e.name}.act2", e.act2)
        yield from emit(f"{e.name}.mul3", e.mul3)
    for i, b in enumerate(t.blocks):
        yield from blocks(f"model.blocks.{i}", b)
    if t.trunk_norm_kind == TRUNK_NORM_KIND_STANDARD:
        yield from emit("model.norm_trunkfinal", t.trunk_tip_bn)
    else:
        yield from emit("model.norm_trunkfinal", t.trunk_tip_rmsnorm)
    yield from emit("model.act_trunkfinal", t.trunk_tip_activation)

    p = model.policy_head
    pn = p.name
    for suffix, layer in (
        (".conv1p", p.p1_conv),
        (".conv1g", p.g1_conv),
        (".biasg", p.g1_bn),
        (".actg", p.g1_activation),
        (".linear_g", p.gpool_to_bias_mul),
        (".bias2", p.p1_bn),
        (".act2", p.p1_activation),
        (".conv2p", p.p2_conv),
        (".linear_pass", p.gpool_to_pass_mul),
        (".linear_pass_bias", p.gpool_to_pass_bias),
        (".act_pass", p.pass_activation),
        (".linear_pass2", p.gpool_to_pass_mul2),
    ):
        if model.model_version >= 15 or not suffix.startswith((".linear_pass_bias", ".act_pass", ".linear_pass2")):
            yield from emit(pn + suffix, layer)

    v = model.value_head
    vn = v.name
    for suffix, layer in (
        (".conv1", v.v1_conv),
        (".bias1", v.v1_bn),
        (".act1", v.v1_activation),
        (".linear2", v.v2_mul),
        (".bias2", v.v2_bias),
        (".act2", v.v2_activation),
        (".linear_valuehead", v.v3_mul),
        (".bias_valuehead", v.v3_bias),
        (".linear_miscvaluehead", v.sv3_mul),
        (".bias_miscvaluehead", v.sv3_bias),
        (".conv_ownership", v.v_ownership_conv),
    ):
        yield from emit(vn + suffix, layer)


@dataclass
class RoundtripReport:
    """round-trip 结果。`identical` 为真时其余字段无意义。"""

    identical: bool
    original_length: int
    reserialized_length: int
    consumed_length: int
    first_diff_offset: Optional[int]
    first_diff_expected: Optional[str]
    first_diff_actual: Optional[str]
    num_diff_bytes: int
    trailing_bytes: bytes

    @property
    def summary(self) -> str:
        if self.identical:
            return (
                f"字节完全一致 (byte-identical): {self.original_length} bytes, "
                f"parser consumed {self.consumed_length}, "
                f"trailing {len(self.trailing_bytes)} byte(s) = {self.trailing_bytes!r}"
            )
        return (
            f"不一致 (MISMATCH): 长度 {self.original_length} vs {self.reserialized_length}, "
            f"第一个差异在第 {self.first_diff_offset} 字节, "
            f"期望 {self.first_diff_expected!r} 实际 {self.first_diff_actual!r}, "
            f"共 {self.num_diff_bytes} 字节不同"
        )


def roundtrip_diff(original_raw: bytes) -> Tuple[ModelDesc, RoundtripReport]:
    """解析 -> 重新序列化 -> byte 级 diff。返回 `(模型, 报告)`。"""
    model, consumed = read_model_bytes(original_raw)
    reserialized = serialize_model(model)
    reference = maybe_gunzip(original_raw)

    if reserialized == reference:
        return model, RoundtripReport(
            identical=True,
            original_length=len(reference),
            reserialized_length=len(reserialized),
            consumed_length=consumed,
            first_diff_offset=None,
            first_diff_expected=None,
            first_diff_actual=None,
            num_diff_bytes=0,
            trailing_bytes=reference[consumed:],
        )

    limit = min(len(reference), len(reserialized))
    first = next((i for i in range(limit) if reference[i] != reserialized[i]), limit)
    num_diff = sum(
        1 for i in range(limit) if reference[i] != reserialized[i]
    ) + abs(len(reference) - len(reserialized))
    lo = max(0, first - 24)
    return model, RoundtripReport(
        identical=False,
        original_length=len(reference),
        reserialized_length=len(reserialized),
        consumed_length=consumed,
        first_diff_offset=first,
        first_diff_expected=repr(reference[lo : first + 24]),
        first_diff_actual=repr(reserialized[lo : first + 24]),
        num_diff_bytes=num_diff,
        trailing_bytes=reference[consumed:],
    )


def summarize(model: ModelDesc) -> str:
    """给 `inspect` 打印的层清单 / 结构摘要。"""
    lines: List[str] = []
    t = model.trunk
    add = lines.append
    add(f"model name            : {model.name}")
    add(f"sha256 (not in file)  : {model.sha256}")
    add(f"modelVersion          : {model.model_version}")
    add(f"inputsVersion         : {_inputs_version(model.model_version)}")
    add(f"numInputChannels      : {model.num_input_channels}")
    add(f"numInputGlobalChannels: {model.num_input_global_channels}")
    add(f"metaEncoderVersion    : {model.meta_encoder_version} "
        f"(numInputMetaChannels={model.num_input_meta_channels})")
    add(f"preferPassAlive       : {int(model.prefer_pass_alive_under_suicide_rules)}")
    add(f"preferExcludeTerritory: {int(model.prefer_exclude_territory_adjacent_to_atari)}")
    add("postProcessParams     : " + ", ".join(
        f"{k}={getattr(model, k).text}"
        for k in (
            "td_score_multiplier",
            "score_mean_multiplier",
            "score_stdev_multiplier",
            "lead_multiplier",
            "variance_time_multiplier",
            "shortterm_value_error_multiplier",
            "shortterm_score_error_multiplier",
        )
    ))
    add("")
    add("trunk")
    add(f"  name                : {t.name}")
    add(f"  numBlocks           : {t.num_blocks}")
    add(f"  trunkNumChannels    : {t.trunk_num_channels}")
    add(f"  midNumChannels      : {t.mid_num_channels}")
    add(f"  regularNumChannels  : {t.regular_num_channels}")
    add(f"  dilatedNumChannels  : {t.dilated_num_channels}   (源码标 //unused，但在文件里)")
    add(f"  gpoolNumChannels    : {t.gpool_num_channels}")
    add(f"  trunkNormKind       : {t.trunk_norm_kind}")
    add(f"  trunk options (5)   : {list(t.trunk_options)}")
    add(f"  trunk tip norm      : {'BatchNorm' if t.trunk_norm_kind == TRUNK_NORM_KIND_STANDARD else 'RMSNorm'}")
    add(f"  sgf metadata encoder: {'yes' if t.sgf_metadata_encoder else 'no'}")
    add(f"  hasAnyTransformer   : {int(t.has_any_transformer_blocks())}")
    add(f"  hasAnyNestedBottle  : {int(t.has_any_nested_bottleneck_blocks())}")

    def dump_blocks(prefix: str, blocks: Sequence[Block], indent: str) -> None:
        for i, b in enumerate(blocks):
            d = b.desc
            head = f"{indent}[{i}] {b.kind} {d.name}"
            if isinstance(d, NestedBottleneckDesc):
                add(f"{head}  (numBlocks={d.num_blocks}, "
                    f"pre {d.pre_conv.conv_y}x{d.pre_conv.conv_x} "
                    f"{d.pre_conv.in_channels}->{d.pre_conv.out_channels}, "
                    f"post {d.post_conv.conv_y}x{d.post_conv.conv_x} "
                    f"{d.post_conv.in_channels}->{d.post_conv.out_channels})")
                dump_blocks(f"{prefix}.{i}", d.blocks, indent + "    ")
            elif isinstance(d, TransformerAttentionDesc):
                add(f"{head}  (heads={d.num_heads}, kvHeads={d.num_kv_heads}, "
                    f"qDim={d.q_head_dim}, vDim={d.v_head_dim}, "
                    f"rope={int(d.use_rope)}, learnableRope={int(d.learnable_rope)})")
            elif isinstance(d, TransformerFFNDesc):
                add(f"{head}  (numChannels={d.num_channels}, ffnChannels={d.ffn_channels}, "
                    f"swiglu={int(d.use_swiglu)})")
            elif isinstance(d, ResidualBlockDesc):
                add(f"{head}  (mid={d.regular_conv.out_channels})")
            elif isinstance(d, GlobalPoolingResidualBlockDesc):
                add(f"{head}  (mid={d.regular_conv.out_channels}, "
                    f"gpool={d.gpool_conv.out_channels})")

    dump_blocks("model.blocks", t.blocks, "  ")
    add("")
    add("policy head")
    add(f"  policyOutChannels   : {model.num_policy_channels}")
    add(f"  policy options (3)  : {list(model.policy_head.policy_options)}")
    add("")
    add("value head")
    add(f"  numValueChannels    : {model.num_value_channels}")
    add(f"  numScoreValueChannels: {model.num_score_value_channels}")
    add(f"  numOwnershipChannels: {model.num_ownership_channels}")
    add(f"  value options (3)   : {list(model.value_head.value_options)}")
    add("")
    add("counts")
    add(f"  floats in file      : {count_file_floats(model)}")
    add(f"  params (KataGo)     : {count_parameters(model)}")
    add(f"  subnormal floats    : {count_subnormals(model)}")
    add(f"  getShortInfoString  : {model.get_short_info_string()}")
    add("")
    add("layers")
    for path, kind, layer in iter_layers(model):
        shape = _layer_shape(layer)
        add(f"  {path:<52} {kind:<28} {shape}")
    return "\n".join(lines)


def _layer_shape(layer: Any) -> str:
    w = getattr(layer, "weights", None)
    if isinstance(w, np.ndarray) and w.size:
        return f"weights[{w.size}]"
    if isinstance(layer, ConvDesc):
        return f"{layer.conv_y}x{layer.conv_x} {layer.in_channels}->{layer.out_channels} dil={layer.dilation_y}"
    if isinstance(layer, MatMulDesc):
        return f"{layer.in_channels}->{layer.out_channels}"
    if isinstance(layer, MatBiasDesc):
        return f"bias[{layer.num_channels}]"
    if isinstance(layer, BatchNormDesc):
        flags = f"scale={int(layer.has_scale)},bias={int(layer.has_bias)}"
        return f"c={layer.num_channels} eps={layer.epsilon.text} {flags}"
    if isinstance(layer, RMSNormDesc):
        return f"c={layer.num_channels} eps={layer.epsilon.text} spatial={int(layer.spatial)}"
    if isinstance(layer, TransformerRMSNormDesc):
        return f"c={layer.num_channels} eps={layer.epsilon.text}"
    if isinstance(layer, ActivationDesc):
        return layer.activation_name
    if isinstance(layer, TransformerAttentionDesc):
        return (
            f"heads={layer.num_heads} kv={layer.num_kv_heads} "
            f"q={layer.q_head_dim} v={layer.v_head_dim} rope={int(layer.use_rope)}"
        )
    if isinstance(layer, TransformerFFNDesc):
        return f"c={layer.num_channels} ffn={layer.ffn_channels} swiglu={int(layer.use_swiglu)}"
    return ""


def _inputs_version(model_version: int) -> int:
    """`NNModelVersion::getInputsVersion`（`modelversion.cpp:35-49`）。"""
    if 8 <= model_version <= 17:
        return 7
    if model_version == 7:
        return 6
    if model_version == 6:
        return 5
    if model_version == 5:
        return 4
    if model_version in (3, 4):
        return 3
    raise UnsupportedModelVersionError(
        f"NNModelVersion: Model version not currently implemented or supported: {model_version}"
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _read_any(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.data.katago_bin",
        description="KataGo .bin.gz 权重的无损解析 / 反向序列化工具",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_rt = sub.add_parser("roundtrip", help="parse -> reserialize -> byte diff")
    p_rt.add_argument("path", help=".bin or .bin.gz model file")
    p_rt.add_argument(
        "--out", default=None, help="optional: also write the reserialized bytes here"
    )

    p_ins = sub.add_parser("inspect", help="print the layer inventory")
    p_ins.add_argument("path", help=".bin or .bin.gz model file")

    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "roundtrip":
        model, report = roundtrip_diff(_read_any(args.path))
        print(report.summary)
        print(f"  parsed {len(list(iter_layers(model)))} layers")
        if args.out:
            with open(args.out, "wb") as f:
                f.write(serialize_model(model))
            print(f"  wrote reserialized bytes to {args.out}")
        return 0 if report.identical else 1

    if args.command == "inspect":
        print(summarize(parse_model(_read_any(args.path))))
        return 0

    parser.error(f"unknown command {args.command!r}")  # pragma: no cover
    return 2  # pragma: no cover
