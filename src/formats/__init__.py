"""KataGo `.bin.gz` 神经网络权重格式的**无损**解析 / 反向序列化（round-trip 验证）

这个模块存在的唯一理由：**证明我们真的懂 `.bin.gz` 的字节布局**，而不是"大概对"。
做法是 round-trip —— 解析官方权重 `katago/kata1-tf2-b10c384-s2941M-d5872M.bin.gz`，
原样重新序列化，与原文件做 byte 级 diff，要求**完全一致**。任何不一致都是格式理解错了。

CLI::

    python -m src.data.katago_bin roundtrip katago/kata1-tf2-b10c384-s2941M-d5872M.bin.gz
    python -m src.data.katago_bin inspect   katago/kata1-tf2-b10c384-s2941M-d5872M.bin.gz

权威格式来源（逐条对着写，一个字没改）
------------------------------------------------
* `cpp/neuralnet/desc.h`   —— 所有 `*LayerDesc` 结构与字段顺序
* `cpp/neuralnet/desc.cpp` —— 全部 reader 的确切实现
* `cpp/neuralnet/modelversion.h/.cpp` —— modelVersion 合法区间 (3..17)
* `python/export_model_pytorch.py`       —— **写入端**（`writeln` / `write_weights`）

格式骨架
------------------------------------------------
整个文件是**一段 ASCII 文本 + 若干裸 float32 块**的交替。文本部分由 C++ 的
`operator>>` 读（跳过空白、按空白切 token），float 部分由 `@BIN@` 标记分隔::

    <token>\n<token>\n...@BIN@<4*N 字节 little-endian float32>\n@BIN@...

写入端 `export_model_pytorch.py` 的两个 primitive 决定了**全部**字节布局::

    def writeln(s):    f.write((str(s)+"\n").encode(...))     # 每个文本字段 = str + "\n"
    def write_weights(w):
        writestr("@BIN@")                                     # 标记，前面没有空格
        f.write(struct.pack(f'<{N}f', *w))                     # 裸 little-endian float32
        writestr("\n") # 二进制块之后也有 "\n"

 **反直觉之处 / 踩坑清单**（每一条都对应官方源码的一行，不写下来下一个人会重踩）
=============================================================================

1. **`@BIN@` 前面恰好一个 `\n`，后面也恰好一个 `\n`**。
   `readFloats`（`desc.cpp:55-61`）是**逐字符**扫描到 `@` 的，最多允许 100 个字符。
   写入端 `writeln` 已经吐了一个 `\n`，所以正常情况下中间只隔 1 个字符。
   ⇒ C++ 读完最后一个 float **不消费**块尾的 `\n`，它留给下一个 `>>`。
   ⇒ **文件最后一个字节是 `\n`，解析器消耗 `len-1` 字节**。反直觉，但这就是
   `42248752` vs `42248751` 的全部来源。序列化时必须把它写回去（`write_weights` 自然会写）。

2. **C++ 会把 fp32 次正规数（subnormal）冲成 0**（`desc.cpp:87-91`），我们**故意不做**。
   做了 round-trip 就对不上。`count_subnormals()` 单独报告有多少个，让 exporter 决定要不要冲。

3. **文本部分的浮点数必须逐字保留原文，不能从 float 反推字符串**。
   最典型的例子是 BN 的 epsilon：写入端 `writeln(1e-20)` 落盘就是字面量 `1e-20`；
   而 C++ 把它读进 `float` 变成 `9.999999682655225e-21`。从后者**永远拼不回** `1e-20`。
   ⇒ 所以文本里的浮点数一律用 `TextFloat`（只存 `text`，`value` 是派生属性）保存。

4. **卷积权重：文件序 `y,x,ic,oc`，内存序 `oc,ic,y,x` col-major**
   （`desc.cpp:133-154`）。写入端 `torch.permute(w,(2,3,1,0))`。
    本模块把权重**按文件序原样存**（`ConvDesc.weights`），因为那样 round-trip
   是纯 memcpy、零位错风险；permute 由 `to_torch_weight()` / `from_torch_weight()` 负责。

5. **MatMul 权重：文件序 `ic,oc`，内存序 `oc,ic`**（`desc.cpp:463-478`）。
   写入端 `torch.permute(w,(1,0))`。

6. **`hasScale` / `hasBias` 是"文件里有没有这个数组"的开关**，不是"值是不是 1/0"。
   `hasScale==0` 时 C++ **不读文件**、自己填 1.0（`desc.cpp:235-249`）。
   ⇒ 序列化时只在 `has_scale` 为真时写 scale 数组，否则会多写一块字节。

7. **块类型由字符串 tag 决定，未知即抛错**（`desc.cpp:1558-1559`）。
   tag 是**独立的一行**，在块自己的 `name` **之前**。

8. **`nested_bottleneck_block` 是递归的**（`desc.cpp:785-803`）：`preBN/act/preConv` →
   `numBlocks` 个子块（子块自己还带 tag！）→ `postBN/act/postConv`。

9. **`modelVersion` 改变文件布局**，不是只有 v≥13/v≥15 两处：
   * v < 11：`ActivationLayerDesc` **不读** kind token，激活被硬编码成 RELU
   * v < 12：policy head 期望 `policyOutChannels == 1`；v12-15 → 2；v16 → 4
   * v < 13：7 个 post-process 缩放系数**不在文件里**
   * v < 15：trunk 的 `trunkNormKind` / 5 个 unused、model 的 `metaEncoderVersion` /
     `preferPassAlive` / `preferExcludeTerritory` / 5 个 unused **都不在文件里**；
     policy head 的 `gpoolToPassBias` / `passActivation` / `gpoolToPassMul2` **也不在文件里**
   * v ≥ 16：value head 的 `sv3*` 宽度是 4；v ≥ 9 是 6；v ≥ 4 是 2；更早是 1
   * v ≥ 17：policy head 显式存 `policyOutChannels`（2 或 4）+ 3 个 unused；
     value head 3 个 unused

10. **`sha256` 不是文件的一部分**。它是 loader 算出来传给 `ModelDesc` 构造函数的
    （`desc.cpp:2467`），序列化时自然不写 —— 解析器同样不从文件读它。对称。

11. **trunk header 的 6 个通道数**里第 4 个是 `dilatedNumChannels`，源码里标了
    `//unused`（`desc.cpp:1678-1680`）—— 但它**在文件里**，必须原样读回原样写回。
    写入端填的是 `c_gpool`。第 3 个 `regularNumChannels` 写入端填 `c_mid - c_gpool`。

12. **`ropeTheta` / learnable `ropeFreqs` 前面各有一个被 C++ 读掉就丢弃的 name token**
    （`desc.cpp:1226` / `desc.cpp:1246`）。但它在文件里，所以要存、要写回。

13. **模型名有硬限制**：`ModelDesc::checkNameValid`（`desc.cpp:2429-2440`）要求
    1..96 字符且只能 `[A-Za-z0-9_-]`。这个限制**只作用于模型名**，层名没有长度限制。

14. **NaN / Inf 权重会被 C++ 拒绝**（`desc.cpp:21-26` 的 `CHECKFINITE`）。我们也拒绝。

15. **`cgroupSize != 0` 被 C++ 明确拒绝**（`desc.cpp:1086-1087`）：grouped spatial RMSNorm
    没实现。`spatial` 标志本身是支持的。

16. ** 千万别用"扫到下一个 `\\n`"或"扫到下一个 `@`"来定位 float 块的结尾** ——
    float32 载荷里**本来就会出现**这些字节。实测官方 b10c384 文件的 328 个载荷里
    含有 **129,087 个 `0x0A`(换行)** 和 **115,326 个 `0x40`('@')**，也就是说
    "扫换行"这种最自然的写法**几乎立刻就会跑飞**（实测：第一个换行就在载荷第 8 字节）。
    C++ 之所以没事，是因为 `readFloats` 用 `in.read(bytes, numFloats*sizeof(float))`
    按**声明的元素个数**精确读（`desc.cpp:71`），从不往载荷里看。
    ⇒ 块边界**只能**来自形状元数据。本模块的 `_Reader.floats` 就是这么做的，
    `tests/test_katago_bin_roundtrip.py::test_weights_containing_delimiter_bytes_roundtrip_exactly`
    用"载荷开头伪装成 `@BIN@`"的权重把这个坑钉住。

17. **同一个 BN 的几个数组是背靠背写的，中间一个文本 token 都没有。**
    `write_bn` 写完 `name / c_in / epsilon / hasScale / hasBias` 之后，
    mean、variance、[scale]、[bias] 是**连续**的 `@BIN@` 块，两个块之间只有块尾 `\n`。
    官方文件里有 **67 个**块的前导文本为空。⇒ 别假设"每个 `@BIN@` 前面都有 token"。

18. `_iter_float_arrays`（本模块内部用来数 float / 数次正规数的遍历器）按
    **dataclass 字段声明顺序**递归，而**序列化顺序是另一回事** ——
    最明显的是 `TransformerFFNDesc` 的字段序是 `pre_ln, linear1, linear2, linear_gate`，
    但 writer 发出的是 `pre_ln, linear1, linear_gate, linear2`（`desc.cpp:1391-1393`）。
    所以它只能用于**顺序无关**的统计（求和 / 计数）。需要真实落盘顺序时请用
    `_Writer.floats` 之类的探针。

**没有实现的层类型**（官方 b10c384nbt 用不到，见文件末尾 `UNSUPPORTED_*` 注释）
------------------------------------------------
`GlobalPoolingResidualBlockDesc` 实现了，但 **FFN 里的 depthwise conv**、
**attention 的 QK-norm / GAB / TAB bias / inline registers / RW registers** 这些
exporter 侧的特性在 `.bin` 里**根本没有表示** —— 官方 exporter 直接 `assert` 掉
（`export_model_pytorch.py:565-576`、`:606-609`）。我们这边也就不需要实现。
"""

# ---------------------------------------------------------------------------
# re-export：包的公开面 = 原 `src.data.katago_bin` 的全部公开名
# ---------------------------------------------------------------------------

from src.formats.binio import (  # noqa: E402
    BIN_MARKER,
    KatagoBinError,
    MAX_CHARS_BEFORE_AT,
    MAX_MODEL_NAME_LEN,
    ModelFormatError,
    TextFloat,
    TruncatedModelError,
    UnsupportedBlockKindError,
    UnsupportedModelVersionError,
    check_name_valid,
    fmt_double,
)
from src.formats.header import (  # noqa: E402
    ACTIVATION_IDENTITY,
    ACTIVATION_MISH,
    ACTIVATION_MISH_SCALE8,
    ACTIVATION_NAMES,
    ACTIVATION_RELU,
    ACTIVATION_SILU,
    BLOCK_KIND_TAGS,
    LATEST_MODEL_VERSION,
    NUM_INPUT_META_CHANNELS,
    OLDEST_MODEL_VERSION,
    TRUNK_NORM_KIND_RMSNORM,
    TRUNK_NORM_KIND_STANDARD,
)
from src.formats.descriptors import (  # noqa: E402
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
from src.formats.blocks import (  # noqa: E402
    Block,
    GlobalPoolingResidualBlockDesc,
    NestedBottleneckDesc,
    ResidualBlockDesc,
    read_block,
    read_block_stack,
)
from src.formats.model import (  # noqa: E402
    ModelDesc,
    PolicyHeadDesc,
    SGFMetadataEncoderDesc,
    TrunkDesc,
    ValueHeadDesc,
)
from src.formats.serialize import (  # noqa: E402
    RoundtripReport,
    count_file_floats,
    count_parameters,
    count_subnormals,
    iter_layers,
    load_model_file,
    maybe_gunzip,
    parse_model,
    read_model_bytes,
    roundtrip_diff,
    save_model_file,
    serialize_model,
    summarize,
)

__all__ = [
    "KatagoBinError",
    "TruncatedModelError",
    "ModelFormatError",
    "UnsupportedModelVersionError",
    "UnsupportedBlockKindError",
    "TextFloat",
    "ConvDesc",
    "BatchNormDesc",
    "ActivationDesc",
    "MatMulDesc",
    "MatBiasDesc",
    "RMSNormDesc",
    "TransformerRMSNormDesc",
    "TransformerAttentionDesc",
    "TransformerFFNDesc",
    "ResidualBlockDesc",
    "GlobalPoolingResidualBlockDesc",
    "NestedBottleneckDesc",
    "SGFMetadataEncoderDesc",
    "Block",
    "TrunkDesc",
    "PolicyHeadDesc",
    "ValueHeadDesc",
    "ModelDesc",
    "OLDEST_MODEL_VERSION",
    "LATEST_MODEL_VERSION",
    "TRUNK_NORM_KIND_STANDARD",
    "TRUNK_NORM_KIND_RMSNORM",
    "ACTIVATION_NAMES",
    "BLOCK_KIND_TAGS",
    "check_name_valid",
    "fmt_double",
    "maybe_gunzip",
    "read_model_bytes",
    "parse_model",
    "serialize_model",
    "load_model_file",
    "save_model_file",
    "count_parameters",
    "count_file_floats",
    "count_subnormals",
    "iter_layers",
    "summarize",
    "roundtrip_diff",
    "RoundtripReport",
]
