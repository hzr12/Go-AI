"""模型文件的官方常量（版本、归一化、激活、块 tag）—— 纯数据，零依赖。"""

OLDEST_MODEL_VERSION = 3   # `modelversion.h:11`
LATEST_MODEL_VERSION = 17  # `modelversion.h:7`

TRUNK_NORM_KIND_STANDARD = 0  # `desc.h:235`
TRUNK_NORM_KIND_RMSNORM = 1   # `desc.h:236`

# `activations.h`
ACTIVATION_IDENTITY = 0
ACTIVATION_RELU = 1
ACTIVATION_MISH = 2
ACTIVATION_SILU = 3
ACTIVATION_MISH_SCALE8 = 12

#: 激活 int -> 文件里的字符串。`desc.cpp:389-397` 只认这四个。
ACTIVATION_NAMES = {
    ACTIVATION_IDENTITY: "ACTIVATION_IDENTITY",
    ACTIVATION_RELU: "ACTIVATION_RELU",
    ACTIVATION_MISH: "ACTIVATION_MISH",
    ACTIVATION_SILU: "ACTIVATION_SILU",
}
_NAME_TO_ACTIVATION = {v: k for k, v in ACTIVATION_NAMES.items()}

#: `metaEncoderVersion` -> 输入通道数（`modelversion.cpp:83-89`）
NUM_INPUT_META_CHANNELS = {0: 0, 1: 192}

#: block kind tag -> 类名标签（`desc.cpp:1460-1559`）
BLOCK_KIND_TAGS = {
    "ordinary_block": "ResidualBlockDesc",
    "gpool_block": "GlobalPoolingResidualBlockDesc",
    "nested_bottleneck_block": "NestedBottleneckDesc",
    "transformer_attention_block": "TransformerAttentionDesc",
    "transformer_ffn_block": "TransformerFFNDesc",
}
