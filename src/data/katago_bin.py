"""KataGo `.bin.gz` 解析的兼容 facade —— 实现已按内聚拆分至 `src/formats/` 包。

本模块只做 re-export：`from src.data.katago_bin import X` 的每一个历史名字
（含全部公开与私有名）都原样可用，消费方零改动。CLI 入口
`python -m src.data.katago_bin roundtrip|inspect` 不变（见模块底部的
`__main__` guard）。格式文档与 19 条坑清单见 `src/formats/__init__.py`。
"""

import sys

from src.formats.binio import (  # noqa: F401
    _Reader,
    _Writer,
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
from src.formats.header import (  # noqa: F401
    _NAME_TO_ACTIVATION,
    ACTIVATION_MISH,
    ACTIVATION_NAMES,
    ACTIVATION_RELU,
    ACTIVATION_SILU,
    BLOCK_KIND_TAGS,
    LATEST_MODEL_VERSION,
    OLDEST_MODEL_VERSION,
    TRUNK_NORM_KIND_RMSNORM,
    TRUNK_NORM_KIND_STANDARD,
)
from src.formats.descriptors import (  # noqa: F401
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
from src.formats.blocks import (  # noqa: F401
    Block,
    GlobalPoolingResidualBlockDesc,
    NestedBottleneckDesc,
    ResidualBlockDesc,
)
from src.formats.model import (  # noqa: F401
    ModelDesc,
    PolicyHeadDesc,
    SGFMetadataEncoderDesc,
    TrunkDesc,
    ValueHeadDesc,
)
from src.formats.serialize import (  # noqa: F401
    _inputs_version,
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
    main,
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


if __name__ == "__main__":
    sys.exit(main())
