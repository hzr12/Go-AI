"""叶子层描述符（卷积 / 归一化 / 激活 / 矩阵乘）—— 官方 `desc.h` 的 1:1 映射。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Tuple

import numpy as np

from src.formats.binio import (
    _EMPTY_F32,
    _Reader,
    _Writer,
    _as_f32,
    ModelFormatError,
    TextFloat,
)
from src.formats.header import (
    ACTIVATION_NAMES,
    ACTIVATION_RELU,
    _NAME_TO_ACTIVATION,
)

# ---------------------------------------------------------------------------
# 叶子层
# ---------------------------------------------------------------------------


@dataclass
class ConvDesc:
    """`ConvLayerDesc`（`desc.h:15-41`）。

     `weights` 是**文件序** `y,x,ic,oc`（`desc.cpp:133-154`），长度
    `conv_y*conv_x*in_channels*out_channels`。内存 / torch 序是 `oc,ic,y,x`，
    用 `to_torch_weight()` 转换。
    """

    name: str
    conv_y: int
    conv_x: int
    in_channels: int
    out_channels: int
    dilation_y: int
    dilation_x: int
    weights: np.ndarray = field(default_factory=lambda: _EMPTY_F32)

    @property
    def num_weights(self) -> int:
        return self.conv_y * self.conv_x * self.in_channels * self.out_channels

    @property
    def num_parameters(self) -> int:
        return int(self.weights.size)

    @property
    def num_file_floats(self) -> int:
        return int(self.weights.size)

    @property
    def spatial_conv_depth(self) -> float:
        """1x1 -> 0，3x3 -> 1，5x5 -> 2 ...（`desc.cpp:180`）"""
        return (self.conv_y + self.conv_x - 2) / 4.0

    def to_torch_weight(self) -> np.ndarray:
        """文件序 `(y,x,ic,oc)` -> torch / 内存序 `(oc,ic,y,x)`。

        对应写入端的 `torch.permute(w,(2,3,1,0))`（`export_model_pytorch.py:396`）的逆。
        """
        w = self.weights.reshape(self.conv_y, self.conv_x, self.in_channels, self.out_channels)
        return np.ascontiguousarray(w.transpose(3, 2, 0, 1))

    @classmethod
    def from_torch_weight(
        cls,
        name: str,
        weight: Any,
        dilation_y: int = 1,
        dilation_x: int = 1,
    ) -> "ConvDesc":
        """torch / 内存序 `(oc,ic,y,x)` -> 文件序 `y,x,ic,oc`（exporter 用）。"""
        w = np.asarray(weight, dtype=np.float32)
        if w.ndim != 4:
            raise ModelFormatError(f"{name}: conv weight must be 4-D (oc,ic,y,x), got {w.shape}")
        oc, ic, dy, dx = (int(v) for v in w.shape)
        return cls(
            name=name,
            conv_y=dy,
            conv_x=dx,
            in_channels=ic,
            out_channels=oc,
            dilation_y=dilation_y,
            dilation_x=dilation_x,
            weights=_as_f32(w.transpose(2, 3, 1, 0).reshape(-1)),
        )

    @classmethod
    def read(cls, r: _Reader) -> "ConvDesc":
        name = r.token()
        conv_y = r.integer(f"{name}: convYSize")
        conv_x = r.integer(f"{name}: convXSize")
        in_channels = r.integer(f"{name}: inChannels")
        out_channels = r.integer(f"{name}: outChannels")
        dilation_y = r.integer(f"{name}: dilationY")
        dilation_x = r.integer(f"{name}: dilationX")

        # `desc.cpp:124-131`
        if conv_x <= 0 or conv_y <= 0:
            raise ModelFormatError(f"{name}: convolution filter sizes must be positive")
        if in_channels <= 0 or out_channels <= 0:
            raise ModelFormatError(f"{name}: number of in and out channels must be positive")
        if dilation_x <= 0 or dilation_y <= 0:
            raise ModelFormatError(f"{name}: dilation factors must be positive")
        if conv_x % 2 != 1 or conv_y % 2 != 1:
            raise ModelFormatError(
                f"{name}: convolution filter sizes must be odd, found even sizes"
            )

        weights = r.floats(conv_y * conv_x * in_channels * out_channels, name)
        return cls(name, conv_y, conv_x, in_channels, out_channels, dilation_y, dilation_x, weights)

    def write(self, w: _Writer) -> None:
        if self.weights.size != self.num_weights:
            raise ModelFormatError(
                f"{self.name}: conv weight count mismatch: have {self.weights.size}, "
                f"expected {self.num_weights}"
            )
        w.token(self.name)
        w.token(self.conv_y)
        w.token(self.conv_x)
        w.token(self.in_channels)
        w.token(self.out_channels)
        w.token(self.dilation_y)
        w.token(self.dilation_x)
        w.floats(self.weights)


@dataclass
class BatchNormDesc:
    """`BatchNormLayerDesc`（`desc.h:43-75`）。

     坑 #6：`has_scale` / `has_bias` 是**"文件里有没有这个数组"**的开关。
    为假时 C++ 不读文件、自己填 1.0 / 0.0（`desc.cpp:235-249`）。序列化时为假
    就不写那个数组，否则多出 8*num_channels 字节。
    """

    name: str
    num_channels: int
    epsilon: TextFloat
    has_scale: bool
    has_bias: bool
    mean: np.ndarray
    variance: np.ndarray
    scale: np.ndarray
    bias: np.ndarray

    @property
    def num_parameters(self) -> int:
        """ 只数可学习的 scale + bias。mean / variance 是 running stats，不是参数。
        复刻 `desc.cpp:278-282`（含那条 "Count the learnable scale and bias" 注释）。"""
        return (self.num_channels if self.has_scale else 0) + (
            self.num_channels if self.has_bias else 0
        )

    @property
    def num_file_floats(self) -> int:
        """文件里这个 BN 实际占的 float 数（mean + variance [+ scale] [+ bias]）。"""
        return 2 * self.num_channels + (
            self.num_channels if self.has_scale else 0
        ) + (self.num_channels if self.has_bias else 0)

    def compute_merged(self) -> Tuple[np.ndarray, np.ndarray]:
        """复刻 `computeMerged`（`desc.cpp:284-291`），给推理侧对齐用。

         这会**读**权重、不改 IR —— exporter 不该调用它，否则 round-trip 就废了。
        """
        merged_scale = self.scale / np.sqrt(self.variance + float(self.epsilon))
        merged_bias = self.bias - merged_scale * self.mean
        return merged_scale.astype(np.float32), merged_bias.astype(np.float32)

    @classmethod
    def read(cls, r: _Reader) -> "BatchNormDesc":
        name = r.token()
        num_channels = r.integer(f"{name}: numChannels")
        epsilon = r.text_float(f"{name}: epsilon")
        has_scale = r.boolean(f"{name}: hasScale")
        has_bias = r.boolean(f"{name}: hasBias")

        # `desc.cpp:220-223`
        if num_channels < 1:
            raise ModelFormatError(f"{name}: numChannels ({num_channels}) < 1")
        if not (epsilon.value > 0) or not np.isfinite(epsilon.value):
            raise ModelFormatError(
                f"{name}: epsilon ({epsilon.text}) is not positive and finite"
            )

        mean = r.floats(num_channels, name)
        variance = r.floats(num_channels, name)
        if has_scale:
            scale = r.floats(num_channels, name)
        else:
            scale = np.ones(num_channels, dtype=np.float32)
        if has_bias:
            bias = r.floats(num_channels, name)
        else:
            bias = np.zeros(num_channels, dtype=np.float32)

        return cls(name, num_channels, epsilon, has_scale, has_bias, mean, variance, scale, bias)

    def write(self, w: _Writer) -> None:
        w.token(self.name)
        w.token(self.num_channels)
        w.token(self.epsilon.text)
        w.token(1 if self.has_scale else 0)
        w.token(1 if self.has_bias else 0)
        w.floats(self.mean)
        w.floats(self.variance)
        if self.has_scale:
            w.floats(self.scale)
        if self.has_bias:
            w.floats(self.bias)


@dataclass
class ActivationDesc:
    """`ActivationLayerDesc`（`desc.h:77-91`）。

     坑 #9：`model_version < 11` 时文件里**没有** kind token，C++ 硬编码成 RELU
    （`desc.cpp:402-404`）。序列化由 `TrunkDesc.write` 之类按 model_version 决定
    写不写，所以这里不需要额外标志位。
    """

    name: str
    activation: int = ACTIVATION_RELU

    @property
    def activation_name(self) -> str:
        try:
            return ACTIVATION_NAMES[self.activation]
        except KeyError:  # pragma: no cover - 写入前会被校验拦住
            raise ModelFormatError(
                f"{self.name}: activation {self.activation} cannot be serialized "
                f"(only {sorted(ACTIVATION_NAMES)} are writable)"
            ) from None

    @classmethod
    def read(cls, r: _Reader, model_version: int) -> "ActivationDesc":
        name = r.token()
        if model_version >= 11:
            kind = r.token()
            try:
                activation = _NAME_TO_ACTIVATION[kind]
            except KeyError:
                raise ModelFormatError(f"{name}: unknown activation {kind}") from None
            return cls(name, activation)
        return cls(name, ACTIVATION_RELU)

    def write(self, w: _Writer, model_version: int) -> None:
        w.token(self.name)
        if model_version >= 11:
            w.token(self.activation_name)


@dataclass
class MatMulDesc:
    """`MatMulLayerDesc`（`desc.h:93-114`）。

     坑 #5：文件序 `ic,oc`（`desc.cpp:463-478`），torch / 内存序 `oc,ic`。
    """

    name: str
    in_channels: int
    out_channels: int
    weights: np.ndarray = field(default_factory=lambda: _EMPTY_F32)

    @property
    def num_parameters(self) -> int:
        return int(self.weights.size)

    @property
    def num_file_floats(self) -> int:
        return int(self.weights.size)

    def to_torch_weight(self) -> np.ndarray:
        """文件序 `(ic,oc)` -> torch 序 `(oc,ic)`（写入端 `permute((1,0))` 的逆）。"""
        return _as_f32(self.weights.reshape(self.in_channels, self.out_channels).transpose(1, 0))

    @classmethod
    def from_torch_weight(cls, name: str, weight: Any) -> "MatMulDesc":
        w = np.asarray(weight, dtype=np.float32)
        if w.ndim != 2:
            raise ModelFormatError(f"{name}: matmul weight must be 2-D (oc,ic), got {w.shape}")
        oc, ic = (int(v) for v in w.shape)
        return cls(name, ic, oc, _as_f32(w.transpose(1, 0).reshape(-1)))

    @classmethod
    def read(cls, r: _Reader) -> "MatMulDesc":
        name = r.token()
        in_channels = r.integer(f"{name}: inChannels")
        out_channels = r.integer(f"{name}: outChannels")
        # `desc.cpp:460-461`
        if in_channels <= 0 or out_channels <= 0:
            raise ModelFormatError(f"{name}: number of in and out channels must be positive")
        weights = r.floats(in_channels * out_channels, name)
        return cls(name, in_channels, out_channels, weights)

    def write(self, w: _Writer) -> None:
        if self.weights.size != self.in_channels * self.out_channels:
            raise ModelFormatError(
                f"{self.name}: matmul weight count mismatch: have {self.weights.size}, "
                f"expected {self.in_channels * self.out_channels}"
            )
        w.token(self.name)
        w.token(self.in_channels)
        w.token(self.out_channels)
        w.floats(self.weights)


@dataclass
class MatBiasDesc:
    """`MatBiasLayerDesc`（`desc.h:116-135`）：一维 bias，无形状信息以外的排列问题。"""

    name: str
    num_channels: int
    weights: np.ndarray = field(default_factory=lambda: _EMPTY_F32)

    @property
    def num_parameters(self) -> int:
        return int(self.weights.size)

    @property
    def num_file_floats(self) -> int:
        return int(self.weights.size)

    @classmethod
    def read(cls, r: _Reader) -> "MatBiasDesc":
        name = r.token()
        num_channels = r.integer(f"{name}: numChannels")
        if num_channels <= 0:
            raise ModelFormatError(f"{name}: number of channels must be positive")
        return cls(name, num_channels, r.floats(num_channels, name))

    def write(self, w: _Writer) -> None:
        if self.weights.size != self.num_channels:
            raise ModelFormatError(
                f"{self.name}: matbias weight count mismatch: have {self.weights.size}, "
                f"expected {self.num_channels}"
            )
        w.token(self.name)
        w.token(self.num_channels)
        w.floats(self.weights)


@dataclass
class RMSNormDesc:
    """`RMSNormLayerDesc`（`desc.h:238-258`）：trunk tip 的最终 norm（v>=15）。

     坑 #15：`cgroup_size != 0` 被 C++ 明确拒绝（`desc.cpp:1086-1087`），
    grouped spatial RMSNorm 没实现。`spatial` 本身是支持的。
    """

    name: str
    num_channels: int
    epsilon: TextFloat
    spatial: bool
    cgroup_size: int
    gamma: np.ndarray
    beta: np.ndarray

    @property
    def num_parameters(self) -> int:
        return int(self.gamma.size + self.beta.size)

    @property
    def num_file_floats(self) -> int:
        return int(self.gamma.size + self.beta.size)

    @classmethod
    def read(cls, r: _Reader) -> "RMSNormDesc":
        name = r.token()
        num_channels = r.integer(f"{name}: numChannels")
        epsilon = r.text_float(f"{name}: epsilon")
        spatial = r.boolean(f"{name}: spatial")
        cgroup_size = r.integer(f"{name}: cgroupSize")

        # `desc.cpp:1082-1087`
        if not (epsilon.value > 0) or epsilon.value > 1.0:
            raise ModelFormatError(
                f"{name}: rmsnorm epsilon ({epsilon.text}) is not positive or is too large"
            )
        if num_channels < 1:
            raise ModelFormatError(f"{name}: rmsnorm numChannels ({num_channels}) < 1")
        if cgroup_size != 0:
            raise ModelFormatError(
                f"{name}: rmsnorm cgroupSize ({cgroup_size}) != 0, grouped spatial "
                "RMSNorm is not supported"
            )

        gamma = r.floats(num_channels, name)
        beta = r.floats(num_channels, name)
        return cls(name, num_channels, epsilon, spatial, cgroup_size, gamma, beta)

    def write(self, w: _Writer) -> None:
        w.token(self.name)
        w.token(self.num_channels)
        w.token(self.epsilon.text)
        w.token(1 if self.spatial else 0)
        w.token(self.cgroup_size)
        w.floats(self.gamma)
        w.floats(self.beta)


@dataclass
class TransformerRMSNormDesc:
    """`TransformerRMSNormDesc`（`desc.h:261-278`）：transformer 内部的轻量 norm。

    只有 `weight`，没有 bias，没有 spatial 模式（`desc.cpp:1127-1145`）。
    """

    name: str
    num_channels: int
    epsilon: TextFloat
    weight: np.ndarray

    @property
    def num_parameters(self) -> int:
        return int(self.weight.size)

    @property
    def num_file_floats(self) -> int:
        return int(self.weight.size)

    @classmethod
    def read(cls, r: _Reader) -> "TransformerRMSNormDesc":
        name = r.token()
        num_channels = r.integer(f"{name}: numChannels")
        epsilon = r.text_float(f"{name}: epsilon")
        # `desc.cpp:1134-1137`
        if num_channels < 1:
            raise ModelFormatError(f"{name}: transformer rmsnorm numChannels ({num_channels}) < 1")
        if not (epsilon.value > 0) or epsilon.value > 1.0:
            raise ModelFormatError(
                f"{name}: transformer rmsnorm epsilon ({epsilon.text}) is not positive "
                "or is too large"
            )
        return cls(name, num_channels, epsilon, r.floats(num_channels, name))

    def write(self, w: _Writer) -> None:
        w.token(self.name)
        w.token(self.num_channels)
        w.token(self.epsilon.text)
        w.floats(self.weight)


@dataclass
class TransformerAttentionDesc:
    """`TransformerAttentionDesc`（`desc.h:280-321`）。

     坑 #12：learnable RoPE 前面有一个 `rope_freqs_name`、fixed RoPE 前面有一个
    `rope_theta_name`，C++ 读掉就丢弃（`desc.cpp:1226` / `desc.cpp:1246`）。
    它们**在文件里**，所以要存要写回。

    RoPE 旋转的是交错通道对 `(2p, 2p+1)`，所以 `use_rope` 时 `q_head_dim` 必须为偶数
    （`desc.cpp:1201-1202`）。
    """

    name: str
    num_heads: int
    num_kv_heads: int
    q_head_dim: int
    v_head_dim: int
    use_rope: bool
    learnable_rope: bool
    pre_ln: TransformerRMSNormDesc
    q_proj: MatMulDesc
    k_proj: MatMulDesc
    v_proj: MatMulDesc
    out_proj: MatMulDesc
    rope_freqs_name: Optional[str] = None
    rope_num_kv_heads: int = 0
    rope_num_pairs: int = 0
    rope_freqs: np.ndarray = field(default_factory=lambda: _EMPTY_F32)
    rope_theta_name: Optional[str] = None
    rope_theta: Optional[TextFloat] = None

    @property
    def num_parameters(self) -> int:
        # `desc.cpp:1283-1291`：rope_freqs 空数组（fixed / 无 rope）贡献 0
        return (
            self.pre_ln.num_parameters
            + self.q_proj.num_parameters
            + self.k_proj.num_parameters
            + self.v_proj.num_parameters
            + self.out_proj.num_parameters
            + int(self.rope_freqs.size)
        )

    @property
    def num_file_floats(self) -> int:
        return (
            self.pre_ln.num_file_floats
            + self.q_proj.num_file_floats
            + self.k_proj.num_file_floats
            + self.v_proj.num_file_floats
            + self.out_proj.num_file_floats
            + int(self.rope_freqs.size)
        )

    @classmethod
    def read(cls, r: _Reader) -> "TransformerAttentionDesc":
        name = r.token()
        num_heads = r.integer(f"{name}: numHeads")
        num_kv_heads = r.integer(f"{name}: numKVHeads")
        q_head_dim = r.integer(f"{name}: qHeadDim")
        v_head_dim = r.integer(f"{name}: vHeadDim")
        use_rope = r.boolean(f"{name}: useRope")
        learnable_rope = r.boolean(f"{name}: learnableRope")

        # `desc.cpp:1192-1202`
        if num_heads < 1 or num_kv_heads < 1:
            raise ModelFormatError(
                f"{name}: transformer attention numHeads and numKVHeads must be positive"
            )
        if num_heads % num_kv_heads != 0:
            raise ModelFormatError(f"{name}: numHeads must be divisible by numKVHeads")
        if q_head_dim < 1 or v_head_dim < 1:
            raise ModelFormatError(f"{name}: head dims must be positive")
        if use_rope and q_head_dim % 2 != 0:
            raise ModelFormatError(
                f"{name}: qHeadDim ({q_head_dim}) must be even when RoPE is used"
            )

        pre_ln = TransformerRMSNormDesc.read(r)
        q_proj = MatMulDesc.read(r)
        k_proj = MatMulDesc.read(r)
        v_proj = MatMulDesc.read(r)
        out_proj = MatMulDesc.read(r)

        # `desc.cpp:1210-1217`
        if q_proj.out_channels != num_heads * q_head_dim:
            raise ModelFormatError(
                f"{name}: qProj.outChannels ({q_proj.out_channels}) != "
                f"numHeads*qHeadDim ({num_heads * q_head_dim})"
            )
        if k_proj.out_channels != num_kv_heads * q_head_dim:
            raise ModelFormatError(
                f"{name}: kProj.outChannels ({k_proj.out_channels}) != "
                f"numKVHeads*qHeadDim ({num_kv_heads * q_head_dim})"
            )
        if v_proj.out_channels != num_kv_heads * v_head_dim:
            raise ModelFormatError(
                f"{name}: vProj.outChannels ({v_proj.out_channels}) != "
                f"numKVHeads*vHeadDim ({num_kv_heads * v_head_dim})"
            )
        if out_proj.in_channels != num_heads * v_head_dim:
            raise ModelFormatError(
                f"{name}: outProj.inChannels ({out_proj.in_channels}) != "
                f"numHeads*vHeadDim ({num_heads * v_head_dim})"
            )

        rope_freqs_name: Optional[str] = None
        rope_num_kv_heads = 0
        rope_num_pairs = 0
        rope_freqs = _EMPTY_F32
        rope_theta_name: Optional[str] = None
        rope_theta: Optional[TextFloat] = None

        if use_rope:
            if learnable_rope:
                rope_freqs_name = r.token()
                rope_num_kv_heads = r.integer(f"{name}: ropeNumKVHeads")
                rope_num_pairs = r.integer(f"{name}: ropeNumPairs")
                rope_dim2 = r.integer(f"{name}: rope dim2")
                # `desc.cpp:1233-1238`
                if rope_num_kv_heads != num_kv_heads:
                    raise ModelFormatError(
                        f"{name}: ropeNumKVHeads ({rope_num_kv_heads}) != numKVHeads ({num_kv_heads})"
                    )
                if rope_num_pairs != q_head_dim // 2:
                    raise ModelFormatError(
                        f"{name}: ropeNumPairs ({rope_num_pairs}) != qHeadDim/2 ({q_head_dim // 2})"
                    )
                if rope_dim2 != 2:
                    raise ModelFormatError(f"{name}: rope freq dim2 must be 2")
                rope_freqs = r.floats(rope_num_kv_heads * rope_num_pairs * 2, name)
            else:
                rope_theta_name = r.token()
                rope_theta = r.text_float(f"{name}: ropeTheta")
                if not (rope_theta.value > 0) or not np.isfinite(rope_theta.value):
                    raise ModelFormatError(f"{name}: rope theta must be positive and finite")

        return cls(
            name=name,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            q_head_dim=q_head_dim,
            v_head_dim=v_head_dim,
            use_rope=use_rope,
            learnable_rope=learnable_rope,
            pre_ln=pre_ln,
            q_proj=q_proj,
            k_proj=k_proj,
            v_proj=v_proj,
            out_proj=out_proj,
            rope_freqs_name=rope_freqs_name,
            rope_num_kv_heads=rope_num_kv_heads,
            rope_num_pairs=rope_num_pairs,
            rope_freqs=rope_freqs,
            rope_theta_name=rope_theta_name,
            rope_theta=rope_theta,
        )

    def write(self, w: _Writer, model_version: int = 0) -> None:
        w.token(self.name)
        w.token(self.num_heads)
        w.token(self.num_kv_heads)
        w.token(self.q_head_dim)
        w.token(self.v_head_dim)
        w.token(1 if self.use_rope else 0)
        w.token(1 if self.learnable_rope else 0)

        self.pre_ln.write(w)
        self.q_proj.write(w)
        self.k_proj.write(w)
        self.v_proj.write(w)
        self.out_proj.write(w)

        if not self.use_rope:
            return
        if self.learnable_rope:
            if self.rope_freqs_name is None:
                raise ModelFormatError(
                    f"{self.name}: learnable RoPE needs a rope_freqs_name token"
                )
            w.token(self.rope_freqs_name)
            w.token(self.rope_num_kv_heads)
            w.token(self.rope_num_pairs)
            w.token(2)
            w.floats(self.rope_freqs)
        else:
            if self.rope_theta is None:
                raise ModelFormatError(f"{self.name}: fixed RoPE needs a rope_theta value")
            w.token(self.rope_theta_name if self.rope_theta_name is not None else self.name)
            w.token(self.rope_theta.text)


@dataclass
class TransformerFFNDesc:
    """`TransformerFFNDesc`（`desc.h:323-345`）。

     `use_swiglu` 时 `linear_gate` 才在文件里（`desc.cpp:1391-1393`）。
    """

    name: str
    num_channels: int
    ffn_channels: int
    use_swiglu: bool
    pre_ln: TransformerRMSNormDesc
    linear1: MatMulDesc
    linear2: MatMulDesc
    linear_gate: MatMulDesc = field(default_factory=lambda: MatMulDesc("", 0, 0, _EMPTY_F32))

    @property
    def num_parameters(self) -> int:
        return (
            self.pre_ln.num_parameters
            + self.linear1.num_parameters
            + self.linear_gate.num_parameters  # 非 swiglu 时是空数组 -> 0
            + self.linear2.num_parameters
        )

    @property
    def num_file_floats(self) -> int:
        return (
            self.pre_ln.num_file_floats
            + self.linear1.num_file_floats
            + self.linear_gate.num_file_floats
            + self.linear2.num_file_floats
        )

    @classmethod
    def read(cls, r: _Reader) -> "TransformerFFNDesc":
        name = r.token()
        num_channels = r.integer(f"{name}: numChannels")
        ffn_channels = r.integer(f"{name}: ffnChannels")
        use_swiglu = r.boolean(f"{name}: useSwiGLU")

        # `desc.cpp:1386-1387`
        if num_channels < 1 or ffn_channels < 1:
            raise ModelFormatError(f"{name}: transformer ffn channels must be positive")

        pre_ln = TransformerRMSNormDesc.read(r)
        linear1 = MatMulDesc.read(r)
        linear_gate = MatMulDesc.read(r) if use_swiglu else MatMulDesc("", 0, 0, _EMPTY_F32)
        linear2 = MatMulDesc.read(r)

        # `desc.cpp:1396-1407`
        if linear1.in_channels != num_channels:
            raise ModelFormatError(
                f"{name}: linear1.inChannels ({linear1.in_channels}) != numChannels ({num_channels})"
            )
        if linear1.out_channels != ffn_channels:
            raise ModelFormatError(
                f"{name}: linear1.outChannels ({linear1.out_channels}) != ffnChannels ({ffn_channels})"
            )
        if use_swiglu:
            if linear_gate.in_channels != num_channels:
                raise ModelFormatError(
                    f"{name}: linearGate.inChannels ({linear_gate.in_channels}) != "
                    f"numChannels ({num_channels})"
                )
            if linear_gate.out_channels != ffn_channels:
                raise ModelFormatError(
                    f"{name}: linearGate.outChannels ({linear_gate.out_channels}) != "
                    f"ffnChannels ({ffn_channels})"
                )
        if linear2.in_channels != ffn_channels:
            raise ModelFormatError(
                f"{name}: linear2.inChannels ({linear2.in_channels}) != ffnChannels ({ffn_channels})"
            )
        if linear2.out_channels != num_channels:
            raise ModelFormatError(
                f"{name}: linear2.outChannels ({linear2.out_channels}) != numChannels ({num_channels})"
            )

        return cls(name, num_channels, ffn_channels, use_swiglu, pre_ln, linear1, linear2, linear_gate)

    def write(self, w: _Writer, model_version: int = 0) -> None:
        w.token(self.name)
        w.token(self.num_channels)
        w.token(self.ffn_channels)
        w.token(1 if self.use_swiglu else 0)

        self.pre_ln.write(w)
        self.linear1.write(w)
        if self.use_swiglu:
            self.linear_gate.write(w)
        self.linear2.write(w)
