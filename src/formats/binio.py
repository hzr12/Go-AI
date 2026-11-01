"""二进制文本原语的读写器与格式异常。

`_Reader` / `_Writer` 复刻 `desc.cpp` 的 token 流语义；`TextFloat` 保住
官方写盘的**字面文本**；异常族与官方语义一一对应。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, List

import numpy as np

#: float 块的标记（`desc.cpp:50`）。写入端 `write_weights` 原样吐出。
BIN_MARKER = b"@BIN@"

#: `readFloats` 在扫描到 `@` 之前最多允许跳过多少个字符（`desc.cpp:58`）
MAX_CHARS_BEFORE_AT = 100


#: `ModelDesc::checkNameValid` 的长度上限（`desc.cpp:2433`）
MAX_MODEL_NAME_LEN = 96

_ASCII_MODEL_NAME_RE = re.compile(r"\A[A-Za-z0-9_-]+\Z")
_INT_RE = re.compile(r"\A[+-]?[0-9]+\Z")
_FLOAT_RE = re.compile(
    r"\A[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z"
    r"|\A[+-]?(?:inf(?:inity)?|nan)\Z",
    re.IGNORECASE,
)
_WS = frozenset(b" \t\n\v\f\r")

_EMPTY_F32 = np.zeros(0, dtype=np.float32)


# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class KatagoBinError(Exception):
    """.bin / .bin.gz 的所有解析失败都归到这一族，便于调用方一把抓住。"""


class TruncatedModelError(KatagoBinError):
    """文件提前结束（token 读空、float 块不够长）。"""


class ModelFormatError(KatagoBinError):
    """token 读到了但内容不合法（形状矛盾、unused 槽非 0、未知激活名 ...）。"""


class UnsupportedModelVersionError(ModelFormatError):
    """`modelVersion` 不在 `[3, 17]`。"""


class UnsupportedBlockKindError(ModelFormatError):
    """块 tag 不是那五个之一（`desc.cpp:1558-1559`）。"""


# ---------------------------------------------------------------------------
# 文本里的浮点数：逐字保留
# ---------------------------------------------------------------------------


def fmt_double(value: float) -> str:
    """把 Python float 格式化成写入端 `writeln` 会吐出的样子。

    Python 的 `repr(float)` 和 `str(float)` 完全一样（3.1+），而写入端
    `writeln(epsilon)` 就是 `str(1e-20)` == `'1e-20'`。所以这里就是往返的正解。
    """
    return repr(float(value))


@dataclass(frozen=True)
class TextFloat:
    """文件文本部分里的一个浮点数，**只存原文**。

    为什么不能只存 `float`：见模块 docstring 的坑 #3。BN 的 epsilon 在文件里是
    字面量 `1e-20`，读成 float32 之后是 `9.999999682655225e-21`，拼不回去。
    存原文是唯一可证明无损的做法。
    """

    text: str

    @property
    def value(self) -> float:
        return float(self.text)

    @classmethod
    def of(cls, value: float) -> "TextFloat":
        """从 Python float 构造（合成模型时用），走写入端同样的格式化路径。"""
        return cls(fmt_double(value))

    def __float__(self) -> float:  # pragma: no cover - 便利方法
        return float(self.text)

    def __str__(self) -> str:  # pragma: no cover - 便利方法
        return self.text


def check_name_valid(name: str) -> str:
    """复刻 `ModelDesc::checkNameValid`（`desc.cpp:2429-2440`）。

    只作用于**模型名**：1..96 字符，字符集 `[A-Za-z0-9_-]`。层名不受此限制。
    模型名会被拼进磁盘缓存文件名（比如 TensorRT plan cache），所以必须是文件系统安全的。
    """
    if len(name) == 0:
        raise ModelFormatError("Model name is empty, a nonempty model name is required")
    if len(name) > MAX_MODEL_NAME_LEN:
        raise ModelFormatError(
            f"Model name is too long ({len(name)} chars, max {MAX_MODEL_NAME_LEN}): {name}"
        )
    if not _ASCII_MODEL_NAME_RE.match(name):
        raise ModelFormatError(
            "Model name must contain only alphanumeric characters, underscores, "
            f"and hyphens: {name}"
        )
    return name


# ---------------------------------------------------------------------------
# Reader
# ---------------------------------------------------------------------------


class _Reader:
    """字节流上的 C++ `istream >>` 模拟器。

    `token()` 用 latin-1 解码：任何字节序列都能无损往返（`str.encode('latin-1')`
    是字节透明的）。写入端用 ascii+backslashreplace，那是 exporter 的事，不是格式的事。
    """

    __slots__ = ("data", "pos")

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    # -- 基础 token ------------------------------------------------------

    def token(self) -> str:
        data = self.data
        n = len(data)
        i = self.pos
        while i < n and data[i] in _WS:
            i += 1
        if i >= n:
            raise TruncatedModelError(
                f"expected a token at byte offset {i} but the file ends at {n}"
            )
        j = i
        while j < n and data[j] not in _WS:
            j += 1
        self.pos = j
        return data[i:j].decode("latin-1")

    def integer(self, what: str) -> int:
        tok = self.token()
        if not _INT_RE.match(tok):
            raise ModelFormatError(f"{what}: expected an integer, got {tok!r}")
        val = int(tok)
        if not (-(2**31) <= val < 2**31):
            raise ModelFormatError(f"{what}: integer out of 32-bit range: {tok!r}")
        return val

    def boolean(self, what: str) -> bool:
        # C++ 读成 int 再 `!= 0`，所以任何非 0 都算真
        return self.integer(what) != 0

    def text_float(self, what: str) -> TextFloat:
        tok = self.token()
        if not _FLOAT_RE.match(tok):
            raise ModelFormatError(f"{what}: expected a floating point number, got {tok!r}")
        return TextFloat(tok)

    # -- float 块（`desc.cpp:40-92`） ------------------------------------

    def floats(self, count: int, name: str) -> np.ndarray:
        """复刻 `readFloats` 的 `binaryFloats=true` 分支。

         与 C++ 的两处**故意**不同：
        1. C++ 会把 fp32 次正规数冲成 0（`desc.cpp:89-90`）—— 我们不做，见模块
           docstring 坑 #2，否则 round-trip 对不上。
        2. C++ 在 big-endian 上会翻转字节 —— 我们显式按 `<f4` 读，与平台无关。

         坑 #16：这里**必须**按 `count` 精确读 `4*count` 字节。
        float32 载荷里会出现 `\\n`(0x0A) 和 `@`(0x40)（实测官方文件分别有
        129,087 和 115,326 个），扫描分隔符定位块尾一定跑飞。
        """
        data = self.data
        n = len(data)

        chars_before_at = 0
        while True:
            if self.pos >= n:
                raise TruncatedModelError(
                    f"{name}: expected '@BIN@' marker for {count} floats but the file ends"
                )
            ch = data[self.pos]
            self.pos += 1
            if ch == 0x40:  # '@'
                break
            chars_before_at += 1
            if chars_before_at > MAX_CHARS_BEFORE_AT:
                raise ModelFormatError(
                    f"{name}: could not read float weights -- more than "
                    f"{MAX_CHARS_BEFORE_AT} characters before '@'. Invalid model -- "
                    "perhaps you are trying to load a .txt.gz model as a .bin.gz model?"
                )
        if data[self.pos : self.pos + 4] != b"BIN@":
            got = data[self.pos : self.pos + 4]
            raise ModelFormatError(
                f"{name}: did not find expected header for binary float block "
                f"(got {got!r} instead of b'BIN@')"
            )
        self.pos += 4

        end = self.pos + 4 * count
        if end > n:
            raise TruncatedModelError(
                f"{name}: expected {count} floats ({4 * count} bytes) but only "
                f"{n - self.pos} bytes remain"
            )
        arr = np.frombuffer(data, dtype="<f4", count=count, offset=self.pos).copy()
        self.pos = end
        if not np.isfinite(arr).all():
            raise ModelFormatError(f"{name}: NaN or infinite neural net weight or parameter")
        return arr

    def at_eof(self) -> bool:
        return self.pos >= len(self.data)


# ---------------------------------------------------------------------------
# Writer（与 Reader 逐条对称）
# ---------------------------------------------------------------------------


class _Writer:
    """字节流构造器。两个 primitive 对应写入端的 `writeln` / `write_weights`。"""

    __slots__ = ("_parts",)

    def __init__(self) -> None:
        self._parts: List[bytes] = []

    def token(self, value: Any) -> None:
        """`writeln(s)`：文本 + `\\n`（坑 #1：float 块前面就靠这个 `\\n`）。"""
        self._parts.append(str(value).encode("latin-1"))
        self._parts.append(b"\n")

    def floats(self, arr: np.ndarray) -> None:
        """`write_weights(w)`：`@BIN@` + 裸 little-endian float32 + `\\n`。

        `ascontiguousarray(..., dtype='<f4')` 对已经是 `<f4` C 连续 的数组是**零拷贝**，
        所以 `.tobytes()` 是纯 memcpy —— 逐位一致的保证来自这里，不是来自"小心处理"。
        """
        a = np.ascontiguousarray(arr, dtype="<f4")
        self._parts.append(BIN_MARKER)
        self._parts.append(a.tobytes())
        self._parts.append(b"\n")

    def value(self) -> bytes:
        return b"".join(self._parts)


def _as_f32(values: Any) -> np.ndarray:
    """把任意 float 序列变成 C 连续 `<f4`（供合成模型构造用）。"""
    return np.ascontiguousarray(np.asarray(values, dtype=np.float32), dtype="<f4")
