"""Zobrist 哈希表（P1-2 自 src/game/go_rules.py 原样搬入，方法体逐字未改）。

``_zobrist_entry/_build_zobrist_table`` 在 import 时即建表（与旧 facade 相同）。
"""

import hashlib

import numpy as np


# ---- Zobrist 哈希表（位置超级劫的地基）----------------------------------- #
#
# 为什么必须是确定性的：PSK 判定 = 「新局面的哈希是否命中历史集合」。哈希一旦
# 不确定，同一局面两次算出不同值，重复局面就会时灵时不灵 —— 规则引擎会**静默**
# 放行本不该放、或禁掉本不该禁的着法。所以下面三条都必须成立：
#   1) 固定种子（_ZOBRIST_SEED，写死在源码里）；
#   2) 模块加载时一次性预生成（不是首次调用时随机生成）；
#   3) 表项不借用 numpy 的随机流，而是 sha256(种子 || 用途 || 索引) 的前 8 字节
#      —— 任何语言、任何 numpy 版本都能按同一规则复算出同一批常量。
#
# 覆盖范围：每个交叉点 × {黑, 白} 两色（空点不需要表项：空 = 所有点项都不异或上去）
#          + 行棋方一项。
# 行棋方那一项**只**属于 `hash()`（通用局面指纹），**不属于** `position_hash()`
#   （重复判定专用）。见 GoBoard.position_hash 的 docstring：用含行棋方的键判重复
#   就是 SSK（situational superko），与 Tromp-Taylor / OpenSpiel 的 PSK 分歧。
_ZOBRIST_SEED = b"Go-AI/v21/GoBoard/Zobrist/v1"
# 种子串里的 `v21` 是**冻结**的历史字符串（v21 代定的种子），不是待清理的
#   残留：改它 = 全部 Zobrist 键值换一批，任何记录过哈希值的外部数据与历史
#   版本就此不可比。通道数清理不碰这里，**勿改**。
_ZOBRIST_MASK = (1 << 64) - 1
# 按 (行, 列) 索引而非 r*board_size+c：这样同一坐标在任何盘口下都是同一把钥匙，
# 且与盘口大小无关。棋盘边长需 <= 32（覆盖 9/13/19 等全部在用盘口）。
_ZOBRIST_STRIDE = 32


def _zobrist_entry(label: bytes) -> int:
    return int.from_bytes(hashlib.sha256(_ZOBRIST_SEED + b"|" + label).digest()[:8],
                          "little") & _ZOBRIST_MASK


def _build_zobrist_table() -> tuple:
    """每个交叉点两把钥匙：黑 1 把、白 1 把。索引 = 2*(r*STRIDE+c) + (0黑/1白)。"""
    tbl = [0] * (2 * _ZOBRIST_STRIDE * _ZOBRIST_STRIDE)
    for r in range(_ZOBRIST_STRIDE):
        for c in range(_ZOBRIST_STRIDE):
            base = 2 * (r * _ZOBRIST_STRIDE + c)
            tbl[base] = _zobrist_entry(b"p|%d|%d|B" % (r, c))
            tbl[base + 1] = _zobrist_entry(b"p|%d|%d|W" % (r, c))
    return tuple(tbl)


# 模块加载时预生成（确定性要求，见上）
_ZOBRIST_TABLE = _build_zobrist_table()
_ZOBRIST_TO_PLAY = (_zobrist_entry(b"to_play|B"), _zobrist_entry(b"to_play|W"))
# 行棋方翻转的增量 = 两个行棋方钥匙的异或。XOR 是对合运算，所以「落子」与
# 「撤销落子」用的是同一份增量，undo() 只需再异或一次就能精确回到父局哈希。
_ZOBRIST_TO_PLAY_XOR = _ZOBRIST_TO_PLAY[0] ^ _ZOBRIST_TO_PLAY[1]


def _zobrist_key(r: int, c: int, color: int) -> int:
    """交叉点 (r, c) 上颜色 color（1=黑, -1=白）的 Zobrist 钥匙。"""
    return _ZOBRIST_TABLE[2 * (r * _ZOBRIST_STRIDE + c) + (0 if color > 0 else 1)]


# 每个 (board_size, color) 一份的扁平钥匙数组（uint64），供掩码的 PSK 段向量化。
# **必须是 uint64 而不是 int64**：`_ZOBRIST_MASK = 2**64 - 1`，所以一把钥匙
#   可以 >= 2**63，落进 int64 会 OverflowError；而掩码算的是 `pos_key ^ key`
#   （同样可能 >= 2**63），`searchsorted` 也要求两侧同 dtype。
# 盘口只有 5/9/13/19 几种，缓存最多 8 条目，构建成本一次性。
_ZKEY_ARRAYS = {}


def _zkey_array(n: int, color: int):
    """(n*n,) uint64 数组：第 r*n+c 项 = 该点上的 color 色 Zobrist 钥匙。"""
    cached = _ZKEY_ARRAYS.get((n, color))
    if cached is None:
        base = np.arange(n, dtype=np.int64)[:, None] * _ZOBRIST_STRIDE
        idx = (2 * (base + np.arange(n, dtype=np.int64)[None, :])
               + (0 if color > 0 else 1)).ravel()
        cached = np.fromiter((_ZOBRIST_TABLE[i] for i in idx),
                             dtype=np.uint64, count=idx.size)
        _ZKEY_ARRAYS[(n, color)] = cached
    return cached
