"""坐标与 8 种对称变换（P1-2 自 src/game/go_rules.py 原样搬入；零第三方依赖）。

外部入口仍是 facade ``src.game.go_rules``（SYMMETRIES / transform_coord 由其逐名
re-export，既有用法字节不变）。本模块被 rules / groups / board 显式 import。
"""


# 对称变换：8 种（4 旋转 × 2 翻转）。用于数据增强时的坐标重映射。
# 每个变换是一个函数 (r, c) -> (r, c)，作用在 (board_size, board_size) 的平面上。
_ROT0 = lambda r, c, n: (r, c)
_ROT90 = lambda r, c, n: (c, n - 1 - r)
_ROT180 = lambda r, c, n: (n - 1 - r, n - 1 - c)
_ROT270 = lambda r, c, n: (n - 1 - c, r)
_FLIP = lambda r, c, n: (r, n - 1 - c)
_FLIP_ROT90 = lambda r, c, n: (n - 1 - c, n - 1 - r)
_FLIP_ROT180 = lambda r, c, n: (n - 1 - r, c)
_FLIP_ROT270 = lambda r, c, n: (c, r)

SYMMETRIES = [
    _ROT0, _ROT90, _ROT180, _ROT270,
    _FLIP, _FLIP_ROT90, _FLIP_ROT180, _FLIP_ROT270,
]


def transform_coord(r: int, c: int, transform_id: int, board_size: int) -> int:
    """把 (r, c) 按 8 种对称之一变换，返回扁平坐标 r*board_size + c。"""
    r2, c2 = SYMMETRIES[transform_id % 8](r, c, board_size)
    return r2 * board_size + c2


# 4 邻域偏移（模块级常量，避免在逐候选的热循环里每次重建元组）。
# 与 _neighbor_groups / _group_has_liberty / _group_liberty_count 里的内联写法同义。
_NB4 = ((-1, 0), (1, 0), (0, -1), (0, 1))
