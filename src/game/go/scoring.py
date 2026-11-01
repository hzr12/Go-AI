"""数目/胜负判定层（P1-2 自 src/game/go_rules.py 原样搬入，方法体逐字未改）。

``_ScoringMixin`` 不单独使用：由 go.board.GoBoard 组装。
"""

import numpy as np


class _ScoringMixin:
    """score / result 的宿主 mixin。"""

    def score(self) -> float:
        """
        中国规则（数子法）计分：区域计分，黑分 = 黑子 + 黑围空，白同理 + 贴目 7.5。
        返回黑方视角得分（>0 黑胜，<0 白胜）。

        算法与 Tromp-Taylor 计分等价（空点归仅与一种颜色相邻的空区域）。
        与正式中国规则的差异：正式规则终局需先提净死子再数子；本实现没有
        死子判定，因此对局双方应在 pass 认输前实际提掉对方的死子，否则死子
        所在点会被判为双方共邻的中立区域，不参与计分。
        """
        n = self.board_size
        board = self.board
        empty = (board == 0)
        # 每个空点归属：与相邻同色块判定的简化版本 —— 用 flood fill 连通空区域，
        # 区域若只与一种颜色相邻，则该区域归该颜色。
        visited = np.zeros((n, n), dtype=bool)
        black_territory = 0
        white_territory = 0
        for r in range(n):
            for c in range(n):
                if not empty[r, c] or visited[r, c]:
                    continue
                # flood fill 这片空区域
                stack = [(r, c)]
                region = []
                border_colors = set()
                visited[r, c] = True
                while stack:
                    cr, cc = stack.pop()
                    region.append((cr, cc))
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = cr + dr, cc + dc
                        if not self.is_on_board(nr, nc):
                            continue
                        if empty[nr, nc] and not visited[nr, nc]:
                            visited[nr, nc] = True
                            stack.append((nr, nc))
                        elif board[nr, nc] != 0:
                            border_colors.add(int(board[nr, nc]))
                if len(border_colors) == 1:
                    if 1 in border_colors:
                        black_territory += len(region)
                    elif -1 in border_colors:
                        white_territory += len(region)
                # 否则中立，不计

        black_stones = int((board == 1).sum())
        white_stones = int((board == -1).sum())
        black_score = black_stones + black_territory
        white_score = white_stones + white_territory + self.komi
        return float(black_score - white_score)

    def result(self) -> int:
        """返回 +1 黑胜, -1 白胜, 0 平（理论上贴目 6.5 不会平）。"""
        s = self.score()
        if s > 0:
            return 1
        elif s < 0:
            return -1
        return 0

    # ---- 文本 / 坐标辅助（供推理与交互使用）------------------------------
