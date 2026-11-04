import numpy as np
import torch
from typing import List, Tuple


def board_to_string(board: np.ndarray) -> str:
    """将棋盘转换为字符串"""
    board_size = board.shape[0]
    lines = []
    
    # 添加列号
    lines.append("  " + " ".join(str(i) for i in range(board_size)))
    
    # 添加棋盘内容
    for i in range(board_size):
        row = f"{i} "
        for j in range(board_size):
            if board[i, j] == 1:
                row += "● "
            elif board[i, j] == -1:
                row += "○ "
            else:
                row += ". "
        lines.append(row)
    
    return "\n".join(lines)


def print_board(board: np.ndarray, current_player: int = 1):
    """打印棋盘"""
    print(board_to_string(board))
    print(f"当前玩家: {'黑棋' if current_player == 1 else '白棋'}")


def move_to_position(move: int, board_size: int = 9) -> Tuple[int, int]:
    """将着法转换为坐标"""
    row = move // board_size
    col = move % board_size
    return row, col


def count_parameters(model: torch.nn.Module) -> int:
    """计算模型参数数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


