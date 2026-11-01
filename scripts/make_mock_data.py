"""生成 19×19 模拟监督数据集（P0-1：smoke/CI 用，不追求棋力）。

跑 `python scripts/make_mock_data.py` 得到 `data/mock_sft.npz`：固定 seed 的
随机合法对局（`src.game.go_rules.GoBoard` 判合法性：空点 / 禁自杀 / PSK），
行格式与 `scripts/build_dataset.py` 的产物**逐列同形**（字段 / dtype / 语义），
因此能被 `scripts/train_sft.py::load_dataset` 与 `V7Dataset` 直接消费。

行语义（照抄 build_dataset `_emit` 的口径，第 i 行）：
    boards[i]   落子**之前**的局面快照（int8，+1=黑 / -1=白 / 0=空）；
    to_play[i]  落子前的行棋方（±1）；
    ko[i]       落子前的 ko_point（扁平坐标，-1=无）；
    moves[i]    本手（扁平 0..360；**-1=pass**，npz 方言）；
    my_hist/op_hist  与 `v7_dataset.rebuild_history_columns` 同口径现算：
                    my[i,s] = 局内往回第 s+1 个由 to_play[i] 落下的手，
                    op 同理对手；往回至多 6 手、各至多 3 槽，不足 -1；
    winrates[i] = tanh(value * to_play[i])，**to_play 视角**（value 每局
                随机 ±1，黑方视角）；
    values[i]   = round(winrates[i]) ∈ {-1, +1}（int8）；
    game_ids[i] 每局一个 id（0..G-1）；**每局的行连续，但局块顺序被打乱** ——
                真实数据里 game_ids 沿行是非升序的排列，这样 next_move /
                policy_opp 的跨局守卫（同 game_ids 才取）与真实数据同语义；
    game_weights[i] = 1.0（占位，真实数据是 exp(夹住的 avg/20)）。

对局规则：每局目标长度在 [60, 180) 均匀抽（到长即截断）；前 10 手只落实着，
之后每手以 2% 概率 pass；两次连续 pass 终局（`is_terminal`）。总行数精确
等于 `--rows`（末局截断）。

输出（全部经 `np.savez_compressed`，dtype 与 build_dataset `_flush_chunk`
一致）：boards int8 (N,19,19) / my_hist op_hist int16 (N,3) / ko moves int16
(N,) / values to_play int8 (N,) / winrates game_weights float32 (N,) /
game_ids int32 (N,)。

用法::

    python scripts/make_mock_data.py                  # 默认 data/mock_sft.npz
    python scripts/make_mock_data.py --rows 128 --seed 7 --out /tmp/x.npz
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.game.go_rules import GoBoard  # noqa: E402

DEFAULT_OUT = os.path.join('data', 'mock_sft.npz')
DEFAULT_ROWS = 512
DEFAULT_SEED = 20261101
BOARD_SIZE = 19
KOMI = 7.5

#: 与 ``src/data/v7_dataset.py`` 的 ``HISTORY_SLOTS`` / ``HISTORY_PAST`` 一致
#: （my/op 各 3 槽；往回至多 6 手）。刻意不 import——mock 生成器只依赖
#: go_rules，字段语义在这里独立写一份，再由 tests 对拍钉住。
HISTORY_SLOTS = 3
HISTORY_PAST = 6

#: npz 方言：pass 在 ``moves`` 里记 **-1**（喂动作空间时由 sample_batch
#: 归一成 bs*bs 类）。
PASS_MOVE = -1

#: 前 ``EARLY_MOVES_BEFORE_PASS`` 手只落实着（保证每局有实着、my/op 历史非空），
#: 之后每手以 ``PASS_PROB`` 概率 pass。
EARLY_MOVES_BEFORE_PASS = 10
PASS_PROB = 0.02

#: 每局目标长度（含截断）均匀抽自 [lo, hi)。
GAME_LEN_LO, GAME_LEN_HI = 60, 180


def _history_cols(history, to_play):
    """本局已落手的 ``(mover, mv)`` 序列（旧→新，含 pass=-1，**不含当前行**）
    → ``(my, op)`` 各 ``HISTORY_SLOTS`` 的 int16，index 0 = 最近一手。

    语义与 ``v7_dataset.rebuild_history_columns`` 一致：只在**同局**内往回
    至多 ``HISTORY_PAST`` 手；my 只收 ``to_play`` 落的、op 只收对手落的，
    各至多 ``HISTORY_SLOTS`` 手；不足处 -1。逐手按执子方归档，不按奇偶。
    """
    my, op = [], []
    for mover, mv in reversed(history[-HISTORY_PAST:]):
        if mover == to_play and len(my) < HISTORY_SLOTS:
            my.append(mv)
        elif mover != to_play and len(op) < HISTORY_SLOTS:
            op.append(mv)
    my = (my + [PASS_MOVE] * HISTORY_SLOTS)[:HISTORY_SLOTS]
    op = (op + [PASS_MOVE] * HISTORY_SLOTS)[:HISTORY_SLOTS]
    return my, op


def _play_random_game(rng, board_size=BOARD_SIZE):
    """随机合法对局一局。返回逐行记录 ``(board快照, my, op, ko, mv, to_play)``。

    合法性唯一真相源是 ``GoBoard.get_legal_moves()``（空点 / 禁自杀 / PSK），
    ``play(-1)``（pass）恒合法；两次连续 pass 或达到本局目标长度即止。
    """
    board = GoBoard(board_size, komi=KOMI)
    rows, history = [], []
    max_moves = int(rng.integers(GAME_LEN_LO, GAME_LEN_HI))
    while not board.is_terminal() and len(rows) < max_moves:
        to_play = int(board.current_player)
        ko = int(board.ko_point)
        snap = np.array(board.board, dtype=np.int8, copy=True)
        if len(rows) >= EARLY_MOVES_BEFORE_PASS and rng.random() < PASS_PROB:
            mv = PASS_MOVE
        else:
            cand = np.flatnonzero(board.get_legal_moves())
            mv = int(rng.choice(cand)) if cand.size else PASS_MOVE
        my, op = _history_cols(history, to_play)
        rows.append((snap, my, op, ko, mv, to_play))
        history.append((to_play, mv))
        assert board.play(mv), f'合法掩码内的手被 play 拒绝：mv={mv}'
    return rows


def generate_mock_npz(out_path, *, rows=DEFAULT_ROWS, seed=DEFAULT_SEED,
                      board_size=BOARD_SIZE):
    """生成 mock 数据集并落盘。返回 ``(行数, 局数, out_path)``。

    固定 ``seed`` ⇒ 输出逐字节确定（tests/test_mock_data.py 有两次生成
    逐列相等的对拍）。
    """
    rng = np.random.default_rng(seed)
    games, total = [], 0
    while total < rows:
        recs = _play_random_game(rng, board_size)
        # 黑方视角的局胜负：随机 ±1（smoke 不需要与盘面打分一致，合法即可）。
        value = float(rng.choice((-1.0, 1.0)))
        games.append((recs, value))
        total += len(recs)

    # 局块顺序打乱（每局行保持连续，否则「下一行 = 下一手」的标签语义就错）；
    # game_id 用生成序号 ⇒ 沿行的 game_ids 是非升序的排列，与真实数据同语义。
    order = rng.permutation(len(games))
    bs_rows = {k: [] for k in
               ('boards', 'my_hist', 'op_hist', 'ko', 'moves', 'values',
                'winrates', 'to_play', 'game_ids', 'game_weights')}
    for gid in order:
        recs, value = games[gid]
        for snap, my, op, ko, mv, tp in recs:
            soft = np.tanh(value * tp)          # to_play 视角
            bs_rows['boards'].append(snap)
            bs_rows['my_hist'].append(my)
            bs_rows['op_hist'].append(op)
            bs_rows['ko'].append(ko)
            bs_rows['moves'].append(mv)
            bs_rows['values'].append(int(round(soft)))
            bs_rows['winrates'].append(soft)
            bs_rows['to_play'].append(tp)
            bs_rows['game_ids'].append(gid)
            bs_rows['game_weights'].append(1.0)

    n = min(total, int(rows))                   # 末局截断到精确行数
    save_dict = {
        'boards': np.stack(bs_rows['boards'])[:n].astype(np.int8),
        'my_hist': np.asarray(bs_rows['my_hist'], dtype=np.int16)[:n],
        'op_hist': np.asarray(bs_rows['op_hist'], dtype=np.int16)[:n],
        'ko': np.asarray(bs_rows['ko'], dtype=np.int16)[:n],
        'moves': np.asarray(bs_rows['moves'], dtype=np.int16)[:n],
        'values': np.asarray(bs_rows['values'], dtype=np.int8)[:n],
        'winrates': np.asarray(bs_rows['winrates'], dtype=np.float32)[:n],
        'to_play': np.asarray(bs_rows['to_play'], dtype=np.int8)[:n],
        'game_ids': np.asarray(bs_rows['game_ids'], dtype=np.int32)[:n],
        'game_weights': np.asarray(bs_rows['game_weights'], dtype=np.float32)[:n],
    }
    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(out_path, **save_dict)

    n_games = len(np.unique(save_dict['game_ids']))
    n_pass = int((save_dict['moves'] == PASS_MOVE).sum())
    print(f'mock 数据集 → {out_path}')
    print(f'  行数 {n}（目标 {rows}），局数 {n_games}，'
          f'平均局长 {n / max(n_games, 1):.1f} 手，pass 行 {n_pass}')
    print(f'  boards 形状 {save_dict["boards"].shape}，'
          f'game_ids 范围 [{save_dict["game_ids"].min()}, '
          f'{save_dict["game_ids"].max()}]')
    return n, n_games, out_path


def main():
    ap = argparse.ArgumentParser(
        description='生成 19×19 模拟监督数据集（schema 与 build_dataset 产物一致）')
    ap.add_argument('--out', default=DEFAULT_OUT, help='输出 npz 路径')
    ap.add_argument('--rows', type=int, default=DEFAULT_ROWS,
                    help=f'目标行数（默认 {DEFAULT_ROWS}，精确等于）')
    ap.add_argument('--seed', type=int, default=DEFAULT_SEED,
                    help=f'随机种子（默认 {DEFAULT_SEED}，固定 ⇒ 可复现）')
    ap.add_argument('--board-size', type=int, default=BOARD_SIZE,
                    help='棋盘边长（V7 固定 19，勿改）')
    args = ap.parse_args()
    generate_mock_npz(args.out, rows=args.rows, seed=args.seed,
                      board_size=args.board_size)


if __name__ == '__main__':
    main()
