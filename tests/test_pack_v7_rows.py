"""pack_v7_rows 的往返对拍：board 语料 → packed 分片 → 逐行等价。

三条防线：

1. **roundtrip 全键对拍**——同一批行，board 路径（``V7Dataset.
   sample_batch_v7``）与打包读回（``V7PackedDataset``）在 spatial/global/
   soft/next_move/next_move_opp/outcome/w/future 上逐位相等；
2. **pass 行回归**——361（pass 类）必须是合法目标：读者掩码 ``rk < 361``
   的旧实现会把纯 pass 行的计数清零 → 均匀兜底把质量加到动作 0（A1），
   本测试钉死修复；
3. **分片算术**——``g % num_shards`` 切分必须恰好覆盖、互不重叠。
"""

import numpy as np
import pytest

from src.data.v7_dataset import V7Dataset, dense_move_target
from src.data.v7_packed_dataset import V7PackedDataset
from src.data_pipeline.pack_v7_rows import ConversionError, pack_rows

BS = 19
N_ROWS = 17

_MOVES = np.array(
    [40, 25, 60, -1, 12, 33,      # game 0（idx3 是 pass）
     100, 130, -1, 5, 250,        # game 1
     7, 8, 9, 10, 11, 240],       # game 2
    dtype=np.int64)


def _board_rows(n=N_ROWS):
    """构造能直接喂 ``V7Dataset`` 的 10 键列 dict（含 pass 行、3 局）。"""
    rng = np.random.default_rng(7)
    moves = _MOVES[:n].copy()
    gid = np.zeros(n, dtype=np.int32)
    gid[6:11] = 1
    gid[11:] = 2
    tp = np.array([(-1) ** i for i in range(n)], dtype=np.int8)
    boards = np.zeros((n, BS, BS), dtype=np.int8)
    for i in range(n):
        if moves[i] >= 0:
            r, c = divmod(int(moves[i]), BS)
            boards[i, r, c] = tp[i] if i else 1
    return {
        'boards': boards,
        'my_hist': np.full((n, 3), -1, dtype=np.int16),
        'op_hist': np.full((n, 3), -1, dtype=np.int16),
        'ko': np.full(n, -1, dtype=np.int16),
        'moves': moves,
        'values': rng.random(n).astype(np.float32),
        'to_play': tp,
        'game_ids': gid,
        'winrates': rng.random(n).astype(np.float32),
        'game_weights': np.ones(n, dtype=np.float32),
    }


@pytest.fixture()
def board_npz(tmp_path):
    d = _board_rows()
    p = tmp_path / 'board.npz'
    np.savez(p, **d)
    return str(p), V7Dataset(d, verify_history=None)


IDX_ALL = np.arange(N_ROWS, dtype=np.int64)


def test_roundtrip_matches_board_dataset(board_npz, tmp_path):
    src, ds = board_npz
    out = tmp_path / 'packed.npz'
    pack_rows(src, str(out), chunk=5)

    packed = V7PackedDataset([str(out)])
    sp_b, gl_b, mv_b, lbl_b = ds.sample_batch_v7(IDX_ALL, augment=False)
    pl = packed._build_labels(IDX_ALL, None, False)

    # 空间/全局特征逐位相等
    assert np.array_equal(packed.sample_spatial(IDX_ALL), sp_b.astype(bool))
    assert np.array_equal(packed.sample_global(IDX_ALL),
                          gl_b.astype(np.float32))

    # soft == 训练侧 dense_move_target（含 pass 行：361 是真实第 362 类）
    want = dense_move_target(mv_b).numpy()
    assert np.array_equal(pl['soft'], want)
    pass_rows = np.flatnonzero(mv_b == 361)
    assert pass_rows.size >= 1, 'fixture 必须含 pass 行'
    for r in pass_rows:
        assert pl['soft'][r, 361] == 1.0
        assert pl['soft'][r, :361].sum() == 0.0

    # next_move = 玩家本手；next_move_opp = 对手应手（board 的 -1 原样保留）
    assert np.array_equal(pl['next_move'], mv_b.astype(np.int64))
    assert np.array_equal(pl['next_move_opp'],
                          np.asarray(lbl_b['next_move'], dtype=np.int64))

    # outcome / game_weight / outcome_black（由 global ch18 推导的口径对拍）
    assert np.array_equal(pl['outcome'],
                          np.asarray(lbl_b['outcome'], dtype=np.int64))
    assert np.array_equal(pl['game_weight'],
                          np.asarray(lbl_b['game_weight'], np.float32))
    to_play = gl_b[:, 18].astype(np.float32)
    oc = np.asarray(lbl_b['outcome'], dtype=np.int64)
    want_black = np.where(oc == 2, 2, np.where(to_play > 0, oc, 1 - oc))
    assert np.array_equal(pl['outcome_black'], want_black)

    # w 七项：policy 缺键默认 1.0；其余与 board w 逐位相等
    assert np.all(pl['w']['policy'] == 1.0)
    for k in ('policy_opp', 'ownership', 'score', 'lead', 'futurepos',
              'scoring'):
        assert np.array_equal(pl['w'][k],
                              np.asarray(lbl_b['w'][k], np.float32)), k

    # future 平面（packed 存 (B,2,361)，读侧 reshape 成 (B,2,19,19)）+ 零占位列
    assert np.array_equal(pl['future'].reshape(len(pl['future']), -1),
                          np.asarray(lbl_b['future'], np.float32).reshape(
                              len(pl['future']), -1))
    assert (pl['score'] == 0).all()
    # score=0 占位 ⇒ center=0、λ=0.5 ⇒ upper=50 —— 与 board 路径 loss 内
    # build_score_distr_target 的推导一致（且 w_score=0，该路 stage-1 不训练）
    assert (pl['sb_center'] == 0).all() and (pl['sb_upper'] == 50).all()
    assert (pl['ownership'] == 0).all() and (pl['seki'] == 0).all()


def test_reader_pass_row_is_one_hot_at_361(tmp_path):
    """读者回归：纯 pass 行（rank[0]=361）的 soft 必须落在 361，不是动作 0。

    旧掩码 ``rk < 361`` 下：该行计数全零 → 均匀兜底 1/16 × 16 槽全部加到
    动作 0 —— 「该 pass 的局面被教成下 A1」。此测试在旧实现上必红。
    """
    n = 2
    rank = np.full((n, 16), -1, dtype=np.int32)
    rank[0, 0] = 5
    rank[1, 0] = 361
    prob = np.zeros((n, 16), dtype=np.float32)
    prob[:, 0] = 1.0
    p = tmp_path / 'passrow.npz'
    np.savez(
        p,
        **{
            'spatial_packed': np.zeros((n, 22, 46), dtype=np.uint8),
            'global': np.zeros((n, 19), dtype=np.float32),
            'policy_player_rank': rank,
            'policy_player_prob': prob,
            'outcome': np.zeros(n, dtype=np.int64),
            'game_weight': np.ones(n, dtype=np.float32),
        })
    ds = V7PackedDataset([str(p)])
    pl = ds._build_labels(np.arange(n, dtype=np.int64), None, False)
    assert pl['soft'][0, 5] == 1.0 and pl['soft'][0].sum() == 1.0
    assert pl['soft'][1, 361] == 1.0
    assert pl['soft'][1, 0] == 0.0
    assert pl['next_move'][1] == 361


def test_shard_partition_covers_all_rows_exactly_once(board_npz, tmp_path):
    src, ds = board_npz
    sp_b, _, _, _ = ds.sample_batch_v7(IDX_ALL, augment=False)

    outs = []
    for sid in range(3):
        pack_rows(src, str(tmp_path / 'rows.npz'), num_shards=3, shard_id=sid)
        outs.append(str(tmp_path / ('rows_s%d.npz' % sid)))

    q, r = divmod(N_ROWS, 3)
    want_counts = [q + (1 if s < r else 0) for s in range(3)]
    seen = []
    for sid, (o, wc) in enumerate(zip(outs, want_counts)):
        dsg = V7PackedDataset([o])
        assert len(dsg) == wc
        g = dsg.game_ids
        assert g is not None and len(g) == wc
        seen.append(g)
        assert np.array_equal(
            dsg.sample_spatial(np.arange(wc, dtype=np.int64)),
            sp_b[(np.arange(N_ROWS) % 3) == sid].astype(bool))
    allg = np.concatenate(seen)
    # packer 落盘的是真实 game_ids（非全局行号）：逐行覆盖性 = game_ids 多重集
    # 与源一致（每行恰好一次），位置性已由上面的 spatial 对位证明
    assert sorted(allg.tolist()) == sorted(ds.game_ids.tolist())


def test_rejects_already_packed_input(tmp_path):
    """已是 packed 的输入必须拒绝（load 出来不是 V7Dataset）。"""
    n = 2
    rank = np.full((n, 16), -1, dtype=np.int32)
    rank[:, 0] = 5
    prob = np.zeros((n, 16), dtype=np.float32)
    prob[:, 0] = 1.0
    p = tmp_path / 'already.npz'
    np.savez(
        p,
        **{
            'spatial_packed': np.zeros((n, 22, 46), dtype=np.uint8),
            'global': np.zeros((n, 19), dtype=np.float32),
            'policy_player_rank': rank,
            'policy_player_prob': prob,
            'outcome': np.zeros(n, dtype=np.int64),
            'game_weight': np.ones(n, dtype=np.float32),
        })
    with pytest.raises(ConversionError):
        pack_rows(str(p), str(tmp_path / 'out.npz'), chunk=4)
