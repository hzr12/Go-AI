"""P0-1 验收：`data/mock_sft.npz` 的 schema / 可读性 / game_ids 语义。

这些测试**自产数据**（`/data` 整个目录被 .gitignore 忽略，测试不能依赖
仓库里有现成文件）：先以子进程跑 `scripts/make_mock_data.py` 生成到 tmp
目录，再用与 `scripts/train_sft.py::load_dataset` 相同的方式读取断言。

钉住的契约：
  1. 字段齐全 + dtype/形状与 build_dataset 产物逐列一致（值域合法）；
  2. `SupervisedDataset` / `V7Dataset` 能直接构造，`sample_batch_v7` 产出
     V7 形状的 batch，`to_v7_loss_labels` 产出 loss 认得的键集合；
  3. game_ids 是「局块连续、块序打乱」的非升序排列（跨局守卫的真实语义）；
  4. my_hist/op_hist 与 `rebuild_history_columns`（独立实现）逐位一致；
  5. 同 seed 两次生成逐列相等（可复现）。
"""

import os
import subprocess
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(REPO, 'scripts', 'make_mock_data.py')
ROWS = 512
SEED = 20261101

#: build_dataset `_flush_chunk` 写出的全部列（前 7 个是 SupervisedDataset
#: 的必需键，game_ids/winrates/game_weights 是 V7 路径的必需/可选键）。
REQUIRED_FIELDS = ('boards', 'my_hist', 'op_hist', 'ko', 'moves', 'values',
                   'winrates', 'to_play', 'game_ids', 'game_weights')


def _run_gen(out_path, rows=ROWS, seed=SEED):
    """子进程跑生成器（与验收命令同形：PYTHONUTF8=1 py scripts/...）。"""
    env = dict(os.environ, PYTHONUTF8='1')
    proc = subprocess.run(
        [sys.executable, SCRIPT, '--out', out_path,
         '--rows', str(rows), '--seed', str(seed)],
        capture_output=True, text=True, env=env, cwd=REPO, timeout=600)
    assert proc.returncode == 0, f'生成失败：\n{proc.stdout}\n{proc.stderr}'
    return proc


@pytest.fixture(scope='module')
def mock_npz(tmp_path_factory):
    out = tmp_path_factory.mktemp('mock') / 'mock_sft.npz'
    _run_gen(str(out))
    return str(out)


def _load_cols(path):
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


# --------------------------------------------------------------------------- #
# 1. schema：字段 / dtype / 形状 / 值域
# --------------------------------------------------------------------------- #

def test_fields_complete(mock_npz):
    cols = _load_cols(mock_npz)
    missing = [k for k in REQUIRED_FIELDS if k not in cols]
    assert not missing, f'缺字段：{missing}（load_dataset 会 KeyError）'


def test_shapes_and_dtypes(mock_npz):
    cols = _load_cols(mock_npz)
    n = cols['boards'].shape[0]
    assert n == ROWS, f'行数应为 {ROWS}，实得 {n}'
    assert cols['boards'].shape == (ROWS, 19, 19)
    for k in ('my_hist', 'op_hist'):
        assert cols[k].shape == (ROWS, 3), k
    for k in ('ko', 'moves', 'values', 'winrates', 'to_play', 'game_ids',
              'game_weights'):
        assert cols[k].shape == (ROWS,), k

    dtypes = {'boards': np.int8, 'my_hist': np.int16, 'op_hist': np.int16,
              'ko': np.int16, 'moves': np.int16, 'values': np.int8,
              'winrates': np.float32, 'to_play': np.int8,
              'game_ids': np.int32, 'game_weights': np.float32}
    for k, want in dtypes.items():
        assert cols[k].dtype == np.dtype(want), \
            f'{k} dtype 应为 {np.dtype(want)}，实得 {cols[k].dtype}'


def test_value_ranges(mock_npz):
    cols = _load_cols(mock_npz)
    assert set(np.unique(cols['boards'])) <= {-1, 0, 1}
    assert set(np.unique(cols['to_play'])) <= {-1, 1}
    assert set(np.unique(cols['values'])) <= {-1, 0, 1}
    assert cols['moves'].min() >= -1 and cols['moves'].max() <= 360
    assert cols['ko'].min() >= -1 and cols['ko'].max() <= 360
    assert np.isfinite(cols['winrates']).all()
    assert np.abs(cols['winrates']).max() <= 1.0
    assert (cols['game_weights'] > 0).all()
    assert np.isfinite(cols['game_weights']).all()
    # values 与 winrates 同源：values == round(winrates)
    assert np.array_equal(cols['values'],
                          np.rint(cols['winrates']).astype(np.int8))
    # 有实着（全部是 pass 的数据集没法训 policy）
    assert (cols['moves'] >= 0).any()


# --------------------------------------------------------------------------- #
# 2. 可读性：load_dataset 同构读取 + V7 取批 + loss 标签翻译
# --------------------------------------------------------------------------- #

def test_supervised_dataset_loads(mock_npz):
    # 与 scripts/train_sft.py::load_dataset 逐句同构
    d = np.load(mock_npz, allow_pickle=False)
    from src.data.dataset import SupervisedDataset
    ds = SupervisedDataset({k: d[k] for k in d.files})
    assert ds.boards.shape[0] == ROWS


def test_v7_dataset_and_batch(mock_npz):
    d = np.load(mock_npz, allow_pickle=False)
    from src.data.v7_dataset import V7Dataset, to_v7_loss_labels
    ds = V7Dataset({k: d[k] for k in d.files})   # 构造即重建 my/op hist 并抽查

    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(ROWS, size=8, replace=False))
    sp, gl, mv, lbl = ds.sample_batch_v7(idx, rng=rng, augment=True)
    assert sp.shape == (8, 22, 19, 19) and sp.dtype == np.float16
    assert np.isfinite(sp.astype(np.float32)).all()
    assert gl.shape == (8, 19) and gl.dtype == np.float16
    # moves 已归一到动作空间：pass → 361，合法类 [0, 361]
    assert mv.shape == (8,) and mv.dtype == np.int64
    assert (mv >= 0).all() and (mv <= 361).all()

    loss_lbl = to_v7_loss_labels(lbl, mv)
    assert loss_lbl['policy_player'].shape == (8, 362)
    assert loss_lbl['policy_opp'].shape == (8, 362)
    assert 'futurepos' in loss_lbl and 'outcome' in loss_lbl
    row_sum = loss_lbl['policy_player'].detach().numpy().sum(axis=1)
    assert np.all((row_sum == 0) | (row_sum == 1))     # one-hot 或全零行
    # loss 的 w 必须无缺键（缺键 ⇒ w_of 返回全 1 ⇒ 静默按权重 1 训练）
    from src.data.v7_dataset import LOSS_W_KEYS
    assert set(LOSS_W_KEYS) <= set(lbl['w'])


# --------------------------------------------------------------------------- #
# 3. game_ids：局块连续、块序打乱的非升序排列
# --------------------------------------------------------------------------- #

def test_game_ids_permutation_semantics(mock_npz):
    cols = _load_cols(mock_npz)
    gids = cols['game_ids']
    assert gids.dtype.kind in 'iu'
    distinct = np.unique(gids)
    n_games = int(distinct.size)
    assert n_games >= 2, '至少要有两局才能练跨局守卫'
    assert int(gids.min()) == 0 and set(distinct.tolist()) == set(range(n_games)), \
        'game_ids 应是 0..G-1 的稠密局号'
    # 每局的行恰好一段连续（「下一行=下一手」标签语义的前提）
    breaks = np.flatnonzero(gids[1:] != gids[:-1]) + 1
    starts = np.concatenate(([0], breaks))
    assert starts.size == n_games, \
        f'{n_games} 局但只有 {starts.size} 个连续段：局块被切开了'
    # 块序是打乱的（非升序）——真实数据里 game_ids 沿行就是这样的排列
    block_ids = gids[starts]
    assert not np.all(np.diff(block_ids) > 0), \
        f'局块顺序不应升序：{block_ids.tolist()}'


# --------------------------------------------------------------------------- #
# 4. my_hist/op_hist 与独立实现逐位一致
# --------------------------------------------------------------------------- #

def test_history_columns_match_rebuild(mock_npz):
    cols = _load_cols(mock_npz)
    from src.data.v7_dataset import rebuild_history_columns
    my, op = rebuild_history_columns(cols['moves'], cols['to_play'],
                                     cols['game_ids'])
    assert np.array_equal(my, cols['my_hist']), 'my_hist 与 rebuild 口径不一致'
    assert np.array_equal(op, cols['op_hist']), 'op_hist 与 rebuild 口径不一致'


# --------------------------------------------------------------------------- #
# 5. 可复现：同 seed 两次生成逐列相等
# --------------------------------------------------------------------------- #

def test_generation_is_deterministic(tmp_path):
    a, b = str(tmp_path / 'a.npz'), str(tmp_path / 'b.npz')
    _run_gen(a, rows=128, seed=SEED)
    _run_gen(b, rows=128, seed=SEED)
    ca, cb = _load_cols(a), _load_cols(b)
    assert set(ca) == set(cb)
    for k in ca:
        assert np.array_equal(ca[k], cb[k]), f'{k} 两次生成不一致'
    # 顺带：行数精确等于 --rows（末局截断语义）
    assert ca['boards'].shape[0] == 128
