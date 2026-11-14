"""`--feature-backend tensor`：v7_batch_sync_tensor 的对拍 / 回退 / packed 直通。

这份测试守四件事
----------------
1. **张量路径与 numpy 路径同源同形**：同一份 `tforms` 下 moves/labels/tforms
   逐位一致；spatial/global 与 numpy 版逐位一致（fp16 张量 vs numpy fp16），
   且已在指定设备上。这是「集成进训练管线但不改语义」的最弱判据。
2. **回退链真的会接住**：把 `v7_features_tensor` 打成必炸 → 返回 numpy 结果
   （不是张量）、与 numpy 路径一致、告警只打一次（模块全局闸门翻转）。
3. **packed 数据集不受张量旗影响**：`sample_spatial` 直读原样返回 numpy——
   重算预算好的位打包平面只会更慢（`v7_batch_features` docstring 口径）。
4. **train_sft 的旗默认 numpy**：默认路径一行不改（与
   `test_train_sft_v7` 的「默认路径逐位不变」同一立场）。
"""

import pathlib
import sys

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_sft import (  # noqa: E402
    v7_batch_sync,
    v7_batch_sync_tensor,
)
from src.data.dataset import SupervisedDataset  # noqa: E402
import src.training.batches as batches_mod  # noqa: E402

BOARD = 19


def make_dataset(n_games=4, game_len=48, seed=7):
    """小合成数据集（与 test_train_sft_v7.make_dataset 同一形态的精简版）。

    每 3 行撒一个 ±1 的 3×3 连通块 + 少量随机子，让 `calculate_area`
    （ch18/19）与 `iterLadders`（ch14-17）有活可干；`game_ids` 带跨局守卫。
    """
    rng = np.random.default_rng(seed)
    n = n_games * game_len
    boards = np.zeros((n, BOARD, BOARD), dtype=np.int8)
    for g in range(n_games):
        base = g * game_len
        for k in range(0, game_len, 3):
            r0 = int(rng.integers(0, BOARD - 4))
            c0 = int(rng.integers(0, BOARD - 4))
            sign = 1 if (g + k) % 2 == 0 else -1
            boards[base + k, r0:r0 + 3, c0:c0 + 3] = sign
    boards[boards == 0] = rng.choice(
        np.array([0, 1, -1], dtype=np.int8), size=int((boards == 0).sum()))
    to_play = np.where(np.arange(n) % 2 == 0, 1, -1).astype(np.int8)
    my_hist = rng.integers(-1, BOARD * BOARD, size=(n, 3)).astype(np.int16)
    op_hist = rng.integers(-1, BOARD * BOARD, size=(n, 3)).astype(np.int16)
    ko = rng.integers(-1, BOARD * BOARD, size=n).astype(np.int16)
    moves = rng.integers(0, BOARD * BOARD, size=n).astype(np.int16)
    values = np.where((np.arange(n) // 7) % 2 == 0, 1, -1).astype(np.int8)
    game_ids = np.repeat(np.arange(n_games, dtype=np.int32), game_len)
    data = dict(boards=boards, my_hist=my_hist, op_hist=op_hist, ko=ko,
                moves=moves, values=values, to_play=to_play, game_ids=game_ids)
    return SupervisedDataset(data, n_channels=12)


@pytest.fixture(scope='module')
def ds():
    return make_dataset()


def _assert_labels_equal(a, b, path='lbl'):
    """标签 dict 递归逐位比较（numpy 数组 / dict / 标量）。"""
    if isinstance(a, dict):
        assert set(a) == set(b), f'{path} 键集不同：{set(a) ^ set(b)}'
        for k in a:
            _assert_labels_equal(a[k], b[k], f'{path}.{k}')
        return
    if isinstance(a, np.ndarray):
        assert np.array_equal(a, np.asarray(b)), f'{path} 数值不一致'
        return
    assert a == b, f'{path} 标量不一致：{a!r} != {b!r}'


def test_sync_tensor_parity_with_numpy(ds):
    """同一种子 ⇒ 同一份 tforms ⇒ 特征/标签逐位一致，且张量在指定设备上。"""
    idxs = np.arange(8)
    sp_np, gl_np, mv_np, lbl_np, tf_np = v7_batch_sync(
        ds, idxs, rng=np.random.default_rng(42))
    sp_t, gl_t, mv_t, lbl_t, tf_t = v7_batch_sync_tensor(
        ds, idxs, 'cpu', rng=np.random.default_rng(42))

    assert torch.is_tensor(sp_t) and torch.is_tensor(gl_t)
    assert sp_t.device.type == 'cpu'
    assert sp_t.shape == sp_np.shape == (8, 22, BOARD, BOARD)
    assert gl_t.shape == gl_np.shape == (8, 19)
    # fp16：与 v7_to_device「AMP 下保持 planes 原样」的口径一致。
    assert sp_t.dtype == torch.float16 and gl_t.dtype == torch.float16
    assert torch.equal(sp_t, torch.from_numpy(np.ascontiguousarray(sp_np)))
    assert torch.equal(gl_t, torch.from_numpy(np.ascontiguousarray(gl_np)))
    # moves/tforms 与 numpy 路径同源（同一份 tforms 同时喂特征与标签）。
    assert np.array_equal(mv_np, np.asarray(mv_t))
    assert np.array_equal(tf_np, np.asarray(tf_t))
    _assert_labels_equal(lbl_np, lbl_t)
    # ch0 = on-board 恒 1（语义锚点，错了整张特征图就反了）。
    assert torch.all(sp_t[:, 0] == 1.0)


def test_sync_tensor_fallback_to_numpy(ds, monkeypatch, capsys):
    """张量内核必炸 ⇒ 返回 numpy 结果、与 numpy 路径一致、告警只打一次。"""
    import src.features.v7_tensor as vt

    def _boom(*_a, **_k):
        raise RuntimeError('注入的内核故障')

    monkeypatch.setattr(vt, 'v7_features_tensor', _boom)
    # 重置「只告警一次」闸门，让本测试能观测到它翻转。
    monkeypatch.setattr(batches_mod, '_V7_TENSOR_FALLBACK_LOGGED', False)

    idxs = np.arange(8)
    sp_np, gl_np, mv_np, lbl_np, tf_np = v7_batch_sync(
        ds, idxs, rng=np.random.default_rng(42))
    sp, gl, mv, lbl, tf = v7_batch_sync_tensor(
        ds, idxs, 'cpu', rng=np.random.default_rng(42))

    assert not torch.is_tensor(sp) and not torch.is_tensor(gl)
    assert np.array_equal(sp, sp_np) and np.array_equal(gl, gl_np)
    assert np.array_equal(mv, mv_np) and np.array_equal(tf, tf_np)
    _assert_labels_equal(lbl_np, lbl)
    out = capsys.readouterr().out
    assert '[v7-tensor]' in out and '回退 numpy' in out, out
    # 闸门已置位：第二次失败不再刷屏。
    sp2, _gl2, _mv2, _lbl2, _tf2 = v7_batch_sync_tensor(
        ds, idxs, 'cpu', rng=np.random.default_rng(42))
    assert not torch.is_tensor(sp2)
    assert capsys.readouterr().out.count('[v7-tensor]') == 0, '告警应只打一次'


def test_sync_tensor_packed_passthrough(monkeypatch):
    """packed 数据集（sample_spatial）不受张量旗影响：原样直读返回 numpy。"""
    tag = np.float16(7.0)
    tag_g = np.float16(3.0)

    class _FakePacked:
        board_size = BOARD

        def sample_spatial(self, idxs):
            return np.full((len(idxs), 22, BOARD, BOARD), tag, dtype=np.float16)

        def sample_global(self, idxs):
            return np.full((len(idxs), 19), tag_g, dtype=np.float16)

        def _build_labels(self, idxs, tforms, augment):
            return {'next_move': np.zeros(len(idxs), dtype=np.int64)}

    ds = _FakePacked()
    sp, gl, mv, lbl, tf = v7_batch_sync_tensor(
        ds, np.arange(5), 'cpu', rng=np.random.default_rng(0))
    assert not torch.is_tensor(sp) and not torch.is_tensor(gl)
    assert np.all(sp == tag) and np.all(gl == tag_g)
    assert mv.shape == (5,) and lbl['next_move'].shape == (5,)


def test_train_sft_flag_defaults_to_numpy():
    """--feature-backend 必须存在且默认 numpy（默认路径一行不改）。"""
    src = (ROOT / 'scripts' / 'train_sft.py').read_text(encoding='utf-8')
    assert "--feature-backend" in src
    assert "default='numpy'" in src or 'default="numpy"' in src
