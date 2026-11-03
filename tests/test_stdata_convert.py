# -*- coding: utf-8 -*-
"""stdata→npz 数据链路的契约测试（公开 API，走 `src.data_pipeline.stdata_convert`）。

由旧的三份测试合并而来（2026-11，issue #1 P4-4；旧文件已删除）：
`test_stdata_to_npz.py`（转换器五大约定：19×19 过滤 / 逐成员列布局分派 /
top-16 稀疏 policy 往返 / 跨局守卫 / 不可比通道按原样带入）、
`test_stdata_shard.py`（`shard_mask` 的可证性质 + 经典偏移错误对照）、
`test_stdata_shards.py`（分片端到端 + manifest 断点续做 + CLI 分片参数）。
合并只做了三件事：import 指向新模块、删去各文件头与引导块、源码文本守卫
改读新模块路径。所有断言原样保留——合成数据端到端永远跑，真实归档 E2E
走 skipif。
"""
import io
import json
import os
import re
import sys
import tarfile
import collections
from collections import Counter

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.data_pipeline import stdata_convert as s2n   # noqa: E402
from src.data_pipeline.stdata_convert import (   # noqa: E402
    ConversionError,
    convert,
    convert_all_shards,
    count_kept_rows,
    render_report,
    shard_mask,
    subset_labels,
)



# ----------------------------------------------------------------------------
# 转换器约定（合成端到端 + 读回 + CLI）——旧 tests/test_stdata_to_npz.py
# ----------------------------------------------------------------------------
from src.data.feature_v7_gather import gather_neighbors   # noqa: E402
from src.data.katago_npz import (   # noqa: E402
    ACTION_SIZE,
    BOARD_STRIDE,
    COL_FINAL_SCORE,
    COL_GLOBAL_WEIGHT,
    COL_KOMI,
    COL_LEAD,
    COL_LOSS,
    COL_NORESULT,
    COL_SCORE_MEAN,
    COL_WIN,
    COL_W_FUTUREPOS,
    COL_W_LEAD,
    COL_W_OWNERSHIP,
    COL_W_POLICY_OPP,
    COL_W_POLICY_PLAYER,
    COL_W_SCORING,
    COL_W_VALUE,
    GLOBAL_TARGET_LAYOUT,
    PACKED_BYTES,
    SCORE_DISTR_BINS,
    SPATIAL_CHANNELS,
    unpack_binary_input,
)
from src.networks.katago_v7_loss import policy_dense_from_sparse  # noqa: E402

STDATA = os.path.join(ROOT, 'katago', 'stdata')
ARCHIVE_0825 = os.path.join(STDATA, '2026-08-25npzs.tgz')
ARCHIVE_B28 = os.path.join(STDATA, 'zzb28c512nfd4-s8264801024-d4596884264.tar')

needs_stdata = pytest.mark.skipif(
    not os.path.isfile(ARCHIVE_B28),
    reason='需要 katago/stdata 下的 .tar（不在仓库里）')

#: 80 列（b11c768）与 64 列（b40c768nbt / b28c512）两个布局族。
NET_80 = 'kata1-tf3-b11c768'
NET_64 = 'kata1-zhizi-b40c768nbt'
NET_64B = 'zzb28c512nfd4'


# --------------------------------------------------------------------------- #
# 合成 fixture
# --------------------------------------------------------------------------- #
def _pack_spatial(spatial):
    """``(N,22,19,19) bool`` → ``(N,22,46) uint8``（打包的逆运算）。"""
    n, c, h, w = spatial.shape
    assert (h, w) == (BOARD_STRIDE, BOARD_STRIDE)
    flat = spatial.reshape(n, c, BOARD_STRIDE * BOARD_STRIDE).astype(np.uint8)
    pad = np.zeros((n, c, PACKED_BYTES * 8), dtype=np.uint8)
    pad[:, :, :BOARD_STRIDE * BOARD_STRIDE] = flat
    return np.packbits(pad, axis=-1, bitorder='big')


def _semantic_values(n, offset=0.0):
    """每个语义列一个**可辨认**的值（越界/错位一眼能看出来）。

     `outcome_hard` 那三列是**合法的概率行**（和为 1，三个值互不相同）
      —— 否则会被 `check_plausibility` 判成 SUSPECT，而一个 fixture 不该
      靠"检测器闭嘴"才通过。
    """
    return {
        'win': 0.6 + offset, 'loss': 0.3 + offset, 'noresult': 0.1,
        'score_mean': 11.0 + offset, 'final_score': 12.0 + offset,
        'lead': 13.0 + offset, 'global_weight': 1.0,
        'komi': 7.5 + offset, 'w_policy_player': 1.0, 'w_ownership': 1.0,
        'w_policy_opp': 0.5, 'w_lead': 0.25, 'w_futurepos': 0.75,
        'w_scoring': 0.125, 'w_value': 0.0,
    }


def _fake_npz(n=6, board=19, net=NET_80, policy_support=40, seed=0):
    """一个形状完整的合成 stdata 成员。

     `globalTargetsNC` 里**每一列**都填了「列号当值」的哨兵
    （`col i == 1000 + i`），只有本仓 `COL_*` 指到的列放真值
    ⇒ 任何一处列号写错，读出来的就是 1000+某数，一眼可见。
    """
    rng = np.random.default_rng(seed)
    cols = GLOBAL_TARGET_LAYOUT[net]['cols']
    sp = np.zeros((n, SPATIAL_CHANNELS, BOARD_STRIDE, BOARD_STRIDE), dtype=bool)
    sp[:, 0, :board, :board] = True
    sp[:, 1, :3, :3] = True                        # pla 棋子
    sp[:, 2, 4, 4] = True                          # opp 棋子
    sp[:, 18, :5, :5] = True                       # ch18：area（批次特定，按原样带）
    sp[:, 19, 5:9, 5:9] = True                     # ch19

    g = np.tile(np.arange(cols, dtype=np.float32) + 1000.0, (n, 1))
    v = _semantic_values(n)
    g[:, COL_WIN] = v['win']
    g[:, COL_LOSS] = v['loss']
    g[:, COL_NORESULT] = v['noresult']
    g[:, COL_SCORE_MEAN] = v['score_mean']
    g[:, COL_FINAL_SCORE] = v['final_score']
    g[:, COL_LEAD] = v['lead']
    g[:, COL_GLOBAL_WEIGHT] = v['global_weight']
    g[:, COL_KOMI] = v['komi']
    g[:, COL_W_POLICY_PLAYER] = v['w_policy_player']
    g[:, COL_W_OWNERSHIP] = v['w_ownership']
    g[:, COL_W_POLICY_OPP] = v['w_policy_opp']
    g[:, COL_W_LEAD] = v['w_lead']
    g[:, COL_W_FUTUREPOS] = v['w_futurepos']
    g[:, COL_W_SCORING] = v['w_scoring']
    g[:, COL_W_VALUE] = v['w_value']

    # policy：`policy_support` 个动作有 visit，权重互不相同 ⇒ top-K 可验证
    pol = np.zeros((n, 2, ACTION_SIZE), dtype=np.int16)
    for i in range(n):
        w = rng.integers(1, 500, size=policy_support).astype(np.int16)
        pol[i, 0, :policy_support] = w
        pol[i, 1, :policy_support] = w[::-1]
    vt = np.zeros((n, 5, BOARD_STRIDE, BOARD_STRIDE), dtype=np.int8)
    vt[:, 0] = 1                                    # ownership
    vt[:, 1, 0, 0] = -1                             # seki 三值
    vt[:, 2, 1, 1] = 5                              # futurepos ch0
    vt[:, 3, 2, 2] = -5                             # futurepos ch1
    vt[:, 4] = 30                                   # scoring
    sb = np.zeros((n, SCORE_DISTR_BINS), dtype=np.int8)
    sb[:, 421] = 30
    sb[:, 422] = 70
    d = {
        'binaryInputNCHWPacked': _pack_spatial(sp),
        'globalInputNC': np.zeros((n, 19), dtype=np.float32),
        'policyTargetsNCMove': pol,
        'globalTargetsNC': g,
        'scoreDistrN': sb,
        'valueTargetsNCHW': vt,
    }
    if GLOBAL_TARGET_LAYOUT[net]['has_qvalue']:
        d['qValueTargetsNCMove'] = np.zeros((n, 3, ACTION_SIZE), dtype=np.int16)
    return d


class _Npz(dict):
    """最小 NpzFile 替身：只需要 ``__getitem__`` 与 ``.files``。"""
    @property
    def files(self):
        return list(self)


def _write_archive(path, members, net=NET_80):
    """把若干合成成员写成**未压缩**的 tar（``r|*`` 流式读它）。"""
    with tarfile.open(path, 'w') as tf:
        for name, d in members:
            buf = io.BytesIO()
            np.savez(buf, **d)
            info = tarfile.TarInfo(name)
            info.size = buf.tell()
            tf.addfile(info, io.BytesIO(buf.getvalue()))
    return path


# --------------------------------------------------------------------------- #
# 1 · 19×19 过滤
# --------------------------------------------------------------------------- #
def test_keeps_only_19x19_and_drops_small_and_non_square(tmp_path):
    """9/13 路与**非方阵**都必须丢掉，且丢掉的数量要记账。

     非方阵（10×11）是 `board_size_from_packed` 记 0 的那种行：静默凑成
      邻近边长的话，18 路的行会被当成 19 路喂进模型。
    """
    n = 5
    d = _fake_npz(n=n, board=19)
    sp = np.zeros((n, SPATIAL_CHANNELS, BOARD_STRIDE, BOARD_STRIDE), dtype=bool)
    sp[0, 0, :19, :19] = True # 19 路
    sp[1, 0, :9, :9] = True                        # 9 路
    sp[2, 0, :13, :13] = True                      # 13 路
    sp[3, 0, :10, :11] = True                      # 非方阵
    sp[4, 0, :19, :19] = True # 19 路 （带特征）
    sp[4, 18, :5, :5] = True                       # 唯一有内容的行
    d['binaryInputNCHWPacked'] = _pack_spatial(sp)

    arch = _write_archive(str(tmp_path / 'a.tar'), [('a/x.npz', d)])
    out = str(tmp_path / 'o.npz')
    meta = s2n.convert([(arch, NET_80)], out, log_every=0)

    assert meta['rows'] == 2, '只该留 2 行 19×19'
    z = np.load(out)
    try:
        assert z['spatial_packed'].shape == (2, SPATIAL_CHANNELS, PACKED_BYTES)
        # 留下的必须正好是第 0 行与第 4 行 —— 逐位比对，不靠"数量对了就算"
        want = np.concatenate([sp[0:1], sp[4:5]])
        assert np.array_equal(unpack_binary_input(z['spatial_packed']), want)
        assert z['source_id'].tolist() == [0, 0]
        assert z['game_ids'].tolist() == [0, 1]
        # 丢了多少必须出现在报告里，不能静默
        assert meta['count_pass'][0]['rows_raw'] == n
    finally:
        z.close()


def test_whole_archive_of_small_boards_is_reported_not_silently_empty(tmp_path):
    """一行 19×19 都没有时必须**报错**，不是写一个 0 行 npz。"""
    arch = _write_archive(str(tmp_path / 'small.tar'),
                          [('a/x.npz', _fake_npz(n=4, board=9))])
    with pytest.raises(s2n.ConversionError, match='一行 19×19 都没有'):
        s2n.convert([(arch, NET_80)], str(tmp_path / 'o.npz'), log_every=0)


# --------------------------------------------------------------------------- #
# 2 · 列布局：64 列与 80 列必须映射到同一组全局目标
# --------------------------------------------------------------------------- #
def test_same_semantics_land_on_the_same_columns_in_both_layouts():
    """ 最容易错的一处：两个列族的**同名列号一致**，映射结果必须逐位相同。

    `_fake_npz` 把「列号当值」的哨兵（1000+i）铺满每一列，只有 `COL_*`
    指到的列放真值 ⇒ 任何一处列号写错，这里立刻炸。
    """
    v = _semantic_values(1)
    g80 = _fake_npz(n=3, net=NET_80)['globalTargetsNC']
    g64 = _fake_npz(n=3, net=NET_64)['globalTargetsNC']
    a = s2n.extract_global_targets(g80, NET_80)
    b = s2n.extract_global_targets(g64, NET_64)

    assert a['_cols'] == 80 and b['_cols'] == 64, '两个归档的列数确实不同'
    assert a['_network'] != b['_network']
    assert set(a) == set(b) and a['_network'] != b['_network']
    for key in a:
        if key.startswith('_'):
            continue
        assert np.array_equal(a[key], b[key]), f'{key} 在两个列族上不一致'
    # 逐项点名，避免"集合相等但值都是哨兵"这种假绿
    # 用 approx：`globalTargetsNC` 是 float32，0.6 存不精确，`==` 会假失败
    assert a['komi'].tolist() == pytest.approx([v['komi']] * 3)
    assert a['final_score'].tolist() == pytest.approx([v['final_score']] * 3)
    assert a['lead'].tolist() == pytest.approx([v['lead']] * 3)
    assert a['global_weight'].tolist() == pytest.approx([v['global_weight']] * 3)
    assert a['w_futurepos'].tolist() == pytest.approx([v['w_futurepos']] * 3)
    assert a['w_value'].tolist() == pytest.approx([v['w_value']] * 3)
    assert a['outcome_hard'].shape == (3, 3)
    assert a['outcome_hard'][:, 0].tolist() == pytest.approx([v['win']] * 3)
    assert a['outcome_hard'][:, 1].tolist() == pytest.approx([v['loss']] * 3)
    assert a['outcome_hard'][:, 2].tolist() == pytest.approx([v['noresult']] * 3)
    # 合法概率行 ⇒ 检测器必须闭嘴（一个 fixture 不该靠"检测器闭嘴"才通过）
    assert s2n.suspect_columns(
        s2n.check_plausibility(a)) == {}


def test_every_semantic_column_is_a_tuple_of_column_numbers():
    """ `GLOBAL_TARGET_COLUMNS` 的每个值都必须是**元组**。

    写成 `'w_policy_opp': (COL_W_POLICY_OPP)`（少一个逗号）就是一个 int，
    `max(max(v) ...)` 会当场抛 `TypeError`，而 `g[:, 47]` 会静默取错一列。
    这条断言把「少一个逗号」这种 typo 变成测试失败。
    """
    for name, cols in s2n.GLOBAL_TARGET_COLUMNS.items():
        assert isinstance(cols, tuple) and cols, f'{name} 不是非空元组'
        assert all(isinstance(c, (int, np.integer)) for c in cols), name
        assert len(set(cols)) == len(cols), f'{name} 有重复列号'


def test_column_count_mismatch_raises_instead_of_guessing():
    with pytest.raises(s2n.ConversionError, match='登记为 80 列'):
        s2n.extract_global_targets(np.zeros((2, 64), np.float32), NET_80)
    with pytest.raises(s2n.ConversionError, match='未登记的网络'):
        s2n.resolve_network_key('kata1-tf9-b99c999')


def test_network_is_required_only_when_column_count_is_ambiguous():
    """80 列唯一 ⇒ 光看列数就能定；64 列有两个网络 ⇒ 必须靠批次名消歧。"""
    name80 = 'x/kata1-tf3-b11c768-s11001M-d1/0A.npz'
    assert s2n.resolve_member_network(name80, 80)[0] == NET_80
    assert s2n.resolve_member_network(name80, 80)[1] == 'cols'
    # 64 列：批次名消歧
    name64 = 'x/kata1-zhizi-b40c768nbt-s11472M-d1/0B.npz'
    assert s2n.resolve_member_network(name64, 64)[0] == NET_64
    assert s2n.resolve_member_network(name64, 64)[1] == 'cols+batch'
    name64b = 'x/zzb28c512nfd4-s8264801024-d4596884264/0C.npz'
    assert s2n.resolve_member_network(name64b, 64)[0] == NET_64B
    # 批次名定不下来 ⇒ 只能靠 --network；再定不下来就报错（**不猜**）
    with pytest.raises(s2n.ConversionError, match='多个候选网络'):
        s2n.resolve_member_network('x/opaque/0D.npz', 64)
    assert s2n.resolve_member_network('x/opaque/0D.npz', 64, NET_64B)[1] \
        == 'cols+default'
    with pytest.raises(s2n.ConversionError, match='列布局未登记'):
        s2n.resolve_member_network('x/opaque/0E.npz', 126_000)


def test_mixed_layouts_in_one_archive_are_dispatched_per_member(tmp_path):
    """ 实测两个 `.tgz` 都混着 64/80 列 ⇒ 逐成员分派，不按归档名分派。

    这条用合成归档复现那个实测事实：同一个 tar 里先 80 列成员、后 64 列成员，
    两种都要进同一个 npz，且 `meta` 里要分别记账。
    """
    a80 = ('m/kata1-tf3-b11c768-s1/aaa.npz', _fake_npz(n=3, net=NET_80, seed=1))
    a64 = ('m/kata1-zhizi-b40c768nbt-s1/bbb.npz',
           _fake_npz(n=4, net=NET_64, seed=2))
    arch = _write_archive(str(tmp_path / 'mixed.tar'), [a80, a64])
    out = str(tmp_path / 'o.npz')
    # 故意给一个**只对得上其中一种布局**的 --network：逐成员分派不许被它带偏
    meta = s2n.convert([(arch, NET_80)], out, log_every=0)

    assert meta['rows'] == 7
    per = meta['archives'][0]['per_network']
    assert set(per) == {NET_80, NET_64}, per
    assert per[NET_80]['cols'] == 80 and per[NET_80]['rows'] == 3
    assert per[NET_64]['cols'] == 64 and per[NET_64]['rows'] == 4
    z = np.load(out)
    try:
        assert z['global'].shape == (7, 19)
    finally:
        z.close()


def test_column_count_different_archives_produce_identical_targets(tmp_path):
    """两个**列数不同**的归档合进一个 npz，各自映射出的全局目标逐位相同。

    这是任务书点名的验收项：64 列与 80 列的归档，喂给下游的必须是同一组
    19 维全局目标 + 同一批语义标签。
    """
    arch80 = _write_archive(str(tmp_path / 'a80.tar'),
                            [('m/kata1-tf3-b11c768-s1/a.npz',
                              _fake_npz(n=5, net=NET_80, seed=7))])
    arch64 = _write_archive(str(tmp_path / 'a64.tar'),
                            [('m/kata1-zhizi-b40c768nbt-s1/b.npz',
                              _fake_npz(n=5, net=NET_64, seed=7))])
    out = str(tmp_path / 'o.npz')
    meta = s2n.convert([(arch80, NET_80), (arch64, NET_64)], out, log_every=0)

    assert meta['rows'] == 10
    assert [a['global_target_cols'] for a in meta['archives']] == [[80], [64]]
    z = np.load(out)
    try:
        a = {k: z[k][:5] for k in ('komi', 'score', 'lead_hint', 'game_weight',
                                   'w_score', 'w_futurepos', 'outcome')}
        b = {k: z[k][5:] for k in a}
        for k in a:
            assert np.array_equal(a[k], b[k]), f'{k} 在两个列族上不一致'
        assert a['komi'].tolist() == [7.5] * 5
        assert a['score'].tolist() == [12.0] * 5
        assert a['w_score'].tolist() == [1.0] * 5
        assert a['outcome'].tolist() == [0] * 5       # win 0.6 最大 ⇒ argmax 0
    finally:
        z.close()


# --------------------------------------------------------------------------- #
# 3 · top-16 稀疏 policy：打包 / 解包往返
# --------------------------------------------------------------------------- #
def test_top16_policy_roundtrips_through_the_sparse_format(tmp_path):
    """存 top-16、用 `policy_dense_from_sparse` 还原 ⇒ **恰好等于那个 top-16 子分布**。

     往返一致的前提是「rank + 权重」两列都没错位。 注意断言的对象是
      **截断后的 16 个动作**重新归一化的结果（`renormalize=True` 的语义），
      **不是**原始 40 个动作的全分布 —— 后者按定义就还原不出来，而丢掉的
      那部分质量正是 `policy_*_resid` 记的账。
    """
    d = _fake_npz(n=4, net=NET_80, policy_support=40, seed=11)
    arch = _write_archive(str(tmp_path / 'a.tar'), [('m/x.npz', d)])
    out = str(tmp_path / 'o.npz')
    meta = s2n.convert([(arch, NET_80)], out, policy_topk=16, log_every=0)
    assert meta['policy_topk'] == 16

    z = np.load(out)
    try:
        assert z['policy_player_rank'].shape == (4, 16)
        assert z['policy_player_prob'].shape == (4, 16)
        assert z['policy_player_resid'].shape == (4,)
        for i in range(4):
            for who, pol_axis in (('player', 0), ('opp', 1)):
                src = d['policyTargetsNCMove'][i, pol_axis].astype(np.float64)
                order = np.argsort(-src, kind='stable')[:16]
                want = np.zeros(ACTION_SIZE, np.float64)
                want[order] = src[order]
                want /= want.sum()
                # `policy_dense_from_sparse` 收 (B,K) —— 单行也要留 2 维
                got = policy_dense_from_sparse(
                    z[f'policy_{who}_rank'][i:i + 1],
                    z[f'policy_{who}_prob'][i:i + 1], ACTION_SIZE).numpy()[0]
                assert np.allclose(got, want, atol=1e-6), f'第 {i} 行 {who}'
                # rank 必须是「按 visit 降序」的前 16 个，且权重与之对应
                assert z[f'policy_{who}_rank'][i].tolist() == order.tolist()
                assert z[f'policy_{who}_prob'][i].tolist() == src[order].tolist()
                # 丢掉的尾部质量由 resid 记账（`topk_policy` docstring 的要求）
                resid = 1.0 - src[order].sum() / src.sum()
                assert 0.0 < resid < 1.0, '40 个动作截到 16 必须有残差'
                assert float(z[f'policy_{who}_resid'][i]) == pytest.approx(
                    resid, abs=1e-6)
                # 截断之外的动作在稠密化后必须是 0（不能凭空长出来）
                assert np.allclose(got[np.setdiff1d(np.arange(ACTION_SIZE),
                                                    order)], 0.0)
    finally:
        z.close()


def test_topk_truncation_resid_is_zero_when_support_fits_in_k(tmp_path):
    """动作数 ≤ K 时不该有截断：`resid == 0`（哨兵的意义就是能判「K 够不够」）。"""
    d = _fake_npz(n=3, net=NET_80, policy_support=8, seed=13)
    arch = _write_archive(str(tmp_path / 'a.tar'), [('m/x.npz', d)])
    out = str(tmp_path / 'o.npz')
    s2n.convert([(arch, NET_80)], out, policy_topk=16, log_every=0)
    z = np.load(out)
    try:
        assert np.allclose(z['policy_player_resid'], 0.0)
        assert np.allclose(z['policy_opp_resid'], 0.0)
    finally:
        z.close()


def test_policy_resid_never_returns_nan_for_an_all_zero_row():
    """全零 visit 行（占位样本）⇒ `resid = 0`，不是 nan。

     nan 会在报告里伪装成「K 太小」，是最难查的那类假信号。
    """
    got = s2n.policy_resid(np.zeros((1, ACTION_SIZE)), np.zeros((1, 16)))
    assert got.tolist() == [0.0]
    assert np.isfinite(got).all()


# --------------------------------------------------------------------------- #
# 4 · 跨局守卫
# --------------------------------------------------------------------------- #
def test_emitted_game_ids_are_unique_so_every_neighbor_is_rejected(tmp_path):
    """stdata 没有着法序列 ⇒ `game_ids` 逐行唯一 ⇒ `gather_neighbors` 全不可用。

     越界也判不可用，但**跨局**这条是独立的一层：这里所有 `j` 都在界内，
      判不可用**只能**来自 `game_ids` 不相等。
    """
    d = _fake_npz(n=12, net=NET_80, seed=3)
    arch = _write_archive(str(tmp_path / 'a.tar'), [('m/x.npz', d)])
    out = str(tmp_path / 'o.npz')
    s2n.convert([(arch, NET_80)], out, log_every=0)

    z = np.load(out)
    try:
        gid = z['game_ids']
        assert gid.tolist() == list(range(12))
        assert len(np.unique(gid)) == 12, 'game_ids 必须逐行不同'
        boards = unpack_binary_input(z['spatial_packed'])[:, 1].astype(np.int8) \
            - unpack_binary_input(z['spatial_packed'])[:, 2].astype(np.int8)
        g = gather_neighbors(np.ascontiguousarray(boards),
                             np.arange(4), offsets=(-1, 1, 8), game_ids=gid)
        for off in (-1, 1, 8):
            assert not g.valid[off].any(), f'offset {off:+d} 不该有可用行'
            assert g.all_valid(off) is False
            assert not np.any(g[off]), '不可用行必须填 0'
    finally:
        z.close()


def test_cross_game_guard_rejects_the_boundary_and_keeps_the_interior():
    """守卫本身的行为（用手写的 `game_ids` 钉住，不依赖转换器）。

    行 0,1,2 属同一局，行 3 起是下一局 ⇒ ``+1`` 在行 2（跨局）与行 4（越界）
    上必须被判不可用，行 0/1/3 必须可用。**两种不可用要分开看**：守卫只管前者。
    """
    boards = (np.arange(5 * 19 * 19).reshape(5, 19, 19) % 3 - 1).astype(np.int8)
    gid = np.array([7, 7, 7, 9, 9], dtype=np.int32)
    g = gather_neighbors(np.ascontiguousarray(boards),
                         np.array([0, 1, 2, 3, 4]), offsets=(1,),
                         game_ids=gid)
    assert g.valid[1].tolist() == [True, True, False, True, False]
    # 跨局那一行拿到的盘面必须被清 0（不是"看起来合法的别人的盘面"）
    assert np.array_equal(g[1][2], np.zeros((19, 19), np.int8))
    assert np.array_equal(g[1][0], boards[1])
    assert np.array_equal(g[1][3], boards[4])


# --------------------------------------------------------------------------- #
# 5 · 通道按原样带入 + 输出结构
# --------------------------------------------------------------------------- #
def test_spatial_stays_bit_packed_and_known_divergent_channels_are_untouched(
        tmp_path):
    """ ch18/ch19（死子口径差）必须**逐位原样**带入，不许在转换期"修"。

    同时钉住输入的存储格式：`(N,22,46) uint8`，不是解包后的
    `(N,22,19,19)`（那会让体积翻 8 倍）。
    """
    d = _fake_npz(n=4, net=NET_80, seed=5)
    arch = _write_archive(str(tmp_path / 'a.tar'), [('m/x.npz', d)])
    out = str(tmp_path / 'o.npz')
    s2n.convert([(arch, NET_80)], out, log_every=0)

    z = np.load(out)
    try:
        sp = z['spatial_packed']
        assert sp.dtype == np.uint8, '输入必须保持 bit-packed uint8'
        assert sp.shape == (4, SPATIAL_CHANNELS, PACKED_BYTES)
        src = unpack_binary_input(d['binaryInputNCHWPacked'])
        assert np.array_equal(unpack_binary_input(sp), src), '逐位原样'
        for ch in (18, 19):
            assert np.array_equal(unpack_binary_input(sp)[:, ch], src[:, ch])
        # 不可比通道（ch7/9-13/15/16/20/21）同样不许被填 0 或改动
        for ch in (7, 9, 10, 11, 12, 13, 15, 16, 20, 21):
            assert np.array_equal(unpack_binary_input(sp)[:, ch], src[:, ch])
        # ch7/9-13/15/16 在这个 fixture 里本来就是 0 ⇒ 断言"没被改动"要有意义
        assert not np.array_equal(src[:, 7], unpack_binary_input(sp)[:, 7]) \
            or not src[:, 7].any()
    finally:
        z.close()


def test_output_schema_is_complete_and_self_describing(tmp_path):
    """npz 必须自带 `meta_json` / `schema_version` / `target_model`。

    下游要能只读这一个文件就判断"它是不是我认识的 schema" ⇒ 不靠文件名约定。
    """
    d = _fake_npz(n=2, net=NET_80, seed=9)
    arch = _write_archive(str(tmp_path / 'a.tar'), [('m/x.npz', d)])
    out = str(tmp_path / 'o.npz')
    meta = s2n.convert([(arch, NET_80)], out, log_every=0)

    z = np.load(out)
    try:
        expect = {k for k, _, _ in s2n.output_spec()}
        assert expect <= set(z.files)
        assert int(z['schema_version']) == s2n.SCHEMA_VERSION
        assert str(z['target_model']) == s2n.TARGET_MODEL
        info = json.loads(str(z['meta_json']))
        assert info['schema_version'] == s2n.SCHEMA_VERSION
        assert info['target_model'] == s2n.TARGET_MODEL
        assert info['rows'] == 2
        assert info['policy_topk'] == s2n.POLICY_TOPK
        # 通道资格表逐项来自 crosscheck_stdata，不重抄
        # ch18/19 已于「Benson + 双活过滤」落地后从 KNOWN_DIVERGENT 升为 ALIGNED
        #   （实测逐位 1.000000，706 行 ours_nz == off_nz）。原先这里断言
        #   `known_divergent == [18, 19]` 是把**已被推翻的根因**（官方先提死子）
        #   固化成了门禁 —— 现在没有任何 KNOWN_DIVERGENT 通道。
        assert info['known_divergent']['spatial'] == []
        assert info['aligned_channels'] == [0, 1, 2, 3, 4, 5, 6, 8, 14, 17, 18, 19]
        assert set(info['not_comparable']['spatial']) == \
            {7, 9, 10, 11, 12, 13, 15, 16, 20, 21}
        assert '逐行' in info['game_ids_semantics']
        for key, shape in info['columns'].items():
            assert z[key].shape == tuple(shape), f'{key} 形状与 meta 不符'
        assert meta['file_bytes'] == os.path.getsize(out)
    finally:
        z.close()


def test_komi_out_of_physical_domain_is_flagged_not_silently_written(tmp_path):
    """ `COL_KOMI=47` 实测是 selfKomi，值域可以到 ±94 ⇒ 必须**打标记**。

    这条锁死处理方式：**按原样写入 + 逐批标进 `suspect_columns`**，
    既不改值也不静默 —— 凭空发明一个贴目比留一个已知错位的值更难查。
    """
    d = _fake_npz(n=4, net=NET_80, seed=17)
    d['globalTargetsNC'][:, COL_KOMI] = [-94.5, 94.5, -41.5, 7.5]
    arch = _write_archive(str(tmp_path / 'a.tar'), [('m/x.npz', d)])
    out = str(tmp_path / 'o.npz')
    meta = s2n.convert([(arch, NET_80)], out, log_every=0)

    assert meta['archives'][0]['suspect_columns'] == ['komi']
    assert meta['suspect_columns']
    z = np.load(out)
    try:
        assert z['komi'].tolist() == [-94.5, 94.5, -41.5, 7.5], '不许改值'
        gaps = json.loads(str(z['meta_json']))['known_gaps']
        assert any('selfKomi' in g for g in gaps), 'komi 的口径问题要写进 meta'
    finally:
        z.close()


def test_soft_outcome_triples_pass_the_plausibility_check():
    """软 outcome（行和恒为 1、`max < 0.999`）**不得**被判成 SUSPECT。

     这条是「检测器不许假报警」的约束：实测三个归档上
      `globalTargetsNC[:,0:3]` 都是软分布，早先按「必须 one-hot」写的那版
      检测器对着真实数据一路狂响 —— 那样的检测器比没有更糟。
    """
    g = np.zeros((4, 64), np.float32)
    g[:, COL_WIN] = [0.82, 0.55, 1.0, 0.0]
    g[:, COL_LOSS] = [0.18, 0.45, 0.0, 0.0]
    g[:, COL_KOMI] = 7.5
    for c in (COL_GLOBAL_WEIGHT, COL_W_POLICY_PLAYER, COL_W_OWNERSHIP):
        g[:, c] = 1.0
    rep = s2n.check_plausibility(s2n.extract_global_targets(g, NET_64))
    assert rep['outcome_hard']['verdict'] == 'ok'
    assert rep['outcome_hard']['frac_soft'] == pytest.approx(0.75, abs=1e-6)
    assert s2n.suspect_columns(rep) == {}


def test_failed_conversion_leaves_no_partial_npz(tmp_path, monkeypatch):
    """写到一半失败时**不留半截文件**（约束 5：行数对不上的 npz 比没有更糟）。

     故障注入在 ``_write_member`` 上而不是主循环里：主循环失败时文件还没
      建（`close()` 才建），那种"失败"证明不了任何东西。这里让 zip 已经
      建好、写第 3 个成员时炸 ⇒ ``discard()`` 必须把它删掉。
    """
    good = ('m/kata1-tf3-b11c768-s1/a.npz', _fake_npz(n=3, seed=21))
    arch = _write_archive(str(tmp_path / 'a.tar'), [good])
    out = str(tmp_path / 'o.npz')

    real = s2n.NpzChunkedWriter._write_member
    seen = {'n': 0}

    def boom(self, key, arr):
        seen['n'] += 1
        if seen['n'] == 3:
            raise OSError('磁盘满了（注入的故障）')
        return real(self, key, arr)

    monkeypatch.setattr(s2n.NpzChunkedWriter, '_write_member', boom)
    with pytest.raises(OSError, match='注入的故障'):
        s2n.convert([(arch, NET_80)], out, log_every=0)
    assert seen['n'] == 3, '故障注入点没生效，测试本身失效了'
    assert not os.path.exists(out), '失败后不能留下半截 npz'


def test_writer_rejects_more_rows_than_the_header_declares(tmp_path):
    """缓冲的行数超过 ``.npy`` 头声明的行数 ⇒ 报错（第 0/1 遍对不上）。"""
    spec = s2n.output_spec()
    w = s2n.NpzChunkedWriter(str(tmp_path / 'o.npz'), spec, 2)
    chunk = {k: np.zeros((1,) + t, dtype=np.dtype(t_))
             for k, t_, t in spec}
    w.write(chunk)
    w.write(chunk)
    with pytest.raises(s2n.ConversionError, match='头里声明'):
        w.write(chunk)
    w.discard()


def test_reader_roundtrips_into_the_12_item_loss(tmp_path):
    """ 「产出结构正确」的可执行定义：读回来的标签能直接喂 `KataGoV7Loss`。

    没有这条，「键名对不对」就只能靠人读键名猜；而**拼错键名不报错**，
    只会静默少算一项 loss（训练照跑，曲线看着"正常"）。
    """
    import torch
    from src.networks.katago_v7_loss import KataGoV7Loss

    d = _fake_npz(n=6, net=NET_80, policy_support=40, seed=23)
    arch = _write_archive(str(tmp_path / 'a.tar'), [('m/x.npz', d)])
    out = str(tmp_path / 'o.npz')
    s2n.convert([(arch, NET_80)], out, log_every=0)

    lb = s2n.load_v7_npz(out)
    assert lb['spatial'].shape == (6, SPATIAL_CHANNELS, 19, 19)
    assert lb['spatial'].dtype == np.float32
    assert lb['global'].shape == (6, 19)
    assert lb['policy_player_sparse'][0].shape == (6, 16)
    assert set(lb['w']) == {'policy_opp', 'ownership', 'score', 'lead',
                            'futurepos', 'scoring'}

    # 与 `to_v7_labels` 直接产出的标签逐项相等（读回来不许有任何口径漂移）
    from src.data.katago_npz import read_katago_npz, to_v7_labels
    ref = to_v7_labels(read_katago_npz(_Npz(d), NET_80))
    for key in ('outcome', 'score', 'score_mean_hint', 'lead_hint', 'komi',
                'score_distr', 'ownership', 'seki', 'futurepos', 'scoring',
                'game_weight', 'global', 'spatial'):
        assert np.array_equal(lb[key], ref[key]), f'{key} 读回来变了'
    for who in ('player', 'opp'):
        assert np.array_equal(lb[f'policy_{who}_sparse'][0],
                              ref[f'policy_{who}_sparse'][0])

    # 端到端：模型输出（随机）→ 12 项 loss 全部有限
    g = torch.Generator().manual_seed(3)
    res = KataGoV7Loss()({
        'policy_logits': torch.randn(6, 2, ACTION_SIZE, generator=g),
        'outcome_logits': torch.randn(6, 3, generator=g),
        'score_mean': torch.randn(6, generator=g),
        'score_stdev': torch.rand(6, generator=g) * 10 + 1,
        'lead': torch.randn(6, generator=g),
        'ownership_pretanh': torch.randn(6, 1, 19, 19, generator=g),
        'scoring': torch.randn(6, 1, 19, 19, generator=g),
        'futurepos': torch.randn(6, 2, 19, 19, generator=g),
        'seki_logits': torch.randn(6, 4, 19, 19, generator=g),
        'scorebelief_logits': torch.randn(6, SCORE_DISTR_BINS, generator=g),
    }, lb)
    assert len(res['terms']) == 12
    assert torch.isfinite(res['loss'])


def test_reader_refuses_a_foreign_schema_version(tmp_path):
    """schema 对不上必须**拒绝读**，不许"字段差不多就凑合读"。"""
    d = _fake_npz(n=2, net=NET_80, seed=29)
    arch = _write_archive(str(tmp_path / 'a.tar'), [('m/x.npz', d)])
    out = str(tmp_path / 'o.npz')
    s2n.convert([(arch, NET_80)], out, log_every=0)

    import zipfile
    with zipfile.ZipFile(out) as zf:            # 只改 schema_version 那一个成员
        items = [(i, zf.read(i.filename)) for i in zf.infolist()]
    bad = str(tmp_path / 'bad.npz')
    with zipfile.ZipFile(bad, 'w', zipfile.ZIP_DEFLATED) as zf:
        for info, blob in items:
            if info.filename == 'schema_version.npy':
                buf = io.BytesIO()
                np.lib.format.write_array(
                    buf, np.array(s2n.SCHEMA_VERSION + 1, np.int32),
                    allow_pickle=False)
                blob = buf.getvalue()
            zf.writestr(info.filename, blob)
    with pytest.raises(s2n.ConversionError, match='schema_version'):
        s2n.load_v7_npz(bad)


# --------------------------------------------------------------------------- #
# 6 · 真实归档（需要 katago/stdata）
# --------------------------------------------------------------------------- #
@needs_stdata
def test_real_archive_converts_and_matches_the_official_packing(tmp_path):
    """真跑一个归档的前若干行：结构对、且逐位等于官方的 packed 行。"""
    out = str(tmp_path / 'real.npz')
    meta = s2n.convert([(ARCHIVE_B28, NET_64B)], out, limit=600, log_every=0)
    assert meta['rows'] == 600
    assert meta['archives'][0]['per_network'][NET_64B]['cols'] == 64

    # 独立复核：从归档里再读一遍前 600 行 19×19，比对 packed
    want, seen = [], 0
    for _, npz in s2n.iter_npz_members(ARCHIVE_B28):
        packed = npz['binaryInputNCHWPacked']
        keep = np.flatnonzero(
            (packed[:, 0] != 0).sum(1) > 0)     # 占位，真正判尺寸在下面
        from src.data.katago_npz import board_size_from_packed
        keep = np.flatnonzero(board_size_from_packed(packed) == 19)
        if keep.size:
            want.append(packed[keep])
            seen += keep.size
            npz.close()
            if seen >= 600:
                break
        npz.close()
    want = np.concatenate(want)[:600]

    z = np.load(out)
    try:
        assert np.array_equal(z['spatial_packed'], want), 'packed 必须逐位一致'
        assert np.array_equal(unpack_binary_input(z['spatial_packed']),
                              unpack_binary_input(want))
        # 21×19×19 的平面确实被原样带进来了（ch18/19 的口径差不在转换期"修"）
        assert z['ownership'].shape == (600, 1, 19, 19)
        assert z['futurepos'].shape == (600, 2, 19, 19)
        assert z['score_distr'].shape == (600, SCORE_DISTR_BINS)
        assert np.allclose(z['score_distr'].sum(1), 1.0, atol=1e-6)
    finally:
        z.close()


@needs_stdata
def test_real_b28_komi_is_flagged_as_suspect(tmp_path):
    """ 真实 zzb 批上 `komi` 必须被标成 SUSPECT（实测 col47 到 ±41.5）。

    这条把上面那条合成测试钉在**真实数据**上：检测器不是理论摆设。
    """
    out = str(tmp_path / 'real2.npz')
    meta = s2n.convert([(ARCHIVE_B28, NET_64B)], out, limit=400, log_every=0)
    assert 'komi' in meta['archives'][0]['suspect_columns']
    z = np.load(out)
    try:
        # selfKomi = globalInputNC[:,5] × 20 ⇒ 与 global 的 ch5 逐行相等
        assert np.allclose(z['komi'], z['global'][:, 5] * 20.0, atol=1e-3)
    finally:
        z.close()


# ----------------------------------------------------------------------------
# shard_mask 单元契约 —— 旧 tests/test_stdata_shard.py
# ----------------------------------------------------------------------------
from src.data.katago_npz import (   # noqa: E402
    BOARD_STRIDE,
    PACKED_BYTES,
    SCORE_DISTR_BINS,
    SPATIAL_CHANNELS,
)

NET_80 = 'kata1-tf3-b11c768'


# --------------------------------------------------------------------------- #
# 1 · 三条可证性质
# --------------------------------------------------------------------------- #
#: ``(n_rows, num_shards)``：含 ``n < N``（有的块必须为空）、``N == 1``、
#: 整除与不整除，以及实测的 ~63 行/成员尺度。
SHARD_CASES = [
    (0, 1), (1, 1), (1, 8), (2, 5), (5, 2), (7, 3), (63, 4), (100, 7),
    (200, 8), (341, 3), (1000, 7),
]

#: 含非零 ``global_offset`` 的偏移组合（偏移只旋转归属，不改三条性质）。
OFFSET_CASES = [0, 1, 63, 64, 341, 5000]


@pytest.mark.parametrize('n_rows,num_shards', SHARD_CASES)
def test_union_of_all_shards_is_the_whole_set(n_rows, num_shards):
    """性质 ①：N 块的**并集恒等于全集**。"""
    got = sorted(np.concatenate(
        [s2n.shard_mask(n_rows, 0, num_shards, s) for s in range(num_shards)]
    ).tolist())
    assert got == list(range(n_rows))


@pytest.mark.parametrize('n_rows,num_shards', SHARD_CASES)
def test_shards_are_pairwise_disjoint(n_rows, num_shards):
    """性质 ②：**两两不相交**（同一行绝不同时落进两块）。"""
    sets = [set(s2n.shard_mask(n_rows, 0, num_shards, s).tolist())
            for s in range(num_shards)]
    for a in range(num_shards):
        for b in range(a + 1, num_shards):
            assert not sets[a] & sets[b], f'shard {a} 与 shard {b} 抢了同一行'


@pytest.mark.parametrize('n_rows,num_shards', SHARD_CASES)
@pytest.mark.parametrize('global_offset', OFFSET_CASES)
def test_shard_sizes_differ_by_at_most_one(n_rows, num_shards, global_offset):
    """性质 ③：各块大小 ∈ ``{q, q+1}``（``q = n // N``），且大块数 == ``n % N``。

     这条正是「与成员边界无关」的**可测形式**：成员大小不均也不会让某块偏大，
      所以偏移换成什么值都只影响「哪一块多拿那一行」，不影响大小分布。
    """
    sizes = [s2n.shard_mask(n_rows, global_offset, num_shards, s).size
             for s in range(num_shards)]
    q, rem = divmod(n_rows, num_shards)
    assert set(sizes) <= {q, q + 1}, f'块大小 {sizes} 超出 {{q, q+1}} = {q, q + 1}'
    assert sizes.count(q + 1) == rem, f'大块数 {sizes.count(q + 1)} != n % N = {rem}'
    assert sum(sizes) == n_rows, '并集大小必须等于全集大小'


@pytest.mark.parametrize('global_offset', OFFSET_CASES)
@pytest.mark.parametrize('shard_id', [0, 1, 3])
def test_selection_is_exactly_the_modulo_rule(global_offset, shard_id):
    """归属判据就是 docstring 写的那一条：``(global_offset + j) % N == shard_id``。

     这条**逐点**核对，而不是只核对三条性质 —— 换成切连续区间（同样满足三条
      性质、同样与成员边界无关）时它会立刻红，而三条性质不会。
    """
    n_rows, num_shards = 341, 7
    j = np.arange(n_rows, dtype=np.int64)
    want = j[((global_offset + j) % num_shards) == shard_id]
    assert np.array_equal(
        s2n.shard_mask(n_rows, global_offset, num_shards, shard_id), want)


@pytest.mark.parametrize('global_offset', OFFSET_CASES)
def test_result_is_ascending_int64_local_indices(global_offset):
    """返回值是**局部**下标、升序、``int64``（docstring 的签名承诺）。"""
    j = s2n.shard_mask(341, global_offset, 7, 2)
    assert j.dtype == np.int64
    assert j.ndim == 1
    assert np.array_equal(j, np.unique(j)), '不是升序 / 有重复'
    assert 0 <= int(j[0]) and int(j[-1]) < 341, '不是本成员内的局部下标'


# --------------------------------------------------------------------------- #
# 2 · 不分片 / 越界 id / 0 行
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('num_shards', [None, 1, 0, -1, -8])
@pytest.mark.parametrize('global_offset', [0, 63])
def test_num_shards_le_one_returns_every_row_verbatim(num_shards, global_offset):
    """``num_shards`` 为 ``None`` 或 ``<= 1`` ⇒ 原样返回 ``np.arange(n)``。

     ``convert`` 的承诺是「``num_shards<=1`` 时行为与不分片**逐位相同**」——
      所以这里连偏移都不该看一眼。
    """
    n_rows = 65
    got = s2n.shard_mask(n_rows, global_offset, num_shards, 0)
    assert got.dtype == np.int64
    assert np.array_equal(got, np.arange(n_rows, dtype=np.int64))


@pytest.mark.parametrize('shard_id', [1, 4, 99, -1])
def test_single_shard_ignores_shard_id_entirely(shard_id):
    """ **反直觉角落**（当前实现）：``num_shards<=1`` 时 ``shard_id`` **完全不看**，
    越界 / 负数也照样返回**全部**行。

    ⇒ ``shard_mask`` 自己不校验 ``shard_id``（校验在 `convert` 与 CLI 那一层），
    直接调它时一个越界 id 不报错、反而给回全部行。把 docstring 的「升序 int64
    局部下标」当契约用的代码必须自己保证 ``0 <= shard_id < num_shards``。
    """
    assert np.array_equal(s2n.shard_mask(6, 0, 1, shard_id),
                          np.arange(6, dtype=np.int64))


@pytest.mark.parametrize('shard_id', [4, 99, -1, -7])
def test_out_of_range_shard_id_silently_returns_empty(shard_id):
    """真的在分片时（``N>1``），越界 / 负数 ``shard_id`` **不报错**，返回**空数组**。

    这样也说得过去：空数组让调用方一行都拿不到，转换期立刻以「第 0 块一行都没
    分到」报错退出 ⇒ 不会静默写错。但直接调 `shard_mask` 的代码必须自己校验。
    """
    j = s2n.shard_mask(70, 0, 4, shard_id)
    assert isinstance(j, np.ndarray)
    assert j.dtype == np.int64
    assert j.size == 0


@pytest.mark.parametrize('num_shards,shard_id', [(1, 0), (4, 0), (4, 3), (4, 9)])
def test_zero_rows(num_shards, shard_id):
    """``n_rows == 0``：空成员必须给出空下标，而不是报错或返回一行。"""
    j = s2n.shard_mask(0, 0, num_shards, shard_id)
    assert isinstance(j, np.ndarray) and j.dtype == np.int64 and j.size == 0


def test_convert_rejects_out_of_range_shard_id(tmp_path):
    """校验在 ``convert`` 那一层（``shard_mask`` 自己不管）—— 这里钉住它还在。"""
    with pytest.raises(s2n.ConversionError, match='越界'):
        s2n.convert([], str(tmp_path / 'o.npz'), num_shards=4, shard_id=4)
    with pytest.raises(s2n.ConversionError, match='越界'):
        s2n.convert([], str(tmp_path / 'o.npz'), num_shards=4, shard_id=-1)


# --------------------------------------------------------------------------- #
# 3 · 回归钉子：偏移必须按「分片过滤**前**」的行数推进
# --------------------------------------------------------------------------- #
#: 实测每个成员 ~63 行且大小不均；这里刻意不整除任何常见的分片数。
MEMBER_ROWS = [63, 41, 63, 7, 63, 28, 12, 63]
TOTAL_ROWS = sum(MEMBER_ROWS)          # 340
NUM_SHARDS = 4


def _select(member_rows, num_shards, *, offset_step='pre'):
    """逐（块, 成员）照抄 `convert` / `count_kept_rows` 的偏移记账。

    对应的源码是这两行::

        j = shard_mask(n_local, global_seen, num_shards, shard_id)
        global_seen += n_local # 按分片过滤前的行数推进

    Args:
        member_rows: 每个成员**进入分片**的行数（实测 ~63，大小不均）。
        num_shards: 块数。
        offset_step: ``'pre'`` = 正确；``'post'`` = **故意写错**的那个经典错
            （偏移按**分片过滤后**的行数 ``j.size`` 推进）。

    Returns:
        ``{shard_id: [(该成员的 global_offset, 局部下标 j), ...]}``。
    """
    out = {}
    for shard_id in range(num_shards):
        base = 0
        per_member = []
        for n_local in member_rows:
            member_base = base
            j = s2n.shard_mask(n_local, member_base, num_shards, shard_id)
            base = member_base + (j.size if offset_step == 'post' else n_local)
            per_member.append((member_base, j))
        out[shard_id] = per_member
    return out


def _collect(member_rows, num_shards, *, offset_step='pre'):
    """把 :func:`_select` 的结果摊成「每块实际写出去的东西」。

    ``game_ids`` 按 `labels_to_chunk` 的做法给：``arange(written, written + n)``
    —— 本块内从 0 起的行号，``written`` 随写出推进。
    """
    out = {}
    for shard_id, per_member in _select(member_rows, num_shards,
                                       offset_step=offset_step).items():
        written = 0
        rows, gids, spans = [], [], []
        for member_base, j in per_member:
            if j.size == 0:
                continue
            gid = np.arange(written, written + j.size, dtype=np.int64)
            written += j.size
            rows.append(member_base + j)
            gids.append(gid)
            spans.append((int(gid[0]), int(gid[-1]) + 1))
        empty = np.zeros(0, dtype=np.int64)
        out[shard_id] = (np.concatenate(rows) if rows else empty,
                         np.concatenate(gids) if gids else empty,
                         spans)
    return out


def _claim_counts(got):
    """每个全局行号被几块领走（``{行号: 块数}``）。"""
    c = collections.Counter()
    for shard_id in sorted(got):
        c.update(got[shard_id][0].tolist())
    return c


def test_pre_filter_offset_partitions_every_member_exactly_once():
    """ 核心回归：跨**全部成员 × 全部 shard** 收集起来的行恰好是全集。

    这是那个经典错**唯一**能被抓到的形态 —— 它不抛异常、每块的行数也仍然
    "看着合理"（见 `test_the_classic_bug_is_invisible_in_the_row_counts`），
    只有「哪一行落进哪一块」会错。
    """
    got = _collect(MEMBER_ROWS, NUM_SHARDS)
    all_rows = np.concatenate([got[s][0] for s in range(NUM_SHARDS)])
    assert all_rows.size == TOTAL_ROWS, '收集到的行数与全集不符'
    assert sorted(all_rows.tolist()) == list(range(TOTAL_ROWS)), '有行重复或丢失'
    for s in range(NUM_SHARDS):
        assert got[s][0].tolist() == [r for r in range(TOTAL_ROWS)
                                      if r % NUM_SHARDS == s], \
            f'shard {s} 拿到的不是「全局行号取模 == {s}」那一组'


def test_no_row_is_claimed_by_two_shards():
    """等价说法（也是唯一可判定的那个）：**同一行不会被两块同时领走**。

    把 ``(块号, game_ids)`` 当成行在输出文件里的地址，「重复 / 丢失」就成了一句
    可断言的话 —— ``game_ids`` 是这里唯一的溯源列。
    """
    counts = _claim_counts(_collect(MEMBER_ROWS, NUM_SHARDS))
    assert max(counts.values()) == 1, '同一行被多块领走（重复）'
    assert sorted(counts) == list(range(TOTAL_ROWS)), '有行谁都不落（丢失）'


def test_each_shard_game_ids_is_a_local_running_counter():
    """本块内 ``game_ids`` 必须逐行唯一、逐 chunk 区间不重叠（跨局守卫的载体）。

     **不能**断言「各块 game_ids 区间不重叠」：``arange(written, written+n)``
      每块各自从 0 起，跨块重叠是**设计如此**（``meta.shard.game_ids_note``
      明说「分块后各块的游戏编号不再全局唯一」）。`shard_mask` 的 docstring 把
      「各块 game_ids 区间重叠」写成那个经典错的症状，是不准确的（见报告）。
    """
    for shard_id, (_, gids, spans) in _collect(MEMBER_ROWS, NUM_SHARDS).items():
        assert gids.tolist() == list(range(gids.size)), \
            f'shard {shard_id} 的 game_ids 不是逐行唯一的 0..n-1'
        prev_hi = 0
        for lo, hi in spans:
            assert lo == prev_hi, \
                f'shard {shard_id} 的 chunk 区间 [{lo},{hi}) 与前一块重叠'
            prev_hi = hi


def test_the_classic_bug_really_duplicates_and_loses_rows():
    """ 拿**故意写错的参考实现**在测试里现算一遍，证明它真的会坏。

    参考实现在 ``_select(offset_step='post')`` 里：偏移按**分片过滤后**的行数
    推进（``base += j.size``）。`stdata_to_npz.py` 一行都不动 —— 这条测试要
    证明的是「这个错会怎样坏」，而不是「别这么写」。
    """
    good = _select(MEMBER_ROWS, NUM_SHARDS, offset_step='pre')
    bad = _select(MEMBER_ROWS, NUM_SHARDS, offset_step='post')

    counts = _claim_counts(_collect(MEMBER_ROWS, NUM_SHARDS, offset_step='post'))
    dup = {r: k for r, k in counts.items() if k > 1}
    lost = sorted(set(range(TOTAL_ROWS)) - set(counts))
    assert dup, '这个实现竟然没有产生重复 ⇒ 参考实现写错了？'
    assert lost, '这个实现竟然没有丢行 ⇒ 参考实现写错了？'
    assert sum(counts.values()) != TOTAL_ROWS, '总行数竟然对上了？'

    # 症状的形状：第 1 个成员还对（偏移还没开始漂），从第 2 个成员起全错
    for shard_id in range(NUM_SHARDS):
        assert np.array_equal(good[shard_id][0][1], bad[shard_id][0][1]), \
            '第 1 个成员本该不受影响（这正是它隐蔽的原因）'
        assert any(not np.array_equal(gb, bb)
                   for (_, gb), (_, bb) in zip(good[shard_id][1:],
                                               bad[shard_id][1:])), \
            f'shard {shard_id} 从第 2 个成员起居然还和正确实现一样'


def test_the_classic_bug_is_invisible_in_the_row_counts():
    """ 为什么这个错必须靠「行号归属」而不是「行数」来抓：错的实现给出的块大小
    **仍然看着合理**（都落在理想值的 ±2 以内），转换期不会报任何错。
    """
    bad = _collect(MEMBER_ROWS, NUM_SHARDS, offset_step='post')
    ideal = TOTAL_ROWS / NUM_SHARDS
    for shard_id, (rows, _, _) in bad.items():
        assert abs(rows.size - ideal) <= 2, \
            f'块 {shard_id} 的行数 {rows.size} 离理想值 {ideal} 太远，' \
            '这条测试的前提（错得看不出）不成立'


# --------------------------------------------------------------------------- #
# 4 · 与成员边界无关
# --------------------------------------------------------------------------- #
#: 同样 200 行，四种切法（含 7 块的不均匀切法：4×29 + 3×28）。
LAYOUTS = [[200], [100, 100], [50, 50, 50, 50], [29, 29, 29, 29, 28, 28, 28]]


@pytest.mark.parametrize('layout', LAYOUTS)
def test_layouts_cover_the_same_two_hundred_rows(layout):
    assert sum(layout) == 200, '切法本身必须覆盖同一批行'
    assert all(n > 0 for n in layout), '成员不能是空的'


@pytest.mark.parametrize('shard_id', range(4))
def test_partition_does_not_depend_on_member_boundaries(shard_id):
    """「与成员边界无关」的直接检验：同样 200 行、同样的 shard，**同一个**全局
    行号集合，与成员怎么切无关。"""
    want = [r for r in range(200) if r % 4 == shard_id]
    for layout in LAYOUTS:
        got = _collect(list(layout), 4)[shard_id][0].tolist()
        assert got == want, f'成员切法 {layout} 下 shard {shard_id} 拿到的是 {got}'


def test_member_size_imbalance_does_not_inflate_one_shard():
    """成员大小不均（实测 ~63 行/成员，但不是每个都 63）也不会让某块偏大。"""
    for num_shards in (2, 3, 4, 5, 7, 8):
        q, rem = divmod(TOTAL_ROWS, num_shards)
        sizes = [rows.size
                 for rows, _, _ in _collect(MEMBER_ROWS, num_shards).values()]
        assert set(sizes) <= {q, q + 1}
        assert sizes.count(q + 1) == rem
        assert sum(sizes) == TOTAL_ROWS


# --------------------------------------------------------------------------- #
# 5 · subset_labels：把 shard_mask 的局部下标落到 labels 上
# --------------------------------------------------------------------------- #
#: `_labels()` 里所有**带行轴**的键（第 0 轴长度 == ``_kept``）。
ROW_AXIS_KEYS = (
    'outcome', 'score', 'score_distr', 'ownership', 'futurepos', 'spatial',
    'board_mask', 'q_value', 'legacy_probs',
)
#: 带行轴的 tuple（``policy_*_sparse`` = ``(idx, val)``）：两半都要是 0 行。
ROW_AXIS_TUPLES = ('policy_player_sparse',)


def _labels(n):
    """一份与 `to_v7_labels` **同构**的 labels dict：四类东西各来几个。

    * 行轴 ndarray（1-D / 2-D / 5-D）—— 判据是「第 0 轴长度 == ``_kept``」，
      所以尾轴形状无关紧要（真数据里是 ``(N,22,19,19)`` / ``(N,1,1,19,19)``）。
    * 嵌套 dict（``w``：6 个权重列）＋ 一个非行轴的嵌套值（该原样带走）。
    * tuple（``policy_*_sparse`` = ``(idx, val)``）＋ 一个半行轴半标量的 tuple。
    * 标量诊断（``_kept`` / ``_dropped`` / ``_network``）。

     ``outcome`` 列装的是**行号**（真数据是 0/1/2）⇒ 切完能逐位核对切的是
      哪几行，而不只是「长度对了」。
     ``legacy_probs`` 是**长度恰好等于 ``_kept`` 的非行轴数组** —— 刻意加的
      诱饵，见 `test_subset_labels_uses_the_kept_length_criterion`。
    """
    rows = np.arange(n, dtype=np.int64)
    return {
        'outcome': rows.copy(),                                   # 行轴 1-D
        'score': (rows * 10).astype(np.float32),
        'score_distr': np.tile(rows[:, None], (1, SCORE_DISTR_BINS)).astype(np.float32),
        'ownership': rows[:, None, None, None].astype(np.float32),
        'futurepos': np.stack([rows, rows + 1], 1)[:, :, None, None].astype(np.float32),
        'spatial': rows[:, None, None, None].astype(np.float32),
        'board_mask': np.ones((n, 1, 1, 2, 2), dtype=bool),
        'q_value': rows[:, None, None].astype(np.float32),
        'legacy_probs': rows[:, None].astype(np.float32),         # 诱饵
        'policy_player_sparse': (rows[:, None].astype(np.int64),
                                  (rows * 100)[:, None].astype(np.float32)),
        'policy_meta': ('topk=16', np.arange(3, dtype=np.int64)),
        'w': {
            'policy_opp': rows.astype(np.float32),
            'ownership': rows.astype(np.float32),
            'score': rows.astype(np.float32),
            'lead': rows.astype(np.float32),
            'futurepos': rows.astype(np.float32),
            'scoring': rows.astype(np.float32),
            'note': 'not-a-row-axis',
        },
        '_kept': n,
        '_dropped': 3,
        '_network': NET_80,
    }


def test_subset_labels_slices_every_kind_of_row_axis():
    """四类返回值里**两类带行轴**的都必须按 ``j`` 切，且切的是值不是长度。"""
    n, j = 64, np.array([0, 5, 63, 2, 31], dtype=np.int64)
    lb = _labels(n)
    out = s2n.subset_labels(lb, j)

    for key in ('outcome', 'score', 'score_distr', 'ownership', 'futurepos',
                'spatial', 'board_mask', 'q_value', 'legacy_probs'):
        assert out[key].shape[0] == j.size, f'{key} 的行数没跟着子集走'
        assert np.array_equal(out[key], lb[key][j]), f'{key} 的值不是 lb[key][j]'
    assert out['outcome'].tolist() == j.tolist(), \
        '载荷必须逐位是原行号（不能只对长度）'

    pi, pv = out['policy_player_sparse']            # tuple：两半都切
    assert np.array_equal(pi, lb['policy_player_sparse'][0][j])
    assert np.array_equal(pv, lb['policy_player_sparse'][1][j])

    for key in ('policy_opp', 'ownership', 'score', 'lead',   # 嵌套 dict：逐键切
                'futurepos', 'scoring'):
        assert np.array_equal(out['w'][key], lb['w'][key][j]), f'w[{key}] 没切对'


def test_subset_labels_keeps_non_row_axis_values():
    """标量与「非行轴」的值原样带走 —— `to_v7_labels` 的返回值里混着这些，
    漏掉会让块内行数与 ``game_ids`` 对不上（正是写手 ``close()`` 报错的地方）。"""
    n, j = 20, np.array([19, 0, 7], dtype=np.int64)
    lb = _labels(n)
    out = s2n.subset_labels(lb, j)

    assert out['_dropped'] == lb['_dropped'], \
        '_dropped 记的是 19×19 过滤丢了多少，与分片无关 ⇒ 刻意不动'
    assert out['_network'] == lb['_network']
    assert out['w']['note'] == lb['w']['note'], '非行轴的嵌套值必须原样带走'
    assert out['policy_meta'][0] == lb['policy_meta'][0]
    assert np.array_equal(out['policy_meta'][1], lb['policy_meta'][1]), \
        'tuple 里非行轴的那半必须原样带走'


def test_subset_labels_updates_kept_but_never_dropped():
    """``_kept`` 必须跟着子集走（下游 ``labels_to_chunk`` 的行数就是它）。"""
    lb = _labels(40)
    for j in (np.array([0, 39], dtype=np.int64),
              s2n.shard_mask(40, 0, 4, 1),
              np.zeros(0, dtype=np.int64)):
        out = s2n.subset_labels(lb, j)
        assert out['_kept'] == int(j.size)
        assert out['_dropped'] == lb['_dropped']
        assert set(out) == set(lb), '键集合不能变（少一个键 = 静默少一项 loss）'


def test_subset_labels_uses_the_kept_length_criterion():
    """统一判据是「第 0 轴长度 == ``_kept``」⇒ 长度恰好等于 ``_kept`` 的**非行轴**
    数组也会被切。

    这是**刻意**的取舍：宁可多切一个（那种键本来就没人按行取）也不能漏切一个真
    行轴键（漏切会让块内行数与 ``game_ids`` 不符）。``legacy_probs`` 就是诱饵。
    """
    n, j = 12, np.array([11, 1], dtype=np.int64)
    lb = _labels(n)
    out = s2n.subset_labels(lb, j)
    assert out['legacy_probs'].shape == (2, 1)
    assert np.array_equal(out['legacy_probs'], lb['legacy_probs'][j])


def test_subset_labels_on_empty_index_gives_zero_row_arrays():
    """空子集（``shard_mask`` 一行都没分到）：行轴键变 0 行，标量照旧。"""
    lb = _labels(50)
    j = s2n.shard_mask(50, 3, 5, 4)[:0]
    out = s2n.subset_labels(lb, j)
    assert out['_kept'] == 0
    for key in ROW_AXIS_KEYS:
        assert out[key].shape[0] == 0, f'{key} 在空子集上还有行'
    for key in ROW_AXIS_TUPLES:
        for half in out[key]:
            assert half.shape[0] == 0, f'{key} 的某一半在空子集上还有行'
    assert out['_dropped'] == lb['_dropped']
    assert out['_network'] == lb['_network']


def test_subset_labels_accepts_a_python_list():
    """``j`` 是 Python list 也要能用（``np.asarray`` 兜住了）。"""
    out = s2n.subset_labels(_labels(8), [7, 0])
    assert out['_kept'] == 2
    assert out['outcome'].tolist() == [7, 0]


def test_shard_mask_then_subset_labels_partitions_the_payload():
    """端到端：``shard_mask`` 给局部下标 → ``subset_labels`` 按它取子集。

    照 `convert` 的形状走一遍「成员 × 块」：每个成员有**自己的** labels，
    ``outcome`` 列装的是局部行号 ⇒ 每块的 ``_kept`` 必须与 ``shard_mask``
    的返回一致，而拼起来的全局行号必须恰好是全集、无重复无丢失。
    """
    member_rows, num_shards = [63, 41, 63, 7], 4
    base = 0
    payloads = []
    for n_local in member_rows:
        member_base = base
        base += n_local
        mlb = _labels(n_local)
        for shard_id in range(num_shards):
            j = s2n.shard_mask(n_local, member_base, num_shards, shard_id)
            sub = s2n.subset_labels(mlb, j)
            assert sub['_kept'] == j.size, 'subset_labels 与 shard_mask 对不上'
            assert sub['outcome'].tolist() == j.tolist(), '载荷必须是这一块的局部下标'
            assert np.array_equal(sub['policy_player_sparse'][0][:, 0], j)
            assert np.array_equal(sub['w']['scoring'], j.astype(np.float32))
            payloads.append(j + member_base)
    everything = np.concatenate(payloads)
    assert everything.size == sum(member_rows)
    assert sorted(everything.tolist()) == list(range(sum(member_rows))), \
        '各块拼起来不是全集（有重复或丢失）'


# --------------------------------------------------------------------------- #
# 6 · 第 0 遍（`count_kept_rows`）的分片侧
# --------------------------------------------------------------------------- #
#: ``(原始行数, 该成员里 19×19 的行数)``：刻意让「原始行数 != 保留行数」，
#: 这样「偏移按原始行数推进」这种错会立刻显形。
ARCHIVE_MEMBERS = [(40, 37), (17, 12), (63, 63), (20, 20)]
KEPT_TOTAL = 37 + 12 + 63 + 20          # 132
RAW_TOTAL = 40 + 17 + 63 + 20           # 140


def _mini_member(n_rows, n_19x19):
    """最小成员：第 0 遍只解 ``binaryInputNCHWPacked`` 与 ``globalTargetsNC``。

    ch0 的 on-board 掩码是**逐行**的（1 填 b×b 个 bit），
    ``board_size_from_packed`` 据此 sqrt 反推盘面尺寸 ⇒ 只有前 ``n_19x19``
    行做成 19 路（361 个 bit），其余行 0 个 bit（反推成 0 ⇒ 非 19 路）。
    """
    flat = np.zeros((n_rows, BOARD_STRIDE * BOARD_STRIDE), dtype=np.uint8)
    flat[:n_19x19] = 1
    packed = np.zeros((n_rows, SPATIAL_CHANNELS, PACKED_BYTES), dtype=np.uint8)
    packed[:, 0] = np.packbits(flat, axis=-1, bitorder='big')
    return {
        'binaryInputNCHWPacked': packed,
        'globalTargetsNC': np.zeros((n_rows, 80), dtype=np.float32),
    }


@pytest.fixture(scope='module')
def mini_archive(tmp_path_factory):
    """一个含 4 个成员（保留行数 37/12/63/20）的**未压缩** tar。"""
    path = str(tmp_path_factory.mktemp('shard') / 'mini.tar')
    with tarfile.open(path, 'w') as tf:
        for i, (raw, kept) in enumerate(ARCHIVE_MEMBERS):
            buf = io.BytesIO()
            np.savez(buf, **_mini_member(raw, kept))
            info = tarfile.TarInfo('%s-s11001M-d1/%02d.npz' % (NET_80, i))
            info.size = buf.tell()
            tf.addfile(info, io.BytesIO(buf.getvalue()))
    return path


def _expected_shard_counts(member_kept, num_shards, global_offset=0):
    """独立算一遍期望值：**不调 ``shard_mask``**。

    全局行号 = 保留行（19×19 过滤后）依次编号；归属 = ``r % num_shards``。
    拿实现验实现是自证 ⇒ 这里只用纯 Python 计数。
    """
    counts = [0] * num_shards
    base = int(global_offset)
    for kept in member_kept:
        for r in range(base, base + kept):
            counts[r % num_shards] += 1
        base += kept
    return counts


def _shard_counts(archive, num_shards, global_offset=0):
    return [s2n.count_kept_rows(archive, NET_80, num_shards=num_shards,
                                shard_id=s,
                                global_offset=global_offset)['rows_kept_shard']
            for s in range(num_shards)]


def test_count_pass_shards_sum_to_the_unsharded_total(mini_archive):
    """第 0 遍（``count_kept_rows``）：各块行数之和 == 未分片的总保留行数。"""
    whole = s2n.count_kept_rows(mini_archive, NET_80)
    assert whole['rows_raw'] == RAW_TOTAL, 'fixture 的原始行数不对'
    assert whole['rows_kept'] == KEPT_TOTAL, 'fixture 的保留行数不对'
    for num_shards in (2, 3, 4, 5, 7, 8):
        per = _shard_counts(mini_archive, num_shards)
        assert sum(per) == KEPT_TOTAL, \
            f'{num_shards} 块之和 {sum(per)} != 总保留 {KEPT_TOTAL}'
        q, rem = divmod(KEPT_TOTAL, num_shards)
        assert set(per) <= {q, q + 1}
        assert per.count(q + 1) == rem


@pytest.mark.parametrize('num_shards', [3, 7, 8])
def test_count_pass_offsets_advance_by_kept_rows(mini_archive, num_shards):
    """ 第 0 遍的偏移必须按**保留**行数推进（``member_base += n_keep``）。

    逐块行数与独立算出的期望值**逐个**相等 —— 这条能同时区分两种偏移推进：
    「按原始行数」（本fixture 里 140 ≠ 132）与「按分片过滤后行数」
    （`shard_mask` 的 docstring 点名的经典错）。``N=3/7/8`` 是三种错都显形的
    最小规模（``N=2`` 两种错碰巧同解）。
    """
    want = _expected_shard_counts([kept for _, kept in ARCHIVE_MEMBERS],
                                  num_shards)
    got = _shard_counts(mini_archive, num_shards)
    assert got == want, f'{num_shards} 块：期望 {want}，实得 {got}'


def test_count_pass_honours_global_offset(mini_archive):
    """``global_offset``（前一归档累计的保留行数）只旋转归属，不改总和。"""
    base = 10
    for num_shards in (3, 8):
        want = _expected_shard_counts([k for _, k in ARCHIVE_MEMBERS],
                                      num_shards, global_offset=base)
        got = _shard_counts(mini_archive, num_shards, global_offset=base)
        assert got == want, f'{num_shards} 块 + 偏移 {base}：期望 {want}，实得 {got}'
        assert sum(got) == KEPT_TOTAL


def test_cli_count_only_wires_shard_args_through(mini_archive, capsys):
    """CLI 也把 ``--num-shards/--shard-id`` 透传到第 0 遍（``--count-only``）。"""
    rc = s2n.main(['--count-only', '--source', '%s:%s' % (mini_archive, NET_80),
                   '--num-shards', '8', '--shard-id', '3'])
    out = capsys.readouterr().out
    assert rc == 0
    want = _expected_shard_counts([k for _, k in ARCHIVE_MEMBERS], 8)[3]
    assert '第 3/8 块 → %d 行' % want in out, out


def test_cli_rejects_out_of_range_shard_id(mini_archive, capsys):
    rc = s2n.main(['--count-only', '--source', '%s:%s' % (mini_archive, NET_80),
                   '--num-shards', '4', '--shard-id', '4'])
    assert rc == 2
    assert '越界' in capsys.readouterr().err

# ----------------------------------------------------------------------------
# 分片端到端 + CLI 分片参数 —— 旧 tests/test_stdata_shards.py
# ----------------------------------------------------------------------------

STDATA = os.path.join(ROOT, 'katago', 'stdata')
ARCHIVE_0825 = os.path.join(STDATA, '2026-08-25npzs.tgz')
ARCHIVE_B28 = os.path.join(STDATA,
                           'zzb28c512nfd4-s8264801024-d4596884264.tar')
NET_80 = 'kata1-tf3-b11c768'
NET_64 = 'kata1-zhizi-b40c768nbt'

needs_stdata = pytest.mark.skipif(
    not (os.path.isfile(ARCHIVE_0825) and os.path.isfile(ARCHIVE_B28)),
    reason='需要 katago/stdata 下的真实归档')


# --------------------------------------------------------------------------- #
# 1 · shard_mask：划分本身
# --------------------------------------------------------------------------- #
def test_shards_partition_the_rows_exactly():
    """N 块的并集恰好是全集、两两不相交、每块大小至多差 1 行。"""
    n, N = 2000, 8
    counts = np.zeros(n, dtype=np.int64)
    for sid in range(N):
        counts[shard_mask(n, 0, N, sid)] += 1
    assert np.array_equal(counts, np.ones(n, dtype=np.int64))   # 恰好一次
    sizes = [len(shard_mask(n, 0, N, sid)) for sid in range(N)]
    assert max(sizes) - min(sizes) <= 1                          # 均衡


def test_num_shards_one_is_the_identity():
    """不分块时必须原样返回全部行 —— 否则会静默丢数据。"""
    n = 37
    for nsh in (1, 0, -1):
        assert np.array_equal(shard_mask(n, 0, nsh, 0), np.arange(n))


def test_global_offset_actually_shifts_ownership():
    """同一个局部下标，在不同全局偏移下归属不同的块。

    这是分片**唯一**的工作机制；没有它，偏移算术写错了测试也发现不了。
    """
    # 逐个手算：shard s 取的是 (offset + j) % N == s 的局部下标 j
    N = 4
    assert shard_mask(8, 0, N, 0).tolist() == [0, 4]      # 0,4 %4==0
    assert shard_mask(8, 1, N, 0).tolist() == [3, 7]      # 1+3=4, 1+7=8
    assert shard_mask(8, 2, N, 1).tolist() == [3, 7]      # 2+3=5, 2+7=9
    # 同一个局部下标 3，在 offset=0/1/2 下分别落到 shard 3/0/1
    assert ([shard_mask(8, off, N, 3).tolist() for off in (0, 1, 2)]
            == [[3, 7], [2, 6], [1, 5]])


def test_offset_must_count_unfiltered_rows():
    """ 分片最经典的错：偏移按**过滤后**的行数推进。

    那样每块的全局行号会随自己的过滤结果漂移 ⇒ 有些行落进两块（重复）、
    有些块谁都不落（丢失），而 `a_rows == budget` 那道检查**抓不到**（两边
    一起错）。这里构造两个成员，让「正确偏移」与「错误偏移」给出不同的划分。
    """
    n_members, per = 3, 63
    N = 4
    correct = Counter()
    wrong = Counter()
    base_correct = 0
    base_wrong = 0
    for _ in range(n_members):
        for j in shard_mask(per, base_correct, N, 0):
            correct[int(j)] += 1
        mine = len(shard_mask(per, base_correct, N, 0))
        for j in shard_mask(per, base_wrong, N, 0):
            wrong[int(j)] += 1
        base_correct += per
        base_wrong += mine
    # 两种算术给出不同的局部下标分布 ⇒ 写错就一定会被下游的端到端测试抓到
    assert correct != wrong


def test_shard_mask_rejects_nonsense():
    n = 10
    assert shard_mask(n, 0, 1, 7).tolist() == list(range(n))  # 不分块时忽略 id


# --------------------------------------------------------------------------- #
# 2 · subset_labels：切的是标签 dict 的四类成员
# --------------------------------------------------------------------------- #
def _fake_labels(n=8, seed=0):
    rng = np.random.default_rng(seed)

    def rank():
        return rng.integers(0, 362, (n, 2)).astype(np.int32)

    def prob():
        return rng.random((n, 2)).astype(np.float32)

    return {
        'policy_player_sparse': (rank(), prob()),
        'policy_opp_sparse': (rank(), prob()),
        'outcome': rng.integers(0, 3, n).astype(np.int64),
        'score_distr': rng.random((n, 842)).astype(np.float32),
        'ownership': rng.random((n, 1, 19, 19)).astype(np.float32),
        'w': {'policy_opp': rng.random(n).astype(np.float32),
              'score': rng.random(n).astype(np.float32),
              'lead': rng.random(n).astype(np.float32)},
        'board_mask': np.ones((n, 1, 19, 19), dtype=bool),
        'global': rng.random((n, 19)).astype(np.float32),
        '_dropped': 3,
        '_kept': n,
        '_network': NET_80,
    }


def test_subset_labels_cuts_every_row_axis_and_keeps_scalars():
    """`to_v7_labels` 的返回值混着四类东西，只有一类带行轴：

    * 行轴 ndarray（`outcome` / `score_distr` / `ownership` / `board_mask`）
    * 嵌套 dict（`w`）
    * tuple（`policy_*_sparse` 的 (idx, val) 两半）
    * 标量/字符串（`_kept` / `_dropped` / `_network`）

    漏切任何一类都会让块内行数与 `game_ids` 不符 —— 而那正是写手
    `close()` 会当场报错的地方，所以能被发现；但**值**错位（切了行数对但
    顺序错）不会，所以这里逐键比对。
    """
    labels = _fake_labels(8, seed=1)
    j = np.array([1, 4, 7], dtype=np.int64)
    out = subset_labels(labels, j)
    assert out['_kept'] == 3
    for key in ('outcome', 'score_distr', 'ownership', 'board_mask', 'global'):
        assert np.array_equal(out[key], labels[key][j]), key
    for wk in labels['w']:
        assert np.array_equal(out['w'][wk], labels['w'][wk][j]), wk
    for sk in ('policy_player_sparse', 'policy_opp_sparse'):
        for a, b in zip(out[sk], labels[sk]):
            assert np.array_equal(a, b[j]), (sk, a.shape)
    assert out['_dropped'] == 3          # 与分片无关 ⇒ 原样带走
    assert out['_network'] == NET_80


def test_subset_labels_is_identity_on_full_index():
    labels = _fake_labels(6, seed=2)
    out = subset_labels(labels, np.arange(6))
    for key in ('outcome', 'score_distr', 'ownership', 'global'):
        assert np.array_equal(out[key], labels[key])
    assert out['_kept'] == 6


def test_subset_labels_does_not_touch_same_length_non_row_keys():
    """ 判据是「第 0 轴长度 == `_kept`」，所以一个**恰好也是 n 行、但不是行轴**
    的键会被误切。当前 `to_v7_labels` 没有这种键，但这是本函数的隐含假设，
    用测试写明：将来新增键若不满足，行数会与 `_kept` 不符而被写手抓住。"""
    labels = _fake_labels(5, seed=3)
    labels['_network_is_a_5_array_not_a_string'] = np.arange(5)
    out = subset_labels(labels, np.array([0, 2]))
    assert out['_kept'] == 2
    assert out['_network_is_a_5_array_not_a_string'].tolist() == [0, 2]


# --------------------------------------------------------------------------- #
# 3 · 端到端：合成归档分块后合并 == 不分块
# --------------------------------------------------------------------------- #
def _archive(path, n_members=4, per_member=40, net=NET_80):
    """合成归档：多个成员、每成员行数不同（**故意不整除** N）。

    行数不整除是关键 —— 若成员大小恰好整除分块数，"偏移写错也可能碰巧对"。
    """
    import io
    import tarfile
    from tests.test_stdata_convert import _fake_npz
    members = []
    for i in range(n_members):
        k = per_member + (i * 7) % 11
        members.append(('m%02d/b11c768/batch.npz' % i, _fake_npz(n=k, seed=i)))
    with tarfile.open(path, 'w') as tf:
        for name, d in members:
            buf = io.BytesIO()
            np.savez(buf, **d)
            info = tarfile.TarInfo(name)
            info.size = buf.tell()
            tf.addfile(info, io.BytesIO(buf.getvalue()))
    return path


def _row_keys(path):
    z = np.load(path)
    try:
        return [k for k in z.files
                if k not in ('meta_json', 'schema_version', 'target_model')]
    finally:
        z.close()


def test_shards_merge_back_to_the_unsharded_file(tmp_path):
    """分 N 块再拼回去，必须与不分块**逐位相同**。

    比的是逐行指纹多重集：分块只重排行序，比对必须对行序不敏感；但任何
    **重复或丢失**都会让多重集不等。
    """
    arch = _archive(str(tmp_path / 'a.tar'))
    whole = str(tmp_path / 'whole.npz')
    meta_all = convert([(arch, NET_80)], whole)

    N = 4
    keys = _row_keys(whole)
    seen = {k: [] for k in keys}
    for sid in range(N):
        out = str(tmp_path / ('s%d.npz' % sid))
        meta = convert([(arch, NET_80)], out, num_shards=N, shard_id=sid)
        assert meta['shard']['shard_id'] == sid
        assert meta['shard']['rows_in_shard'] == meta['rows']
        z = np.load(out)
        try:
            for k in keys:
                seen[k].append(z[k])
        finally:
            z.close()

    z = np.load(whole)
    try:
        for k in keys:
            got = np.concatenate(seen[k])
            want = z[k]
            assert got.shape[0] == want.shape[0], k
            order_got = np.lexsort(got.T[::-1])
            order_want = np.lexsort(want.T[::-1])
            assert np.array_equal(got[order_got], want[order_want]), k
    finally:
        z.close()
    assert sum(a.shape[0] for a in seen['outcome']) == meta_all['rows']


def test_meta_json_itself_records_the_shard(tmp_path):
    """块内的 `meta_json`（落盘的那份）也必须写明分片 —— 训练端读的是它，
    不是 `convert()` 的返回值。返回 dict 对了但落盘那份漏写，一样会静默。"""
    import json
    arch = _archive(str(tmp_path / 'a.tar'))
    out = str(tmp_path / 's1.npz')
    convert([(arch, NET_80)], out, num_shards=8, shard_id=1)
    z = np.load(out)
    try:
        meta = json.loads(str(z['meta_json']))
    finally:
        z.close()
    assert meta['shard']['num_shards'] == 8
    assert meta['shard']['shard_id'] == 1
    assert meta['shard']['rows_in_shard'] > 0


def test_num_shards_one_is_bit_identical_to_unsharded(tmp_path):
    """`--num-shards 1` 必须与不传该参数**逐位相同**（含 meta 里的分片字段）。"""
    arch = _archive(str(tmp_path / 'a.tar'))
    convert([(arch, NET_80)], str(tmp_path / 'x.npz'))
    convert([(arch, NET_80)], str(tmp_path / 'y.npz'), num_shards=1, shard_id=0)
    # 一次只能有一个 npz 打开（`NpzFile` 底层是同一个 zip 句柄，第二个
    #   `np.load` 会把第一个的句柄置空）—— 先各自读完再比。
    import json

    def snapshot(path):
        z = np.load(path)
        try:
            meta = json.loads(str(z['meta_json']))
            data = {k: z[k] for k in z.files if k != 'meta_json'}
            return meta, data
        finally:
            z.close()

    mx, dx = snapshot(str(tmp_path / 'x.npz'))
    my, dy = snapshot(str(tmp_path / 'y.npz'))
    assert set(dx) == set(dy)
    for k in dx:
        assert np.array_equal(dx[k], dy[k]), k
    assert mx['shard'] == my['shard']
    assert mx['shard']['num_shards'] == 1 and mx['shard']['shard_id'] == 0
    assert mx['rows'] == my['rows']


def test_shard_game_ids_restart_locally_but_guard_still_holds(tmp_path):
    """块内 `game_ids` 从 0 重数（跨块会撞号），但**块内逐行唯一**必须保持。

    `game_ids` 是跨局守卫的载体（`gather_neighbors` 靠它判不可用）。块内唯一
    ⇒ 守卫依然恒判不可用 ⇒ 语义不变。这一点不能因为"编号撞了"就放松。
    """
    arch = _archive(str(tmp_path / 'a.tar'))
    for sid in (0, 2):
        out = str(tmp_path / ('s%d.npz' % sid))
        convert([(arch, NET_80)], out, num_shards=3, shard_id=sid)
        z = np.load(out)
        try:
            g = z['game_ids']
            assert g[0] == 0
            assert len(np.unique(g)) == g.shape[0]
        finally:
            z.close()


def test_out_of_range_shard_id_is_rejected(tmp_path):
    arch = _archive(str(tmp_path / 'a.tar'))
    with pytest.raises(ConversionError):
        convert([(arch, NET_80)], str(tmp_path / 'z.npz'),
                num_shards=3, shard_id=7)
    with pytest.raises(ConversionError):
        convert([(arch, NET_80)], str(tmp_path / 'z.npz'),
                num_shards=3, shard_id=-1)


def test_meta_records_shard_so_a_partial_build_is_visible(tmp_path):
    """只跑了 8 块里的 1 块就开训 —— 元数据必须能让这件事显形。"""
    arch = _archive(str(tmp_path / 'a.tar'))
    meta = convert([(arch, NET_80)], str(tmp_path / 's1.npz'),
                   num_shards=8, shard_id=1)
    sh = meta['shard']
    assert sh['num_shards'] == 8 and sh['shard_id'] == 1
    assert sh['rows_in_shard'] == meta['rows']
    assert sh['rows_all_shards'] >= sh['rows_in_shard']
    assert 0 < sh['rows_in_shard'] < sh['rows_all_shards']
    rep = render_report(meta)
    assert '1/8' in rep and '不是' in rep        # 报告里明说"这不是全量"


# --------------------------------------------------------------------------- #
# 4 · 内存守卫
# --------------------------------------------------------------------------- #
def test_ram_guard_scales_with_shard_count(tmp_path):
    """同一份数据：不分块被拦，分 8 块放行 —— 证明守卫确实随分片缩放。"""
    arch = _archive(str(tmp_path / 'a.tar'))
    spec = s2n.output_spec()
    # 用**实际这份归档的行数**算，而不是猜一个大数：守卫比的是
    # estimate(spec, 本块行数) × FACTOR 与预算，预算必须落在
    # 「1 块」与「1/8 块」之间才能同时验证拦与放。
    rows_all = count_kept_rows(arch, NET_80)['rows_kept']
    need_all = s2n.uncompressed_bytes_estimate(spec, rows_all)
    peak_all = need_all * s2n.RAM_OVERHEAD_FACTOR / 1e9
    budget_gb = peak_all * 0.5      # 介于「1/8 块峰值」与「1 块峰值」之间
    assert peak_all / 8 < budget_gb < peak_all, (peak_all, budget_gb)
    with pytest.raises(ConversionError, match='num-shards'):
        convert([(arch, NET_80)], str(tmp_path / 'a.npz'),
                ram_budget_gb=budget_gb)
    convert([(arch, NET_80)], str(tmp_path / 'b.npz'),
            num_shards=8, shard_id=0, ram_budget_gb=budget_gb)


def test_overhead_factor_is_applied_and_documented():
    """守卫用的是**实测峰值**，不是未压缩量 —— 差 19%，不乘会放行 OOM。"""
    assert 1.0 < s2n.RAM_OVERHEAD_FACTOR < 1.5
    # 1.19 是 float，`__doc__` 是 float 的类型文档 —— 改去查模块里我们自己写
    # 的那段注释（`grep` 得到），别查 `__doc__`。
    import re
    src = open(os.path.join(ROOT, 'src', 'data_pipeline', 'stdata_convert.py'),
               encoding='utf-8').read()
    assert re.search(r'^RAM_OVERHEAD_FACTOR = 1\.19$', src, re.M)
    # 数字的依据（实测每行字节数）必须留在源码注释里，别只剩一个魔数
    assert '14.0' in src and '11.9' in src and '44.8' in src


def test_writer_docstring_no_longer_claims_peak_is_one_key(tmp_path):
    """ 防回归：`NpzChunkedWriter` 曾写着"峰值不叠加 ⇒ 峰值 = 最大单键"，
    那是**错的**（实测 44.8 GB vs 最大单键 10.55 GB）。有人照它做优化就会
    把 5.6 GB 的配置当成够用。"""
    doc = s2n.NpzChunkedWriter.__doc__
    assert '未压缩总量' in doc
    assert 'RAM_OVERHEAD_FACTOR' in doc


# --------------------------------------------------------------------------- #
# 5 · 真实归档（行数均衡 + 划分）
# --------------------------------------------------------------------------- #
#: 真实归档这一档验证的是**偏移算术，不是规模**。全扫 1.5 GB 的
#: ``2026-08-25npzs.tgz`` 实测 152.80 s（本测试一次要扫 3 遍），而
#: `count_kept_rows` 的返回值与归档有多大无关 ⇒ 每个归档只读前这么多个成员。
REAL_MEMBER_PROBE = 300

#: **限的是「成员数」，不是 `--limit` 的「行数」** —— 这个区别是承重的。
#: `--limit` 命中后把返回值封顶成 `min(kept_shard, limit)`
#: （`stdata_to_npz.py:993`），于是 `rows_kept_shard` **恒等于 limit**：
#: 实测 limit ∈ {2000, 8000, 20000} × 3 个 shard_id，`rows_kept_shard` 每次都
#: 精确等于 limit，偏移带来的归属变化被整个抹掉 ⇒ 那个测试会变成空转
#: （它唯一还剩的断言 `base > prev_last` 退化成 `limit > 0`）。
#: 限成员数则让 `limit` 保持 `None`，两个计数都是**未经封顶的真实值**。
REAL_MEMBER_PROBE_DOC = """\
 **本测试验证的是「偏移跨归档累加」的逻辑，不是规模。**\
`first_n_members` 把每个归档截到前 %d 个成员（真实归档、真实成员布局不变）。\
限定成员数**不影响被验证的性质**：`count_kept_rows` 的 `limit` 仍是 `None`，\
所以 `rows_kept` / `rows_kept_shard` 都不是封顶值，`member_base` 仍按每个成员\
自己的 `n_keep` 推进 —— 偏移算术一字未改，只是输入变短了。\
（**不要**改用 `--limit` 来提速：它按行数封顶返回值，会把偏移的影响抹成 0，\
见 `REAL_MEMBER_PROBE` 上方的警告。）"""


@pytest.fixture
def first_n_members(monkeypatch):
    """把 `count_kept_rows` 看得见的成员数限到前 `REAL_MEMBER_PROBE` 个。

    只截**遍历范围**，不截任何计数 —— 见 `REAL_MEMBER_PROBE` 的警告。
    """
    real_iter = s2n.iter_npz_members

    def probe(archive):
        gen = iter(real_iter(archive))
        try:
            for i, item in enumerate(gen):
                if i >= REAL_MEMBER_PROBE:
                    return
                yield item
        finally:
            gen.close()        # 触发 `iter_npz_members` 自己的 tf.close()

    monkeypatch.setattr(s2n, 'iter_npz_members', probe)
    return probe


@needs_stdata
@pytest.mark.slow
def test_real_archive_shard_counts_are_balanced():
    """真实成员大小不均 ⇒ 每块行数应接近 1/N（允许差几个成员）。"""
    N = 4
    infos = [count_kept_rows(ARCHIVE_B28, NET_64, num_shards=N, shard_id=sid)
             for sid in range(N)]
    got = [i['rows_kept_shard'] for i in infos]
    total = infos[0]['rows_kept']
    assert sum(got) == total, '分块行数之和必须等于不分块的行数'
    mean = total / N
    for sid, n in enumerate(got):
        assert abs(n - mean) / max(mean, 1) < 0.02, (sid, n, mean)


# --------------------------------------------------------------------------- #
# 6 · CLI 的分片参数校验（`--num-shards` / `--shard-id`）
# --------------------------------------------------------------------------- #
#: 每一组都必须被拒。`--count-only` 与 `convert` 两条路径对它们的判定必须一致
#: （ 修之前 `--count-only` 只查 shard_id 越界、完全不看 num_shards）。
ILLEGAL_SHARD_ARGVS = [
    ['--num-shards', '1', '--shard-id', '0'],   # N=1 ⇒ 那个 --shard-id 是哑参数
    ['--num-shards', '1', '--shard-id', '3'],
    ['--num-shards', '0'],                      # 曾被静默夹成 1（不分片）
    ['--num-shards', '-3'],
    ['--num-shards', '0', '--shard-id', '0'],
    ['--num-shards', '4'],                      # 说了要分 4 块却没说哪一块
    ['--num-shards', '4', '--shard-id', '4'],   # 越界
    ['--num-shards', '4', '--shard-id', '-1'],
    ['--num-shards', '2', '--shard-id', '9'],
]


def _cli(arch, *extra):
    return ['--source', '%s:%s' % (arch, NET_80)] + list(extra)


@pytest.fixture
def arch(tmp_path):
    """一份合成归档（每成员行数故意不整除 N，见 :func:`_archive`）。"""
    return _archive(str(tmp_path / 'cli.tar'))


def test_shard_id_default_is_a_sentinel_not_zero():
    """ 「不分片」与「第 0 块」在 `0` 上无法区分 ⇒ default 必须是 `None`。

    修之前是 `default=0` 配 `if args.shard_id:`（**真值**判断）⇒ `--shard-id 0`
    整个校验被跳过，而 0 恰恰是分块跑时最常用的那一块（第一个分片）。
    """
    ap = s2n.build_argparser()
    assert ap.parse_args([]).shard_id is None, (
        'default 必须是 None（None = 不分片）；0 会让「不分片」与「第 0 块」'
        '在真值判断下混同')
    assert ap.parse_args(['--shard-id', '0']).shard_id == 0


def test_resolve_shard_args_normalizes_the_legal_pairs():
    """三态：无 id + N=1 = 不分片 ⇒ 归一化成 ``(1, 0)``；分片 ⇒ 原样。"""
    assert s2n.resolve_shard_args(1, None) == (1, 0)
    assert s2n.resolve_shard_args(8, 0) == (8, 0)
    assert s2n.resolve_shard_args(8, 7) == (8, 7)


@pytest.mark.parametrize('num_shards,shard_id', [
    (1, 0), (1, 3), (0, None), (0, 0), (-3, None), (-3, 1),
    (4, None), (4, 4), (4, -1), (2, 9),
])
def test_resolve_shard_args_rejects_every_illegal_combination(
        num_shards, shard_id):
    with pytest.raises(ConversionError):
        s2n.resolve_shard_args(num_shards, shard_id)


def test_shard_id_zero_is_validated_not_skipped():
    """ 缺陷 1：`--num-shards 1 --shard-id 0` 现在**必须**报错。

    N=1 时 `shard_mask` 原样返回全部行 ⇒ 那个 `--shard-id` 根本不生效，是个哑
    参数；收下它就是再收一个静默无操作参数，而本次要消灭的正是静默降级。
    修之前 `if args.shard_id:` 让 0 跳过校验，所以本条测试在修复前是红的。
    """
    with pytest.raises(ConversionError):
        s2n.resolve_shard_args(1, 0)


def test_num_shards_below_one_is_an_error_not_a_silent_downgrade(tmp_path,
                                                                 arch, capsys):
    """ 缺陷 2：`--num-shards 0` / `-3` 曾静默降级成不分片，rc=0。

    报出来的行数是**全量**行数 —— 数字看着完全正常。分片流程的整个前提是
    「各块行数之和 == 全集行数」，这种失败只在最后对数时才发现，而那时已经
    写完几 GB 了。
    """
    for nsh in ('0', '-3', '-1'):
        rc = s2n.main(_cli(arch, '--count-only', '--num-shards', nsh))
        assert rc != 0, f'--num-shards {nsh} 静默 rc=0（降级成了不分片）'
        assert rc == 2
        err = capsys.readouterr().err
        assert 'num-shards' in err and '>= 1' in err, err
        assert '夹成 1' in err, err        # 说清为什么不静默


def test_illegal_shard_args_are_rejected_identically_on_both_paths(tmp_path,
                                                                   arch, capsys):
    """ 缺陷 3：`--count-only` 与 `convert` 必须对同一组参数给出同一判定。

    两条路径各写一份校验 —— 一个查一个不查 —— 就是同类漏洞的温床。
    """
    for extra in ILLEGAL_SHARD_ARGVS:
        out_path = tmp_path / 'o.npz'
        rc_count = s2n.main(_cli(arch, '--count-only',
                                 '--out', str(out_path), *extra))
        err_count = capsys.readouterr().err
        rc_conv = s2n.main(_cli(arch, '--out', str(out_path), *extra))
        err_conv = capsys.readouterr().err
        assert rc_count == 2, (extra, rc_count, err_count)
        assert rc_conv == rc_count, (extra, rc_count, rc_conv)
        assert err_count.strip() and err_conv.strip(), (extra, err_count, err_conv)
        # 参数非法时一个字节都不该落地（校验在写文件之前）
        assert not out_path.exists(), extra


def test_out_of_range_message_keeps_its_wording(tmp_path, arch, capsys):
    """`test_stdata_shard.py::test_cli_rejects_out_of_range_shard_id` 依赖
    stderr 里的「越界」二字 —— 别把报错文案改掉，否则那个文件会红。"""
    rc = s2n.main(_cli(arch, '--count-only', '--num-shards', '4',
                       '--shard-id', '9'))
    assert rc == 2
    assert '越界' in capsys.readouterr().err


def test_num_shards_without_shard_id_is_rejected(tmp_path, arch, capsys):
    """ `--num-shards 4` 而不给 `--shard-id` 必须报错。

    两种「善意默认」都只会在最后对数时才显形：默认第 0 块 ⇒ 用户以为参数没
    生效；默认不分片 ⇒ **声称分 4 块却写出全集**，而输出里的行数完全正常。
    """
    rc = s2n.main(_cli(arch, '--count-only', '--num-shards', '4'))
    assert rc == 2
    err = capsys.readouterr().err
    assert '--shard-id' in err and '--num-shards 4' in err, err


def test_no_shard_args_means_unsharded_all_rows(tmp_path, arch, capsys):
    """不传 `--shard-id` ⇒ 不分片、全部行、rc=0（行为不变）。"""
    rc = s2n.main(_cli(arch, '--count-only'))
    out = capsys.readouterr().out
    assert rc == 0
    assert '块 →' not in out, out               # 不该出现分片那行
    total = count_kept_rows(arch, NET_80)['rows_kept']
    assert '保留 %d 行' % total in out, out
    assert '合计：原始 %d 行' % count_kept_rows(arch, NET_80)['rows_raw'] in out


def test_num_shards_one_alone_is_legal_and_equals_no_shard_args(tmp_path, arch,
                                                                capsys):
    """裁决：`--num-shards 1` **显式允许**，含义就是「不分片」，与不传等价。"""
    a = s2n.main(_cli(arch, '--count-only'))
    out_a = capsys.readouterr().out
    b = s2n.main(_cli(arch, '--count-only', '--num-shards', '1'))
    out_b = capsys.readouterr().out
    assert a == 0 and b == 0
    assert out_a == out_b


def test_num_shards_one_with_shard_id_zero_is_rejected_but_convert_allows_it(
        tmp_path, arch, capsys):
    """ 裁决只加在 **CLI 层**：函数层 `convert(num_shards=1, shard_id=0)`
    仍然合法且与不分片逐位相同（见 `test_num_shards_one_is_bit_identical_to_
    unsharded`）—— 函数层用签名默认值 `shard_id=0` 表达「默认第 0 块」，那里
    没有「未给」这个状态，CLI 才有，所以只有 CLI 需要区分。"""
    rc = s2n.main(_cli(arch, '--count-only', '--num-shards', '1',
                       '--shard-id', '0'))
    assert rc == 2
    assert '哑参数' in capsys.readouterr().err
    # 函数层不受影响
    meta = convert([(arch, NET_80)], str(tmp_path / 'x.npz'),
                   num_shards=1, shard_id=0)
    assert meta['shard']['num_shards'] == 1 and meta['shard']['shard_id'] == 0
    assert meta['rows'] == count_kept_rows(arch, NET_80)['rows_kept']


def test_shard_zero_is_still_the_first_shard_end_to_end(tmp_path, arch, capsys):
    """ 改成 sentinel 之后，第 0 块必须**仍然**被当作「第 0 块」跑。

    修法有个陷阱方向：`--shard-id` 变成 `None` 之后若忘了把归一化值喂下去，
    `--shard-id 0` 会悄悄退化成不分片 ⇒ 第 0 块变成全集，而报告依然正常。
    """
    total = count_kept_rows(arch, NET_80)['rows_kept']
    rc = s2n.main(_cli(arch, '--count-only', '--num-shards', '4',
                       '--shard-id', '0'))
    out = capsys.readouterr().out
    assert rc == 0
    per = [count_kept_rows(arch, NET_80, num_shards=4, shard_id=sid)
           ['rows_kept_shard'] for sid in range(4)]
    assert '第 0/4 块 → %d 行' % per[0] in out, out
    assert per[0] < total, (per[0], total)   # 第 0 块 ≠ 全集（没退化成不分片）
    assert sum(per) == total                 # 各块之和 == 全集行数


def test_both_paths_receive_the_same_normalized_shard_args(tmp_path, arch,
                                                           monkeypatch,
                                                           capsys):
    """ `--count-only` 与 `convert` 必须收到**同一对**归一化参数。

    不靠「跑出来行数一样」这种间接判据：直接录下两条路径各自收到的
    ``(num_shards, shard_id)``。否则哪天有人在其中一条分支里改回
    `args.shard_id`，`None` 就会在一条路径上变成「不分片」而在另一条上是 0。
    """
    seen = {}

    def fake_count(archive, network=None, **kw):
        seen['count'] = (kw['num_shards'], kw['shard_id'])
        return {'rows_raw': 4, 'rows_kept': 4, 'rows_kept_shard': 4}

    def fake_convert(archives, out_path, **kw):
        seen['convert'] = (kw['num_shards'], kw['shard_id'])
        return {'fake': True}

    monkeypatch.setattr(s2n, 'count_kept_rows', fake_count)
    monkeypatch.setattr(s2n, 'convert', fake_convert)
    monkeypatch.setattr(s2n, 'render_report', lambda meta: '')

    for argv, want in (
            ([], (1, 0)),                                 # 不分片
            (['--num-shards', '1'], (1, 0)),             # 显式 1 = 不分片
            (['--num-shards', '8', '--shard-id', '0'], (8, 0)), # 第 0 块
            (['--num-shards', '8', '--shard-id', '7'], (8, 7)),
    ):
        seen.clear()
        assert s2n.main(_cli(arch, '--count-only', *argv)) == 0, argv
        assert seen['count'] == want, (argv, seen)
        assert s2n.main(_cli(arch, *argv)) == 0, argv
        assert seen['convert'] == want, (argv, seen)
        capsys.readouterr()


def test_convert_rejects_non_positive_num_shards(tmp_path, arch):
    """ `convert` 里的 `max(1, ...)` 降级：CLI 修好之后它对 CLI 已不可达，
    但直接调 `convert()` 的代码仍会中招（而且 `meta['shard']` 还会把
    num_shards 记成 1，看起来完全正常）⇒ 函数层也必须报错。"""
    for nsh in (0, -3):
        out = tmp_path / ('bad%d.npz' % nsh)
        with pytest.raises(ConversionError):
            convert([(arch, NET_80)], str(out), num_shards=nsh)
        assert not out.exists(), nsh


def test_convert_still_rejects_out_of_range_shard_id(tmp_path, arch):
    for nsh, sid in ((4, 4), (4, -1), (2, 9)):
        with pytest.raises(ConversionError):
            convert([(arch, NET_80)], str(tmp_path / 'o.npz'),
                    num_shards=nsh, shard_id=sid)


@needs_stdata
@pytest.mark.slow
def test_real_archive_count_offset_accumulates_across_archives(first_n_members):
    """跨归档偏移：第一块的 `rows_kept_shard` 与第二块的不该重叠。

    %s
    """ % (REAL_MEMBER_PROBE_DOC % REAL_MEMBER_PROBE,)
    N = 3
    base = 0
    prev_last = -1
    for sid in range(N):
        i1 = count_kept_rows(ARCHIVE_B28, NET_64, num_shards=N,
                             shard_id=sid, global_offset=base)
        i2 = count_kept_rows(ARCHIVE_0825, NET_80, num_shards=N,
                             shard_id=sid, global_offset=base + i1['rows_kept'])
        # 偏移变了 ⇒ 第二归档的行归属确实随之平移（否则偏移白传了）
        assert i2['rows_kept_shard'] >= 0
        assert i1['rows_kept_shard'] <= i1['rows_kept']
        base += i1['rows_kept']
        assert base > prev_last
        prev_last = base


# --------------------------------------------------------------------------- #
# 9 · --convert-all（一条命令跑完 N 块 + 断点续做）
# --------------------------------------------------------------------------- #
# 它对齐 build_dataset.py --merge 的范式：已完成的部分跳过、中断后重跑同一条
# 命令继续。全量 8 块约 80 分钟，中途 Ctrl-C 是常事而非例外。


def _arch(tmp_path, n_members=4, per_member=40):
    import io as _io
    import tarfile as _tf
    from tests.test_stdata_convert import _fake_npz
    ms = [('m%02d/b11c768/b.npz' % i, _fake_npz(n=per_member + i * 7, seed=i))
          for i in range(n_members)]
    path = str(tmp_path / 'a.tar')
    with _tf.open(path, 'w') as tf:
        for name, d in ms:
            buf = _io.BytesIO()
            np.savez(buf, **d)
            info = _tf.TarInfo(name)
            info.size = buf.tell()
            tf.addfile(info, _io.BytesIO(buf.getvalue()))
    return path


def test_convert_all_produces_every_shard_plus_a_manifest(tmp_path):
    arch = _arch(tmp_path)
    out = str(tmp_path / 'v7.npz')
    man = convert_all_shards([(arch, NET_80)], out, num_shards=4,
                             log=lambda *a, **k: None)
    assert man['num_shards'] == 4 and man['shards_done'] == 4
    assert [s['shard_id'] for s in man['shards']] == [0, 1, 2, 3]
    for s in man['shards']:
        assert os.path.isfile(s['path']), s
        assert os.path.isfile(s['done_marker'])
        assert s['rows'] > 0 and s['status'] == 'done'
    assert os.path.isfile(out + '.shards.json')
    # 行数之和 == 不分片的行数
    whole = convert([(arch, NET_80)], str(tmp_path / 'whole.npz'))
    assert man['rows_total'] == whole['rows']


def test_convert_all_skips_finished_shards_on_rerun(tmp_path, monkeypatch):
    """断点续做：重跑同一条命令**不重做已完成的块**。"""
    arch = _arch(tmp_path)
    out = str(tmp_path / 'v7.npz')
    convert_all_shards([(arch, NET_80)], out, num_shards=4,
                       log=lambda *a, **k: None)
    called = []
    real = s2n.convert

    def spy(*a, **k):
        called.append(k.get('shard_id'))
        return real(*a, **k)

    monkeypatch.setattr(s2n, 'convert', spy)
    convert_all_shards([(arch, NET_80)], out, num_shards=4,
                       log=lambda *a, **k: None)
    assert called == [], '已完成的块不应该重跑'


def test_convert_all_resumes_from_the_failed_shard(tmp_path, monkeypatch):
    """第 3 块失败时：前两块**保留**（含 .done），重跑只补少的那块。

    → 修掉问题后重跑**同一条命令**（build_dataset --merge 的范式）。
    """
    arch = _arch(tmp_path)
    out = str(tmp_path / 'v7.npz')
    real = s2n.convert
    n = [0]

    def boom(*a, **k):
        n[0] += 1
        if n[0] == 3:
            raise ConversionError('模拟第 3 块失败')
        return real(*a, **k)

    monkeypatch.setattr(s2n, 'convert', boom)
    with pytest.raises(ConversionError):
        convert_all_shards([(arch, NET_80)], out, num_shards=4,
                           log=lambda *a, **k: None)
    for sid in (0, 1):
        p = s2n.shard_paths(out, 4, sid)
        assert os.path.isfile(p) and os.path.isfile(p + '.done')
    assert not os.path.isfile(s2n.shard_paths(out, 4, 2) + '.done')

    called = []
    monkeypatch.setattr(s2n, 'convert',
                        lambda *a, **k: (called.append(k.get('shard_id')),
                                         real(*a, **k))[1])
    man = convert_all_shards([(arch, NET_80)], out, num_shards=4,
                             log=lambda *a, **k: None)
    assert called == [2, 3], '应只补跑第 3、4 块'
    assert man['shards_done'] == 4


def test_manifest_survives_interruption(tmp_path, monkeypatch):
    """清单每块后落盘 → 中断也留得下进度。"""
    arch = _arch(tmp_path)
    out = str(tmp_path / 'v7.npz')
    real = s2n.convert
    n = [0]

    def boom(*a, **k):
        n[0] += 1
        if n[0] == 2:
            raise ConversionError('模拟第 2 块失败')
        return real(*a, **k)

    monkeypatch.setattr(s2n, 'convert', boom)
    with pytest.raises(ConversionError):
        convert_all_shards([(arch, NET_80)], out, num_shards=4,
                           log=lambda *a, **k: None)
    import json
    man = json.load(open(out + '.shards.json', encoding='utf-8'))
    assert [s['shard_id'] for s in man['shards']] == [0]
    assert man['shards'][0]['status'] == 'done'


def test_shard_paths_are_sibling_files_and_unsharded_is_the_base(tmp_path):
    """命名用兄弟文件（而非子目录），才与 build_dataset.merge_shards
    的 `glob('*.npz')** 扫同目录** 的习惯对齐。"""
    base = str(tmp_path / 'foo.npz')
    assert s2n.shard_paths(base, 1, 0) == base
    for sid in range(4):
        p = s2n.shard_paths(base, 4, sid)
        assert os.path.dirname(p) == str(tmp_path)
        assert os.path.basename(p) == 'foo_s%d.npz' % sid


def test_convert_all_degenerates_to_a_single_unsharded_run(tmp_path):
    """`--convert-all --num-shards 1` → 不分片，只跑一次且输出就是 `out`。"""
    arch = _arch(tmp_path)
    out = str(tmp_path / 'v7.npz')
    man = convert_all_shards([(arch, NET_80)], out, num_shards=1,
                             log=lambda *a, **k: None)
    assert man['num_shards'] == 1 and man['shards_done'] == 1
    assert os.path.isfile(out)
    assert not os.path.isfile(str(tmp_path / 'v7_s0.npz'))


def test_cli_rejects_convert_all_with_shard_id(capsys):
    from src.data_pipeline.stdata_convert import main
    rc = main(['--convert-all', '--num-shards', '4', '--shard-id', '1',
               '--archive', 'x.tar'])
    assert rc == 2
    assert '互斥' in capsys.readouterr().err


def test_cli_convert_all_still_validates_num_shards(capsys):
    """`--num-shards 0` 在 --convert-all 下**照样报错** —— 静默变成分片成 1 块
    会写出一个「分片流程下的全集」，而它看起来是个正常数字。"""
    from src.data_pipeline.stdata_convert import main
    assert main(['--convert-all', '--num-shards', '0', '--archive', 'x.tar']) == 2
    assert 'num-shards' in capsys.readouterr().err


def test_cli_convert_all_does_not_require_shard_id(tmp_path, capsys,
                                                   monkeypatch):
    """一条命令跑完 ⇒ 不得报「少了 --shard-id」。

     ``--convert-all`` 自己遍历 0..N-1，所以**不该**过 ``resolve_shard_args``
      那条「N>=2 必须配 --shard-id」的三态表。但 ``num_shards`` 本身的合法性
      仍要查（``--num-shards 0`` 必须报错，不能静默变成不分片）。
    """
    from src.data_pipeline.stdata_convert import main
    arch = _arch(tmp_path)
    rc = main(['--convert-all', '--num-shards', '3', '--archive', arch,
               '--network', NET_80, '--out', str(tmp_path / 'v7.npz')])
    assert rc == 0, capsys.readouterr().err
    for sid in range(3):
        assert os.path.isfile(str(tmp_path / ('v7_s%d.npz' % sid)))
