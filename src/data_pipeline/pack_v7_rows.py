"""board 级语料 → packed V7 分片（离线预打包，A 段提速的结构性修复）。

``sgf_19x19_full.npz`` 这类 board 级语料在训练时由 worker **现场**提特征
（``V7Dataset.sample_batch_v7`` → ``spatial_channels_v7``，纯 Python），8 核容器
只能供 ~2000 行/s，batch 768 时预取缓冲被掏空，``d`` 桶涨到 150ms+ 且 dmax 随
mmap 冷页 IO 单调爬升（2026-11-06 云端 log 实测）。本模块把同一语料**一次性**
转成 ``stdata_convert`` 同款 packed 分片（``spatial_packed`` 位打包 + top-1 稀疏
policy），训练侧 ``load_from_path`` 看到 ``spatial_packed`` 就自动切
``V7PackedDataset``——worker 只剩索引 + 8 折增强，``d`` 归零，吞吐回到 GPU 上限。

引擎与保真
----------
逐行特征与标签**只能**由 ``V7Dataset.sample_batch_v7(idxs, augment=False)``
产出（与训练侧逐位一致的唯一途径，``tests/test_v7_dataset.py`` 的逐位对拍
钉住这条链）。本模块不重新实现任何特征/标签语义，只做**格式搬运**：

- ``spatial`` float16 {0,1} → ``np.packbits``（axis=2，361 bit → 46 byte）；
- policy 目标是 board 路径的 one-hot top-1：``policy_player_rank[:,0] =
  moves``（``sample_batch_v7`` 已把 -1/pass 归一到 **361 = pass 类**，与
  ``dense_move_target`` 同口径）、``prob[0]=1.0``；``policy_opp_rank[:,0] =
  next_move``（board 语义 -1 = 局末/跨局/下一手 pass，全 -1 行落盘）；
- ``w`` 六项直读 ``lbl['w']``（已过 ``finalize_loss_weights``，lead 显式 0）；
  **不写** ``w_policy_player``——board 路径 policy 恒开，读取侧缺键默认 1.0
  （``v7_packed_dataset`` 的 ``wcol('w_policy_player', default=1.0)``）；
- ``future`` 平面 int8 落盘（值域 {-1,0,1}，断言兜底）；读取侧
  ``planes()`` 透明 astype(float32)。

刻意省略的列（读取侧全零/缺键兜底，与 board 路径语义一致）
--------------------------------------------------------
``ownership``/``scoring``/``seki``/``score``/``score_distr``：board 语料本就是
零占位、权重 0；``sb_center``/``sb_upper`` 随 score 归零；``q_value``/
``var_time_left``/``source_id`` board 路径不产出。

分片
----
行按**全局行号** ``g % num_shards == shard_id`` 切（与
``stdata_convert.shard_paths`` 的兄弟文件命名配套，``load_from_path`` 目录模式
自动收集）。``--limit`` 先截前 N 行再分片，便于试跑。

用法（云端，8 进程并行打完 34.2M 行 ≈ 30-40 分钟）::

    python -m src.data_pipeline.pack_v7_rows \
        --data data/sgf_19x19_full.npz --games-npz data/labels/games.npz \
        --out data/packed_a/rows.npz --num-shards 8 --shard-id 0
    # shard 1..7 同理；训练：--data data/packed_a
"""

import argparse
import json
import os
import sys
import time

import numpy as np

from src.data_pipeline.stdata_convert import (
    POLICY_TOPK,
    SPATIAL_CHANNELS,
    ConversionError,
    NpzChunkedWriter,
    human_bytes,
    shard_paths,
)
from src.training.batches import load_from_path

BOARD_SIZE = 19
PACK_SCHEMA_VERSION = 1
PACK_TARGET_MODEL = 'board-packed-v1'
TOOL = 'src/data_pipeline/pack_v7_rows.py'

#: board 级路径产得出的全部键（读取侧缺键兜底的清单见模块 docstring）。
PACK_SPEC = (
    ('spatial_packed', np.uint8, (SPATIAL_CHANNELS, 46)),
    ('global', np.float32, (19,)),
    ('policy_player_rank', np.int32, (POLICY_TOPK,)),
    ('policy_player_prob', np.float32, (POLICY_TOPK,)),
    ('policy_opp_rank', np.int32, (POLICY_TOPK,)),
    ('policy_opp_prob', np.float32, (POLICY_TOPK,)),
    ('outcome', np.int64, ()),
    ('game_weight', np.float32, ()),
    ('w_policy_opp', np.float32, ()),
    ('w_score', np.float32, ()),
    ('w_ownership', np.float32, ()),
    ('w_lead', np.float32, ()),
    ('w_futurepos', np.float32, ()),
    ('w_scoring', np.float32, ()),
    ('futurepos', np.int8, (2, 361)),
    ('game_ids', np.int32, ()),
)


def _pack_chunk(ds, idxs):
    """一个 chunk 的 board 行 → ``PACK_SPEC`` 形状的行 dict。"""
    spatial, gl, moves, lbl = ds.sample_batch_v7(idxs, augment=False)
    b = int(idxs.size)
    if spatial.shape != (b, SPATIAL_CHANNELS, BOARD_SIZE, BOARD_SIZE):
        raise ConversionError(
            'spatial 形状 %s 与行数 %d 不符（chunk 边界错位）'
            % (spatial.shape, b))
    if not np.isin(spatial, (0.0, 1.0)).all():
        raise ConversionError(
            'spatial 特征出现 0/1 之外的值，无法位打包（board 路径不应发生）')
    packed = np.packbits(
        np.ascontiguousarray(spatial).astype(bool).reshape(b, SPATIAL_CHANNELS, 361),
        axis=2)
    fut = lbl.get('future')
    if fut is None:
        fut = np.zeros((b, 2, 361), dtype=np.int8)
    fut = np.asarray(fut)
    if fut.shape != (b, 2, 361):
        fut = fut.reshape(b, 2, 361)
    if not np.isin(fut, (-1, 0, 1)).all():
        raise ConversionError(
            'future 平面值域超出 {-1,0,1}，int8 无法无损落盘')
    w = lbl['w']
    rank_p = np.full((b, POLICY_TOPK), -1, dtype=np.int32)
    rank_p[:, 0] = np.asarray(moves, dtype=np.int64)
    prob_p = np.zeros((b, POLICY_TOPK), dtype=np.float32)
    prob_p[:, 0] = 1.0
    nm = np.asarray(lbl['next_move'], dtype=np.int64)
    rank_o = np.full((b, POLICY_TOPK), -1, dtype=np.int32)
    ok_o = nm >= 0
    rank_o[ok_o, 0] = nm[ok_o]
    prob_o = np.zeros((b, POLICY_TOPK), dtype=np.float32)
    prob_o[ok_o, 0] = 1.0
    return {
        'spatial_packed': packed,
        'global': np.asarray(gl, dtype=np.float32),
        'policy_player_rank': rank_p,
        'policy_player_prob': prob_p,
        'policy_opp_rank': rank_o,
        'policy_opp_prob': prob_o,
        'outcome': np.asarray(lbl['outcome'], dtype=np.int64),
        'game_weight': np.asarray(lbl['game_weight'], dtype=np.float32),
        'w_policy_opp': np.asarray(w['policy_opp'], dtype=np.float32),
        'w_score': np.asarray(w['score'], dtype=np.float32),
        'w_ownership': np.asarray(w['ownership'], dtype=np.float32),
        'w_lead': np.asarray(w['lead'], dtype=np.float32),
        'w_futurepos': np.asarray(w['futurepos'], dtype=np.float32),
        'w_scoring': np.asarray(w['scoring'], dtype=np.float32),
        'futurepos': fut.astype(np.int8),
        'game_ids': np.asarray(ds.game_ids[idxs], dtype=np.int32),
    }


def _shard_row_count(n_eff, num_shards, shard_id):
    """``g % num_shards == shard_id`` 的行数（0..n_eff-1）。"""
    q, r = divmod(int(n_eff), int(num_shards))
    return q + (1 if shard_id < r else 0)


def pack_rows(data, out_path, *, games_npz=None, chunk=8192, limit=0,
              num_shards=1, shard_id=0, compress=True, level=1,
              log=print, log_every=10):
    """把 board 级语料打成 packed 分片；返回 meta dict。

    ``data`` 是任何 ``load_from_path`` 能加载的 board 级来源（单文件 npz /
    目录 / tgz）；已经是 packed 的输入会被拒绝（重打包无意义且会二次有损）。
    """
    if num_shards < 1:
        raise ConversionError('--num-shards 必须 >= 1，实得 %d' % num_shards)
    if not 0 <= shard_id < num_shards:
        raise ConversionError(
            '--shard-id 必须在 [0, %d) 内，实得 %d' % (num_shards, shard_id))
    if chunk < 1:
        raise ConversionError('--chunk 必须 >= 1，实得 %d' % chunk)
    from src.data.v7_dataset import V7Dataset
    ds = load_from_path(data, BOARD_SIZE, games_npz=games_npz)
    if not isinstance(ds, V7Dataset):
        raise ConversionError(
            '输入 %s 已是 packed 分片（含 spatial_packed），无需再打包' % data)
    n_total = int(np.asarray(ds.boards).shape[0])
    n_eff = n_total if limit in (0, None) else min(int(limit), n_total)
    n_rows = _shard_row_count(n_eff, num_shards, shard_id)
    if n_rows == 0:
        raise ConversionError(
            '分片 %d/%d 在前 %d 行内没有行（--limit 太小或 shard-id 越界）'
            % (shard_id, num_shards, n_eff))
    out_path = shard_paths(out_path, num_shards, shard_id)
    t0 = time.perf_counter()
    writer = NpzChunkedWriter(out_path, PACK_SPEC, n_rows,
                              compress=compress, level=level)
    written = 0
    log('[pack] %s -> %s（本分片 %d 行，分片 %d/%d，源共 %d 行）'
        % (data, out_path, n_rows, shard_id, num_shards, n_eff))
    try:
        for ci, start in enumerate(range(0, n_eff, chunk)):
            idxs_all = np.arange(start, min(start + chunk, n_eff),
                                 dtype=np.int64)
            if num_shards > 1:
                idxs_all = idxs_all[(idxs_all % num_shards) == shard_id]
                if idxs_all.size == 0:
                    continue
            writer.write(_pack_chunk(ds, idxs_all))
            written += int(idxs_all.size)
            if log_every and ci % log_every == 0:
                dt = time.perf_counter() - t0
                log('[pack] %d/%d 行 %.0f 行/s（elapsed %.0fs）'
                    % (written, n_rows, written / max(dt, 1e-9), dt))
        meta = {
            'tool': TOOL,
            'schema_version': PACK_SCHEMA_VERSION,
            'target_model': PACK_TARGET_MODEL,
            'source': str(data),
            'games_npz': str(games_npz) if games_npz else None,
            'source_rows': n_total,
            'limit': int(limit or 0),
            'shard': {'num_shards': num_shards, 'shard_id': shard_id,
                      'rows_in_shard': n_rows,
                      'rows_all_shards': n_eff,
                      'partition_rule': 'global_row_index % num_shards == shard_id'},
            'rows': int(n_rows),
            'policy_topk': int(POLICY_TOPK),
            'columns': {k: [n_rows] + list(tail) for k, _, tail in PACK_SPEC},
            'omitted_columns_note': (
                'ownership/scoring/seki/score/score_distr/sb_*：board 语料零占位'
                '（权重 0），读取侧全零兜底；q_value/var_time_left/source_id '
                'board 路径不产出'),
            'policy_semantics_note': (
                'one-hot top-1：policy_player_rank[:,0]=moves（361=pass 合法类），'
                'policy_opp_rank[:,0]=next_move（-1=局末/跨局/下一手 pass）；'
                '不写 w_policy_player，读取侧默认 1.0'),
            'game_ids_semantics': '真实全局 game_id（跨局守卫载体，逐行唯一）',
        }
        writer.add_scalars({
            'meta_json': np.array(json.dumps(meta, ensure_ascii=False)),
            'schema_version': np.array(PACK_SCHEMA_VERSION, np.int32),
            'target_model': np.array(PACK_TARGET_MODEL),
        })
        writer.close()
    except BaseException:
        writer.discard()
        raise
    dt = time.perf_counter() - t0
    meta['elapsed_seconds'] = round(dt, 2)
    try:
        meta['file_bytes'] = int(os.path.getsize(out_path))
        meta['file_bytes_human'] = human_bytes(meta['file_bytes'])
    except OSError:
        meta['file_bytes'] = None
    log('[pack] 完成：%s（%d 行，%.0fs）' % (out_path, written, dt))
    return meta


def build_argparser():
    ap = argparse.ArgumentParser(
        description='board 级语料 -> packed V7 分片（离线预打包，训练提速）')
    ap.add_argument('--data', required=True,
                    help='board 级语料（npz/目录/tgz，load_from_path 可加载）')
    ap.add_argument('--games-npz', default=None,
                    help='sidecar（软标签/future），与训练 --games-npz 同源')
    ap.add_argument('--out', required=True, help='输出 npz（多分片自动加 _sN 后缀）')
    ap.add_argument('--chunk', type=int, default=8192,
                    help='每次现场提特征的行数（内存与效率的平衡，默认 8192）')
    ap.add_argument('--limit', type=int, default=0,
                    help='>0 只打包前 N 行（试跑）')
    ap.add_argument('--num-shards', type=int, default=1,
                    help='总分片数（行按全局行号取模切分）')
    ap.add_argument('--shard-id', type=int, default=0, help='本进程打的分片号')
    ap.add_argument('--no-compress', dest='compress', action='store_false',
                    help='不压缩（ZIP_STORED；磁盘充裕时打包/读取更快）')
    ap.add_argument('--compress-level', type=int, default=1)
    ap.add_argument('--log-every', type=int, default=10,
                    help='每多少个 chunk 打一行进度（0 关闭）')
    return ap


def main(argv=None):
    args = build_argparser().parse_args(argv)
    pack_rows(args.data, args.out, games_npz=args.games_npz, chunk=args.chunk,
              limit=args.limit, num_shards=args.num_shards,
              shard_id=args.shard_id, compress=args.compress,
              level=args.compress_level, log=print, log_every=args.log_every)
    return 0


if __name__ == '__main__':
    sys.exit(main())
