# -*- coding: utf-8 -*-
"""``batches`` —— 数据读取 / V7 特征与标签装配 / 批预取。

原 ``scripts/train_sft.py`` 的 ``load_dataset`` / ``load_from_path`` /
``v7_batch_features`` / ``v7_loss_labels`` / ``_dihedral_batch*`` /
``_concat_*`` / ``_labels_dict_to_tensors`` 等整体搬来，**零逻辑改动**。

依赖方向：``flags`` → ``batches``（只读常量），不依赖 trainer/evalhooks。

``sys.path`` 兜底：``load_from_path`` 用到 ``from scripts.build_dataset import build``
（原脚本在模块级导入它）。为了在「不经由 ``scripts/train_sft.py`` 而直接
``import`` 本模块时也能解析，这里保留与薄壳同款的一行
``sys.path.insert``；薄壳自己也插一份，两者幂等。

"""

import glob
import logging
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))))
from src.data.dataset import SupervisedDataset
from scripts.build_dataset import build
from .flags import (
    SOFT_INDEX_KEYS,
    V7_ACTION_SIZE,
    V7_BOARD_SIZE,
)


# --------------------------------------------------------------------------- #
# 局级 sidecar（spec §5.3）→ V7Dataset 的逐局贴目
# --------------------------------------------------------------------------- #
def _sidecar_kwargs(dataset, games_npz):
    """`games.npz` → `V7Dataset(game_komi=..., game_rules_flags=...)` 的 kwargs。

    没给 `--games-npz` ⇒ 返回 ``{}`` ⇒ 构造函数两个参数都留 `None` ⇒
    `game_row_for()` 返回 `None` ⇒ 贴目按 0（**逐位等于本函数接入之前**，
    所以这个旗默认关闭时不会动任何已有数值）。
    """
    if not games_npz:
        return {}
    komi, rules, diag = load_games_sidecar(games_npz, dataset)
    print('[sidecar] %s' % diag['path'])
    print('[sidecar] 局数 %d（sidecar）/ %d（数据集）| 有贴目 %d（缺 %d）| '
        '有分差 %d | 认输 %d'
        % (diag['sidecar_games'], diag['dataset_games'],
            diag['has_komi_games'], diag['missing_komi_games'],
            diag['has_score_games'], diag['resign_games']))
    if diag['nondefault_rules']:
        # 如实报「接不进」而不是悄悄按简单局算
        print('[sidecar] %d 局的 g_rules 非默认，但**逐局规则化尚未接进特征**'
            '（官方 calculateArea 只吃标量 rules_flags）⇒ 这些局的空间特征仍按'
            '简单局算。这是已知缺口，不是本次接入能解决的。'
            % diag['nondefault_rules'])
    return {'game_komi': komi, 'game_rules_flags': rules}

def load_games_sidecar(path, dataset):
    """读 `games.npz`，按 **game_id** 对齐，返回 ``(game_komi, game_rules, 诊断)``。

    口径（spec §5.3）：sidecar 是**局级**表，左索引是 `game_id`，
    读法 ``sidecar[game_ids[idxs]]`` —— 不是按行号。搞错的后果是**静默取到
    别局的贴目**：全局 ch5/ch18 跟着错，loss 照降，不报任何错。

    Args:
        path: ``games.npz`` 路径。
        dataset: 已建好的 board 级数据集（只用它的 ``game_ids``）。

    Returns:
        ``(komi_1d, rules_1d, diag)``；``komi_1d`` / ``rules_1d`` 是按 game_id
        索引的一维数组（可直接交给 ``V7Dataset(game_komi=...)``）。

    Raises:
        SystemExit: sidecar 短于 game_id 空间、或缺必需键。**这两种都必须
            当场报错** —— 短了只能靠 ``.get(g, 0.0)`` 补 0，那等于给部分局
            编了一个「贴目 0」的真值。
    """
    need = ('g_komi', 'g_rules', 'g_score', 'g_resign', 'g_re', 'g_resign_side')
    z = np.load(path, allow_pickle=False)
    try:
        missing = [k for k in need if k not in z.files]
        if missing:
            raise SystemExit(
                f'{path} 缺键 {missing}。\n'
                f'  契约见 scripts/build_games_sidecar.py 的 savez 与 '
                f'tests/test_games_sidecar_alignment.py::test_sidecar_keys。'
                f'\n 别「缺哪个补哪个」：键名对不上说明这不是本脚本的产物，'
                f'硬凑只会得到**逐位错位**的标签。')
        komi = z['g_komi'].astype(np.float32)
        rules = z['g_rules'].astype(np.int64)
        score = z['g_score'].astype(np.float32)
        resign = np.asarray(z['g_resign'], bool)
        G = int(komi.shape[0])
    finally:
        z.close()

    gid = np.asarray(dataset.game_ids)
    if gid.size == 0:
        raise SystemExit(f'{path} 无从对齐：数据集没有 game_ids。')
    need_n = int(gid.max()) + 1
    if G < need_n:
        raise SystemExit(
            f'sidecar 只有 {G} 局，但数据集的 game_id 最大到 {need_n - 1}'
            f'（需要 >= {need_n} 局）。\n'
            f' 短了只能给缺失的局补「贴目 0」，那不是缺失标记而是**一个假真值**'
            f'（全局 ch5 变 0、ch18 三角波走偏，且不报任何错）。\n'
            f'  常见原因：sidecar 是旧主 npz 扫的，而数据集已 rebuild —— '
            f'重跑 scripts/build_games_sidecar.py。')

    # 「有真贴目」的判定用 sidecar 自己的约定：`g_komi == 0` ⇔ 缺失
    # （sgf_parser.py:218 的 has_komi 标志；不能拿 `komi != 7.5` 当判据）。
    has_komi = komi[:need_n] != 0.0
    n_game = int(np.unique(gid).size)
    diag = {
        'path': os.path.abspath(path),
        'sidecar_games': G,
        'needed_games': need_n,
        'dataset_games': n_game,
        'has_komi_games': int(has_komi.sum()),
        'missing_komi_games': int(need_n - has_komi.sum()),
        'has_score_games': int(np.isfinite(score[:need_n]).sum()),
        'resign_games': int(resign[:need_n].sum()),
        'nondefault_rules': int((rules[:need_n] != 0).sum()),
    }
    return komi[:need_n], rules[:need_n], diag

# 为什么需要一个**新的**装配函数而不是复用 `dataset.sample_batch_numpy`
# ----------------------------------------------------------------------
# `sample_batch_numpy` 返回的是 `feature_planes_batched` 的 12 通道路径
# （`SupervisedDataset.n_channels` 的产物），而 V7 要的是
# `feature_v7.spatial_channels_v7` 的 22 通道 + `global_features_v7` 的 19 维。
# 两者**通道语义不同**（ch1/ch2 在 V7 里按「对方/自己」固定着色，与 12 通道的
# to_play 相对口径不一样），所以 V7 必须自己造特征。
#
# **邻行 gather 是 V7 独有的成本**：ch15/ch16 需要 `i-1` / `i-2` 两个历史盘面，
#   它们不在 npz 里。走 `feature_v7_gather.gather_neighbors` 一次取回（每个偏移
#   一次 fancy-index，不随 B 逐行循环），跨局由 `game_ids` 守卫。
#
# **batch 不得为迁就特征侧而设**：特征侧对 batch 几乎不敏感（32→311.4 /
#   128→309.7 / 1024→307.1 行/s，离散度 1.7%），成本在 `iterLadders` 逐行 DFS 而不是
#   batch 固定开销 ⇒ batch 按显存选即可。


def _v7_row_gather(dataset, idxs, boards):
    """一次 gather 取回 ``i-2`` / ``i-1`` 两组邻行（纯 numpy）。

    **不把 offset 0 一起 gather**：`gather_neighbors` 明确拒绝 0（「邻行
    gather 存在的意义就是取**别的**行」），当前盘面直接从 `boards[idxs]` 取。
    两条路取的是**同一个**数组对象上的 fancy-index，所以口径一致。
    """
    from src.data.feature_v7_gather import gather_neighbors
    return gather_neighbors(boards, idxs, offsets=(-2, -1),
                            game_ids=dataset.game_ids, to_play=dataset.to_play,
                            ko=dataset.ko)

def v7_batch_features(dataset, idxs, *, boards=None, rules_flags=0):
    """按 dataset 的行号造出 V7 的两份输入。

    Returns:
        ``(spatial, global_features)`` = ``(B,22,19,19) fp16`` / ``(B,19) fp16``。
        dtype 与 `GoBoard.feature_planes_batched` / `feature_v7.py` 一致（fp16），
        AMP 下不必再升精度。

    **对称增强不在这里做**：8 路 dihedral 变换由调用方（预取 worker 或
    `v7_batch_sync`）施加，且**必须与标签用的同一份 `tforms`**（标签侧的
    `next_move` / `future` 会被那一份同步重映射；输入与标签不同源是「loss 照降、
    棋力不涨」的经典静默错）。19 维全局量在棋盘翻转下不变（与 `_build_labels`
    docstring 的口径一致），故只有 22 通道空间量要变换。

    `game_row=None` ⇒ 贴目按 0 处理（`feature_v7._komi_of` 的 NaN 分支口径）：
    主数据集 npz **没有**贴目列，SGF 的 `KM` 在 D0 sidecar（B 组）里。
    后果是全局 ch5（`selfKomi/20`）恒 0、全局 ch18 的 parity 相位按 0 算 ——
    这两维在段 1 拿不到真值，是已知缺口，不在这里假装它有。
    """
    from src.data.feature_v7 import global_features_v7, spatial_channels_v7
    idxs = np.asarray(idxs, dtype=np.int64)

    # `V7PackedDataset` 已经把 22 通道**预算好**并位打包存了（`spatial_packed`）。
    #   那条路上 `boards` / `my_hist` 这些字段根本不存在，也**不该**重算 ——
    #   重算要再做一遍 Benson/seki/劫争，CPU 上比读盘贵一个量级，而且可能与
    #   转换时用的代码版本漂移（那就成了静默的特征错位）。
    if hasattr(dataset, 'sample_spatial'):
        return dataset.sample_spatial(idxs), dataset.sample_global(idxs)

    src = dataset.boards if boards is None else boards
    g = _v7_row_gather(dataset, idxs, src)
    my = np.asarray(dataset.my_hist)[idxs]
    op = np.asarray(dataset.op_hist)[idxs]
    tp = np.asarray(dataset.to_play)[idxs]
    ko = np.asarray(dataset.ko)[idxs]
    b_now = np.asarray(src)[idxs]
    spatial = spatial_channels_v7(
        b_now, tp, ko, my, op,
        prev_board=g.boards[-1], prev_prev_board=g.boards[-2],
        rules_flags=rules_flags,
        prev_valid=g.valid[-1], prev_prev_valid=g.valid[-2])
    gl = global_features_v7(
        None, my, op,
        prev_board=g.boards[-1], prev_prev_board=g.boards[-2],
        rules_flags=rules_flags, to_play=tp,
        board_area=V7_BOARD_SIZE * V7_BOARD_SIZE)
    return spatial, gl

def _dense_move_target(moves, action_size):
    """``(B,)`` 行号 → ``(B, action_size)`` 稠密 one-hot；**-1 ⇒ 全零行**。

    `-1` 不是「随便哪个类」：dataset 的 `next_move` 用 -1 表示「局末手 /
    下一行不是同一局 / 下一手是 pass」，语义是**没有下一手**，对应
    `w['policy_opp'] == 0`。若交给 `F.one_hot(-1)`，PyTorch 的行为不是本仓
    可以依赖的契约（不同版本不同），所以这里**显式**置零 —— 权重本来就是 0，
    全零行既安全又语义正确。

    **设备无关：不许把设备张量送进 numpy**（2026-10-04 云端 旧多卡环境 实测崩）
    ------
    调用方传的是 `move_t`，而它是 `torch.from_numpy(...).to(device)` 的结果
    ⇒ 在 加速器 上是 **设备索引 设备张量**，而 `np.asarray()` 对它抛：

        TypeError: can't convert 设备索引 device type tensor to numpy.
        Use Tensor.cpu() to copy the tensor to host memory first.

    CPU 上恰好能跑（numpy 消费 CPU 张量的 `__array__`）⇒ **本机 CPU 冒烟
    永远发现不了这个 bug**，只有真机 加速器 才会炸。这也是它此前一直没被
    发现的原因，不是「别人都写对了」。

    修法是**按类型分派**而不是无条件 `.cpu()`：`.cpu()` 能让 numpy 转换成功，
    但那样 one-hot 目标会被搬回主机、再在 loss 里搬回设备 ⇒ 每步多两次
    H2D/D2H（`(B, 362)` × 2 项）。直接在设备上 `one_hot` 既修好崩溃，又省掉搬运。
    """
    if isinstance(moves, torch.Tensor):
        # `.detach()`：这一项参与 loss 的图，梯度不经过 one-hot（标签是常量）
        mv = moves.detach().reshape(-1).to(torch.long)
    else:
        mv = torch.as_tensor(np.asarray(moves)).reshape(-1).to(torch.long)
    valid = (mv >= 0) & (mv < int(action_size))
    safe = torch.where(valid, mv, torch.zeros_like(mv))
    out = F.one_hot(safe, int(action_size)).to(torch.float32)
    out[~valid] = 0.0
    return out

def v7_loss_labels(labels_dict, moves, *, action_size=V7_ACTION_SIZE):
    """dataset 的 `labels_dict` → `KataGoV7Loss.forward(out, labels)` 的键集合。

    这是 `src/data/dataset.py::_build_labels` 与 `src/networks/katago_v7_loss.py`
    之间**唯一**的翻译层。两边都不能改（本仓的硬约束），所以差异全部收在这里：

    ==========================  ==============================================
    loss 要的键                 来源
    ==========================  ==============================================
    ``policy_player``           由**本行着法** `moves` 造 one-hot
    ``policy_opp``              由 `labels_dict['next_move']` 造 one-hot
                                （-1 ⇒ 全零行，见 `_dense_move_target`）
    ``outcome``                 直取（**to_play 视角**，三分类 {0胜,1负,2无结果}）
    ``outcome_black``           直取但**不参与** loss（黑方视角，保留给日志/段 3）
    ``ownership`` / ``score`` / 直取（段 1 是占位零值，权重 0）
    ``scoring`` / ``seki`` /
    ``sb_center`` / ``sb_upper``
    ``game_weight``             直取
    ``w``                       直取（**含** `futurepos` / `policy_opp` 等行权重）
    ``futurepos``               **由 `future` 改名**（loss 叫 `futurepos`，
                                dataset 叫 `future`；值域与 -1 哨兵完全一致）
    ==========================  ==============================================

    **`w['futurepos']` 绝不能改成 OR**（这是承重语义，不是风格）：
    loss 的 #11 把 `future` reshape 成 `(b,2,bs²)` 之后**塌成逐样本标量**、
    再乘**一个**权重，而 `_weighted_mean` 是 `(per_sample*weight).mean()`
    （**刻意不除 Σw**）⇒ 权重的最小作用单位是「整块 2×bs²」。
    只活一路时若给 1，那一路的 -1 哨兵会被当真值去拟合 tanh，头会学出一个
    恒 −0.76 的假平面。dataset 给的**与**语义（`w_h0 & w_h1`）是唯一正确的
    口径，本函数**原样透传**，不改。

    **`outcome_black` 不能由 `outcome * to_play` 推出**：`0 * -1 == 0`，
    于是「白胜」会被报成「黑胜」。直接用 dataset 给的键。
    """
    lbl = dict(labels_dict)
    lbl['policy_player'] = _dense_move_target(moves, action_size)
    # `policy_opp` 必须用**对手侧**的着法。`V7PackedDataset` 会给
    #   `next_move_opp`（来自 `policy_opp_rank[:,0]`）；缺席时才退回 `next_move`
    #   —— 那条退路是 board 级路径的旧行为，而在 stdata 上会让 #1 与 #2 两个
    #   loss 项拿到**同一个**目标（π_opp 白训）。
    lbl['policy_opp'] = _dense_move_target(
        labels_dict.get('next_move_opp', lbl['next_move']), action_size)
    lbl['futurepos'] = lbl['future']
    return lbl

def _rebind_futurepos_mmap(dataset):
    """ **spawn 语义下重新打开 boards 的映射，而不是用传进来的那份数据。**

    为什么这是必须的（**实测**结论，不是推测）
    ----------------------------------------
    `mp.Process` 在 Linux 上默认 fork（地址空间整份继承），在 **Windows 上是
    spawn**。spawn 不继承内存：子进程拿到的是参数 **pickle 之后**的副本。而本机
    （numpy 1.26.4 / CPython 3.11）实测：**pickle 一个 `np.memmap` 会把整份数据
    复制进 payload**，往返后的对象丢掉映射信息（`filename` / `offset` 都是
    `None`），即它不再是「按需分页的映射」。
    ⇒ 主数据集的 boards 走 spawn 通道就是 **12.3 GB × worker 数**，症状是 OOM
    或者「每个 worker 各持一份、互相不一致」，**都不会**报「句柄不继承」。
    `tests/test_train_sft_v7.py::test_pickling_a_memmap_materializes_its_
    whole_payload` 把这个前提钉死（payload 字节数 ≥ 数组字节数、映射信息丢失）。

    为什么**重新打开**而不是**继承**
    ------------------------------
    重开后每个 worker 各持一个独立的按需分页映射，页缓存由 OS 在进程间共享，
    内存占用是「被点到的页」而不是「12.3 GB」。
    `dataset._futurepos_boards` 末尾那句 `np.asarray(boards)` 会把 memmap 降级成
    `ndarray` **视图**（共享同一块映射、不复制），所以判「是否还挂着映射」要看
    base 链上有没有 memmap，**不能**判 `isinstance(x, np.memmap)`。

    **绝不在 worker 里走会落盘的那条分支**
    那会把 12.3 GB × worker 数真正写出来（还可能几个进程同时写同一个路径互相
    踩坏）。本函数只把**父进程已经落好的 `.npy` 路径**重新 `np.load` 一次 ——
    那个路径由 `attach_futurepos(source=<.npy>)` 直接给出，或从
    `fp['materialized_paths']` 取回（那只是几个**字符串**的字典，穿过 pickle
    的代价可忽略）。见 `_futurepos_mmap_path`。

    **它依赖父进程已经 warm 过**：只有 warm 过，`materialized_paths` 才被填上，
    worker 才知道该重开哪个文件。`main()` 里 `warm_futurepos()` 因此排在
    `_BatchPrefetcher(...)` **之前**（顺序有测试钉）。

    走的是**公开 API**（`attach_futurepos(source=...)` + `warm_futurepos()`），
    没有伸手进 `dataset.py` 的私有字段：上一个进程留下的 `fp['boards']` 缓存被
    新的 `attach_futurepos` 直接重置（它整体重建 `self._fp`），所以不需要手动
    清缓存，也就不会出现「清了一半」的中间态。

    返回可 mmap 的 boards 数组；**没有可重开的路径时返回 `None`**，调用方退回
    `dataset.boards`（fork 下正确；spawn 下那是**数据集本身**的性质 —— 列本来就在
    内存里、根本不是映射 —— 不是本函数能修的）。
    """
    path = _futurepos_mmap_path(dataset)
    if path is None:
        return None
    dataset.attach_futurepos(source=path, mode='live')
    dataset.warm_futurepos()
    fp = getattr(dataset, '_fp', None)
    return None if not isinstance(fp, dict) else fp.get('boards')

def _futurepos_mmap_path(dataset):
    """从（已被 pickl 过来的）futurepos 配置里取「可以直接 ``np.load`` 的 .npy」。

    两条命中路径：
    1. `fp['materialized_paths']['boards']` —— 父进程跑过 `materialize_dataset`
        留下的产物路径（只有字符串 ⇒ 能安全穿过 spawn 的 pickle）；
    2. `fp['source']` 是路径 —— `attach_futurepos(source=<.npy>)` 的直接形态。

    返回 `None` 的两种情况：futurepos 没启用（`fp is None` / `mode != 'live'`）、
    或来源是**数组**（那已经在 pickle 里整份传过来了，再开一次没有意义）。
    """
    fp = getattr(dataset, '_fp', None)
    if not isinstance(fp, dict) or fp.get('mode') != 'live':
        return None
    paths = fp.get('materialized_paths')
    if isinstance(paths, dict) and paths.get('boards'):
        return os.fspath(paths['boards'])
    src = fp.get('source')
    if src is None or isinstance(src, (str, bytes, os.PathLike)):
        return None if src is None else os.fspath(src)
    return None

def attach_soft_index(dataset, path, data_npz=None):
    """把软标签索引挂到数据集上（`--soft-index` 的实现）。

    产物格式（与 `scripts/build_soft_index.py` / `src/data/kata_label_join.py`
    的 `build_soft_index` 一字对齐）::

        idx     int64  (M,)      数据集行号
        policy  float16(M, 362)  对应的 KataGo 访问分布（行和 ≈ 1）

    必须在**预取器 fork 之前**调用：软标签挂在 dataset 对象上，fork 之后
    再挂就只有父进程看得见，worker 会继续造 `soft_mask` 全 0 的批 —— 而训练
    不报任何错，只是「软标签训了个寂寞」。

    Args:
        data_npz: 主数据集 npz 路径。给了就做**防陈旧校验**（2026-10-06 事故）：
            把产物 `cache_meta` 里记录的数据集指纹（行数等）与**当前**数据集
            现算指纹比对，行数不一致 ⇒ SystemExit。事故形态：数据集重建、
            labels 续跑/重打之后 `soft_index.npz` 没有重建，训练直接吃旧文件
            —— 行号全体错位，policy 与局面**逐行无关**（真机实测：
            train_top1 崩到 0.2%、policy CE 钉在均匀上界 5.85、argmax 30.8%
            落在已占点上）。本校验只算文件指纹，秒级。
            不给 `data_npz`（单测/旧调用）则跳过。
    """
    z = np.load(path, allow_pickle=False)
    missing = [k for k in SOFT_INDEX_KEYS if k not in z.files]
    if missing:
        raise KeyError(
            f'--soft-index {path} 缺字段 {missing}；现有 {sorted(z.files)}。'
            f'请用 scripts/build_soft_index.py 重新生成（它是唯一的产物写者）。')
    if data_npz is not None:
        if 'cache_meta' not in z.files:
            print(f'[soft] ⚠ {path} 没有 cache_meta 指纹（旧版产物），'
                f'无法校验新鲜度 —— 建议用 scripts/build_soft_index.py 重建',
                flush=True)
        else:
            import json as _json  # noqa: PLC0415
            from src.data.kata_label_join import npz_fingerprint  # noqa: PLC0415
            meta = _json.loads(str(np.asarray(z['cache_meta']).reshape(-1)[0]))
            ds_meta = (meta or {}).get('dataset') or {}
            cur = npz_fingerprint(data_npz, id_key='game_ids')
            # 行数不符 = 行号全体平移 ⇒ **硬失败**（2026-10-06 真机事故就是它：
            # 数据集重建 +61,512 行，旧索引的行号指向完全不同的局面）。
            if ds_meta.get('rows') not in (None, cur['rows']):
                raise SystemExit(
                    f'--soft-index {path} 是对**旧版数据集**建的'
                    f'（索引时 {ds_meta.get("rows")} 行，当前 {cur["rows"]} 行）'
                    f'⇒ 行号全体错位、policy 与局面逐行无关（2026-10-06 事故）。\n'
                    f'请重建后再训：\n'
                    f'  python scripts/build_soft_index.py --data {data_npz} '
                    f'--labels <kata_labels.npz> --out {path} '
                    f'--materialized-dir tmp/materialized')
            # mtime/size/game_id 去重数不符只告警：跨机拷贝会改 mtime，硬失败
            # 会误伤；但它们值得被看见。
            drift = [k for k in ('n_distinct', 'mtime_ns', 'size')
                    if ds_meta.get(k) not in (None, cur.get(k))]
            if drift:
                print(f'[soft] ⚠ {path} 相对其构建时的数据集有字段漂移：{drift}'
                    f'（行数一致 ⇒ 行号仍有效；若换过数据内容请重建索引）',
                    flush=True)
    idx = np.asarray(z['idx']).ravel()
    pol = np.asarray(z['policy'])
    diag = dataset.attach_soft(idx, pol)
    diag.update({'path': os.path.abspath(path),
                'index_rows': int(idx.size),
                'policy_shape': tuple(int(x) for x in pol.shape),
                'hit_rate': (int(idx.size) / max(len(dataset), 1))})
    return diag

def _npz_looks_packed(path):
    """这个 npz / 目录里有没有 V7 stdata 分片（含 `spatial_packed`）。

    **只读 zip 头，不载数据**（`np.load` 对 npz 是惰性的），所以在「加载数据集
    之前」廉价地问一句是可行的 —— 这正是早期守卫需要的。

    判据刻意用**文件内容**而不是文件名：目录模式下同一个目录里可能同时躺着
    两种分片，名字（`stdata_v7_s*.npz`）只是约定、不是保证（见
    `v7_packed_dataset.py` 顶部关于「现有分片生成于 col22 接进转换之前」的说明）。
    """
    import glob as _glob
    import numpy as _np
    cands = ([path] if os.path.isfile(path)
             else sorted(_glob.glob(os.path.join(path, '**', '*.npz'),
                                    recursive=True)))
    for p in cands:
        try:
            with _np.load(p, allow_pickle=False) as z:
                if 'spatial_packed' in z.files:
                    return True
        except Exception:      # noqa: BLE001 — 探测失败按「不是分片」处理
            continue
    return False

def split_train_eval_by_game(dataset):
    """按棋局把**行号**切成 train / eval 两侧，返回
    ``(train_idx, eval_idx, 总棋局数, 训练棋局数)``；`dataset.game_ids is None`
    时返回 `None`（调用方走「按行随机切」的退路）。

    防泄漏：同一棋局的相邻位置若同时落在两侧，eval 指标会虚高。

    ⚠⚠ **`dataset.game_ids` 必须在这里取一次，且绝不能进循环。**
    `V7PackedDataset.game_ids` 是 **property**，每次访问都重新
    `_gather('game_ids', arange(N))` 跑一遍全量（`searchsorted` + 花式索引，
    **O(N)**）。原实现写成
    ``[i for i in range(n) if dataset.game_ids[i] in train_game_set]``
    —— n 次迭代 × 每次 O(N) 重建 = **O(N²)**。

    2026-10-11 真机事故：C 段（stdata 分片，3.1M 行）启动后**卡死在按棋局分割**，
    无任何报错也无日志，栈底（Ctrl-C 后）停在 `numpy/lib/format.py:_read_bytes`。
    B 段同一条代码路径没事，因为 `V7Dataset.game_ids` 是 `__init__` 里的普通
    属性、索引 O(1) —— **同一段代码，两条数据路径复杂度差一个平方级**，
    这就是「只有 C 段卡」的原因。

    修法两处：取一次属性 + 用 `np.isin` 向量化（`np.flatnonzero` 给出的
    升序索引与原列表推导逐字一致）。语义、`rng = default_rng(0)` 的种子、
    0.98 的切分比例全部不变。
    """
    gids = dataset.game_ids          # ← 就这一次
    if gids is None:
        return None
    gids = np.asarray(gids)
    unique_games = np.unique(gids)
    rng = np.random.default_rng(0)
    rng.shuffle(unique_games)
    n_train_games = int(len(unique_games) * 0.98)
    # `set(...)` 与原实现同义；`fromiter` 只是为了喂给 np.isin（unique_games
    # 无重复 ⇒ 集合大小恰为 n_train_games，count 断言得住）。
    train_games = np.fromiter(set(unique_games[:n_train_games]),
                              dtype=np.int64, count=n_train_games)
    is_train = np.isin(gids, train_games)
    # ⚠ `rng` 必须**一并返回**：调用方（main()）的 epoch 循环里还有
    #   `rng.shuffle(train_idx)`，它复用**同一个** Generator —— 即棋局洗牌之后
    #   接着继续抽，而不是重新播种。搬进 helper 时若不把这个句柄带出来，
    #   主路径（`game_ids` 非 None，也就是 V7 / C 段全部）会在 epoch 循环里
    #   `UnboundLocalError: local variable 'rng' referenced before assignment`
    #   （2026-10-11 真机事故；而 repo 里 2098 项测试全绿，因为没有测试跑过
    #   main() 的分割之后那段）。
    #   重新播种**也不行**：那会改变每个 epoch 的洗牌序列，破坏可复现性。
    return (np.flatnonzero(is_train), np.flatnonzero(~is_train),
            len(unique_games), n_train_games, rng)

def narrow_to_soft_rows(train_idx, dataset):
    """`--soft-only-sampling`：把训练行索引空间收窄到「有软标签的行」。

    段 2 的决定（spec §1.2）：**只训软行**，而不是全量混训 / 靠权重混 ——
    同一个 head 同时收到搜索分布与人类 one-hot 会去折中而不是学搜索；
    `--soft-weight 0` 关不掉（那是「开了软标签但 99% 样本仍在教 one-hot」的
    静默半吊子）。与 Phase 4 item 3 的滑动窗口**正交**，两者可叠加。

    收窄到 0 行必须**报错**而不是退回全量：静默退回正是本函数要防的那个
    失败模式（用户以为在跑段 2，实际在跑段 1）。
    """
    # 先钉成 int64 再用。上游按棋局切分是 `np.array([...])` 的推导式，
    #   当棋局数太少（`int(局数 * 0.98) == 0`）时它返回**空**数组，而
    #   `np.array([])` 的 dtype 是 float64 —— 直接拿去索引会抛
    #   「arrays used as indices must be of integer」，把「这批数据切不出
    #   训练集」这件清楚的事报成一个 numpy 内部错误。
    train_idx = np.asarray(train_idx, dtype=np.int64)
    if train_idx.size == 0:
        raise SystemExit(
            '--soft-only-sampling 之前的**训练集就是空的**，所以无法收窄。\n'
            '  最常见原因：按棋局切分要留 2% 做验证集，而这批数据棋局数太少'
            '（`int(棋局数 * 0.98) == 0`）⇒ 全被划去验证集了。\n'
            '  这与软标签无关，别去查软索引。')
    keep = dataset.soft_row_mask()
    if keep.shape[0] != len(dataset.moves):
        raise SystemExit(
            f'软标签掩码长度 {keep.shape[0]} ≠ 数据集行数 '
            f'{len(dataset.moves)} ⇒ 软索引与数据不是同一份，别硬跑。')
    out = train_idx[keep[train_idx]]
    if out.size == 0:
        raise SystemExit(
            '--soft-only-sampling 之后训练行为 0：软标签与训练集没有交集'
            '（索引陈旧？散列口径漂移？）。**不要**把它当成「这批局面真的没标签」'
            '—— 先跑 scripts/build_soft_index.py 看它的缓存告警。')
    return out

def load_dataset(path):
    """加载单个 .npz 训练集。"""
    d = np.load(path, allow_pickle=False)
    # 只作为 V7Dataset 的基类使用；V7 的特征装配固定 22 通道，与父类
    # `n_channels`（特征平面布局）无关。
    return SupervisedDataset({k: d[k] for k in d.files})

def _concat_dicts(dicts):
    """按相同 key 沿第 0 轴拼接多个数据 dict（字段形状一致）。"""
    out = {}
    for k in dicts[0].keys():
        out[k] = np.concatenate([dd[k] for dd in dicts], axis=0)
    return out

def load_from_path(path, board_size, max_games_per_tgz=0, v7=True,
                games_npz=None):
    """加载 V7 训练数据（`v7` 参数仅为兼容旧调用，恒为 V7）。

    两种**布局**，都走同一个 22 通道模型（10,529,929 参数）：

    - stdata 分片（含 ``spatial_packed``）→ `V7PackedDataset`；
    - board 级语料（含 ``boards`` / ``my_hist`` / ``moves``）→ `V7Dataset`。

    判据用「文件里有没有 `spatial_packed`」而不是文件名：目录模式下
    一个目录里可能同时躺着两种分片。与早期守卫共用 `_npz_looks_packed`
    （那里在加载数据集**之前**就要回答同一个问题），避免两份实现漂移。
    """
    import numpy as _np

    def _looks_packed(p: str) -> bool:
        try:
            with _np.load(p, allow_pickle=False) as z:
                return 'spatial_packed' in z.files
        except Exception:
            return False

    if os.path.isfile(path):
        cands = [path]
    else:
        cands = sorted(glob.glob(os.path.join(path, '**', '*.npz'),
                                 recursive=True))
    packed = [p for p in cands if _looks_packed(p)]
    if packed:
        from src.data.v7_packed_dataset import load_v7_packed

        ds = load_v7_packed(packed[0] if len(packed) == 1 else path)
        print(f"[data] V7 分片（预算特征）：{ds.describe()}")
        return ds
    if os.path.isdir(path):
        tgzs = (sorted(glob.glob(os.path.join(path, '**', '*.tgz'), recursive=True))
                + sorted(glob.glob(os.path.join(path, '**', '*.tar.gz'), recursive=True)))
        npzs = sorted(glob.glob(os.path.join(path, '**', '*.npz'), recursive=True))
        # 直接子目录也作为数据源（build 支持递归解析目录内的 .sgf，
        # 例如 data/games/ 这种已解压的棋谱目录）
        subdirs = sorted(d for d in glob.glob(os.path.join(path, '*'))
                        if os.path.isdir(d) and d not in npzs)
        dicts = []
        n_games_total = 0
        n_skip_total = 0

        def _try_build(src):
            """build 可能对单个分片返回 0 有效局并抛 RuntimeError，这里吞掉并跳过。"""
            _log = logging.getLogger('train')
            try:
                d, n_games, skip = build(src, board_size, max_games_per_tgz)
            except RuntimeError as e:
                _log.warning("[data] 跳过分片 %s：%s", src, e)
                return None, 0, 0
            if n_games == 0:
                _log.warning("[data] 跳过分片 %s：0 有效局（与 --board-size %d 不匹配或空）",
                            src, board_size)
                return None, 0, 0
            return d, n_games, skip

        for tg in tgzs + subdirs:
            d, n_games, skip = _try_build(tg)
            if d is not None:
                dicts.append(d)
                n_games_total += n_games
                n_skip_total += skip
        print(f"[data] 已解析 {len(dicts)} 个有效分片，有效局 {n_games_total}，跳过 {n_skip_total}")
        for npz in npzs:
            dd = np.load(npz, allow_pickle=False)
            dicts.append({k: dd[k] for k in dd.files})
        if not dicts:
            raise RuntimeError(
                f"目录 {path} 下未解析到任何有效棋谱，请检查 --board-size 是否与棋谱尺寸匹配")
        merged = _concat_dicts(dicts)
        print(f"[data] 合并后样本数 {merged['boards'].shape[0]}")
        from src.data.v7_dataset import V7Dataset
        return V7Dataset(merged, **_sidecar_kwargs(merged, games_npz))
    from src.data.v7_dataset import V7Dataset
    # `load_dataset` 返回的是**已构造好的 SupervisedDataset**，不是 dict。
    # V7Dataset 是它的子类且只多两样东西（重建历史列 + 22 通道装配），
    # 所以直接搬它已加载好的数组，比重新 np.load 一遍 469 MB 划算得多。
    base = load_dataset(path)
    return V7Dataset({k: getattr(base, k) for k in (
        'boards', 'my_hist', 'op_hist', 'ko', 'moves', 'values', 'to_play',
        'game_ids', 'game_weights', 'winrates') if hasattr(base, k)},
        **_sidecar_kwargs(base, games_npz))

_worker_dataset = None  # multiprocessing worker 进程中由 initializer 设置

def _prefetch_worker_init(dataset):
    """multiprocessing worker 初始化：在子进程中保存 dataset 引用。"""
    global _worker_dataset
    _worker_dataset = dataset

# ---- A3 · labels_dict 的主进程侧工具 --------------------------------------
# **必须放在 `_prefetch_worker` 之前**：`tests/test_prefetch_fork_order.py::
# test_prefetch_workers_do_not_touch_cuda_or_npu` 对源码做的是**切片**扫描 ——
# 它取 worker 函数定义处到 `_BatchPrefetcher` 类定义处之间的那一段，禁止其中
# 出现设备相关字面量。下面这几个函数里 `.to(device)` 是**必需**的（张量转换
# 只允许发生在主进程，见 A3），放进切片会让那条测试变红 —— 而那条测试要守的
# 判据是「worker 纯 numpy」，这里不是 worker。
# 这段注释本身也不能出现 worker 定义的那一行源码：切片用的是 `str.find`，
#   第一个匹配就会被注释里的字面量抢走。
# --------------------------------------------------------------------------


def _concat_label_dicts(dicts):
    """把各子块的 `labels_dict` 沿 **batch 轴**拼成整批（顶层入口）。

    `w` 是**嵌套 dict** ⇒ 拼接必须递归（见 `_concat_tree`）。键集合必须
    一致：同一份 dataset 造出来的 dict 形状恒定（`SupervisedDataset.
    _build_labels`），所以这里做**严格**校验而不是取交集 —— 少一个键就是
    「某个子块用了旧契约」，宁可炸。
    """
    if not dicts:
        raise ValueError('_concat_label_dicts: 没有可拼的子块')
    return _concat_tree(dicts)

def _concat_tree(vals):
    """递归拼接：叶子是 numpy（沿 batch 轴），中间层是 dict。

    `vals` 是「同一层、同一父键」在各子块里的取值列表。**键集合在每一层都做
    对称校验**（不只查「后者缺前者有的」，也查「后者多出前者没有的」）：少一个
    `w` 里的权重项同样会被静默丢掉，而症状是「某个权重恒 0」，没人会想到是
    拼接时丢的。
    """
    out = {}
    keys0 = set(vals[0])
    for v in vals[1:]:
        if set(v) != keys0:
            raise KeyError(
                f'labels_dict 键集合在子块之间不一致：缺 {sorted(keys0 - set(v))}、'
                f'多 {sorted(set(v) - keys0)}（契约分叉）')
    for k, v0 in vals[0].items():
        if isinstance(v0, dict):
            out[k] = _concat_tree([v[k] for v in vals])
        else:
            out[k] = np.concatenate([v[k] for v in vals], axis=0)
    return out

def _labels_dict_to_tensors(d, device=None):
    """numpy 的 `labels_dict` → 同 device 的张量 dict（**递归**）。

    与 `SupervisedDataset.sample_batch(labels=True)` 用同一套口径（含嵌套的
    `w`）：**只有一种 payload 形状**是 A3 的全部意义。
    """
    def conv(x):
        if isinstance(x, dict):
            return {k: conv(v) for k, v in x.items()}
        # 标签张量来自 pageable 的 numpy 内存：直接 `.to(device, non_blocking=True)`
        # 在 CUDA 上会对**未固定**内存发起异步 H2D，偶发 `CUDA error: misaligned
        # address`（见 2330 附近崩溃栈，全仓其它搬运路径都不这么写）。与
        # `v7_to_device` / 12 通道路径同口径：CUDA 上先 `pin_memory()` 再非阻塞搬运；
        # 其余后端（非 CUDA）走普通 `.to`。`ascontiguousarray` 防御非连续数组。
        t = torch.from_numpy(np.ascontiguousarray(x))
        if device is not None and str(device).split(':')[0] == 'cuda':
            return t.pin_memory().to(device, non_blocking=True)
        return t.to(device) if device is not None else t
    return {k: conv(v) for k, v in d.items()}

def v7_batch_sync(dataset, idxs, device=None, *, rng=None, augment=True):
    """同步取一个 V7 batch（`--prefetch-workers <= 1` 时的回退路径）。

    返回 ``(spatial, gl, moves, labels_dict)``，前两项仍是 numpy（与预取器路
    径**同形**），由 `v7_to_device` 统一搬到设备上 ⇒ 两条取批路径的下游代码
    完全一样，回退时不会出现「一边是 numpy 一边是张量」的分支。
    """
    idxs = np.asarray(idxs, dtype=np.int64)
    if rng is None:
        rng = np.random.default_rng()
    tforms = (rng.integers(0, 8, size=idxs.size) if augment
            else np.zeros(idxs.size, dtype=np.int64))
    moves, lbl = _v7_labels_and_moves(dataset, idxs, tforms)
    sp, gl = v7_batch_features(dataset, idxs)
    # 返回 raw spatial + tforms，增强在主循环用 `_dihedral_batch_torch` 上 GPU 做
    # （与前后向重叠）。tforms 与 moves/labels 同源，输入/标签仍一致。
    return sp, gl, moves, lbl, tforms

_V7_TENSOR_FALLBACK_LOGGED = False


def v7_batch_sync_tensor(dataset, idxs, device=None, *, rng=None,
                         augment=True, rules_flags=0):
    """同步取一个 V7 batch，22 通道特征走**张量路径**（`--feature-backend tensor`）。

    与 :func:`v7_batch_sync` **同形**返回 ``(spatial, gl, moves, lbl, tforms)``，
    但前两项是**已在 `device` 上**的 torch 张量（fp16）——主循环用
    ``torch.is_tensor(spatial)`` 判别后跳过 `v7_to_device`（对齐其浮点语义：
    全精度才升 fp32）。moves/labels/tforms 与 numpy 路径**同源同形**（同一份
    `tforms` 同时喂特征与标签，`_v7_labels_and_moves` 的口径不变）。

    **packed 数据集不走张量**：`V7PackedDataset` 的 22 通道是离线预算好的位
    打包平面，重算只会更慢（`v7_batch_features` 的 docstring 写明贵一个量级），
    检测到 `sample_spatial` 直接走 numpy 路径原样返回。

    **回退链**：非 packed 路径上任何异常（torch 不可用 / 内核 bug / 输入形态
    未覆盖）都回落到 :func:`v7_batch_features` 的 numpy 结果，只告警一次
    （每进程一条日志，训练循环里刷屏比慢更糟）。
    """
    idxs = np.asarray(idxs, dtype=np.int64)
    if rng is None:
        rng = np.random.default_rng()
    tforms = (rng.integers(0, 8, size=idxs.size) if augment
            else np.zeros(idxs.size, dtype=np.int64))
    moves, lbl = _v7_labels_and_moves(dataset, idxs, tforms)
    if hasattr(dataset, 'sample_spatial'):
        sp, gl = v7_batch_features(dataset, idxs)
        return sp, gl, moves, lbl, tforms

    global _V7_TENSOR_FALLBACK_LOGGED
    try:
        src = dataset.boards
        g = _v7_row_gather(dataset, idxs, src)
        my = np.asarray(dataset.my_hist)[idxs]
        op = np.asarray(dataset.op_hist)[idxs]
        tp = np.asarray(dataset.to_play)[idxs]
        ko = np.asarray(dataset.ko)[idxs]
        b_now = np.asarray(src)[idxs]
        from src.features.v7_tensor import v7_features_tensor
        sp, gl = v7_features_tensor(
            b_now, tp, ko, my, op,
            prev_board=g.boards[-1], prev_prev_board=g.boards[-2],
            rules_flags=rules_flags,
            prev_valid=g.valid[-1], prev_prev_valid=g.valid[-2],
            board_area=V7_BOARD_SIZE * V7_BOARD_SIZE, device=device)
        return sp, gl, moves, lbl, tforms
    except Exception as exc:  # noqa: BLE001 —— 回退链入口，故意宽
        if not _V7_TENSOR_FALLBACK_LOGGED:
            _V7_TENSOR_FALLBACK_LOGGED = True
            print(f'[v7-tensor] 张量特征路径不可用，回退 numpy：{exc!r}',
                  flush=True)
        sp, gl = v7_batch_features(dataset, idxs)
        return sp, gl, moves, lbl, tforms


def v7_to_device(x, device, amp_dtype, *, pin=False):
    """V7 输入的 H2D：AMP 下保持 planes 的 **fp16**，全精度才升 fp32。

    与主循环里 12 通道那段**同口径**（同一条「不白带一倍 H2D 字节数」的判据）。
    V7 走的是默认 contiguous 布局、**没有** channels_last 那一摊，所以不需要
    numpy 端转置；`pin` 只在 CUDA 上开（加速器/CPU 的 pin_memory 语义不同，
    12 通道那条路也是只在 `_backend == 'cuda'` 时 pin）。

    ⚠ **非浮点输入必须在设备上转成 `amp_dtype`**（2026-10-11 真机 C 段事故）。
    `V7PackedDataset.spatial` 解位打包后是 **`bool`**（`unpack_binary_input`
    的天然类型，`spatial` 的 docstring 里写着），而旧的「`amp_dtype != float32`
    就原样保留」在 BF16（A100 就是）下把 **bool 一路放行到卷积**：

        RuntimeError: Input type (CUDABoolType) and weight type
                      (CUDABFloat16Type) should be the same

    这条路此前从未跑通过 —— C 段每一次尝试都死在更早的地方（分片静默加载期、
    按棋局分割的 O(N²)、`rng` 未定义），所以这个缺陷一直被挡着。

    **为什么在设备上转而不是 CPU 上转**：bool 只有 **1 字节**，比 fp16 还省一半
    H2D。先在 CPU 转成 fp32 恰好把这个优势抵掉（还多一次全张量拷贝），
    而设备侧那一次 cast 是按带宽走的、几乎免费。
    """
    t = torch.from_numpy(np.ascontiguousarray(x))
    # bool / uint8 之类：先按原样过线（1 字节），到设备再转浮点。
    _non_float = not torch.is_floating_point(t)
    if not _non_float and amp_dtype == torch.float32:
        t = t.float()
    if pin:
        t = t.pin_memory()
    t = t.to(device, non_blocking=True)
    return t.to(amp_dtype) if _non_float else t

def _v7_labels_and_moves(dataset, idxs, tforms):
    """V7 路径的「本行着法 + 标签」，**用调用方给的那份 `tforms`**。

    为什么不用 `dataset.sample_batch_numpy(..., labels=True)`
    -------------------------------------------------------
    那条路径内部自己抽 `tforms` 并同时施加到 `states` 与 `_build_labels`，调用方
    **拿不到那份 `tforms`**。V7 需要用同一份去变换 22 通道空间量，于是只有两种
    选择：(a) 反推，(b) 自己抽。选 (b)。

    (a) 反推（比对 8 个候选变换的结果）有一个**静默失败**的洞：当盘面本身对某组
    变换不变时（空盘、对称局面；训练早期大量如此），8 个候选输出**完全相同**，
    反推会挑一个**不一定等于真值**的 `t`，而标签是按真值重排过的 ⇒ 输入与标签
    不同源。这类错不报错、loss 照降、只有棋力不涨。

    ⇒ 这里显式抽 `tforms`，并把它同时喂给空间量与 `_build_labels`。
    `_build_labels` 是本仓唯一的标签构造器（`sample_batch_numpy` 的 labels 分支
    就是 `self._build_labels(idxs, tforms, augment)`，一字不差），而本任务不得
    改动 `src/data/dataset.py`，所以这是唯一能拿到「与输入同源的那份 tforms」的
    入口。`tests/test_train_sft_v7.py::test_v7_labels_match_dataset_under_same_tform`
    把本函数与 `sample_batch_numpy` 在**固定 tforms 下**逐项对拍，防它漂移。

    `moves` 的口径逐字照抄 `sample_batch_numpy`：非法/越界归一到 `bs*bs`（pass 类），
    且**只有** `0 <= mv < bs*bs` 被重映射。
    """
    from src.data.dataset import permute_move_vector
    bs = dataset.board_size
    idxs = np.asarray(idxs, dtype=np.int64)
    # `V7PackedDataset` 每行**自带**该行的目标着法，`_build_labels` 已经把它
    #   放进 `next_move`（并按同一 tform 重编号过）。若在这里再走 board 级路径的
    #   `moves[idxs+1]`，会取到**下一行**的答案 —— 监督信号整体错位一行，
    #   而形状完全合法、不报错。所以本类必须直接用 `next_move`。
    if hasattr(dataset, 'sample_spatial'):
        lbl = dataset._build_labels(idxs, tforms, True)
        moves = np.asarray(lbl['next_move'], dtype=np.int64).copy()
        return moves, lbl

    moves = np.full(len(idxs), bs * bs, dtype=np.int64)
    mv = np.asarray(dataset.moves[np.asarray(idxs, dtype=np.int64)],
                    dtype=np.int64)
    valid = (mv >= 0) & (mv < bs * bs)
    moves[valid] = mv[valid]
    permute_move_vector(moves, tforms, bs)
    return moves, dataset._build_labels(np.asarray(idxs, dtype=np.int64),
                                        tforms, True)

def _dihedral_batch(x, tforms):
    """对 ``(B,C,H,W)`` 施加逐行 8 路 dihedral 变换（4 旋转 × 2 镜像）。

    与 `dataset.sample_batch_numpy` 的向量化增强**同一套约定**：
    `t >= 4` 先翻 W 轴（`[..., ::-1]`），`k = t % 4` 再顺时针转 `k`（numpy 的
    `np.rot90` 是逆时针，故取 `-k`）。口径分叉的症状与漏同步重排着法完全一样
    （静默错标签），所以这段复制品在这里显式写出来并由
    `tests/test_train_sft_v7.py::test_dihedral_matches_dataset_augmentation`
    与 dataset 的实现对拍。
    """
    x = np.asarray(x)
    out = np.empty_like(x)
    for t in range(8):
        mask = tforms == t
        if not mask.any():
            continue
        arr = x[mask]
        if t >= 4:
            arr = arr[:, :, :, ::-1]
        k = t % 4
        if k:
            arr = np.rot90(arr, k=-k, axes=(2, 3))
        out[mask] = arr
    return out

def _dihedral_batch_torch(x, tforms):
    """torch 版 8 路 dihedral，语义与 :func:`_dihedral_batch` 逐位一致。

    ``x``: ``(B,C,H,W)`` 张量（CUDA 上即在 GPU 做增强，与前后向同流重叠）；
    ``tforms``: ``(B,)`` 长整型。约定同 numpy 版：``t>=4`` 先翻 W 轴（末维），
    ``k=t%4`` 再顺时针转 ``k``（torch.rot90 取逆时针，故 ``k`` 取负）。
    纯索引/翻转，无算术，fp16 下与 numpy 版逐位相同。
    """
    out = x.clone()
    for t in range(8):
        mask = (tforms == t)
        if not mask.any():
            continue
        sub = x[mask]
        if t >= 4:
            sub = sub.flip(-1)
        k = t % 4
        if k:
            sub = torch.rot90(sub, k=-int(k), dims=(2, 3))
        out[mask] = sub
    return out
