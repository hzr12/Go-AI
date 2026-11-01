"""V7 端到端冒烟训练（tracer bullet）：mock 数据 → V7 标签 → NbtTfNet → 12 项 loss。

它回答一个问题：**整条链真的能学吗** —— npz 读取 → V7Dataset 取批 →
`to_v7_loss_labels` → NbtTfNet/KataGoConv → KataGoV7Loss → 反传 → 优化器，
一步都不缺地跑几十步，看逐项 loss 是否下降。

P0-1 起默认数据源是 `data/mock_sft.npz`（`scripts/make_mock_data.py` 生成：
19×19、~512 行随机合法对局，schema 与 build_dataset 产物逐列同形）。
取批/标签路径是 `V7Dataset.sample_batch_v7` → `to_v7_loss_labels`，与
`train_sft` 的生产路径逐位同形（`tests/test_v7_dataset.py` 有对拍钉住），
只是没有预取 worker 与 DDP。

所以这里的代码刻意**不追求快**：单进程、batch 8、几百行数据、几十步。
它要的是「每一项 loss 都从随机噪声级别掉下来」。

 **只读数据，不写任何产物**（不落盘 checkpoint、不改仓库文件）。

用法::

    python scripts/smoke_train_v7.py --arch nbt --steps 21
    python scripts/smoke_train_v7.py --arch conv --steps 21
    python scripts/smoke_train_v7.py --data path/to/other.npz --rows 256
"""

import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.v7_dataset import V7Dataset, to_v7_loss_labels   # noqa: E402
from src.networks.katago_v7_loss import KataGoV7Loss           # noqa: E402

DEFAULT_DATA = os.path.join('data', 'mock_sft.npz')


def load_rows(path, max_rows=None):
    """单 npz → `V7Dataset`（`train_sft.load_dataset` 的 V7 版，少一层包装）。

    `V7Dataset` 构造时会重建 my_hist/op_hist 并抽查（默认 4096 行），
    构造通过本身就等于跑了一遍历史列口径的回归检查。
    """
    d = np.load(path, allow_pickle=False)
    data = {k: d[k] for k in d.files}
    d.close()
    if max_rows:
        data = {k: v[:int(max_rows)] for k, v in data.items()}
    ds = V7Dataset(data)
    n = ds.boards.shape[0]
    n_games = int(ds.game_ids.max()) + 1
    print(f'读了 {path}：{n} 行（{ds.boards.shape[1]}×{ds.boards.shape[2]}），'
          f'{n_games} 局', flush=True)
    return ds


def to_device_labels(lbl, device):
    """`sample_batch_v7` + `to_v7_loss_labels` 的标签 dict → 张量。

    与旧 stdata 路径的 `split_inputs` 同构：tuple/dict 递归、numpy→torch、
    统一搬设备。batch 已是按行取好的，不再做 ``v[idxs]`` 索引。
    """
    sub = {}
    for k, v in lbl.items():
        if isinstance(v, tuple):
            sub[k] = tuple(torch.as_tensor(x, device=device) for x in v)
        elif isinstance(v, dict):
            sub[k] = {kk: torch.as_tensor(vv, device=device)
                      for kk, vv in v.items()}
        else:
            sub[k] = torch.as_tensor(v, device=device)
    return sub


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=DEFAULT_DATA,
                    help='npz 数据源（默认 data/mock_sft.npz，'
                         '可用 scripts/make_mock_data.py 重新生成）')
    ap.add_argument('--rows', type=int, default=None,
                    help='只用前 N 行（默认全部）')
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--steps', type=int, default=40)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--arch', default='nbt', choices=['nbt', 'conv'],
                    help='nbt=官方 b10c384h6nbttflrs（默认）| '
                         'conv=官方 b15c192（SE/gpool ResNet）')
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(0)

    ds = load_rows(args.data, args.rows)
    n = ds.boards.shape[0]
    print(f'用 {n} 行训练，batch={args.batch}，steps={args.steps}，'
          f'arch={args.arch}', flush=True)

    if args.arch == 'conv':
        from src.networks.katago_conv import build_katago_conv_net
        model = build_katago_conv_net()
    else:
        from src.inference import _build_for_in_channels
        model = _build_for_in_channels(22)
    model = model.to(device)
    model.train()
    print(f'模型参数量 {sum(p.numel() for p in model.parameters()):,}', flush=True)
    lossf = KataGoV7Loss().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    first = last = None
    t0 = time.perf_counter()
    for step in range(args.steps):
        idx = np.sort(np.random.default_rng(step).choice(
            n, size=min(args.batch, n), replace=False))
        # 取批 + 对称增强（tforms 同时喂空间量与标签，不会「输入翻了标签没翻」）
        sp, gl, mv, lbl = ds.sample_batch_v7(
            idx, rng=np.random.default_rng(10_000 + step), augment=True)
        sub = to_device_labels(to_v7_loss_labels(lbl, mv), device)
        sp = torch.as_tensor(np.asarray(sp), dtype=torch.float32, device=device)
        gl = torch.as_tensor(np.asarray(gl), dtype=torch.float32, device=device)
        out = model(sp, gl)
        res = lossf(out, sub)
        opt.zero_grad(set_to_none=True)
        res['loss'].backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        snap = {k: float(v.detach()) if torch.is_tensor(v) else float(v)
                for k, v in res['weighted'].items()}
        snap['_loss'] = float(res['loss'].detach())
        snap['_gnorm'] = float(gn)
        if step == 0:
            first = snap
        last = snap
        if step % 10 == 0 or step == args.steps - 1:
            print('step %3d  loss=%10.4f  |g|=%8.3f  %s'
                  % (step, snap['_loss'], snap['_gnorm'],
                     ' '.join('%s=%.3f' % (k, v) for k, v in snap.items()
                              if not k.startswith('_'))), flush=True)
    print('\n用时 %.1fs' % (time.perf_counter() - t0), flush=True)
    print('%-18s %12s %12s %9s' % ('term', 'step0', 'last', 'change'))
    worse = []
    for k in first:
        if k.startswith('_'):
            continue
        a, b = first[k], last[k]
        chg = (b - a) / max(abs(a), 1e-9) * 100
        print('%-18s %12.5f %12.5f %+8.1f%%' % (k, a, b, chg))
        if chg > 5 and abs(a) > 1e-6:
            worse.append((k, a, b, chg))
    if worse:
        print('\n 变差的项：')
        for k, a, b, c in worse:
            print('   %-16s %.5f -> %.5f (%+.1f%%)' % (k, a, b, c))
    else:
        print('\n 全部加权项都下降')


if __name__ == '__main__':
    main()
