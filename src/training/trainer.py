# -*- coding: utf-8 -*-
"""``trainer`` —— 设备选择 / 建网 / 优化器与检查点 / 日志与 swanlab 后端。

原 ``scripts/train_sft.py`` 的 ``_auto_select_device`` / ``_check_training_env`` /
``build_katago_v7_net`` / ``build_adamw`` / ``save_model`` / ``setup_logging`` /
``_SafeguardedSwanlab`` / ``maybe_autocast`` / ``compose_losses`` / profiler 解析
等整体搬来，**零逻辑改动**。

依赖方向：``flags`` → ``trainer``。``maybe_autocast`` 被 evalhooks 复用，
故 evalhooks 依赖 trainer，反向无依赖（无环）。

"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import logging
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from .flags import (
    _FUSED_OK_BACKENDS,
    _HAS_FOREACH,
    _OVERFLOW_WARN_SCALE,
    V7_ACTION_SIZE,
    V7_BOARD_SIZE,
    V7_RESIDENT_MB_PER_SAMPLE,
    V7_TRANSIENT_MB_PER_SAMPLE_FP16,
    v7_stage1_loss_weights,
)


def _auto_select_device():
    """自动选择最优训练设备。

    策略（按优先级）：
    1. 探测 CUDA 各卡的空闲显存，挑空闲显存最大的那张卡。
    2. 都不可用则回退 CPU。
    返回形如 'cuda:0' / 'cpu' 的具体设备串。
    """
    def _cuda_free(idx):
        # 同样**不能**用 `torch.cuda.memory_allocated` / `get_device_properties`：
        # 它们会 `_lazy_init()` 建 CUDA context，而本函数在 `--device auto` 时
        # 跑在 `_BatchPrefetcher` fork **之前** ⇒ 预取 worker 继承设备上下文，
        # 护栏会直接拒绝构造。
        # 改走 NVML：同样的「空闲显存」语义、**不建 context**。
        try:
            import subprocess
            out = subprocess.run(
                ['nvidia-smi', '--query-gpu=memory.used,memory.total',
                 '--format=csv,noheader,nounits', '--id=%d' % int(idx)],
                capture_output=True, text=True, timeout=20)
            if out.returncode != 0:
                return 0
            used, total = (int(x.strip()) for x in
                           out.stdout.strip().splitlines()[0].split(',')[:2])
            return max(0, total - used)
        except Exception:
            return 0

    best = None  # (free_bytes, backend, idx)
    if torch.cuda.is_available():
        n = torch.cuda.device_count()
        for i in range(n):
            free = _cuda_free(i)
            if best is None or free > best[0]:
                best = (free, 'cuda', i)
    if best is None:
        return 'cpu'
    _, backend, idx = best
    return f'{backend}:{idx}'

def _cuda_name_and_capability(idx=0):
    """读第 `idx` 块卡的型号与算力，**返回 `(name, (major, minor))`**。

    刻意**不**用 `torch.cuda.get_device_properties`：那个调用会 `_lazy_init()`
    建 CUDA primary context。本函数服务于「设备初始化之前」的启动诊断，而后面
    `_BatchPrefetcher` 要 fork 预取 worker，fork 会整份继承父进程的设备上下文
    与显存映射（4 卡 加速器 实测每卡凭空多占 ~24 GiB），它自己有一条硬护栏拒绝在
    设备已初始化后构造。

    走 `nvidia-smi`（NVML）：同样的信息、**不建 context**、也不额外占显存。
    拿不到就返回 `(None, None)` —— 这是纯诊断信息，读不到不该拦住训练。

    `nvidia-smi --query-gpu` 的 `compute_cap` 在驱动不支持时返回 `[N/A]`，解析
    要能扛住这种情况（此时只保留型号，算力给 None）。
    """
    try:
        import subprocess
        out = subprocess.run(
            ['nvidia-smi', '--query-gpu=name,compute_cap',
             '--format=csv,noheader,nounits', '--id=%d' % int(idx)],
            capture_output=True, text=True, timeout=20)
        line = (out.stdout or '').strip().splitlines()
        if out.returncode != 0 or not line:
            return None, None
        parts = [p.strip() for p in line[0].split(',')]
        name = parts[0] if parts else None
        cap = None
        if len(parts) > 1 and parts[1] and not parts[1].startswith('['):
            bits = parts[1].split('.')
            if len(bits) == 2 and all(b.isdigit() for b in bits):
                cap = (int(bits[0]), int(bits[1]))
        return name, cap
    except Exception:  # noqa: BLE001 — 纯诊断，失败就放弃
        return None, None

def _check_training_env(logger):
    """启动时检查两大加速能力并打印诊断：torch.compile / 混合精度。

    纯检测不改变行为；实际的启用决策在设备路径确定后进行（见 main 中
    args.compile / amp_dtype 分支）。检测结果会写入日志，便于比对云端/本地
    环境差异。
    """
    # 1) torch.compile（inductor 后端）
    if hasattr(torch, 'compile'):
        try:
            from torch._inductor import config as _ind_cfg  # noqa: F401
            comp_status = "可用 (inductor)"
        except Exception:
            comp_status = "可用"
    else:
        comp_status = "不可用（torch<2.0）"
    # 2) 混合精度（按后端能力）
    if torch.cuda.is_available():
        # ⚠ 不能用 `torch.cuda.get_device_properties`：它会 `_lazy_init()` 建
        #   CUDA context。本函数在 `_BatchPrefetcher` 构造**之前**跑，预取
        #   worker 是 fork 的、会整份继承设备上下文，撞上那里的硬护栏就抛
        #   （2026-10-08 A100 首启才炸，且报错指向的位置不是真因）。改走 NVML。
        name, cap = _cuda_name_and_capability()
        if cap is None:
            amp_status = "CUDA 可用（型号/算力读取失败，不影响训练）"
        elif cap >= (8, 0):
            amp_status = "bf16+fp16 可用（%s, sm_%d%d）" % (name, cap[0], cap[1])
        else:
            amp_status = "仅 fp16（%s, sm_%d%d，Volta/Turing 无 bf16）" % (name, cap[0], cap[1])
    else:
        amp_status = "不支持（CPU 走 FP32）"
    logger.info("[env] torch.compile: %s | 混合精度: %s", comp_status, amp_status)

def build_v7_stage1_loss(action_size=V7_ACTION_SIZE, num_bins=None):
    """段 1 的 12 项 loss 装配：score 系权重 0，四主目标正常。

    **12 项一个不少地照常计算**：被关掉的那 8 项仍然会出现在返回值的 `terms`
    / `weighted` 两个 dict 里（值恒 0）。这是刻意的 —— 段 2/3 只改系数就能开回来，
    而「结构上保留」在测试里是**逐项可断言**的（见 `tests/test_train_sft_v7.py`）。

    `seki` 的自适应因子（`8·0.005/(0.005+EMA)`）在段 1 仍会随 step 更新
    `seki_ema` buffer。它不影响任何数字（系数 0 ⇒ 贡献 0），但**会**让
    checkpoint 里那个 buffer 在段 1 期间跟着占位标签的噪声动。段 2 打开时
    自适应因子从「被占位标签污染过的 EMA」起步，会比从 0 起步保守 —— 这是
    已知的、方向明确（更保守）的偏差，不修。
    """
    from src.networks.katago_v7_loss import KataGoV7Loss
    kw = {} if num_bins is None else {'num_bins': int(num_bins)}
    return KataGoV7Loss(action_size=int(action_size), coeff=v7_stage1_loss_weights(),
                        **kw)

def build_katago_v7_net(*, board_size=V7_BOARD_SIZE, attn_dropout=None,
                        **kw):
    """按 `NBT_TF_CFG` 建 V7 网（已跑 `initialize()`），返回 `(model, cfg)`。

    `cfg` 是**实际生效**的取值（把 `attn_dropout` 回写进去），
    好让启动日志里的参数量能与 `NBT_TF_CFG` 的预算锚对账。
    """
    from src.networks.katago_v7 import build_katago_v7_net as _build
    from src.networks.katago_v7 import NBT_TF_CFG
    if attn_dropout is not None:
        kw['attn_dropout'] = float(attn_dropout)
    model = _build(board_size=int(board_size),
                   **kw)
    cfg = dict(NBT_TF_CFG)
    cfg['attn_dropout'] = float(
        attn_dropout if attn_dropout is not None else NBT_TF_CFG['attn_dropout'])
    return model, cfg

def build_net_by_arch(*, arch='nbt', board_size=V7_BOARD_SIZE,
                      attn_dropout=None, **kw):
    """按 `--arch` 建网，返回 `(model, cfg)`（均已跑 `initialize()`）。

    - ``nbt``  = 官方 ``b10c384h6nbttflrs``（NBT+Transformer，10.58M，默认）
    - ``conv`` = 官方 ``b15c192``（SE/gpool ResNet，9.95M，SE 模型）

    两网共享同一套 22+19 特征与输出契约（policy (N,6,362)、scorebelief
    (N,842) 等 10 键），损失与数据管道完全一致，可互换训练。
    旧 CLI 归档值 ``resnet`` / ``convnext`` 仍被接受，一律等价 ``nbt``
    （V7 接管建网后的兼容约定，见 :3596 的 `--arch`）。
    """
    arch = str(arch).lower()
    if arch in ('resnet', 'convnext'):
        arch = 'nbt'
    if arch == 'conv':
        from src.networks.katago_conv import KATAGO_CONV_CFG
        from src.networks.katago_conv import build_katago_conv_net
        model = build_katago_conv_net(board_size=int(board_size))
        return model, dict(KATAGO_CONV_CFG)
    if arch != 'nbt':
        raise ValueError(f'未知架构 {arch!r}（可选 nbt | conv）')
    return build_katago_v7_net(board_size=board_size,
                               attn_dropout=attn_dropout, **kw)

def v7_peak_activation_bytes(batch, *, n_layers, heads, tokens, elem_size=2):
    """V7 每层的注意力矩阵总字节（``(B, heads, T, T)``）。

    这是**无 checkpoint** 口径：每样本每层 ``heads × T × T × elem_size``。

    假设**完整注意力**（V7 的注意力块确实如此）：若将来给它加了窗口，
    这个估算会**高估**，届时必须改成 ``T_window``。高估的方向是安全的
    （宁可少报 batch 也不要 OOM 一次）。
    """
    return int(batch) * int(n_layers) * int(heads) * int(tokens) ** 2 * int(elem_size)

def _device_total_bytes(device):
    """设备显存总量（字节）；查不到返回 ``None``（宁可不知道，不要瞎猜）。"""
    try:
        t = str(device)
        if t.startswith('cuda'):
            return int(torch.cuda.get_device_properties(
                torch.cuda.current_device()).total_memory)
    except Exception:  # noqa: BLE001 — 查不到就当没有，别因此拦住训练
        return None
    return None

def v7_batch_memory_advice(args, logger, device, *, n_layers, heads, tokens,
                        ):
    """按 `--max-gpu-memory` 检查 V7 的 batch；明显超了就**启动前**报错。

    为什么不等到 OOM：真机上 OOM 发生在第一个 batch 反向之后，那时已经白跑了
    数据加载、模型构建、 初始化（实测几分钟），而且 OOM 报的是
    `OutOfMemoryError` 这种**看不出原因**的异常 —— 而原因其实只是一行乘法。

    只在能查到设备显存时启用。查不到（CPU / 无 GPU 信息）就只打印估算值，
    不拦 —— 本地冒烟不该被这个门控挡住。
    """
    attn_mb = (n_layers * heads * tokens * tokens * 2) / 1e6
    per_sample = attn_mb + V7_TRANSIENT_MB_PER_SAMPLE_FP16
    basis = ('注意力 %d 层 × %.3f MB = %.1f MB/样本'
             % (n_layers, attn_mb, attn_mb))
    attn = per_sample * args.batch_size * 1e6
    total = _device_total_bytes(device)
    logger.info("[mem] V7 显存：%d 层 × %d 头 × %d² token | %s"
                " | batch=%d ⇒ 约 %.1f GB",
                n_layers, heads, tokens, basis, args.batch_size, attn / 1e9)
    if total is None:
        logger.info("[mem] 查不到设备显存总量 ⇒ 跳过 batch 预检"
                    "（--max-gpu-memory 本次不生效）")
        return
    frac = float(getattr(args, 'max_gpu_memory', 0.9) or 0.0)
    budget = total * (frac if 0.0 < frac <= 1.0 else 0.9)
    ratio = attn / budget
    if ratio > 1.0:
        safe = max(1, int(args.batch_size / ratio))
        raise SystemExit(
            "V7 的 batch 放不进显存：\n"
            "  估算       = %.1f GB（batch=%d，%s）\n"
            "  可用预算   = %.1f GB（设备总量 %.1f GB × --max-gpu-memory %.2f）\n"
            "  ⇒ 需要 --batch-size %d 以下\n"
            " **调小 --attn-window 没用**：V7 的注意力没有窗口参数"
            "（该旗标只对 12 通道路径有意义，而它同样没接进建网）。\n"
            " 也别指望 --gradient-accumulation-steps：它只改有效 batch，"
            "不降**每卡**的瞬时显存。\n"
            "  ⇒ 要更大的有效 batch，用 --gradient-accumulation-steps 配合"
            "更小的 --batch-size。"
            % (attn / 1e9, args.batch_size, basis,
            budget / 1e9, total / 1e9, frac, safe))
    if ratio > 0.8:
        logger.warning("[mem] batch=%d 的估算已达预算的 %.0f%%"
                    "（%.1f / %.1f GB）—— 非注意力部分与碎片可能让它 OOM，"
                    "建议 --batch-size %d 以下",
                    args.batch_size, 100 * ratio, attn / 1e9, budget / 1e9,
                    max(1, int(args.batch_size / ratio)))

def _plain_state_dict(model):
    """`model.state_dict()` 剥掉 `module.` 与 `_orig_mod.` 两种前缀。

    单独抽出来是因为**同步保存与后台写盘共用它** —— 两边必须剥出**同一套**键名，
    否则「异步快照」和「收尾的同步保存」会写出两种布局的 checkpoint，
    `--resume` 挑到哪个都可能是坏的。
    """
    sd = model.state_dict()
    if any(k.startswith('module.') for k in sd.keys()):
        sd = {k.replace('module.', '', 1): v for k, v in sd.items()}
    if any('_orig_mod.' in k for k in sd.keys()):
        sd = {k.replace('_orig_mod.', ''): v for k, v in sd.items()}
    return sd

def save_model(model, path):
    """保存模型权重，并剥离 torch.compile 产生的 '_orig_mod.' 段（可能出现在路径
    任意层级），保证经 compile 的模型也能被普通加载 / resume。

    同时为兼容旧 DDP checkpoint，也一并剥掉 'module.' 前缀；因此
    `src/inference.py` / `scripts/evaluate.py` / `webui.py` / `_load_model_state`
    无需改动，旧存档继续可读。

    '_orig_mod.' 由 `torch.compile` 插入，出现在**路径任意层级**（不只在开头）。
    故这里按 `'_orig_mod.' in k` 判存在性、按 `str.replace` 去**所有**层级，
    不能沿用 `replace(..., 1)`（只换首个）——那在嵌套包装下会原样留下中段前缀，
    存档键与 evaluate.py / inference / webui / convert_ckpt 期待的未编译布局
    对不上，load_state_dict 直接失败。
    （曾经还有第二种形态：加速器 的 Linear-only 逐子模块编译，段落落在路径中段。
    该后端已整体移除，但「去所有层级」这条不能退回只换首个。）
    """
    sd = _plain_state_dict(model)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(sd, path)

def _clone_to_cpu(obj):
    """递归把嵌套结构里的**张量换成独立的 CPU 副本**，其余原样返回。

    为什么必须是「独立副本」而不是视图：optimizer state 在
    提交之后仍会被每个 step 改写，若后台线程去序列化同一块显存，写出来的文件
    可能是**撕裂的**（前半是旧值、后半是新值）。这条在同步保存时不存在 ——
    那时训练线程就卡在 `torch.save` 上，不可能有并发写。
    """
    if torch.is_tensor(obj):
        return obj.detach().to('cpu', copy=True)
    if isinstance(obj, dict):
        return {k: _clone_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_to_cpu(v) for v in obj)
    return obj

class _AsyncSnapshotWriter:
    """后台线程写盘，让训练步不等磁盘。

    为什么需要：2026-10-08 的 A100 40G 实测，GPU 利用率每~25 秒准时跌到 **0**，
    形状与「GPU Time Spent Accessing Memory」一致 ⇒ 卡的是 host。eval 期间 GPU
    是**忙**的（只有 60-70% 的浅谷），能把利用率打到 0 的只有保存：模型 +
    optimizer state（Adam 的 m/v 是参数量的两倍）一次性 D2H 再
    `torch.save`，全在 step 循环里。

    契约
    ----
    * **至多一个在飞**：`submit` 先 join 上一个 ⇒ 显存里最多多留一份快照，不会
      因写盘慢而堆积（堆积 = 吃显存 = 本末倒置）。
    * `close()` 必须被调用，否则最后一份可能没写完。
    * 写盘失败**不抛回训练线程**（训练已跑很久，不能因一次 IO 失败崩掉），只记
      error 日志。同步版本是会崩的 —— 这是行为变化，故在此写明。
    * 自己 `makedirs`：干净检出（`models/` 不存在）时首次周期快照会抛
      `Parent directory does not exist`，而该异常正好被上面那条吞掉。
    """

    def __init__(self, logger):
        self._logger = logger
        self._ex = ThreadPoolExecutor(max_workers=1)
        self._pending = None
        self._n = 0

    def _write(self, model_sd, train_state, model_path, state_path):
        try:
            for p in (model_path, state_path):
                d = os.path.dirname(p)
                if d:
                    os.makedirs(d, exist_ok=True)
            torch.save(model_sd, model_path)
            torch.save(train_state, state_path)
            self._logger.info("[save] 后台写盘完成: %s（第 %d 次快照）",
                              os.path.basename(model_path), self._n)
        except Exception as e:  # noqa: BLE001 — 写盘失败不该带走训练
            # error 而非 warning：失败被吞掉是有意设计，但周期快照失败的后果是
            # 「崩溃后无法恢复」，等级必须够高且写清是哪个文件，否则排查时
            # 根本不会注意到。2026-10-09 真机事故：干净检出（models/ 不存在）
            # 首次快照即抛 FileNotFoundError，被这里吞掉后训练照跑、快照一路
            # 静默失败 ⇒ 上面那行 makedirs 就是为此加的。
            self._logger.error("[save] 后台写盘失败（训练继续）: %s: %s | model=%s state=%s",
                               type(e).__name__, e, model_path, state_path)

    def submit(self, model_sd, train_state, model_path, state_path):
        """排一次快照。`model_sd` / `train_state` 会被**深拷贝成 CPU 副本**。"""
        self.join()
        self._n += 1
        payload = (_clone_to_cpu(model_sd), _clone_to_cpu(train_state))
        self._pending = self._ex.submit(self._write, payload[0], payload[1],
                                       model_path, state_path)

    def join(self):
        """等在飞的那次快照落盘完（不排新的）。

        ⚠ **绝不把写盘异常抛回调用方**。`close()` 是在训练循环**之后**调的，
        那里抛异常会连带跳过最终评估与 ONNX 导出；`submit()` 里的 `join()` 更是在
        step 循环里，一次磁盘故障不该带走整跑。异常在 `_write` 里已记过一次，
        这里只兜底（`future.result()` 会重抛 worker 里的异常，而那条路径不经过
        `_write` 的 try —— 例如线程被中断、或将来有人重构掉那层 try）。
        """
        if self._pending is None:
            return
        try:
            self._pending.result()
        except Exception as e:  # noqa: BLE001 — 见 docstring
            self._logger.warning("[save] 等后台快照时抛出（已忽略）: %s: %s",
                                 type(e).__name__, e)
        finally:
            self._pending = None

    def close(self):
        self.join()
        self._ex.shutdown(wait=True)

def setup_logging(log_file, level: int = logging.INFO, rank: int = 0) -> logging.Logger:
    """配置 logging：同时写文件与输出到控制台（无缓冲，实时可见）。

    rank>0 时仅保留 ERROR 以上到 stderr（单卡下 rank 恒为 0，此分支不触发）——
    各进程是独立进程，各自的 logger 互不干扰，这里只控制本进程输出量。
    """
    logger = logging.getLogger('train')
    logger.setLevel(level)
    logger.handlers.clear()
    fmt = logging.Formatter('[%(asctime)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S')

    if rank == 0:
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(level)
        ch.setFormatter(fmt)
        logger.addHandler(ch)

        if log_file:
            os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
            fh = logging.FileHandler(log_file, encoding='utf-8')
            fh.setLevel(level)
            fh.setFormatter(fmt)
            logger.addHandler(fh)
    else:
        eh = logging.StreamHandler(sys.stderr)
        eh.setLevel(logging.ERROR)
        eh.setFormatter(fmt)
        logger.addHandler(eh)
    return logger

def maybe_autocast(device, dtype=torch.float16):
    """在 CUDA 上开启 autocast，dtype 由设备能力决定（A100/BF16、V100/FP16）。

    CPU 或 amp 关闭时返回 `nullcontext`。device 字符串支持 'cuda'/'cuda:0'。

    ⚠ 必须**总有返回值**：调用点直接 `with maybe_autocast(...)`，一旦落到函数
    末尾（隐式返回 None）就是 `TypeError: 'NoneType' object does not support
    the context manager protocol` —— 而且只在 CPU 路径上炸（eval / 全精度对照），
    GPU 训练那条路完全看不见。
    """
    dev = device.split(':')[0] if isinstance(device, str) else str(device)
    if dev == 'cuda' and hasattr(torch, 'amp') and hasattr(torch.amp, 'autocast'):
        try:
            return torch.amp.autocast(dev, dtype=dtype)
        except TypeError:
            # 老接口回退
            return torch.cuda.amp.autocast(enabled=True, dtype=dtype)
    return nullcontext()

class _SafeguardedSwanlab:
    """`swanlab.log` 的后台队列代理（见模块 docstring 的「Commit 1」）。

    把热路径上的 `swanlab.log(...)` 变成「塞队列、立即返回」，真正的上传/上报
    交给一个 daemon 线程。swanlab 云端模式下若卡死或崩，影响面是那个线程，
    不是整个训练主循环。其它方法/属性透明转发到真正的 swanlab 模块。
    """

    def __init__(self, mod, logger):
        self._mod = mod
        self._logger = logger
        import queue
        import threading
        self._q = queue.Queue()
        self._worker = threading.Thread(target=self._run, name='swanlab-log',
                                        daemon=True)
        self._worker.start()

    def _run(self):
        while True:
            item = self._q.get()
            if item is None:
                return
            d, step = item
            try:
                self._mod.log(d, step=step)
            except Exception as e:  # noqa: BLE001
                self._logger.warning('[swanlab] log 后台失败（训练不受影响）: %r', e)

    def log(self, d, step=None):
        # 永不阻塞主循环：塞进队列即可。无界队列 put 不阻塞。
        self._q.put((d, step))

    def finish(self):
        # 收尾三步（顺序要紧）：
        #   ① 排空队列（带超时防死锁）—— 真模块的 log 由**主线程**做，
        #      不让后台线程与主线程同时调 swanlab（SDK 未必线程安全）。
        #   ② 塞 None 叫停后台线程并 join（有界超时）—— 不然它会在
        #      finish() 之后又调一次 log，报一堆无谓的 warning。
        #   ③ finish 真模块。
        import queue
        try:
            while True:
                item = self._q.get(timeout=2.0)
                if item is None:
                    break
                try:
                    self._mod.log(item[0], step=item[1])
                except Exception:  # noqa: BLE001
                    pass
        except queue.Empty:
            pass
        self._q.put(None)
        try:
            self._worker.join(timeout=5.0)
        except Exception:  # noqa: BLE001
            pass
        try:
            self._mod.finish()
        except Exception:  # noqa: BLE001
            pass

    def __getattr__(self, name):
        # log/finish 已被上面定义，转发其余到真模块。
        return getattr(self._mod, name)

def _scalar_dict_to_host(d):
    """把「一堆标量张量（可能混着几个 Python 浮点）」**一次**读回主机。

    `loss_v7/*` 那 13 项此前是 `{k: float(v) for ...}` —— **13 次 D2H**。
    现在一发 `torch.stack(...).tolist()`。

    值是混的：`_v7_terms_last` 带来的都是设备标量张量，而「权重为 0」的那几项
    是**字面量 `0.0`**（见 `_v7_terms_swanlab` 处注释），`torch.stack` 不吃
    Python 浮点，所以分开过一遍再并回同一个 dict。

    **数值逐位不变**：`weighted` 各项恒为 fp32（损失内部已 `.float()`，bf16 输入
    也一样 —— 实测两种输入下都是 12/13 项 torch.float32），故 `stack` 不引入任何
    类型转换；逐项 `float()` 与 `stack().tolist()` 实测完全相等。
    """
    _tk = [k for k, v in d.items() if torch.is_tensor(v)]
    _out = {k: v for k, v in d.items() if not torch.is_tensor(v)}
    if _tk:
        _out.update(zip(_tk, torch.stack([d[k] for k in _tk]).tolist()))
    return _out

def soft_cross_entropy(policy_logits, soft, soft_mask, soft_weight=1.0):
    """**软标签**交叉熵：`mean_b( mask_b · (−Σ_a soft_b[a]·log_softmax(logits_b)[a]) )`。

    参数
    ----
    policy_logits : (B, A) —— 模型输出，**logits**（不是概率；归一化在本函数里做）
    soft          : (B, A) —— KataGo 访问分布，**概率**（行和 ≈ 1；最后一项是 pass）
    soft_mask     : (B,)  —— 1 = 该行走软 CE，0 = 该行**不参与**软项
    soft_weight   : float —— 软项的全局缩放（`--soft-weight` 的函数侧形参；默认 1.0）

    **掩码是逐行二选一，不是混合。** `mask=0` 的行贡献**恰好 0**，**不退化
    成 one-hot CE**、也不与软项按比例插值。理由（spec §5.7）：同一个 head 同时
    收到「搜索分布」与「人类 one-hot」会去折中而不是学搜索。段 2/3 用独立采样器
    **只取软行**（`--soft-only-sampling`）来喂蒸馏，不靠混合权重。

    **分母恒为 B（不是 mask 的和）。** 这是上面那条「二选一」的直接推论：
    掩掉的行既不进分子也不进分母 ⇒ 软项的量级随「本批软行占比」线性变化。
    段 2 的采样器把占比拉到 1，所以正常训练里 B == Σmask；要在这里改成
    `sum / mask.sum()`（占比无关的平均）会让软项的量级与 1.0 权重的含义
    随 batch 组成漂移。`soft_weight` 就是给这个全局量级用的旋钮。

    精度：**升到 float32，但绝不上 float64**。autocast 下 logits 可能是
    fp16/bf16，而软 target 在低精度下会被舍入掉可观的相对误差（bf16 只有 8 位
    尾数，0.001 量级的概率直接被抹平），所以要 `.to(torch.float32)`。
    但 旧多卡环境 **没有 fp64 硬件**，任何设备侧 fp64 都走「cast 成 fp32」的兜底，
    而实测那条兜底路径会挂 专用内核（`EXCEPTION TASK: task type=aicpu kernel`），
    且故障是**异步**的——报错栈会指向后面第一次同步的无关算子，极难定位。
    由 `tests/test_no_aicpu_ops_in_startup_check.py::test_no_fp64_anywhere_on_the_device_path`
    钉死。返回标量张量（fp32）。
    """
    if soft is None or soft_mask is None:
        raise ValueError(
            "compute_policy_loss(kind='soft_ce') 需要 soft (B,A) 与 soft_mask (B,)；"
            " 现状二者都是 None —— 软标签的接线在 A3/A4（预取器透传 dict + CLI）")
    if tuple(soft.shape) != tuple(policy_logits.shape):
        raise ValueError(f"soft {tuple(soft.shape)} 与 logits "
                        f"{tuple(policy_logits.shape)} 形状不符")
    # 一律 fp32：见 docstring 的 旧多卡环境/fp64 段。`soft` 是 fp16（.npz 里就是
    # float16），直接乘会把 0.001 量级的概率舍掉，必须先升到 fp32。
    calc_dtype = torch.float32
    logp = F.log_softmax(policy_logits.to(calc_dtype), dim=-1)
    tgt = soft.reshape(logp.shape).to(calc_dtype)
    per_row = -(tgt * logp).sum(dim=-1)                     # (B,) 每行的软 CE
    mask = soft_mask.reshape(-1).to(calc_dtype)             # (B,) 逐行二选一
    if mask.numel() != per_row.numel():
        raise ValueError(f"soft_mask 长度 {mask.numel()} 与 batch {per_row.numel()} 不符")
    return float(soft_weight) * (per_row * mask).mean()

def _early_stop_decision(early_stop_metric, current_metric, best_metric, counter, patience):
    """早停的**唯一判定点**：返回 (new_best, new_counter, stop)，纯函数无副作用。

    new_best 是布尔「本次 eval 是否刷新了最佳值」而不是最佳值本身 —— 调用方
    据此决定要不要把 `best_metric` 推到 `current_metric`，方向判断只在这里一处，
    避免「比较用一套方向、赋值用另一套」这种静默写反。

    指标方向沿用既有语义：`loss` 越小越好（调用方已把 brier/kl 解析成
    current_metric），其余（top1）越大越好。

    stop 的判据是 `counter >= patience`（**含等号**）：patience-1 次无改善不停，
    第 patience 次恰好停。
    """
    if early_stop_metric == 'loss':
        improved = current_metric < best_metric
    else:  # top1
        improved = current_metric > best_metric
    new_counter = 0 if improved else counter + 1
    return improved, new_counter, new_counter >= patience

def compose_losses(policy_loss, value_loss, value_loss_weight, l2_report):
    """总损失的两个口径，返回 `(opt_loss, log_loss)` —— **它们故意不相等**。

    · `opt_loss = policy_loss + w·value_loss`：**被 backward** 的量。它**不含**
    `c‖θ‖²`，因为正则走 AdamW 的**解耦** weight decay（`θ ← θ − lr·wd·θ`，在
    参数更新里、按构造不进梯度）。
    · `log_loss = opt_loss + l2_report`：写进日志 `loss` 键的量。多了
    `c‖θ‖²`，是为了让用户裁决的恒等式 `L = L_policy + L_value + c‖θ‖²` 在日志
    上字面成立（`l2_report` 由 `compute_l2_report` 给，纯 python float ⇒
    **不进计算图**，所以即便对 log_loss 反向，L2 项也贡献不出任何梯度）。

    为什么写成函数而不是在 main() 里手写两行：这两个量必须能被测试**按行为**
    区分开（`tests/test_huber_loss.py::test_log_loss_identity` 断言
    「log_loss.backward() 与 opt_loss.backward() 给出逐位相同的参数梯度」，
    即 L2 项确实是纯报告）。只写在 main() 里就只能做源码子串检查 —— 而 P4.5
    的教训正是「文案对了行为没对」。

    `value_loss_weight` 出现在**两项**里：报告口径必须与优化口径同权重，否则
    `loss` 与被优化的目标在 `--value-loss-weight != 1` 时会差两项而不是一项。
    默认 w=1.0 时它就是用户裁决里的 `L_policy + L_value`。
    """
    opt_loss = policy_loss + value_loss_weight * value_loss
    log_loss = opt_loss + l2_report
    return opt_loss, log_loss

def l2_report_resolve(parts):
    """把 `compute_l2_report(..., defer=True)` 的结果读回主机并算成 python float。

    **一次** D2H（`torch.stack` 出来的 2 个标量）+ 主机侧 fp64 乘加 ——
    精度与「同步版」逐位相同（乘加顺序、量级都不变），只是**读回时机**不同。

    之所以乘加必须在主机侧：`_sqs[0] + _sqs[1]` 是 fp32 加法，而组平方和量级
    ~600 ⇒ fp32 的 ulp ≈ 6.1e-5，一次加法就引入 ~3e-5 误差，直接吃掉
    `test_l2_report_uses_decay_group_only` 的 1.2e-6 容差（实测 got=1200.0335
    vs want=1200.0335471477）。Python float 是 fp64，所以乘加放主机侧既不降精度、
    还少一次设备侧舍入。
    """
    _wds, _sqs = parts
    if _sqs is None:
        return 0.0
    _vals = _sqs.tolist()
    _total = 0.0
    for _wd, _sq in zip(_wds, _vals):
        _total += float(_sq) * _wd
    return _total

def build_adamw(param_groups, device, logger=None):
    """按设备构造 AdamW：支持 fused 就走 fused kernel，不支持就回退标准实现。

    返回 `(optimizer, mode)`，`mode ∈ {'fused', 'standard'}`（main 拿去打日志，
    `tests/test_fused_optimizer.py` 拿去钉分支选择与回退契约）。

    **「fused」是什么**：`torch.optim.AdamW(param_groups, fused=True)` —— torch 的
    融合路径（在融合 kernel/多张量一趟里做完 exp_avg、exp_avg_sq 更新与参数写回，
    省逐参数 kernel 启动开销）。它**只换 kernel、不换语义**：四组
    `{非 value, value} × {decay, no_decay}`、解耦 weight decay（L2 不进 loss ——
    P4.5b 的 opt_loss/log_loss 分离与 `compute_l2_report` 的报告口径）在两种模式
    下逐字相同。**不是** 第三方融合优化器（MindSpeed 等 NPU 专属方案）：那是 D6 / P4.11 的事，本函数不碰。

    **设备策略**（A1 记录：CUDA A100 支持；本地开发是 CPU）：

    * `cuda` → `try: AdamW(param_groups, fused=True)`；构造抛 `TypeError`（老
    torch 无此 kwarg）或 `RuntimeError`（无 fused kernel）→ **回退标准构造，
    异常不冒泡**；
    * `cpu` / 其它 → **直接标准构造**（不尝试、不报错）。

    **回退契约（bit-for-bit）**：标准分支就是 `torch.optim.AdamW(param_groups)`
    —— 与 P4.6 之前 main() 非 CUDA 分支**逐字相同、零 kwargs**。同种子、同初始
    权重、同梯度序列下，回退后的参数更新与旧代码 `torch.equal`（零容差，不是
    「近似相等」）。CPU 上由
    `test_fused_optimizer.py::test_cpu_fallback_is_bit_for_bit_head_behaviour`
    钉死；fused 激活时与 standard 是**容差内一致、非逐位**（不同 kernel 的浮点
    结合顺序；实测 torch 2.12.0+cpu 10 步 max|Δ|=2.38e-7，容差 1e-6）——
    见该文件模块 docstring 与 task-p4-6-optimizer-report.md。
    """
    backend = str(device).split(':')[0]
    if backend in _FUSED_OK_BACKENDS:
        try:
            optimizer = torch.optim.AdamW(param_groups, fused=True)
            if logger is not None:
                logger.info("[train] 已启用 fused AdamW (backend=%s)", backend)
            return optimizer, 'fused'
        except (TypeError, RuntimeError, ImportError) as exc:
            if logger is not None:
                logger.warning(
                    "[train] fused AdamW 在 %s 上不可用（%s: %s），回退标准实现",
                    backend, type(exc).__name__, exc)
    # 标准实现兜底。`foreach` 多张量路径**始终**开启：语义与逐参数循环**完全相同**
    # （只是把数百次 kernel 启动合并成批量调用），且不改变浮点结合顺序。
    # 它与 `fused` 不同 —— fused 是融合 kernel、与 standard 只保证容差内一致；
    # foreach 是同一批 kernel 的批量调用、**逐位**等价。
    _std_kwargs = {'foreach': True} if _HAS_FOREACH else {}
    optimizer = torch.optim.AdamW(param_groups, **_std_kwargs)
    if logger is not None:
        if _std_kwargs:
            logger.info("[train] AdamW 标准实现（backend=%s，fused 未启用；"
                        "foreach 多张量路径已启用）", backend)
        else:
            logger.info("[train] AdamW 标准实现（backend=%s，fused 未启用）", backend)
    return optimizer, 'standard'

def _param_group_sizes(source, key=None):
    """数出各参数组的参数个数；结构不可读时返回 None。

    只用来拼告警文案，所以**绝不能自己抛**：它跑在 except 块里，抛一次就把
    「真正该看的那个异常」盖掉了。`key` 给了就从映射里取，否则把 source 当序列用。
    """
    try:
        groups = source[key] if key is not None else source
        return [len(g['params']) for g in groups]
    except (TypeError, AttributeError, KeyError, IndexError):
        return None

def _load_optimizer_state(optimizer, state, logger) -> bool:
    """把 checkpoint 里的优化器状态灌进 optimizer；分组布局不兼容时告警并跳过。

    返回 True = 已加载；False = 已跳过（Adam 动量从零开始）。

    **为什么必须有这一层**：optimizer 的 state_dict 把**每组的参数个数**写进了
    `param_groups`，而 `torch.optim.Optimizer.load_state_dict` 逐组比对大小，
    不一致就直接
    `ValueError: loaded state dict contains a parameter group that doesn't match
    the size of optimizer's group`。C12 把 value 头的一维参数搬进 no-decay 组之后，
    四组大小随之改变（`[7, 13, 11, 0]` → `[7, 13, 4, 7]`）→ **本提交之前存下的
    任何 checkpoint 都再也续不上**，resume 在这里硬崩。分组布局变了以后，旧的动量
    本来就是按「旧分组的参数下标」记的，映射到新分组上没有意义，跳过重训比崩掉正确。

    **刻意只放行这一类失败**：判据是「异常类型 ∈ {ValueError, RuntimeError} 且信息里
    点名 parameter group」（torch 对组布局不兼容只有两条消息，两条都含这个词）。
    其余失败照旧抛出 —— resume 静默降级比崩掉难查得多：训完一整轮才发现动量没恢复。

    torch 的组大小检查发生在 `deepcopy` 之后、`__setstate__` 之前，所以命中时
    optimizer 状态**没有被半途写入**，跳过是干净的。
    """
    try:
        optimizer.load_state_dict(state)
    except (ValueError, RuntimeError) as exc:
        if 'parameter group' not in str(exc):
            raise
        logger.warning(
            "[resume] 【注意】优化器状态与当前参数分组不兼容，已跳过加载。"
            "checkpoint 里的组大小 %s ≠ 当前 %s（torch: %s）。分组方案变了之后，旧的 "
            "Adam 动量是按旧分组的参数下标记的，映射到新分组上已无意义，"
            "因此优化器状态已重置，Adam 动量从零开始。模型权重 / scaler / "
            "step / epoch / rng 仍照常恢复，训练可以继续，但开头若干步的等效学习率会有"
            "一次跳变。要保留动量，请用当前代码写出的 checkpoint 续训。",
            _param_group_sizes(state, 'param_groups'),
            _param_group_sizes(optimizer.param_groups), exc)
        return False
    return True

def _load_model_state(model, ckpt, logger) -> None:
    """把 state_dict 灌进 model，自动对齐 torch.compile 引入的 '_orig_mod.' 段。

    这段可能出现在路径的**任意层级**（整模型 compile 插在开头；历史上还有过
    逐子模块 compile 插在中段的那种形态，后端已移除）。因此这里不按位置处理，
    而是**双向规范化**：先把目标模型与 checkpoint 的键都归一到「未编译布局」，
    再按目标模型当前的真实键写回去。

    比旧实现多修掉一个 bug：旧代码在 `hasattr(model, '_orig_mod')` 时把前缀
    **补回** ckpt，却把权重灌进已经剥掉前缀的 `model._orig_mod`（其
    `state_dict()` 键本就无前缀）——`--compile 1` + `--resume` 必然
    RuntimeError（missing/unexpected key）。现在两侧同归一，这个矛盾不存在。
    """
    target = getattr(model, '_orig_mod', model)  # 整模型 compile：剥到真实模块
    # 未编译布局的键 → 目标模型当前真实键。setdefault 保留首个（真重复才会撞上）。
    canon = {}
    for k in target.state_dict().keys():
        canon.setdefault(k.replace('_orig_mod.', ''), k)
    aligned = {}
    moved = 0
    for k, v in ckpt.items():
        c = k.replace('_orig_mod.', '')
        real = canon.get(c, c)
        moved += real != k
        aligned[real] = v
    # 「对齐有没有发生 / 发生了几处」是可观测的：resume 静默换掉权重比崩掉难查，
    # 键名对不上时也正是从这条日志里看出来的。
    if moved:
        logger.info("[state_dict] %d/%d 个权重键按 compile 包装（_orig_mod.）重定位",
                    moved, len(ckpt))
    target.load_state_dict(aligned)

def _prof_parse_trace(trace, *, row_limit=18):
    """chrome trace JSON →（top-k 内核表, cat 总耗时摘要）。

    **纯函数**：只吃已经 ``json.load`` 出来的对象，不碰 profiler 实例 ⇒ 不装
    NPU 版 torch 也能测。这是 `key_averages()` 那条路走不通时的唯一出口。

    为什么必须有它：``NPU 版 torch 2.1.0.post10`` 的 ``NPU 版 torch.profiler.profile``
    是**独立类**，实例方法只有 ``add_metadata / add_metadata_json /
    export_chrome_trace / export_memory_timeline / export_stacks / start /
    step / stop`` 共 8 个，**没有** ``key_averages / events / profiler_result``
    （真机实测）。于是打表那段在真机上必
    AttributeError，被外层 ``except`` 吞成一行 warning ⇒「窗口跑完了、表没有」。

    聚合口径：按 ``(cat, name)`` 求和时长。只收 ``dur > 0`` 的事件 —— trace 里
    还有大量瞬时（``ph=i``）、计数器、flow、metadata 事件，它们没有时长，
    混进来会把「按耗时排序」变成「按事件条数排序」。
    """
    events = trace.get('traceEvents', trace) if isinstance(trace, dict) else trace
    agg = {}   # (cat, name) -> [total_us, count]
    cats = {}  # cat       -> total_us
    for ev in events:
        if not isinstance(ev, dict):
            continue
        dur = ev.get('dur') or 0
        if dur <= 0:
            continue
        cat = str(ev.get('cat') or '?')
        name = str(ev.get('name') or '?')
        row = agg.setdefault((cat, name), [0.0, 0])
        row[0] += float(dur)
        row[1] += 1
        cats[cat] = cats.get(cat, 0.0) + float(dur)
    if not agg:
        return ('(trace 里没有带时长的事件 —— 采到 0 条，窗口可能是 0 步)',
                '(空)')
    lines = ['%7s %12s  cat / name' % ('cnt', 'total_us')]
    top = sorted(agg.items(), key=lambda kv: -kv[1][0])[:row_limit]
    for (cat, name), (tot, cnt) in top:
        lines.append('%7d %12d  %s / %s'
                     % (cnt, int(round(tot)), cat, name))
    cat_line = ', '.join('%s=%.2fs' % (c, t / 1e6)
                         for c, t in sorted(cats.items(), key=lambda kv: -kv[1])[:14])
    return ('\n'.join(lines), cat_line)

def _prof_trace_table(prof, *, row_limit=18):
    """``key_averages()`` 缺失时的退路：导出 chrome trace → 解析 → 表 + cat 摘要。

    ``export_chrome_trace(path)`` 是 NPU 版 torch **确实提供**的 8 个方法之一，所以
    这条路在真机上是走得通的。trace 落到临时文件、读完即删（一次窗口几百 MB，
    留在 /tmp 里没人收）。
    """
    import json
    import tempfile
    fd, path = tempfile.mkstemp(prefix='goai_prof_', suffix='.json')
    os.close(fd)
    try:
        prof.export_chrome_trace(path)
        with open(path, 'r', encoding='utf-8') as fh:
            trace = json.load(fh)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    return _prof_parse_trace(trace, row_limit=row_limit)
