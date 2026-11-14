"""B5（2026-11-14）：自对弈链路的 BF16 / AMP 精度契约。

用户指令原文："加上BF16支持"。

背景：`scripts/selfplay_train.py` 的 RL 链路此前**硬编码** FP16 + GradScaler
（`maybe_autocast(device)` 默认 float16，`_scaler` 在 cuda 上恒建）。这是 V100
（sm_70，无 bf16）时代的历史包袱。A100 上 bf16 更优：

  - bf16 的指数位与 fp32 同宽 ⇒ **不会下溢**，因此**不需要** GradScaler
    （省掉每步 scale/unscale 与「有没有跳步」的判定，也省掉它带来的一次同步）；
  - PPO 的数值敏感量（advantage / ratio / loss）本来就在 fp32 上算，autocast
    只作用于卷积与线性 ⇒ 精度不吃亏而吞吐更高。

硬约束：**默认行为必须逐位不变**。所以 `--amp-dtype` 默认 `auto`，而
`auto` 的语义固定为「fp16 + GradScaler」= 改造前的行为。要 bf16 必须显式要。

本文件钉住四件事：
  1. 四个取值的 (dtype, use_scaler) 映射，尤其是 `auto` 与「不写参数」等价；
  2. bf16 下**不建** GradScaler，fp16 下**必须建**；
  3. CPU / 非 cuda 设备一律 fp32 且无 scaler（与 maybe_autocast 的 nullcontext 对称）；
  4. train_epochs 真的把解析结果用上了（autocast 收 dtype、scaler 决定 backward 路径），
     而不是解析完就扔 —— 这条是「接线」而不是「纯函数」，最容易静默失效。

全部 CPU 可跑（不依赖真 CUDA：`_amp_dtype_from_arg` 只按设备字符串 + 能力查询分支）。
"""
import ast
import inspect
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import scripts.selfplay_train as st  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_PATH = os.path.join(ROOT, 'scripts', 'selfplay_train.py')


# --------------------------------------------------------------------------- #
# 1. 四个取值的映射（纯函数）
# --------------------------------------------------------------------------- #
def test_auto_is_bitwise_legacy_fp16_plus_scaler():
    """`auto`（默认）必须是 fp16 + GradScaler —— 这就是改造前的行为。"""
    dtype, use_scaler = st._amp_dtype_from_arg('auto', 'cuda')
    assert dtype == torch.float16, f'auto 应解析为 fp16，实为 {dtype}'
    assert use_scaler is True, 'auto 必须建 GradScaler（fp16 会下溢）'


def test_missing_argument_equals_auto():
    """不写 `--amp-dtype`（getattr 兜到 'auto'）与显式 auto 完全等价。

    这是「默认不动」的机器证据：调用点用的是
    `getattr(args, 'amp_dtype', 'auto')`，一旦有人把兜底值改成 'bf16'
    这条就会红。
    """
    assert (st._amp_dtype_from_arg('auto', 'cuda')
            == st._amp_dtype_from_arg(None, 'cuda'))


def test_fp16_alias_same_as_auto():
    assert (st._amp_dtype_from_arg('fp16', 'cuda')
            == st._amp_dtype_from_arg('auto', 'cuda'))


def test_bf16_has_no_scaler():
    """bf16 **绝不**建 GradScaler：它的指数位与 fp32 同宽，不存在下溢。

    留着 scaler 的代价不是「多一层保险」而是**每步多一次 unscale + 判定**，
    并且在 bf16 上那套「scale 掉了 ⇒ 跳步」的推断本身不成立（scale 不该动）。
    """
    dtype, use_scaler = st._amp_dtype_from_arg('bf16', 'cuda')
    assert dtype == torch.bfloat16, f'bf16 应解析为 bfloat16，实为 {dtype}'
    assert use_scaler is False, 'bf16 不该建 GradScaler'


def test_bf16_is_honoured_even_on_old_cards():
    """显式 `bf16` 不看卡能力 —— 用户要什么给什么（旧卡上走 simulate，慢但不炸）。

    为什么不做「自动改回 fp16」：静默降级会让人以为自己在训 bf16。宁可慢，
    也要让启动日志把冲突讲出来（见 main() 里的 sm_ 告警）。
    """
    dtype, use_scaler = st._amp_dtype_from_arg('bf16', 'cuda:1')
    assert (dtype, use_scaler) == (torch.bfloat16, False)


def test_cpu_is_fp32_without_scaler():
    """CPU / 非 cuda：fp32 且无 scaler，与 `maybe_autocast` 的 nullcontext 对称。"""
    for arg in ('auto', 'fp16', 'bf16', 'auto-cuda'):
        dtype, use_scaler = st._amp_dtype_from_arg(arg, 'cpu')
        assert (dtype, use_scaler) == (torch.float32, False), \
            f'CPU 上 --amp-dtype {arg} 应为 fp32/无 scaler，实为 {dtype}/{use_scaler}'


def test_unknown_value_falls_back_to_legacy():
    """写错的值（argparse 已挡，这里兜底）回落 fp16 + scaler，而不是抛错或静默 bf16。"""
    dtype, use_scaler = st._amp_dtype_from_arg('fp8', 'cuda')
    assert (dtype, use_scaler) == (torch.float16, True)


# --------------------------------------------------------------------------- #
# 2. auto-cuda：唯一会「自行改精度」的取值
# --------------------------------------------------------------------------- #
def _fake_cap(monkeypatch, major, minor):
    monkeypatch.setattr(torch.cuda, 'get_device_capability',
                        lambda idx=0: (major, minor))


def test_auto_cuda_upgrades_to_bf16_on_ampere(monkeypatch):
    """sm_80+（A100/A800/H100）⇒ bf16 无 scaler。这是 A100 上推荐的省心写法。"""
    _fake_cap(monkeypatch, 8, 0)
    assert st._amp_dtype_from_arg('auto-cuda', 'cuda') == (torch.bfloat16, False)


def test_auto_cuda_keeps_fp16_on_v100(monkeypatch):
    """sm_70（V100）⇒ fp16 + scaler。旧卡上自动选型不能选出一个跑不快的档。"""
    _fake_cap(monkeypatch, 7, 0)
    assert st._amp_dtype_from_arg('auto-cuda', 'cuda') == (torch.float16, True)


def test_auto_cuda_handles_capability_query_failure(monkeypatch):
    """能力查询失败时按最保守（fp16 + scaler）走，不能冒进选 bf16。"""
    def boom(idx=0):
        raise RuntimeError('no cuda')
    monkeypatch.setattr(torch.cuda, 'get_device_capability', boom)
    assert st._amp_dtype_from_arg('auto-cuda', 'cuda') == (torch.float16, True)


# --------------------------------------------------------------------------- #
# 3. 名字映射（日志 / checkpoint 用）
# --------------------------------------------------------------------------- #
def test_amp_dtype_name_is_short_form():
    assert st._amp_dtype_name(torch.float16) == 'fp16'
    assert st._amp_dtype_name(torch.bfloat16) == 'bf16'
    assert st._amp_dtype_name(torch.float32) == 'fp32'


def test_choices_cover_all_branches():
    """CLI 的 choices 必须与解析函数认识的分支一致（防漏登记）。"""
    assert set(st.AMP_DTYPE_CHOICES) == {'auto', 'fp16', 'bf16', 'auto-cuda'}
    for c in st.AMP_DTYPE_CHOICES:
        st._amp_dtype_from_arg(c, 'cuda')     # 不抛即可


# --------------------------------------------------------------------------- #
# 4. 接线：train_epochs 真的把解析结果用上了
# --------------------------------------------------------------------------- #
def test_train_epochs_passes_amp_dtype_into_autocast():
    """autocast 必须收到解析后的 dtype，而不是继续用「默认 float16」。

    变异防线：把 `maybe_autocast(device, amp_dtype)` 改回
    `maybe_autocast(device)` 时，bf16 会静默退化成 fp16 —— 运行不报错、
    loss 也正常，只有精度白要了。所以这里断言实参。
    """
    src = inspect.getsource(st.train_epochs)
    assert 'maybe_autocast(device, amp_dtype)' in src, \
        'train_epochs 的 autocast 必须显式传 amp_dtype（否则 --amp-dtype 是死参数）'


def test_train_epochs_parses_amp_dtype_before_use():
    """解析必须发生在 autocast 之前（否则读到未定义变量，或读到上一轮的值）。"""
    src = inspect.getsource(st.train_epochs)
    i_parse = src.index('_amp_dtype_from_arg(')
    i_autocast = src.index('maybe_autocast(device, amp_dtype)')
    assert i_parse < i_autocast, '必须先用 _amp_dtype_from_arg 解析出 amp_dtype'


def test_scaler_creation_is_gated_by_use_scaler():
    """scaler 建不建，由 `use_scaler` 决定，不再由 `device_prefix == 'cuda'` 决定。

    变异防线：改回 `if device_prefix == 'cuda'` 时 bf16 也会建 scaler，
    于是 `scaler.step()` 那条路径又被走到 —— 数值上不会炸（bf16 梯度不溢出，
    scaler 只是闲着），但「bf16 不需要 scaler」这条设计就没了，且每步多一次同步。
    """
    src = inspect.getsource(st.train_epochs)
    assert 'if use_scaler:' in src, \
        'scaler 的创建必须由 use_scaler 门控（bf16 下不建）'
    # 旧的「cuda 就建」判据必须消失
    assert "if device_prefix == 'cuda':\n            if hasattr(torch.amp, 'GradScaler')" \
        not in src, '旧的「cuda 恒建 scaler」判据必须已被 use_scaler 取代'


def test_cli_exposes_amp_dtype_with_auto_default():
    """CLI 上确有 `--amp-dtype` 且默认 auto（old 命令行一个字不改就保持旧行为）。"""
    src = open(SRC_PATH, encoding='utf-8').read()
    tree = ast.parse(src)
    main_fn = next(n for n in tree.body
                   if isinstance(n, ast.FunctionDef) and n.name == 'main')
    found = {}
    for call in ast.walk(main_fn):
        if not (isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and call.func.attr == 'add_argument' and call.args):
            continue
        flag = getattr(call.args[0], 'value', None)
        if flag != '--amp-dtype':
            continue
        for kw in call.keywords:
            if kw.arg == 'default':
                found['default'] = ast.literal_eval(kw.value)
            elif kw.arg == 'choices':
                # `choices=list(AMP_DTYPE_CHOICES)` 是 Call 节点，literal_eval 不认；
                # 直接取模块常量（比把四个字符串再抄一遍更不容易跟着漂）。
                if isinstance(kw.value, ast.Call):
                    found['choices'] = list(st.AMP_DTYPE_CHOICES)
                else:
                    found['choices'] = ast.literal_eval(kw.value)
            elif kw.arg == 'help':
                found['help'] = ast.literal_eval(kw.value)
    assert found, 'main() 的 argparse 块里找不到 --amp-dtype'
    assert found['default'] == 'auto', \
        f'--amp-dtype 默认必须是 auto（历史行为），实为 {found["default"]}'
    assert set(found['choices']) == set(st.AMP_DTYPE_CHOICES), \
        f'choices 应与 AMP_DTYPE_CHOICES 一致，实为 {found["choices"]}'
    assert 'bf16' in (found.get('help') or ''), 'help 必须提到 bf16（这是本次的主诉求）'


# --------------------------------------------------------------------------- #
# 5. checkpoint 里的 amp_dtype 记录 + 跨精度恢复
# --------------------------------------------------------------------------- #
def test_save_checkpoint_records_amp_dtype(tmp_path):
    """`_save_checkpoint` 记下 ai._amp_dtype —— 换精度续训时可追溯。"""
    from src.selfplay.trainer import _save_checkpoint

    class _Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(2))

    class _AI:
        model = _Net()

    ai = _AI()
    ai._amp_dtype = torch.bfloat16
    args = type('A', (), {'out': str(tmp_path / 'ck.pth')})()
    path = _save_checkpoint(ai, args, 19, 3)
    ck = torch.load(path, map_location='cpu', weights_only=False)
    assert ck.get('amp_dtype') == 'bfloat16', \
        f'checkpoint 应记录 amp_dtype，实得 {ck.get("amp_dtype")!r}'


def test_save_checkpoint_without_amp_dtype_still_works(tmp_path):
    """没有 _amp_dtype 属性时（老 ai 替身 / 未跑过 train_epochs）不写该键，也不炸。"""
    from src.selfplay.trainer import _save_checkpoint

    class _AI:
        model = torch.nn.Linear(2, 2)

    args = type('A', (), {'out': str(tmp_path / 'ck.pth')})()
    path = _save_checkpoint(_AI(), args, 19, 0)
    ck = torch.load(path, map_location='cpu', weights_only=False)
    assert 'amp_dtype' not in ck, '没有 _amp_dtype 时不该凭空写一个键'


def test_scaler_discard_message_exists_for_bf16_resume():
    """fp16 存档 → bf16 续训时，必须**明说**丢弃了 scale 状态。

    否则「续训到底接上了什么」只能靠猜：scaler 在 bf16 下不存在，
    load 不进任何地方，而用户以为 C3 状态恢复了。
    """
    src = inspect.getsource(st.train_epochs)
    assert '不需要 GradScaler' in src and '丢弃存档中的 fp16 scale' in src, \
        '跨精度续训必须有明确的丢弃日志（别静默）'
