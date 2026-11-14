"""B2（2026-11-14）采集质量：温度视界 / 开局多样性 / mix 课程的单元测试。

三条改造各自解决一个「不报错、只表现为练不出来」的缺陷：

1. **温度视界**（`--temp-moves`）：`temperature_sample` 原先硬编码 `mc/30` 的
   衰减进度 —— 9 路时代 30 手差不多是半局，19 路 `max_moves=640` 时第 31 手起
   温度就钉在 `temp_end=0.1`，后 610 手全是近贪心采样：布局阶段有探索、中后盘
   没探索，而中后盘恰恰是决定胜负的地方。视界改为可传参。

   ⚠ **这是 B2 里唯一改变默认行为的旋钮**：`--temp-moves` 默认 0 = 自动取
   `max_moves` 的 40%（19 路 640 手 → 256），而旧代码写死 30。前者的理由就是
   「30 手视界是为 9 路写的」；要逐位复现旧行为请显式传 `--temp-moves 30`。
   `temperature_sample(progress_moves=None)` 本身仍是 30（底层默认不动），
   所以直接调用采样器的既有代码路径照旧。

2. **开局多样性**（`--root-noise`）：无 MCTS 后 q 是「推演 + 根策略」的确定性
   派生，同一局面永远同一分布 —— 自我对弈会坍缩到少数几条对抗线。在 q 的有效
   支撑上叠加 Dirichlet 噪声，**只在开局**（温度仍在衰减的阶段）生效。

3. **mix 课程**（`--mix-end`）：`mix` 是 q 里分给根策略的质量。固定值意味着
   开局与中后盘用同一种「推演/先验」配比，但两者的正确配比相反（开局要多样、
   中后盘要稳），所以给了终点就让它在同一视界上线性移动。

三者的**默认值全部等于旧行为**，这是能「改动但默认逐位不变」的前提，测试里
对每条都钉了默认路径。
"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.game.go_rules import GoBoard
from src.search.policy_sampler import (
    DEFAULT_MIX,
    MoveSample,
    sample_move,
    temperature_sample,
)

BS = 9
N_ACTIONS = BS * BS + 1


class _PeakyAI:
    """尖峰策略替身：让 q 有可观测的支撑结构（均匀策略下扰动测不出来）。"""

    in_channels = 12

    def __init__(self, bs=BS):
        self.n_actions = bs * bs + 1

    def predict_batch(self, states):
        n = len(states)
        pol = np.full((n, self.n_actions), 1e-3, dtype=np.float32)
        pol[:, 0] = 0.34
        pol[:, 1] = 0.28
        pol[:, 2] = 0.20
        pol[:, -1] = 0.05
        pol /= pol.sum(axis=1, keepdims=True)
        return pol, np.full(n, 0.5, dtype=np.float32)


def _fresh_board(bs=BS):
    return GoBoard(bs)


def _sample(mc, rng, **kw):
    # 历史三槽必须是完整的 3 列（空列表会让 feature_planes_batched 的
    # reshape(B, 3) 炸掉）；-1 = 空手，与 GoBoard 的初始历史同口径。
    hist = [-1, -1, -1]
    kw.setdefault('topk', 4)
    kw.setdefault('width', 2)
    kw.setdefault('depth', 1)
    return sample_move(_PeakyAI(), _fresh_board(), hist, hist, 1, mc=mc,
                       rng=rng, **kw)


# --------------------------------------------------------------------------- #
# 1. 温度视界：progress_moves 生效，None 保持旧的 30
# --------------------------------------------------------------------------- #
def test_temperature_horizon_none_keeps_legacy_thirty():
    """默认（None）= 视界 30：mc=30 时进度满，温度已到 temp_end。"""
    probs = np.array([0.4, 0.3, 0.2, 0.1])
    _, _, p_default = temperature_sample(probs, mc=30)
    _, _, p_explicit = temperature_sample(probs, mc=30, progress_moves=30)
    assert np.allclose(p_default, p_explicit), \
        'progress_moves=None 必须与显式 30 逐位一致（旧行为）'
    # 进度满 ⇒ 温度 = temp_end = 0.1 ⇒ probs^10 归一
    manual = probs ** 10.0
    manual /= manual.sum()
    assert np.allclose(p_default, manual), 'mc=30 应已到温漂终点'


def test_temperature_horizon_extends_exploration_beyond_thirty_moves():
    """视界拉长后，mc=60 仍在衰减途中（旧公式这里早已近贪心）。"""
    probs = np.array([0.5, 0.3, 0.15, 0.05])
    _, _, p_legacy = temperature_sample(probs, mc=60)
    _, _, p_long = temperature_sample(probs, mc=60, progress_moves=256)
    assert abs(float(p_legacy[0]) - float(p_long[0])) > 1e-3, \
        'progress_moves=256 在 mc=60 时不该与旧 30 视界同分布'
    # 新分布更平坦（熵更高）：这是「延长探索」的直接可观测后果
    ent = lambda p: float(-(p * np.log(np.clip(p, 1e-12, None))).sum())
    assert ent(p_long) > ent(p_legacy), \
        f'延长视界应更平坦（{ent(p_long)} 应 > {ent(p_legacy)}）'


def test_temperature_horizon_zero_progress_is_identity():
    """mc=0 时进度恒 0，温度 = temp_init ⇒ 分布不动（与视界取值无关）。"""
    probs = np.array([0.4, 0.35, 0.25])
    for hz in (None, 30, 64, 256, 640):
        _, _, p = temperature_sample(probs, mc=0, progress_moves=hz)
        assert np.allclose(p, probs), f'视界 {hz} 在 mc=0 处应不改分布'


# --------------------------------------------------------------------------- #
# 2. 开局多样性：root_noise 只在开局生效，且 logq 锚定扰动后的分布
# --------------------------------------------------------------------------- #
def test_root_noise_default_zero_is_bitwise_old_behavior():
    """root_noise 默认 0.0：同一 rng 种子下与显式 0 完全一致。"""
    a = _sample(0, np.random.default_rng(11))
    b = _sample(0, np.random.default_rng(11), root_noise=0.0)
    assert a.action == b.action
    assert a.logq == pytest.approx(b.logq)
    assert np.allclose(a.probs, b.probs)


def test_root_noise_changes_opening_distribution():
    rng = np.random.default_rng(3)
    clean = _sample(0, rng)
    noisy = _sample(0, np.random.default_rng(3), root_noise=0.3)
    assert not np.allclose(clean.probs, noisy.probs), \
        'root_noise=0.3 在开局应改变行为分布'
    assert noisy.probs.sum() == pytest.approx(1.0, abs=1e-9), \
        '扰动后仍是概率分布'


def test_root_noise_logq_matches_perturbed_distribution():
    """logq 必须取**扰动后** q 的 log-prob —— 否则重要性权重整条链有偏。"""
    s = _sample(0, np.random.default_rng(5), root_noise=0.25)
    assert s.logq == pytest.approx(math.log(float(s.probs[s.action])), abs=1e-9)


def test_root_noise_silent_after_horizon():
    """视界之后（收敛阶段）加噪只会污染标签 —— 必须关掉。"""
    rng_a = np.random.default_rng(9)
    a = _sample(40, rng_a, root_noise=0.0, progress_moves=30)
    b = _sample(40, np.random.default_rng(9), root_noise=0.5, progress_moves=30)
    assert a.action == b.action, 'mc=40 > 视界 30：噪声不该再影响采样'
    assert np.allclose(a.probs, b.probs), 'mc=40 > 视界 30：q 不该被扰动'


def test_root_noise_single_support_point_is_noop():
    """有效支撑只有 1 个点时 Dir(1) 恒为 1，扰动退化（不产生 NaN）。"""
    s = _sample(0, np.random.default_rng(1), root_noise=0.9, topk=1, width=1,
                depth=1)
    assert np.isfinite(s.logq) and 0 <= s.action < N_ACTIONS


def test_root_noise_survives_rng_without_dirichlet():
    """RNG 替身没有 `.dirichlet` 时回退到 np.random，而不是把整局采集炸掉。

    多样性扰动是可选增强 —— 它不该成为「换了个 RNG」就崩的脆弱点。真实调用
    点传的是 None（走 np.random 模块），但采样器是公开 API，替身挡在这里比
    让它在云端跑到第 200 手才 AttributeError 便宜得多。
    """
    class _RngNoDirichlet:
        """只有 choice（temperature_sample 会用），没有 dirichlet。"""

        def choice(self, a, p=None, size=None):
            p = None if p is None else np.asarray(p, dtype=np.float64)
            if p is None:
                return int(np.random.choice(a, size=size))
            return int(np.random.choice(a, p=p / p.sum()))

    s = _sample(0, _RngNoDirichlet(), root_noise=0.3)
    assert np.isfinite(s.logq) and np.isfinite(s.logp_old)
    assert s.probs.sum() == pytest.approx(1.0, abs=1e-9)


# --------------------------------------------------------------------------- #
# 3. mix 课程：mix_end 在视界上线性移动，None 保持恒定 mix
# --------------------------------------------------------------------------- #
def test_mix_end_none_equals_flat_mix():
    """mix_end=None：q 与显式传入 mix 常量逐位一致（旧行为）。"""
    a = _sample(0, np.random.default_rng(13))
    b = _sample(0, np.random.default_rng(13), mix_end=None, mix=DEFAULT_MIX)
    assert np.allclose(a.probs, b.probs)


def test_mix_end_moves_toward_end_value_progressively():
    """mix 随进度从 mix 移到 mix_end：开盘像 mix、末尾像 mix_end。"""
    # 用「极端」mix_end 让方向可观测：mix_end=0.9 ⇒ 开局推演权重保留更多
    rng = lambda: np.random.default_rng(17)
    early = _sample(0, rng(), mix_end=0.9, progress_moves=100)
    mid = _sample(50, rng(), mix_end=0.9, progress_moves=100)
    late = _sample(100, rng(), mix_end=0.9, progress_moves=100)
    # 越靠后越接近 mix_end=0.9 的分布：用与「恒定 0.9」的距离衡量
    ref_flat = _sample(100, rng(), mix=DEFAULT_MIX)
    ref_high = _sample(100, rng(), mix=0.9)
    d_early = float(np.abs(early.probs - ref_high.probs).sum())
    d_late = float(np.abs(late.probs - ref_high.probs).sum())
    assert d_late < d_early, (
        f'进度越大应越接近 mix_end=0.9（early {d_early:.4f} → late {d_late:.4f}）')
    # 进度满时 == 恒定 mix_end
    assert np.allclose(late.probs, ref_high.probs), \
        'progress=1 时 mix 应恰好等于 mix_end'
    assert not np.allclose(mid.probs, ref_flat.probs), 'mid 不该等于 mix 常量'


def test_mix_end_does_not_touch_root_value_and_policy():
    """课程只改 q；π（ratio 族）与根估值必须保持原义。"""
    a = _sample(10, np.random.default_rng(23), mix_end=0.9, progress_moves=100)
    b = _sample(10, np.random.default_rng(23))
    assert a.value == pytest.approx(b.value)
    assert np.allclose(a.policy, b.policy)


# --------------------------------------------------------------------------- #
# 4. 契约：改动不破坏 MoveSample 的既有字段语义
# --------------------------------------------------------------------------- #
def test_move_sample_fields_stay_consistent():
    s = _sample(7, np.random.default_rng(31), root_noise=0.1, mix_end=0.2,
                progress_moves=64)
    assert isinstance(s, MoveSample)
    assert 0 <= s.action < N_ACTIONS
    assert s.mask.shape == (N_ACTIONS,) and s.mask.dtype == np.bool_
    assert s.mask[s.action], '采样动作必须在自身掩码内'
    assert np.isfinite(s.logp_old) and np.isfinite(s.logq)
    assert s.probs.shape == (N_ACTIONS,) and s.policy.shape == (N_ACTIONS,)


# --------------------------------------------------------------------------- #
# 5. CLI 解析口径：与 max_moves 的「None → 3×点数」保持同一基数
# --------------------------------------------------------------------------- #
def _args(**over):
    import argparse
    ns = argparse.Namespace(board_size=19, max_moves=640, temp_moves=0,
                            mix_end=-1.0)
    for k, v in over.items():
        setattr(ns, k, v)
    return ns


def test_resolve_temp_moves_auto_uses_forty_percent_of_max_moves():
    from src.selfplay.config import TEMP_MOVES_RATIO, _resolve_temp_moves
    assert _resolve_temp_moves(_args(), 19) == int(round(TEMP_MOVES_RATIO * 640)) == 256
    # 9 路：0.4×162 ≈ 65，仍属布局尺度（不是全程高温）
    assert _resolve_temp_moves(_args(board_size=9, max_moves=162), 9) == 65


def test_resolve_temp_moves_falls_back_to_three_times_area():
    """`max_moves=None` 时基数必须是 3×点数 —— 与 worker 侧同一条规则。

    这条是「串行 256 手 / 并行 30 手」静默分叉的直接护栏：两个调用点都从
    `_selfplay_kwargs` 出去，基数口径不能各算各的。
    """
    from src.selfplay.config import _resolve_temp_moves
    assert _resolve_temp_moves(_args(max_moves=None), 19) == int(0.4 * 3 * 19 * 19)
    assert _resolve_temp_moves(_args(max_moves=None, board_size=9), 9) == int(0.4 * 3 * 81)


def test_resolve_temp_moves_explicit_wins():
    from src.selfplay.config import _resolve_temp_moves
    assert _resolve_temp_moves(_args(temp_moves=30), 19) == 30, \
        '显式值必须原样生效（复现旧行为就靠它）'
    assert _resolve_temp_moves(_args(temp_moves=1), 19) == 1
    assert _resolve_temp_moves(_args(temp_moves=-5), 19) == 256, \
        '负值等同自动（<0 与 0 同义）'


def test_resolve_mix_end_negative_means_off():
    from src.selfplay.config import _resolve_mix_end
    assert _resolve_mix_end(_args(mix_end=-1.0)) is None
    assert _resolve_mix_end(_args(mix_end=None)) is None
    assert _resolve_mix_end(_args(mix_end=0.0)) == 0.0, '0.0 是合法终点（全信推演）'
    assert _resolve_mix_end(_args(mix_end=0.6)) == 0.6
