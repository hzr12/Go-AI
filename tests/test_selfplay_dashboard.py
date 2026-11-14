"""B1（2026-11-14）自对弈质量仪表盘回归测试。

覆盖三件事：
  1. game_quality_stats 纯函数：合成一局已知值的对局，五个指标逐一对上
     手算值（moves / pass_rate / black_win_rate / value_mse / open_neglogq）。
  2. _process_game_data 的返回值升级：返回同一份 stats（忽略返回值的旧调用
     方不受影响），且增强倍数不影响 stats（stats 在动 buffer 前算好）。
  3. 上报接线：_log_iter_metrics 聚合 game/* 五键（有 stats 才加键，既有键
     一字不动）；无 swanlab 时 console 行不炸；_drain_queue_into_buffer 经
     stats_out 把 async 侧的单局指标带出来。

全部 CPU、秒级：不加载模型、不起 mp 进程、不落盘。
"""
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import scripts.selfplay_train as st
from src.selfplay.trainer import (
    _aggregate_game_stats,
    _drain_queue_into_buffer,
    _process_game_data,
    game_quality_stats,
)

_BS = 9
_N_ACTIONS = _BS * _BS + 1          # 82：81 个点 + pass


def _row(i, action, logq, player, v):
    """采集行 8 元组 (planes, action, logp_old, to_play, mc, v_collect, mask, logq)。"""
    planes = np.zeros((12, _BS, _BS), np.float32)
    planes[0, 0, 0] = 1.0
    mask = np.ones(_N_ACTIONS, bool)
    return (planes, action, -0.7, player, i, v, mask, logq)


def _synthetic_game(score=-3.5):
    """20 手对局：黑白交替（黑先）、第 5/12 手 pass、logq 已知、v_collect=0.5。

    手算指标（score=-3.5 白胜）：
      moves=20; pass_rate=2/20=0.1; black_win_rate=0.0
      value_mse: z_final = -1（黑行）/ +1（白行），v=0.5
                 → (2.25*10 + 0.25*10)/20 = 1.25
      open_neglogq: 前 10 手 logq=-0.1..-1.0 → 5.5/10 = 0.55
    """
    lq = [-0.1 * (i + 1) for i in range(10)] + [-1.0] * 10
    return [_row(i,
                 _N_ACTIONS - 1 if i in (5, 12) else i,
                 lq[i],
                 1.0 if i % 2 == 0 else -1.0,
                 0.5)
            for i in range(20)]


# --------------------------------------------------------------------------- #
# 1. 纯函数
# --------------------------------------------------------------------------- #

def test_game_quality_stats_pure():
    stats = game_quality_stats(_synthetic_game(), -3.5, _N_ACTIONS)
    assert stats["moves"] == 20
    assert abs(stats["pass_rate"] - 0.1) < 1e-12
    assert stats["black_win_rate"] == 0.0          # score<0 → 黑负
    assert abs(stats["value_mse"] - 1.25) < 1e-12  # 手算见 _synthetic_game
    assert abs(stats["open_neglogq"] - 0.55) < 1e-12


def test_game_quality_stats_black_wins_and_draw():
    g = _synthetic_game()
    assert game_quality_stats(g, 7.5, _N_ACTIONS)["black_win_rate"] == 1.0
    assert game_quality_stats(g, 0.0, _N_ACTIONS)["black_win_rate"] == 0.5


def test_game_quality_stats_empty_game():
    stats = game_quality_stats([], 0.0, _N_ACTIONS)
    assert stats["moves"] == 0
    assert stats["value_mse"] == 0.0
    assert stats["open_neglogq"] == 0.0


# --------------------------------------------------------------------------- #
# 2. _process_game_data 返回 stats
# --------------------------------------------------------------------------- #

def test_process_game_data_returns_stats():
    g = _synthetic_game()
    args = SimpleNamespace(no_augment=1, aug_mult=1, td=0)
    buffer = []
    stats = _process_game_data(g, -3.5, _BS, _N_ACTIONS, buffer, args)
    assert len(buffer) == 20                       # no_augment：每手 1 行
    assert stats == game_quality_stats(g, -3.5, _N_ACTIONS)


def test_process_game_data_stats_independent_of_augmentation():
    """增强/TD 改 buffer，不改 stats —— stats 只看采集行本身。"""
    g = _synthetic_game()
    s1 = _process_game_data(g, -3.5, _BS, _N_ACTIONS, [],
                            SimpleNamespace(no_augment=1, aug_mult=1, td=0))
    s2 = _process_game_data(g, -3.5, _BS, _N_ACTIONS, [],
                            SimpleNamespace(no_augment=0, aug_mult=3, td=1))
    assert s1 == s2


# --------------------------------------------------------------------------- #
# 3. 聚合 + 上报接线
# --------------------------------------------------------------------------- #

def test_aggregate_game_stats():
    a = game_quality_stats(_synthetic_game(), -3.5, _N_ACTIONS)
    b = dict(a, moves=10, pass_rate=0.2)
    agg = _aggregate_game_stats([a, b])
    assert set(agg) == {"game/moves", "game/pass_rate", "game/black_win_rate",
                        "game/value_mse", "game/open_neglogq"}
    assert agg["game/moves"] == (20 + 10) / 2
    assert abs(agg["game/pass_rate"] - 0.15) < 1e-12
    assert _aggregate_game_stats([]) == {}


class _FakeSwan:
    def __init__(self):
        self.logs = []

    def log(self, d, step=None):
        self.logs.append((step, dict(d)))


def test_log_iter_metrics_game_keys():
    """game/* 五键随 stats 注入；无 stats 时一个都不加（既有键一字不动）。"""
    swan = _FakeSwan()
    a = game_quality_stats(_synthetic_game(), -3.5, _N_ACTIONS)
    st._log_iter_metrics(swan, SimpleNamespace(), [], SimpleNamespace(td=1),
                         7, 0.5, 3, 12.0, collected=None, game_stats=[a])
    step, log = swan.logs[-1]
    assert step == 7
    assert log["game/moves"] == 20
    assert abs(log["game/pass_rate"] - 0.1) < 1e-12
    assert log["game/black_win_rate"] == 0.0
    assert abs(log["game/value_mse"] - 1.25) < 1e-12
    assert abs(log["game/open_neglogq"] - 0.55) < 1e-12
    # 既有键仍在（test_swanlab_logging.py 的契约）
    for key in ("iter_loss", "iter_games", "buffer_size", "iter_time_s",
                "games_per_iter", "td/z_mean", "td/z_std", "td/enabled"):
        assert key in log, f"既有键丢了: {key}"


def test_log_iter_metrics_no_stats_no_game_keys():
    swan = _FakeSwan()
    st._log_iter_metrics(swan, SimpleNamespace(), [], SimpleNamespace(td=1),
                         1, 0.5, 0, 1.0, collected=None, game_stats=None)
    _, log = swan.logs[-1]
    assert not [k for k in log if k.startswith("game/")]


def test_log_iter_metrics_console_without_swanlab():
    """swanlab=None + 有 stats：只打 console，不炸（采集质量不接 swanlab 也可见）。"""
    a = game_quality_stats(_synthetic_game(), -3.5, _N_ACTIONS)
    st._log_iter_metrics(None, SimpleNamespace(), [], SimpleNamespace(td=1),
                         1, 0.5, 1, 1.0, collected=1, game_stats=[a])


class _FakeQueue:
    def __init__(self, items):
        self._items = list(items)

    def get(self, timeout=None):
        return self._items.pop(0) if self._items else None


def test_drain_collects_stats_out():
    """async 侧：stats_out 列表逐局收到 _process_game_data 的返回值。"""
    g = _synthetic_game()
    args = SimpleNamespace(batch_size=1, no_augment=1, aug_mult=1, td=0)
    buffer, stats_out = [], []
    collected = _drain_queue_into_buffer(
        _FakeQueue([{"gid": 0, "data": g, "score": -3.5}]),
        buffer, args, _BS, _N_ACTIONS, max_stall=2, max_wait=1.0,
        stats_out=stats_out)
    assert collected == 1
    assert len(stats_out) == 1
    assert stats_out[0] == game_quality_stats(g, -3.5, _N_ACTIONS)
    assert len(buffer) == 20
