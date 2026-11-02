import os
import sys
from pathlib import Path

import numpy as _np
import pytest


# === Large npz redirect to tiny mock (avoid 9GB+ memory) ===
# 逃生门：设 GOAI_USE_REAL_NPZ=1 则关闭重定向（供真实归档专项验证用）；
# 测试里需要"真实归档"的用例应据此 skip（见 test_v7_dataset / test_kata_label_join）。
USE_REAL_NPZ = os.environ.get('GOAI_USE_REAL_NPZ') == '1'
_ORIG_NP_LOAD = _np.load


def _mock_np_load(file, *args, **kwargs):
    try:
        p = Path(file)
        name = p.name
        if name in ("sgf_19x19_full.npz",):
            mock = Path(__file__).resolve().parents[1] / "data" / "mock_sft.npz"
            if mock.exists() and mock.stat().st_size < 10_000_000:
                return _ORIG_NP_LOAD(mock, *args, **kwargs)
    except Exception:
        pass
    return _ORIG_NP_LOAD(file, *args, **kwargs)


if not USE_REAL_NPZ:
    _np.load = _mock_np_load
    _sys_modules = sys.modules
    for _modname in list(_sys_modules.keys()):
        if _modname.startswith('numpy'):
            try:
                _sys_modules[_modname].load = _mock_np_load
            except Exception:
                pass
