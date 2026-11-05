"""Muon 优化器接线（torch 自带 ``torch.optim.Muon``）+ conv/1D 桥接。

**为什么需要包装层**：torch 自带 Muon 在**构造期**就强校验参数必须严格 2D
（``p.ndim != 2`` 直接 ``ValueError``），``step()`` 里也要求梯度是 2D 矩阵。
而本仓两种主干的参数面是：

* 卷积权重是 4D ``(O, I, kh, kw)``（b15/conv 主干几乎全部参数）；
* ``rope_freqs`` 等 3D 小张量；
* RMSNorm / fixup 的 ``gamma``/``beta`` 与 bias 是 1D。

torch 官方 docstring 给出的混用方式是「``p.ndim == 2`` 走 Muon、其余走
AdamW」。本模块在其基础上对 **ndim>=3** 的参数多走一步：造一个**共享存储**
的 2D 视图喂给 Muon——

* ``v = p.detach().view(p.size(0), -1)``：``view`` 不复制数据，``v`` 与 ``p``
  同一块存储；Muon 对 ``v`` 的一切 in-place 更新（正交化动量、解耦 weight
  decay 的 ``mul_``）直接写回 ``p``；
* :meth:`MuonAdamWHybrid.step` 先把 ``p.grad`` 同步成 ``v.grad``（同样 view
  一下），再调 ``torch.optim.Muon.step()``——正交化数学**全部来自 torch 自带
  实现**，本模块零 Newton–Schulz 代码；
* ``ndim == 1``（norm 标量、bias）无法变成 2D 矩阵，按 torch 官方推荐走
  ``torch.optim.AdamW``，保留原组的 ``lr`` / ``weight_decay`` 语义；
* 非 contiguous 的权重（channels_last 布局的 conv 权重）``view`` 会失败，
  构造期先 ``p.data = p.data.contiguous()`` 重排存储（数值不变，只换布局）。

**单一 Optimizer 对象契约**：训练循环、GradScaler（``scaler.unscale_`` 要求
``isinstance(optimizer, Optimizer)``）、LR scheduler（``LinearLR`` /
``CosineAnnealingLR`` / ``SequentialLR`` 同样要求 Optimizer 实例）、
``_load_optimizer_state``（分组布局不兼容则告警跳过）都只认一个 optimizer
对象，因此 :class:`MuonAdamWHybrid` 继承 ``torch.optim.Optimizer`` 并把两个
内部优化器的 ``param_groups`` **按引用合并**暴露——scheduler 对
``group['lr']`` 的改写直接落在内部优化器自己的组字典上。

**state_dict 格式**：``{'hybrid_format': 1, 'muon': ..., 'adamw': ...}``。
旧 AdamW 存档（无 ``hybrid_format``）在恢复时抛 ``ValueError``，由
``_load_optimizer_state`` 捕获后告警跳过——换优化器续训是干净的。

**LR 语义**：构造时固定 ``adjust_lr_fn='match_rms_adamw'``，把 Muon 正交化
更新的 RMS 对齐到 AdamW 尺度——两路（矩阵 / 1D）可以共用同一个 ``--lr``，
``run*.sh`` 沿用原调好的学习率即可，不需要为新优化器重调。
"""

import collections

import torch

__all__ = ['MuonAdamWHybrid', 'build_muon']

_ADJUST_LR_FN = 'match_rms_adamw'


def _require_torch_muon():
    """torch.optim.Muon 是 torch 自带类（约 2.10+ 起可用）；缺失即早失败。

    错误信息给出可操作的指引，而不是在半路炸出 AttributeError。
    """
    muon_cls = getattr(torch.optim, 'Muon', None)
    if muon_cls is None:
        raise RuntimeError(
            '当前 torch 没有 torch.optim.Muon（--optimizer muon 需要 torch '
            '自带的 Muon 实现，约 torch>=2.10）。请升级 torch，或改用 '
            '--optimizer adamw。')
    return muon_cls


def _make_flat_view(p, relaid_out):
    """把 ndim>=3 的参数变成共享存储的 2D 视图 ``(size(0), -1)``。

    返回 ``(p, v)`` 二元组；``p`` 是真参数（可能因 channels_last 被就地重排
    成 contiguous，数值不变），``v`` 是喂给 Muon 的 2D 视图。
    """
    if not p.is_contiguous():
        # channels_last 等 non-standard 布局上 view 会抛错；先把存储重排成
        # contiguous（数值逐位不变，只换内存布局）。放到构造期一次性做，
        # step() 路径保持零分支。
        p.data = p.data.contiguous()
        relaid_out.append(p)
    v = p.detach().view(p.size(0), -1)
    return p, v


class MuonAdamWHybrid(torch.optim.Optimizer):
    """``torch.optim.Muon``（2D 矩阵，含 conv 的共享存储 2D 视图）+ AdamW（1D）。

    内部持有两个真正的优化器；对外满足训练循环的全部契约：

    * ``param_groups``：两个内部优化器的组字典**按引用**合并（LR scheduler 的
      改写直接生效）；
    * ``step()``：先把 ``p.grad`` 同步成 ``v.grad``，再依次步进 Muon 与 AdamW；
    * ``zero_grad()`` / ``state_dict()`` / ``load_state_dict()``：委托或混合
      格式（见模块 docstring）。

    注意：不要调用 ``add_param_group``（未实现；训练循环也不需要）。
    """

    def __init__(self, muon_opt, adamw_opt, flat_pairs):
        # 有意不走 Optimizer.__init__：它会把 defaults 灌进组字典并重建内部
        # 状态，与「param_groups 按引用合并给 scheduler 改写」的设计冲突。
        # 这里手工补齐 Optimizer 实例上被外界（scheduler / scaler / 本仓
        # 辅助函数）读取的最小属性面。
        self._muon = muon_opt
        self._adamw = adamw_opt
        self._flat_pairs = list(flat_pairs)
        self.defaults = {}
        self.state = collections.defaultdict(dict)
        # 某一路组可能为空（内部优化器为 None）：param_groups 只合并存在的路。
        muon_groups = [] if muon_opt is None else list(muon_opt.param_groups)
        adamw_groups = [] if adamw_opt is None else list(
            adamw_opt.param_groups)
        self.param_groups = muon_groups + adamw_groups
        # torch LRScheduler / GradScaler 会读写的实例属性。
        self._step_count = 0
        self._optimizer_step_pre_hooks = collections.OrderedDict()
        self._optimizer_step_post_hooks = collections.OrderedDict()

    # ---- step / zero_grad -------------------------------------------------
    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()
        # 梯度同步：真参数的 4D 梯度 → 2D 视图梯度（共享同一份梯度数据时
        # view 即可；非连续梯度先 contiguous，Muon 内部要求 2D 矩阵）。
        for p, v in self._flat_pairs:
            g = p.grad
            if g is None:
                v.grad = None
            elif g.is_contiguous():
                v.grad = g.view(v.shape)
            else:
                v.grad = g.contiguous().view(v.shape)
        if self._muon is not None:
            self._muon.step()
        if self._adamw is not None:
            self._adamw.step()
        return loss

    def zero_grad(self, set_to_none=True):
        if self._muon is not None:
            self._muon.zero_grad(set_to_none=set_to_none)
        if self._adamw is not None:
            self._adamw.zero_grad(set_to_none=set_to_none)
        # 桥接参数的真身 p 不在内部优化器的组里（组里是视图 v）——上面的
        # 委托清不到 p.grad，必须在这里显式清，否则 set_to_none=False 的
        # 累加语义会被破坏（梯度跨 step 残留）。
        for p, v in self._flat_pairs:
            if set_to_none:
                p.grad = None
                v.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    # ---- state ------------------------------------------------------------
    def state_dict(self):
        payload = {'hybrid_format': 1}
        if self._muon is not None:
            payload['muon'] = self._muon.state_dict()
        if self._adamw is not None:
            payload['adamw'] = self._adamw.state_dict()
        return payload

    def load_state_dict(self, state_dict):
        if not (isinstance(state_dict, dict)
                and state_dict.get('hybrid_format') == 1):
            raise ValueError(
                'MuonAdamWHybrid.load_state_dict 需要 hybrid 格式 '
                "{'hybrid_format': 1, 'muon': ..., 'adamw': ...}；旧 AdamW "
                '存档请走 --model 仅加载权重，或继续用 --optimizer adamw')
        if self._muon is not None and 'muon' in state_dict:
            self._muon.load_state_dict(state_dict['muon'])
        if self._adamw is not None and 'adamw' in state_dict:
            self._adamw.load_state_dict(state_dict['adamw'])

    def __repr__(self):
        n_muon = 0 if self._muon is None else sum(
            len(g['params']) for g in self._muon.param_groups)
        n_adamw = 0 if self._adamw is None else sum(
            len(g['params']) for g in self._adamw.param_groups)
        n_view = len(self._flat_pairs)
        return ('MuonAdamWHybrid(muon_groups_params=%d, adamw_groups_params='
                '%d, conv_flat_views=%d, adjust_lr_fn=%s)' % (
                    n_muon, n_adamw, n_view, _ADJUST_LR_FN))


def build_muon(param_groups, device, logger=None):
    """按参数维度拆组构造 Muon(+conv 视图桥接) + AdamW 混合优化器。

    入参与 ``build_adamw(param_groups, device, logger)`` 同形：吃
    ``_build_param_groups`` 的四组（每组带 ``params``/``lr``/``weight_decay``），
    返回 ``(optimizer, mode)``，``mode == 'muon+adamw'``。

    拆分规则（torch 官方推荐 + conv 桥接）：

    * ``p.ndim == 2`` → Muon 组（保留该组 ``lr`` / ``weight_decay``；Muon 的
      weight decay 是解耦式 ``mul_(1 - lr*wd)``）；
    * ``p.ndim >= 3`` → 经 :func:`_make_flat_view` 变共享存储 2D 视图后进
      Muon 组（卷积权重因此也在 Muon 路径上）；
    * ``p.ndim == 1`` → AdamW 组（原 ``lr`` / ``weight_decay`` 原样保留）。

    ``device`` 仅用于日志与未来的设备分派；torch Muon 自身按参数设备工作。
    """
    muon_cls = _require_torch_muon()
    muon_groups = []
    adamw_groups = []
    flat_pairs = []
    relaid_out = []
    for g in param_groups:
        m_params = []
        a_params = []
        for p in g['params']:
            if p.ndim == 2:
                m_params.append(p)
            elif p.ndim >= 3:
                pair = _make_flat_view(p, relaid_out)
                flat_pairs.append(pair)
                m_params.append(pair[1])
            else:
                a_params.append(p)
        if m_params:
            mg = dict(g)
            mg['params'] = m_params
            muon_groups.append(mg)
        if a_params:
            ag = dict(g)
            ag['params'] = a_params
            adamw_groups.append(ag)

    if not muon_groups:
        raise RuntimeError(
            'build_muon：没有任何 2D/可展平参数进入 Muon 组，混合优化器无意义；'
            '请检查模型或改用 --optimizer adamw')
    muon_opt = muon_cls(muon_groups, adjust_lr_fn=_ADJUST_LR_FN)
    adamw_opt = None
    if adamw_groups:
        adamw_opt = torch.optim.AdamW(adamw_groups)

    if logger is not None:
        n_muon = sum(len(g['params']) for g in muon_opt.param_groups)
        n_adamw = 0 if adamw_opt is None else sum(
            len(g['params']) for g in adamw_opt.param_groups)
        logger.info(
            '[optimizer] muon 混合模式：Muon 组参数 %d 个（其中 conv/3D 桥接 '
            '视图 %d 个，重排存储 %d 个）+ AdamW 组参数 %d 个；'
            'adjust_lr_fn=%s（Muon 更新 RMS 对齐 AdamW，--lr 两路共用）',
            n_muon, len(flat_pairs), len(relaid_out), n_adamw, _ADJUST_LR_FN)

    return MuonAdamWHybrid(muon_opt, adamw_opt, flat_pairs), 'muon+adamw'
