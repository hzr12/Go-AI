"""通道数 → 网络构建器注册表（P2-2 自 src/inference.py 原样搬入，逐字未改）。

``register_in_channels_builder(22, _katago_v7_net)`` 的默认注册保持在 import
时执行（与旧模块一致）。stem 键名白名单与 builder 契约见下方 banner 原文。
外部入口仍是 facade ``src.inference``。
"""

import torch


# --------------------------------------------------------------------------- #
# 通道数 → 网络构建器注册表（P4.8/P4.13）
#
# 接线方式：
#     from src.inference import register_in_channels_builder
#     register_in_channels_builder(N, builder)
# builder 契约：builder(*, in_channels: int, **arch_kwargs) -> nn.Module
#     - in_channels 由 GoAI 从权重 stem 形状推断后传入，必须用于 stem；
#     - arch_kwargs 是 GoAI.__init__ 的架构参数字典，不认识的键直接忽略；
#     - 返回裸模块，.to(device) / eval() 由 GoAI 负责；
#     - stem 必须命名在 `_STEM_WEIGHT_KEYS` 之内：推断（读 checkpoint）与校验
#       （回读建好的模型）两端都靠这几个键，命名落在外面 = 通道数无从校验，
#       GoAI 会直接报错而不是放行一个随机 stem。
# --------------------------------------------------------------------------- #
_STEM_WEIGHT_KEYS = (
    # 官方 KataGo V7 结构（katago_v7.NbtTfNet / katago_conv.KatagoConvNet）的 stem
    # 键名是 conv_spatial.weight —— 必须排在候选里，否则 GoAI 的通道数校验
    # 会把这两条官方结构路径整体拒掉。
    "conv_spatial.weight",
    # resnet / convnext 现行架构的 stem；后面几项是给未来架构变体留的回退
    "backbone.conv1.weight",
    "backbone.stem.weight",
    "stem.weight",
    "conv1.weight",
)

_IN_CHANNEL_BUILDERS = {}

#: `GoAI` 认识的输入通道数集合。
#:
#: 13..17 由 `GoBoard.feature_planes_batched` 供给；22 是 V7 的
#: `fillRowV7` 空间通道数，必须由 `src/search/v7_features.py` 供给（还要额外的
#: 19 维全局输入）。
#:
#: 刻意写成**集合**而不是区间：22 与 13..17 之间是「特征来源不同」的断裂，
#: 写成 `range(13, 23)` 会把 18~21 也放进来，而那几档没有任何特征路径能供给
#: —— 那正是「白名单放行、特征给不出」的静默错配。
_SUPPORTED_IN_CHANNELS = frozenset({13, 14, 15, 16, 17, 22})


def _stem_in_channels(tensors):
    """从 state_dict 的张量**形状**读 stem 的 in 维；找不到可识别键返回 None。

    读形状而不是读配置字段：checkpoint 里可能没有配置，形状是不会说谎的那一侧。
    """
    for k in _STEM_WEIGHT_KEYS:
        v = tensors.get(k)
        if isinstance(v, torch.Tensor) and v.dim() >= 2:
            return int(v.shape[1])
    return None


def register_in_channels_builder(in_channels, builder):
    """注册 in_channels → 网络构建器（同通道数后注册者生效，测试可临时覆盖）。"""
    _IN_CHANNEL_BUILDERS[int(in_channels)] = builder


def _state_key_sample(state, limit=6):
    """checkpoint 顶层键样例（只用于报错文案；键类型可能混着非字符串，故 str 化）。"""
    try:
        return [str(k) for k in list(state)[:limit]]
    except TypeError:  # pragma: no cover - state 不是可迭代映射
        return [type(state).__name__]


def _katago_v7_net(*, in_channels: int, **arch_kwargs):
    """22 通道 = KataGo NBT+Transformer（spec §3/§4，配置 `b11c256h4nbttflrs-...`）。

    22 是官方 `fillRowV7` 的空间通道数（19 全局特征走独立的 `global_fc`，
    不经 stem）。`in_channels` 必须等于 22 —— `NbtTfNet` 的 stem 是
    `Conv2d(22→256, 3×3)`，给它别的数就是建出了与 spec 不符的结构。

    `arch_kwargs` 里本模型**只认** `attn_dropout` 一个行为参数；结构键
    **不接受覆盖**（结构只由 `NBT_TF_CFG` 决定）。传别的键会被静默忽略 ——
    刻意不报错，因为 `GoAI.__init__` 会把一整套历史结构参数一起透传下来。
    """
    from src.networks.katago_v7 import NBT_TF_CFG, build_katago_v7_net
    if int(in_channels) != NBT_TF_CFG['in_channels']:
        raise ValueError(
            f'V7 构建器只接 {NBT_TF_CFG["in_channels"]} 通道，收到 {in_channels}。'
            f'22 是官方 fillRowV7 的空间通道数，改它等于改 spec。')
    return build_katago_v7_net(
        attn_dropout=arch_kwargs.get('attn_dropout'))


register_in_channels_builder(22, _katago_v7_net)


def _build_for_in_channels(in_channels, **arch_kwargs):
    """按通道数建网；建完立刻校验 stem 通道数与请求一致后返回。

    校验抓的是「构建器无视 in_channels、静默建了别的通道数」——这种错
    在 load_state_dict 之前必须拦下，报错同时给出期望与实际两个数字。

    `built is None`（构建器返回的模型里四个候选 stem 键一个都没有）同样是
    **硬错误**而不是「跳过校验」：那条路上通道数对不对根本无从判断，等于
    放行一个 stem 可能是随机权重的模型。注册进来的构建器必须把 stem 命名在
    `_STEM_WEIGHT_KEYS` 之内，否则 GoAI 侧所有通道数保证失效。
    """
    in_channels = int(in_channels)
    builder = _IN_CHANNEL_BUILDERS.get(in_channels)
    if builder is None:
        registered = ", ".join(str(k) for k in sorted(_IN_CHANNEL_BUILDERS))
        raise RuntimeError(
            f"in_channels={in_channels} 没有可用的网络构建器（已注册: {registered}）。"
            f"{in_channels} 通道结构未接线：调用 "
            f"src.inference.register_in_channels_builder({in_channels}, builder)，"
            f"builder 签名 builder(*, in_channels: int, **arch_kwargs) -> nn.Module"
            f"（{in_channels}ch 的结构类由该 builder 提供，且必须把 in_channels "
            f"传给 stem）。")
    model = builder(in_channels=in_channels, **arch_kwargs)
    built = _stem_in_channels(model.state_dict())
    if built is None:
        raise RuntimeError(
            f"构建器返回的模型里找不到 stem 卷积（GoAI 只认这几个键: "
            f"{', '.join(_STEM_WEIGHT_KEYS)}），无法校验 in_channels={in_channels}。"
            f"构建器必须返回一个 stem 键落在上述候选内的 nn.Module —— "
            f"否则通道数校验形同虚设，等于放行随机 stem。")
    if built != in_channels:
        raise RuntimeError(
            f"通道数不匹配：期望 in_channels={in_channels}（由权重 stem 形状推断），"
            f"但构建器返回的模型 stem 实际为 in_channels={built}。"
            f"检查为 {in_channels} 注册的构建器是否把 in_channels 传给了 stem。")
    return model
