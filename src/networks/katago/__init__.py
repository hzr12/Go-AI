"""KataGo b10c384h6nbttflrs 官方结构逐位对齐的 NBT+Transformer 网络。

本文件是 V7 主干的**唯一权威实现**。模块树与官方
`KataGo/python/katago/train/model_pytorch.py` 一一对应，`state_dict()` 键名
与官方构建的 284 键完全一致（10,576,501 参数）：

    NbtTfNet
    ├── conv_spatial            Conv2d(22→384, 3×3, same, bias=False)
    ├── linear_global           Linear(19→384, bias=False)
    ├── blocks.N (×10)          NestedBottleneckTransformerBlock（返回残差）
    │   ├── normactconvp        NormActConv(384→192, fixup_use_gamma=False)
    │   │   ├── norm.beta       (1,384,1,1)   ← 官方 p 侧**无 gamma**
    │   │   └── conv.weight     (192,384,1,1)
    │   ├── blockstack          ModuleList：偶数位 attn、奇数位 ffn
    │   │   ├── .0/.2           TransformerAttentionBlock（norm1/q/k/v/out_proj/rope_freqs）
    │   │   └── .1/.3           TransformerFFNBlock（ffn_linear1/_gate/2 + norm）
    │   └── normactconvq        NormActConv(192→384, fixup_use_gamma=True)
    │       ├── norm.{beta,gamma} (1,192,1,1) ← 官方 q 侧有 gamma，forward 用 (γ+1)
    │       └── conv.weight     (384,192,1,1)
    ├── norm_trunkfinal         NormMask(384, 仅 beta) → SiLU（两步，官方顺序）
    ├── policy_head             PolicyHead  输出 (N,6,HW+1)，含 pass 通道
    └── value_head              ValueHead   score-belief 并入本头，输出 (B,842)

与旧实现（inner.* 融合块 + fson 语义）的差别及旧 ckpt
`models/d_v7_a100.pth` 的迁移映射，见 `NbtTfNet._migrate_state_dict_`。

语义对齐要点（全部对照官方源码核实过）：
- fixup norm：beta 恒有、gamma 仅 q 侧；forward 是 `x·(gamma+1)+beta`，
  **不是** fson 的 `x·gamma+beta`；输出乘棋盘 mask。
- mask 取 `spatial[:, 0:1]`（第 0 通道即棋盘 mask，官方 Model.forward 约定）。
- 官方 gpool 数学（fp32 计算）：policy 段 = [mean, mean·(√A−14)/10,
  max(x+mask−1)]；value 段第三项 = mean·((√A−14)²/100 − 0.1)。
- 官方 RoPE：`angles = col·freq[...,0] + row·freq[...,1]`（freq0 配**列**），
  旋转对 (2j, 2j+1)，q/k 同旋转，off-board key 用加性 −inf mask。
- attention/ffn 子块的 `initialize()` 官方就是 `pass`（Linear 保持 torch
  默认 init）；fixup 只缩放 conv 的 std，`1/√num_blocks` 为**常数**作用于
  全部块，normactconvq 的 conv 置零（scale=0）。
- activation 沿用 **silu**（官方有合法变体 b10c384h6nbttflrs-silu；plain
  官方默认是 relu，导出 .bin 时 activation 字段随我们写 silu）。
"""

# --------------------------------------------------------------------------- #
# 包布局（P2-1 拆分：原 1031 行单体 → 四模块 + 旧路径 facade）
# --------------------------------------------------------------------------- #
# - core.py  ：常量表（NBT_TF_CFG / value 头输出解释倍率）+ 官方 init_weights /
#              compute_gain / _trunc_normal_ + _ScaledLinear/_ScaledConv2d
# - blocks.py：NormMask/NormActConv（fixup 三明治）+ TransformerAttention/FFN 内块
#              + NestedBottleneckTransformerBlock（含旧名 Nbt2TransformerBlock）
# - heads.py ：kata_gpool/gpool_*、BiasMask/BiasMaskLike、PolicyHead/ValueHead/
#              ScorebeliefHead；同时是旧路径 `src.networks.katago_v7` 的
#              sys.modules 重定向目标（原理见该 facade docstring）
# - net.py   ：NbtTfNet + build_katago_v7_net
# 以上 docstring 为原单体模块文档，原样保留。
