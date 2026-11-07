"""主网络 `NbtTfNet`（官方 b10c384h6nbttflrs 等构实现）与构建入口
`build_katago_v7_net`。"""

import math
import re

import torch
import torch.nn as nn

from src.networks.katago.blocks import (
    NestedBottleneckTransformerBlock,
    NormMask,
    RMSNormMaskSpatial,
)
from src.networks.katago.core import NBT_TF_CFG, init_weights
from src.networks.katago.heads import PolicyHead, ValueHead


# --------------------------------------------------------------------------- #
# 主网络：官方 b10c384h6nbttflrs 等构实现
# --------------------------------------------------------------------------- #
class NbtTfNet(nn.Module):
    """官方 b10c384h6nbttflrs 等构网络（V7：22 空间 + 19 全局特征）。

    - mask = spatial[:, 0:1]（官方 Model.forward 约定；board_mask 可显式覆盖）；
    - trunk 后 norm_trunkfinal → SiLU 两步（官方顺序）；
    - heads 在 `torch.autocast('cuda', enabled=False)` 内 fp32 调用（官方语义）；
    - `_load_from_state_dict` 在 prefix=='' 时先跑 `_migrate_state_dict_`，
      把旧 ckpt（inner.* 融合块 + fson 语义）**原地**翻译成官方键。
    """

    REQUIRES_GLOBAL_FEATURES = True

    def __init__(self, cfg=None, attn_dropout=None):
        super().__init__()
        self.cfg = dict(NBT_TF_CFG)
        if cfg:
            self.cfg.update(cfg)
        c = self.cfg
        self.in_channels = c['in_channels']
        self.global_channels = c['global_channels']
        self.trunk_channels = c['trunk_channels']
        self.board_size = c['board_size']
        # b10 官方 attention 无 dropout；此值仅为签名兼容保留
        self.attn_dropout = float(attn_dropout) if attn_dropout is not None \
            else float(c.get('attn_dropout', 0.0))

        self.conv_spatial = nn.Conv2d(self.in_channels, self.trunk_channels, 3,
                                      padding='same', bias=False)
        self.linear_global = nn.Linear(self.global_channels, self.trunk_channels,
                                       bias=False)

        config = dict(c)
        config.update({
            'norm_kind': 'fixup',
            'version': 17,
            'predict_q_values': False,
            'transformer_heads': c['num_heads'],
            'transformer_kv_heads': c['num_heads'],
            'transformer_ffn_channels': c['ffn_hidden'],
            'learnable_rope': True,
        })
        self._block_config = config

        self.blocks = nn.ModuleList()
        for i in range(c['num_blocks']):
            self.blocks.append(NestedBottleneckTransformerBlock(
                name=f'block{i + 1}',
                internal_length=c['num_inner_blocks'],
                c_main=self.trunk_channels,
                c_mid=c['nbt_mid'],
                config=config,
                activation='silu',
                pos_len=self.board_size,
                use_swiglu=True,
                use_rope=True,
                # p 侧 γ：官方 released b10 的 pre-BN 带真实 scale，等构网络需
                # 能承载（cfg 键 `nbt_p_gamma=True` 时启用；默认关闭保持旧
                # checkpoint 兼容）。
                normactconvp_fixup_gamma=bool(c.get('nbt_p_gamma', False)),
            ))

        # trunk 末端归一化：三种官方变体。
        # - 'fixup'（默认）      : NormMask 仅 beta（旧 checkpoint 契约，identity-BN 导出）
        # - 'rms_spatial'        : 官方 RMSNormMask(spatial=True)——released b10
        #                          的真实形态（.bin trunkNormKind=1 + spatial RMS）
        self.trunk_final_norm = str(c.get('trunk_final_norm', 'fixup'))
        if self.trunk_final_norm == 'rms_spatial':
            self.norm_trunkfinal = RMSNormMaskSpatial(self.trunk_channels, eps=1e-6)
        elif self.trunk_final_norm == 'fixup':
            self.norm_trunkfinal = NormMask(self.trunk_channels, fixup_use_gamma=False)
        else:
            raise ValueError(f'未知 trunk_final_norm：{self.trunk_final_norm!r}')
        self.act_trunkfinal = nn.SiLU()
        self.policy_head = PolicyHead(self.trunk_channels, c['policy_channels'],
                                      c['gpool_channels'], config, 'silu')
        self.value_head = ValueHead(self.trunk_channels, c['value_channels'],
                                    c['value_hidden'], config, 'silu')

    def initialize(self):
        """官方 Model.initialize（model_pytorch.py:3656，fixup 分支）。"""
        init_weights(self.conv_spatial.weight, 'silu', 0.8)
        init_weights(self.linear_global.weight, 'silu', 0.6)
        fixup_scale = 1.0 / math.sqrt(len(self.blocks))   # 常数作用所有块
        for block in self.blocks:
            block.initialize(fixup_scale)
        self.policy_head.initialize()
        self.value_head.initialize()
        return self

    def forward(self, spatial, global_features, board_mask=None):
        b, _c, h, w = spatial.shape
        if board_mask is None:
            mask = spatial[:, 0:1]
        else:
            mask = board_mask.reshape(b, 1, h, w)
        mask_sum_hw = mask.sum(dim=(2, 3), keepdim=True)              # (B,1,1,1)

        x = self.conv_spatial(spatial) \
            + self.linear_global(global_features).unsqueeze(-1).unsqueeze(-1)
        for block in self.blocks:
            x = x + block(x, mask=mask)
        if self.trunk_final_norm == 'rms_spatial':
            x = self.norm_trunkfinal(x, mask=mask, mask_sum_hw=mask_sum_hw)
        else:
            x = self.norm_trunkfinal(x, mask=mask)
        x = self.act_trunkfinal(x)

        with torch.autocast('cuda', enabled=False):
            xf = x.float()
            mf = mask.float()
            msum = mask_sum_hw.float()
            policy_logits = self.policy_head(xf, mf, msum, 0.0)
            vout = self.value_head(xf, mf, msum, 0.0, global_features.float())
        vout = dict(vout)
        vout['policy_logits'] = policy_logits
        return vout

    def ownership(self, out):
        return torch.tanh(out['ownership_pretanh'])

    # ------------------------------------------------------------------ #
    # 旧 ckpt → 官方键迁移
    # ------------------------------------------------------------------ #
    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        if prefix == '':
            self._migrate_state_dict_(state_dict)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def _migrate_state_dict_(self, sd):
        """旧 ckpt（inner.* 融合块 + fson 语义）→ 官方键名，**原地**改写 sd。

        torch 会把**同一个 dict 对象**依次传给所有子模块的
        `_load_from_state_dict`，所以在根上一次性完成全部翻译，子模块拿到的
        就是官方键。被消费的旧键一律 pop（不留 unexpected）；无官方对应的键
        DROP 并打印报告（fson 的 γ 乘子、旧 6 头 value scores 等）。

        预期结果：missing 仅 4 键 = value_head.linear_miscvaluehead.{weight,bias}
        + value_head.linear_moremiscvaluehead.{weight,bias}（1,746 参数新初始化），
        unexpected = 0。
        """
        official = set(dict(self.named_parameters()).keys()) \
            | set(dict(self.named_buffers()).keys())

        def reshape4(t):
            return t.reshape(1, -1, 1, 1)

        dropped = []
        n_moved = 0

        def move(old, new, fn=None):
            nonlocal n_moved
            if old in sd:
                v = sd.pop(old)
                sd[new] = fn(v) if fn is not None else v
                n_moved += 1
                return True
            return False

        def drop(old, why):
            if old in sd:
                sd.pop(old)
                dropped.append(f'{old} —— {why}')

        # 1) 输入层
        move('stem.weight', 'conv_spatial.weight')
        move('global_fc.weight', 'linear_global.weight')
        # 2) trunkfinal：两种形态
        #    - fixup（旧契约）：仅 β((1,C,1,1))，γ 是 fson 乘子 DROP；
        #    - rms_spatial（官方 b10 变体）：γ/β 都是一维 (C,)，原样保留。
        if self.trunk_final_norm == 'rms_spatial':
            if 'norm_trunkfinal.gamma' in sd:
                sd['norm_trunkfinal.gamma'] = sd['norm_trunkfinal.gamma'].reshape(-1)
            if 'norm_trunkfinal.beta' in sd:
                sd['norm_trunkfinal.beta'] = sd['norm_trunkfinal.beta'].reshape(-1)
        else:
            move('norm_trunkfinal.beta', 'norm_trunkfinal.beta', reshape4)
            drop('norm_trunkfinal.gamma', '官方 trunkfinal 无 gamma（fson 乘子）')
        # 3) blocks
        for key in [k for k in list(sd.keys()) if k.startswith('blocks.')]:
            m = re.match(r'blocks\.(\d+)\.(.*)', key)
            if m is None:
                continue
            n, rest = m.group(1), m.group(2)
            # 官方布局键（新训练的 checkpoint）原样保留，不做任何翻译。
            if rest.startswith(('blockstack.', 'normactconvp.', 'normactconvq.')):
                continue
            # ours-from-ktbin 的 p 侧 γ（cfg['nbt_p_gamma']）一直保留。
            if rest == 'normactconvp.norm.gamma':
                continue
            if rest.startswith('normact.'):
                if rest == 'normact.beta':
                    move(key, f'blocks.{n}.normactconvp.norm.beta', reshape4)
                else:  # normact.gamma
                    drop(key, '官方 normactconvp 无 gamma（fson 乘子）')
            elif rest == 'conv_p.weight':
                move(key, f'blocks.{n}.normactconvp.conv.weight')
            elif rest == 'conv_q.weight':
                move(key, f'blocks.{n}.normactconvq.conv.weight')
            elif rest.startswith('normact_mid.'):
                if rest == 'normact_mid.beta':
                    move(key, f'blocks.{n}.normactconvq.norm.beta', reshape4)
                else:  # normact_mid.gamma：fson 乘子 γ → 官方 1+γ ⇒ γ_off = γ−1
                    move(key, f'blocks.{n}.normactconvq.norm.gamma',
                         lambda t: ((t.float() - 1.0).to(t.dtype)).reshape(1, -1, 1, 1))
            elif rest.startswith('inner.'):
                mm = re.match(r'inner\.(\d+)\.(.*)', rest)
                if mm is None:
                    drop(key, '未知 inner 子键')
                    continue
                j, sub = int(mm.group(1)), mm.group(2)
                base = f'blocks.{n}.blockstack'
                if sub.startswith('attn.'):
                    sub2 = sub[len('attn.'):]
                    if sub2.startswith('rope.'):
                        # 旧 freq0·col+freq1·row == 官方约定（轴序一致，直接搬）
                        move(key, f'{base}.{2 * j}.rope_freqs')
                    elif sub2 in ('q.weight', 'k.weight', 'v.weight', 'out.weight'):
                        name = sub2.split('.')[0]
                        move(key, f'{base}.{2 * j}.{name}_proj.weight')
                    else:
                        drop(key, '未知 attn 子键')
                elif sub == 'norm_attn.weight':
                    move(key, f'{base}.{2 * j}.norm1.weight')
                elif sub == 'norm_ffn.weight':
                    move(key, f'{base}.{2 * j + 1}.norm.weight')
                elif sub.startswith('ffn.'):
                    sub2 = sub[len('ffn.'):]
                    tgt = {'up.weight': 'ffn_linear1.weight',
                           'gate.weight': 'ffn_linear_gate.weight',
                           'down.weight': 'ffn_linear2.weight'}.get(sub2)
                    if tgt is not None:
                        move(key, f'{base}.{2 * j + 1}.{tgt}')
                    else:
                        drop(key, '未知 ffn 子键')
                else:
                    drop(key, '未知 inner 子键')
            else:
                drop(key, '未知 block 子键')
        # 4) policy_head（9 键 1:1 换名）
        move('policy_head.conv.weight', 'policy_head.conv1p.weight')
        move('policy_head.conv_g.weight', 'policy_head.conv1g.weight')
        move('policy_head.normact_g.beta', 'policy_head.biasg.beta', reshape4)
        move('policy_head.fuse.weight', 'policy_head.linear_g.weight')
        move('policy_head.pass_fc1.weight', 'policy_head.linear_pass.weight')
        move('policy_head.pass_fc1.bias', 'policy_head.linear_pass.bias')
        move('policy_head.pass_fc2.weight', 'policy_head.linear_pass2.weight')
        move('policy_head.normact.beta', 'policy_head.bias2.beta', reshape4)
        move('policy_head.out.weight', 'policy_head.conv2p.weight')
        # 5) value_head
        move('value_head.conv.weight', 'value_head.conv1.weight')
        move('value_head.normact.beta', 'value_head.bias1.beta', reshape4)
        move('value_head.fc.weight', 'value_head.linear2.weight')
        move('value_head.fc.bias', 'value_head.linear2.bias')
        move('value_head.outcome.weight', 'value_head.linear_valuehead.weight')
        move('value_head.outcome.bias', 'value_head.linear_valuehead.bias')
        move('value_head.ownership.weight', 'value_head.conv_ownership.weight')
        move('value_head.scoring.weight', 'value_head.conv_scoring.weight')
        move('value_head.futurepos.weight', 'value_head.conv_futurepos.weight')
        move('value_head.seki.weight', 'value_head.conv_seki.weight')
        drop('value_head.scores.weight', '旧 6 头输出，官方为 misc(10)+moremisc(8)，无对应')
        drop('value_head.scores.bias', '旧 6 头输出，官方为 misc(10)+moremisc(8)，无对应')
        # 6) scorebelief_head → 并入 value_head
        move('scorebelief_head.fc_pooled.weight', 'value_head.linear_s2.weight')
        move('scorebelief_head.fc_pooled.bias', 'value_head.linear_s2.bias')
        move('scorebelief_head.fc_coord.weight', 'value_head.linear_s2off.weight')
        move('scorebelief_head.fc_parity.weight', 'value_head.linear_s2par.weight')
        move('scorebelief_head.fc_comp.weight', 'value_head.linear_s3.weight')
        move('scorebelief_head.fc_comp.bias', 'value_head.linear_s3.bias')
        move('scorebelief_head.fc_mix.weight', 'value_head.linear_smix.weight')
        move('scorebelief_head.fc_mix.bias', 'value_head.linear_smix.bias')
        drop('scorebelief_head.bin_coord', '官方为非持久 buffer，forward 自算')
        drop('scorebelief_head.bin_parity', '官方为非持久 buffer，forward 自算')
        # 7) 其他
        drop('_pos_grid', '官方在 forward 内由 arange 计算位置')
        # 8) 兜底：任何剩余的非官方键一律 DROP（含已官方化 ckpt 的杂物）
        for key in [k for k in list(sd.keys()) if k not in official]:
            dropped.append(f'{key} —— 无官方对应')
            sd.pop(key)

        # 官方新增的头（旧 ckpt 无）——用模块自身初始化值填充，避免 strict 加载报 missing
        for k in ['value_head.linear_miscvaluehead.weight',
                  'value_head.linear_miscvaluehead.bias',
                  'value_head.linear_moremiscvaluehead.weight',
                  'value_head.linear_moremiscvaluehead.bias']:
            if k not in sd:
                try:
                    p = dict(self.named_parameters())[k]
                    sd[k] = p.detach().clone()
                except Exception:
                    pass

        if n_moved or dropped:
            print(f'[katago_v7] 旧 checkpoint 迁移：改写 {n_moved} 键、'
                  f'丢弃 {len(dropped)} 键：')
            for line in dropped:
                print(f'[katago_v7]   drop: {line}')


def build_katago_v7_net(*, board_size=19, attn_dropout=None, cfg=None):
    """构建官方 b10c384h6nbttflrs 等构网络并做官方 initialize。

    - `attn_dropout` 仅为签名兼容保留（b10 官方 attention 无 dropout）；
    - `board_size` 改变 score-belief bin 数与 rope pos_len，参数量不变；
    - `cfg` 覆盖 NBT_TF_CFG 的键（仅供测试/实验）；两个关键变体键：
        * `nbt_p_gamma=True`      —— pre-BN 承载逐通道 scale（官方 released 变体）
        * `trunk_final_norm='rms_spatial'` —— 官方 RMSNormMask(spatial) trunk 尾
    - 注意 scripts/train_sft.py 有自己的同名 wrapper（返回 (model, cfg) 元组）。
    """
    c = dict(cfg or {})
    c.setdefault('board_size', int(board_size))
    net = NbtTfNet(cfg=c, attn_dropout=attn_dropout)
    return net.initialize()
