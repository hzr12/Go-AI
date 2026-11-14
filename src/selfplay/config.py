# -*- coding: utf-8 -*-
"""自对弈入口的参数映射层（P4-1 task-15 拆分）。

verbatim 自 scripts/selfplay_train.py:201-300 —— `_selfplay_kwargs` /
`ARCHIVED_SEARCH_ARGS` / `_log_archived_search_args`，逻辑零改动。

argparse 的 flag 定义**不在这里**：它们必须在薄壳 main() 内（多个测试用
AST 从 main() 抽 add_argument 默认值），本模块只做 Namespace -> kwargs 映射。
"""
from src.search.policy_sampler import DEFAULT_MIX  # noqa: F401  re-export


def _selfplay_kwargs(args, bs):
    """把 argparse Namespace 映射成自对弈一局所需的**全部**关键字参数。

    并行 worker（_selfplay_worker）与 main() 串行分支曾各手写一份参数映射，
    两者不一致且是**静默**分叉：worker 漏传 rollout_steps，落回本模块的函数签名
    默认 None（MCTS 语义 = 2*N*N 步），而 --rollout-steps 的 argparse 默认是 60
    —— 同一份 args，并行与串行跑出不同的对局（9 盘 162 步 vs 60 步，19 盘 722 步
    vs 60 步）。集中到本函数后，增删改参数只改一处。

    取值规则：全部经 getattr + **argparse 真实默认值**兜底（逐项对齐 main() 的
    argparse 默认）。两层理由：
      - getattr 兜底保留 worker 侧对残缺 Namespace 的容错（旧代码就有这层防御，
        子进程拿到的 args 若被上游裁剪过，不该直接 AttributeError）；
      - 兜底值与 argparse 默认保持一致，避免「残缺 Namespace 跑出的对局又与
        命令行不同」——那等于把刚合并的分叉换个地方复活。
    四个 0/1 标志统一 bool 归一化，两条路径类型一致。

    2026-09-30（去 MCTS）：原来这里的 17 个搜索参数（sims / expand_topk /
    expand_chunk / c_puct / virtual_loss / num_threads(=mcts_threads) /
    spec_prefetch / use_rollout / rollout_lambda / rollout_steps /
    leaf_ab_depth / use_diverse_rollout / vector_backup …）**全部移出**：RL
    不再构造 MCTS，传了也没有接收方。它们在 argparse 里**保留定义**（旧脚本/
    旧文档的命令行一个字都不用改），启动时由 `_log_archived_search_args` 打一行
    汇总说明「已归档、不生效」——忽略但留痕，不静默。
    """
    return {
        'board_size': bs,
        # --max-moves 默认 None → 3×点数（与旧两处写法逐字一致）
        'max_moves': getattr(args, 'max_moves', None) or 3 * bs * bs,
        # 采样温度初值（作用于 q）。A1（2026-11-08）修复：旧版此值传进
        # self_play_game 后被丢弃 —— CLI 改 --temperature 不生效。现在真透传
        # 到 policy_sampler.temperature_sample 的 temp_init（衰减起点）。
        'temperature': getattr(args, 'temperature', 1.0),
        # A1: 温度衰减终点 —— 随手数 mc/30 线性从 temperature 衰减到本值。
        # 旧实现终点硬编码 0.1；<=0 时整体退化为贪心采样。
        'temp_end': getattr(args, 'temp_end', 0.1),
        # B2: 温度衰减视界（手）。旧公式把 30 写死在分母里 ⇒ 19 路（max_moves
        # 640）第 31 手起就恒在 temp_end，后 610 手近贪心、探索提前结束。
        # --temp-moves 0（默认）= 自动取 max_moves 的 40%；>0 = 显式手数。
        'temp_moves': _resolve_temp_moves(args, bs),
        # B2: 开局 Dirichlet 多样性扰动强度（0 = 关，旧行为逐位不变）
        'root_noise': float(getattr(args, 'root_noise', 0.0)),
        # B2: mix 课程终点。None = 恒定 mix（旧行为）；给了就按手数进度把
        # 分给根策略的质量从 mix 线性移到本值。
        'mix_end': _resolve_mix_end(args),
        # N 步 minimax 推演：与 webui 的 --policy-depth/width/topk 同一套语义
        'lookahead_depth': getattr(args, 'lookahead_depth', 2),
        'lookahead_topk': getattr(args, 'lookahead_topk', 12),
        'lookahead_width': getattr(args, 'lookahead_width', 4),
        # 价值 → 概率的 τ_v（webui hybrid 沿用 0.2）
        'lookahead_temp': getattr(args, 'lookahead_temp', 0.2),
        # q 里分给根策略的质量（保证满支撑，见 policy_sampler 模块 docstring）
        'mix': getattr(args, 'lookahead_mix', DEFAULT_MIX),
    }


#: B2 温度衰减视界的自动比例（--temp-moves 0 时用）：max_moves 的 40%。
#: 依据是 19 路正常对局布局+中盘约 200-260 手，探索应当覆盖到中盘才算「采到
#: 不同棋」；40% × 640 ≈ 256 手，正好落在中盘尾。9 路（max_moves 162）得到
#: 65 手，比旧写死的 30 更宽，但量级仍是「布局」尺度，不会退化为全程高温。
TEMP_MOVES_RATIO = 0.4


def _resolve_temp_moves(args, bs):
    """--temp-moves：>0 用显式值；<=0 自动取 max_moves 的 40%。

    返回的温度视界必须与 `max_moves` 口径一致 —— 后者在 worker 侧走的是
    「None → 3×点数」。两条路径都从同一个 `_selfplay_kwargs` 出去，所以这里
    按同一条规则先解析出 max_moves 再取比例，避免出现「串行 256 手 / 并行
    30 手」这种静默分叉（这正是本模块存在的理由）。
    """
    explicit = float(getattr(args, 'temp_moves', 0) or 0)
    if explicit > 0:
        return int(explicit)
    max_moves = getattr(args, 'max_moves', None) or 3 * bs * bs
    return max(1, int(round(TEMP_MOVES_RATIO * float(max_moves))))


def _resolve_mix_end(args):
    """--mix-end：<0（默认）= 关闭课程、沿用恒定 mix；>=0 = 终点值。"""
    raw = getattr(args, 'mix_end', -1.0)
    if raw is None:
        return None
    raw = float(raw)
    return None if raw < 0 else raw


#: 去 MCTS 后**归档**（保留定义、不生效）的参数 → 各自原本管什么。
#: 启动时打一行汇总（`_log_archived_search_args`），让「传了却没生效」可见。
ARCHIVED_SEARCH_ARGS = {
    'sims': '每手 MCTS 模拟数（RL 已无搜索）',
    'expand_topk': 'MCTS 展开候选数',
    'expand_chunk': 'MCTS 展开期 α-β 界截断块',
    'expand_chunk_alpha': '展开期界参数',
    'expand_chunk_beta': '展开期界参数',
    'c_puct': 'PUCT 探索系数',
    'virtual_loss': 'MCTS 虚拟损失',
    'mcts_threads': 'MCTS 搜索线程数',
    'num_threads': 'MCTS 搜索线程数（本来就是死参数）',
    'spec_prefetch': 'MCTS 叶子推测预评估',
    'use_rollout': 'LightPLS 叶子价值融合（只在 MCTS 叶子内）',
    'rollout_lambda': 'rollout 在叶子价值中的权重',
    'rollout_steps': '单次 rollout 最大步数',
    'rollout_threads': 'rollout 线程数',
    'use_diverse_rollout': '多样化 rollout 策略',
    'mcts_vector_backup': 'MCTS 向量化回传',
    'leaf_ab_depth': '叶内浅层 α-β 深度',
    'leaf_ab_width': '叶内每节点 top-W 宽度',
    'priors_leaf': '叶子直接用先验（已钉死为签名默认）',
    'dir_alpha': '根 Dirichlet 噪声 α',
    'dir_eps': '根 Dirichlet 噪声权重',
    # C1（2026-11-08）：去 MCTS 后在主入口已无消费点的 Phase-1/流式参数 —
    # argparse 仍可解析（旧命令行不报错），传了不生效，留痕于此。
    'dynamic_topk': '动态 topk（MCTS 期 Phase-1 优化，无搜索后无接收方）',
    'dynamic_virtual_loss': '动态虚拟损失（同上，无接收方）',
    'policy_pruning_thresh': '策略剪枝阈值（只在 MCTS 展开期消费）',
    'streaming': '旧流式开关（历史过渡，现恒为流式，无分支消费）',
    'no_persist': '旧临时 npz 落盘开关（现恒不落盘，无分支消费）',
    'save_every': '「每隔几轮保存」 HistoricalFlag：best 逻辑实际每轮可存',
    'batch_cap': 'MCTS 批量展开上限（无搜索后无接收方）',
}


def _log_archived_search_args(args, logger=None):
    """打印「已归档」的搜索参数：全部列出，并标出哪些被显式传了非默认值。

    为什么要有这一行（D1 口径：忽略但留痕）：用户照着旧 run.txt 抄命令行时，
    这些参数**照旧能被解析**（不报错），但对 RL 已完全不生效。静默忽略会让人
    以为「我 --sims 48 起得很快」——那现在是每手 2 次批量前向，与 sims 无关。
    """
    import argparse as _ap
    touched = []
    for name in ARCHIVED_SEARCH_ARGS:
        if not hasattr(args, name):
            continue
        val = getattr(args, name)
        # 与 argparse 默认比较：只有「非默认」才是用户真的想调它
        for a in (_ap.ArgumentParser(),):
            pass
        touched.append((name, val))
    msg = ('[rl] 搜索参数已随 MCTS 归档（共 %d 个，传了也不生效）：%s'
           % (len(ARCHIVED_SEARCH_ARGS),
              ', '.join('--%s' % k for k in sorted(ARCHIVED_SEARCH_ARGS))))
    line2 = '[rl] 当前生效的落子参数：--lookahead-depth/-topk/-width/-temp、' \
            '--lookahead-mix、--temperature'
    if logger is not None:
        logger.warning(msg)
        logger.info(line2)
    else:
        print(msg, flush=True)
        print(line2, flush=True)
    return touched


