"""
WebUI：19 路围棋人机对弈 + MCTS 实时搜索可视化。

零第三方依赖（Python 标准库 http.server），复用 src.inference.GoAI 与
src.search.mcts.MCTS（含 2026-09 的树复用与增量展开优化）。

启动:
    python scripts/webui.py --model models/sft_19x19_v3.pth --device cuda
    # 浏览器打开 http://127.0.0.1:7860

特性:
  - 19×19 棋盘（人执黑 / AI 执白），点击落子，支持 pass
  - 悔棋：连 AI 应手一并回退（MCTS 树复用路径同步回退），终局后可复活
  - 中国规则（数子法 + 贴目 7.5），终局自动计分
  - AI 每步 MCTS 实时搜索：top 候选着法叠加在棋盘上（访问次数热力）
  - 每次模拟实时渲染：搜索期间前端轮询 /api/search_progress，visits 热力逐模拟演化
  -   侧栏显示各候选 visits / prior / AI 胜率 / 根价值 / 搜索耗时
  - MCTS 树复用（path_moves）：整局搜索树跨步继承，AI 越下越快
  - 可选纯策略模式（无 MCTS）：单次网络前向即落子，秒级响应
"""

import sys
import os
import json
import time
import argparse
import threading

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from src.inference import GoAI
from src.engine.gtp_client import GTPError, KataGoGTP
from src.webui.engine import PASS, Session
from src.webui.pages import HTML_PAGE
from src.webui.server import build_handler


def build_parser():
    """构建 webui 的完整参数解析器。

    修复：原先 main() 在只注册完 --model/--ver 后就调用 ap.parse_args()，导致其后
    注册的 --port/--num-threads/--mode/... 全部报 "unrecognized arguments"。
    现在所有 add_argument 都在返回前完成，main() 只负责解析。
    """
    ap = argparse.ArgumentParser(description="Go-AI WebUI（19 路人机对弈 + MCTS 可视化）")
    ap.add_argument("--model", default="models/sft_19x19_v17.pth")
    ap.add_argument("--ver", default="v17",
                    help="模型版本号 (用于 --model 默认值)")
    ap.add_argument("--board-size", type=int, default=19)
    ap.add_argument("--device", default="auto")
    # ---- KataGo 引擎后端（**可选**；原生 MCTS 已同时支持 12/17/22 通道）----
    ap.add_argument("--engine-gtp", default="",
                    help="改用 KataGo 引擎当 AI 后端：给一个 .bin.gz。"
                         "留空则用原生 MCTS（12/17 通道与 V7 22 通道都支持）。"
                         "选引擎的收益是它能报 visits/胜率/候选着法，"
                         "以及跑在导出的 .bin.gz 上而不是 torch 权重上。")
    ap.add_argument("--engine-gtp-exe", default="",
                    help="katago 可执行文件（默认在 katago/*/katago.exe）")
    ap.add_argument("--engine-gtp-config", default="",
                    help="引擎配置（默认 katago/*/default_gtp.cfg）")
    ap.add_argument("--komi", type=float, default=7.5,
                    help="贴目（黑 − 白）。**V7 必须填对**：全局 ch5=currentSelfKomi/20"
                         "、ch18=贴目三角波都由它算，填错会让模型拿到训练里没见过的"
                         "输入，而且不报任何错。12 通道不用它（那 12..17 通道里没有这一路）。"
                         "⚠ 原生 MCTS 路径此前**恒用** MCTS 默认 7.5 且无任何开关，"
                         "只有 --engine-gtp 路径能改 —— 现在两条路统一走这个参数。")
    ap.add_argument("--engine-komi", type=float, default=None,
                    help="引擎后端的贴目（**仅 --engine-gtp 时生效**）；"
                         "默认跟随 --komi，单独给才覆盖")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--num-threads", type=int, default=8, help="MCTS 选路径线程数")
    ap.add_argument("--mode", choices=["hybrid", "mcts", "policy"], default="hybrid",
                    help="默认 AI 落子模式：hybrid=策略+少量MCTS（默认）, mcts=MCTS 搜索, "
                         "policy=纯策略单次前向（无搜索）")
    ap.add_argument("--hybrid-sims", type=int, default=32,
                    help="hybrid 模式每次落子的 MCTS 模拟数（少量）")
    ap.add_argument("--hybrid-blend", type=float, default=0.5,
                    help="hybrid 模式策略分量权重：score=blend*policy+(1-blend)*visits（1=纯策略）")
    ap.add_argument("--priors-leaf", action="store_true",
                    help="子节点先验改用叶子自身 policy（标准 AlphaZero 方案；少量模拟时"
                         "搜索更贴近策略网络，hybrid 模式推荐开启）")
    ap.add_argument("--compile", action="store_true",
                    help="torch.compile 算子融合（MCTS 网络评估提速 20-40%%；与量化/ONNX 互斥）")
    ap.add_argument("--tf32", action="store_true",
                    help="CUDA tf32 matmul（fp32 matmul 约 2-4x 提速）")
    ap.add_argument("--cpu-threads", type=int, default=0,
                    help="torch CPU 线程数（0=自动取 CPU 核数；与 --num-threads 无关）")
    ap.add_argument("--expand-topk", type=int, default=32,
                    help="MCTS 展开候选截断为 policy top-K（0=全部 ~N²+1 个，GPU 可关；CPU 建议 16-32）")
    ap.add_argument("--expand-chunk", type=int, default=8,
                    help="展开期 α-β 界截断块大小：按 prior 降序分块评估，发现必胜着即截断（0=一块评完，GPU 建议 0）")
    ap.add_argument("--solver-thresh", type=float, default=0.9,
                    help="MCTS-Solver 必胜/必败判定阈值（价值域 [-1,1]）")
    ap.add_argument("--no-prefetch", action="store_true",
                    help="关闭 worker 推测性预评估（默认开启，与主线程前向重叠）")
    ap.add_argument("--leaf-ab-depth", type=int, default=0,
                    help="叶子内浅层 α-β 深度（0=关闭；2-4 = speculative 深化，棋力换时间）")
    ap.add_argument("--leaf-ab-width", type=int, default=4,
                    help="叶内 α-β 每节点 policy top-W 走法排序宽度")
    ap.add_argument("--policy-depth", type=int, default=1,
                    help="策略分量推演层数（minimax 展开深度）：1=关闭推演，直接用根策略概率；"
                         "2=根候选→对手最佳应手→评估（3 次批量前向）；3+=再深挖一层我方应手，"
                         "以此类推。policy/hybrid 模式的策略分量生效。逐层批量前向，层数越大越慢。")
    ap.add_argument("--policy-layers", type=int, default=2,
                    help="Policy head 层数（2=原始 1x1->1x1，3=1x1->3x3->1x1）")
    ap.add_argument("--policy-width", type=int, default=4,
                    help="N 步推演中非根层每节点考察的应手数（top-W）")
    ap.add_argument("--policy-topk", type=int, default=12,
                    help="N 步推演的根候选数（policy top-K）")
    ap.add_argument("--quantize", action="store_true",
                    help="CPU int8 动态量化 Linear 层（与 --compile 互斥）")
    ap.add_argument("--onnx", nargs="?", const="models/goai_cpu.onnx", default=None,
                    help="导出 ONNX 并用 onnxruntime 推理（CPU 提速 1.5-3x，需 pip install onnx onnxruntime）")
    ap.add_argument("--onnx-int8", action="store_true",
                    help="导出 ONNX 时应用 int8 动态量化（模型体积 ~1/4，CPU 推理 ~2x）")
    ap.add_argument("--use-rollout", action="store_true", help="启用 LightPLS 价值融合")
    ap.add_argument("--rollout-lambda", type=float, default=0.25)
    ap.add_argument("--rollout-steps", type=int, default=None,
                    help="单次 rollout 最大步数（默认 2×N²；CPU 19 路建议 60-120 控制耗时）")
    return ap


def _resolve_engine_paths(args):
    """定位 katago 可执行文件与 GTP 配置；找不到就**响亮**失败。

    不猜、不回落：悄悄换一个引擎比直接报错糟得多（模型和引擎版本对不上时，
    你只会看到一堆莫名其妙的着法，没有任何线索指向版本不匹配）。
    """
    exe = args.engine_gtp_exe or _find_katago_exe()
    if not exe:
        raise SystemExit(
            "[webui] 找不到 katago 可执行文件。请用 --engine-gtp-exe 指定，"
            "或确认 katago/ 下有解压好的引擎。")
    cfg = args.engine_gtp_config or _find_katago_cfg()
    if not cfg:
        raise SystemExit("[webui] 找不到 default_gtp.cfg，请用 --engine-gtp-config 指定。")
    return exe, cfg


def _find_katago_exe():
    root = os.path.join(os.getcwd(), "katago")
    if os.path.isdir(root):
        for dirpath, _dirs, files in os.walk(root):
            for f in files:
                if f.lower() in ("katago.exe", "katago"):
                    return os.path.join(dirpath, f)
    return None


def _find_katago_cfg():
    root = os.path.join(os.getcwd(), "katago")
    if os.path.isdir(root):
        for dirpath, _dirs, files in os.walk(root):
            for f in files:
                if f == "default_gtp.cfg":
                    return os.path.join(dirpath, f)
    return None


def main():
    args = build_parser().parse_args()
    # 兼容旧版 --model：未显式指定时按 --ver 推导默认权重路径
    if not args.model or args.model == "models/sft_19x19_v17.pth":
        args.model = f"models/sft_19x19_{args.ver}.pth"

    model_path = args.model
    if not os.path.isfile(model_path):
        print(f"[warn] 模型 {model_path} 不存在，使用随机权重（仅可验证流程）")
        model_path = None

    # CPU 线程配置（先于推理；interop=1 避免双层层级争抢）
    n_threads = args.cpu_threads if args.cpu_threads > 0 else (os.cpu_count() or 1)
    try:
        torch.set_num_threads(n_threads)
        torch.set_num_interop_threads(1)
        print(f"[webui] torch CPU 线程数 = {n_threads}")
    except Exception as e:  # noqa: BLE001
        print(f"[warn] 线程配置失败（可忽略）: {e}")

    # ---- KataGo 引擎后端 ----
    # 给了 --engine-gtp 就**完全不建 GoAI**：引擎搜索全在 KataGo 内部，
    # webui 侧不需要 torch 模型（也拿不到策略，所以 `--use-rollout` 与它互斥）。
    # ⚠ 历史注记（已失效）：此处原注释称原生 MCTS 只支持 12..17 通道、V7 因此
    # 必须走引擎。那只对 `GoBoard.feature_planes` 成立；V7 自 `cb1d2bf` 起走
    # `src/search/v7_features.py`，原生 MCTS 与 hybrid 现在都能跑 V7。
    engine = None
    if args.engine_gtp:
        exe, cfg = _resolve_engine_paths(args)
        print(f"[webui] AI 后端 = KataGo 引擎\n       exe={exe}\n"
              f"       model={args.engine_gtp}\n       config={cfg}")
        engine = KataGoGTP(exe, args.engine_gtp, cfg, board_size=args.board_size,
                           komi=(args.engine_komi if args.engine_komi is not None else args.komi),
                            timeout=300.0)
        try:
            engine.start()
        except GTPError as e:
            raise SystemExit("[webui] 引擎启动失败：%s" % e)
        print("[webui] 引擎就绪。")

    # 量化/ONNX 与 torch.compile 互斥（量化编译后模型无意义）
    use_compile = args.compile and not (args.quantize or args.onnx)
    # 棋盘边长两条分支都要用。**必须在 if 之前赋值**：只在一个分支里赋值而
    # 另一个分支去读，Python 会在运行时抛
    # `UnboundLocalError: cannot access local variable '_bs'` ——
    # 而且只在**没走那个分支**时炸，也就是默认的原生 MCTS 路径。
    # 这类错门禁抓不到（没有测试真把 main() 跑到这一行），只能靠真起一次服务。
    _bs = args.board_size
    if engine is not None:
        # 引擎后端下 `ai` 保持 None：原生 MCTS 用不到它（出招全走 GTP），
        # 建一个 GoAI 纯属白花一次权重加载。`MCTS(None, ...)` 是安全的 ——
        # `use_rollout=False` 时它只在构造期存下 `ai`，不会去问通道数。
        ai = None
        _nt = 1
    else:
        ai = GoAI(model_path=model_path, board_size=args.board_size, device=args.device,
                  use_amp=True, attn_mode="window", attn_window=7,
                  compile=use_compile, tf32=args.tf32,
                  channels_last=(args.device.split(":")[0] == "cuda"),
                  policy_layers=args.policy_layers)
        if args.quantize:
            ai.quantize_dynamic()
        # MCTS worker 线程数：必须 >1 才能启用 spec_prefetch 流水线
        _ncpu = max(1, (os.cpu_count() or 1))
        _nt = min(args.num_threads, _ncpu) if args.num_threads > 0 else _ncpu
        if _nt <= 1 and not args.onnx:
            print(f"[webui] 警告: --num-threads={_nt} 会禁用 spec_prefetch，推理显著变慢。"
                  f"建议 --num-threads {_ncpu}")
        if args.onnx:
            # ONNX intra_op 用满物理核（单次大 batch 吞吐最高）
            _ort_intra = max(2, _ncpu)
            ai.export_onnx(args.onnx, ort_intra_threads=_ort_intra,
                           quantize_int8=args.onnx_int8)
    session = Session(ai, board_size=_bs, num_threads=_nt,
                      engine=engine,
                      default_mode=args.mode, expand_topk=args.expand_topk,
                      expand_chunk=args.expand_chunk,
                      solver_thresh=args.solver_thresh,
                      spec_prefetch=not args.no_prefetch,
                      leaf_ab_depth=args.leaf_ab_depth,
                      leaf_ab_width=args.leaf_ab_width,
                      priors_leaf=args.priors_leaf,
                      hybrid_sims=args.hybrid_sims,
                      hybrid_blend=args.hybrid_blend,
                      policy_depth=args.policy_depth,
                      policy_width=args.policy_width,
                      policy_topk=args.policy_topk,
                      komi=args.komi)
    session.mcts.use_rollout = args.use_rollout
    session.mcts.rollout_lambda = args.rollout_lambda
    session.mcts.rollout_steps = args.rollout_steps
    if args.use_rollout:
        if engine is not None:
            # 引擎后端下没有 torch 模型，rollout 没地方拿策略；静默忽略等于
            # 用户以为开了加速其实没开，所以直接拒绝。
            raise SystemExit("[webui] --use-rollout 与 --engine-gtp 互斥"
                             "（引擎搜索在 KataGo 内部，webui 侧不做 rollout）")
        # 通道数向**模型**要，且与搜索侧建特征同一个源：`mcts.n_channels`
        # 直接就是 `_in_channels()`（P4.13b 起「12 通道」在本路径上不再
        # 出现）。这里绝不写默认值：模型问不到通道数就该响亮地报错，而不是
        # 让 rollout 悄悄按 12 通道造特征——那正是 P4.13b 拆掉的静默错配。
        session.mcts._fast_policy = __import__(
            "src.search.light_rollout", fromlist=["FastPolicy"]).FastPolicy(
                args.board_size, n_channels=session.mcts.n_channels)

    html_page = (HTML_PAGE
                 .replace("__SEL_HYBRID__", "selected" if args.mode == "hybrid" else "")
                 .replace("__SEL_MCTS__", "selected" if args.mode == "mcts" else "")
                 .replace("__SEL_POLICY__", "selected" if args.mode == "policy" else ""))

    handler = build_handler(session, html_page)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    if engine is not None:
        _desc = f"AI后端=KataGo引擎({args.engine_gtp})"
    else:
        _desc = (f"模型={args.model if model_path else '随机权重'}, "
                 f"设备={ai.device}, MCTS线程={_nt}, "
                 f"ONNX内部线程={_ort_intra if args.onnx else 'N/A'}")
    print(f"WebUI: http://127.0.0.1:{args.port}  ({_desc})")
    print("Ctrl+C 退出")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        # 引擎是常驻子进程：不清掉就会在关窗后留一个占着显存的 katago.exe
        if engine is not None:
            engine.close()
            print("[webui] 引擎已关闭。")


if __name__ == "__main__":
    main()
