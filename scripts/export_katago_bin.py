#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""KataGo ``.bin.gz`` 权重转换 CLI（2026-11-07 重写，零 KataGo 依赖）。

本脚本把我们的 PyTorch checkpoint（``.pth`` 盒子）与官方 KataGo 权重文件
（``.bin`` / ``.bin.gz``）互相转换。全部字节级知识来自本仓库
``src/formats``（官方文件逐字节 round-trip 验证过的读写端）与
``src/data/ktbin``（IR ↔ state_dict 翻译 + gzip 信封）；运行期**不 import
``katago/`` 下任何代码、不调用任何外部工具**，可在没有 KataGo 仓库的机器上
独立运行。

两条核心承诺
------------
1. **官方 hash 保真**：官方 released 模型
   ``official.bin.gz → pth → bin.gz`` SHA256 逐位还原（gzip 信封复用：
   原始 deflate 段随盒子携带，payload 未变时写回 = 头 + 原流 + 尾）。
   ``roundtrip`` 子命令即验收入口。
2. **语义忠实**：盒子里的 state_dict 可被 ``NbtTfNet``（cfg 随盒子携带）
   strict-load，前向数学与官方 ``model_pytorch.py`` 对齐；γ 以 fp64 承载，
   ``scale=γ+1`` 往返位级无损。

子命令
------
``import   --in  M.bin[.gz] --out M.pth``
    官方权重 → pth 盒子（state_dict + cfg + gzip 信封 + 元数据）。
``export   --checkpoint M.pth --out M.bin[.gz]``
    pth 盒子 → 官方格式。``.gz``：信封在且 payload 未变 ⇒ 复用原 deflate
    （官方模型 = SHA256 逐位还原）；否则用 GNU gzip（缺则 zlib）新压缩。
``roundtrip --in M.bin[.gz]``
    验收：import → export → 与输入文件逐字节比对（默认写 ``--workdir``）。
``inspect  --in M.bin[.gz]``
    打印层清单与结构摘要（同一套 IR 读出端）。
``forward  --in M.bin[.gz] [--out P]``
    parse → serialize → payload byte-diff（读出端自检；写 P 时信封复用）。

pth 盒子格式见 ``src/data/ktbin.py`` 模块 docstring（``ktbin/1``）。
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from typing import Optional, Sequence

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import ktbin  # noqa: E402
from src.formats.serialize import parse_model, summarize  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: 官方 released 基准（存在时 roundtrip --official 会额外钉死这个值）
OFFICIAL_MODEL = os.path.join(REPO, "official.bin.gz")
OFFICIAL_SHA256 = "8015D49BDF45854C94E5F9E22B2B70E8738D3E56A6EDCA730E5B82509998A5B5"


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# 子命令实现（独立函数，便于测试直接调用）
# --------------------------------------------------------------------------- #
def cmd_import(bin_path: str, out_pth: str) -> int:
    box = ktbin.bin_to_pth(bin_path, out_pth)
    meta = box.get("bin", {})
    gzip_meta = meta.get("gzip")
    desc, _ = ktbin.load_bin(bin_path)
    state, cfg = ktbin.model_to_state(desc)
    print(f"已导入 {bin_path}")
    print(f"  model        : {meta.get('name')} (modelVersion {meta.get('model_version')})")
    print(f"  state_dict   : {len(state)} keys")
    print(f"  cfg          : nbt_p_gamma={cfg.get('nbt_p_gamma')} "
          f"trunk_final_norm={cfg.get('trunk_final_norm')} "
          f"activation={cfg.get('activation')}")
    print(f"  payload sha256: {meta.get('payload_sha256')}")
    print(f"  gzip 信封     : {'保留（hash 保真可用）' if gzip_meta else '无（.bin 或新压缩）'}")
    print(f"已写出 {out_pth}（{os.path.getsize(out_pth):,} 字节）")
    return 0


def cmd_export(pth_path: str, out_path: str) -> int:
    if not out_path.lower().endswith((".bin", ".gz")):
        print(f"输出后缀必须是 .bin 或 .bin.gz：{out_path}", file=sys.stderr)
        return 2
    info = ktbin.pth_to_bin(pth_path, out_path, verify_roundtrip=True)
    print(f"已写出 {out_path}（{os.path.getsize(out_path):,} 字节）")
    print(f"  payload sha256 : {info['payload_sha256']}")
    print(f"  file    sha256 : {info['file_sha256']}")
    print(f"  容器            : {'复用原 deflate 段（hash 保真）' if info['container_reused'] else '新压缩（GNU gzip / zlib）'}")
    return 0


def cmd_roundtrip(bin_path: str, workdir: str) -> int:
    """import → export → 与源文件逐字节比对。返回 0 = hash 一致。"""
    os.makedirs(workdir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(bin_path))[0]
    pth = os.path.join(workdir, f"{stem}.roundtrip.pth")
    out = os.path.join(workdir, f"{stem}.roundtrip.bin.gz")

    src_sha = _sha256_file(bin_path)
    print(f"源文件         : {bin_path}")
    print(f"  sha256       : {src_sha}")

    cmd_import(bin_path, pth)
    cmd_export(pth, out)

    dst_sha = _sha256_file(out)
    identical = src_sha == dst_sha
    print("-" * 60)
    print(f"源  sha256 : {src_sha}")
    print(f"出  sha256 : {dst_sha}")
    print("HASH IDENTICAL: yes" if identical else "HASH IDENTICAL: NO")
    if identical and src_sha.lower() == OFFICIAL_SHA256.lower():
        print("（与官方 released 基准 8015d49b… 一致）")
    return 0 if identical else 1


def cmd_inspect(bin_path: str) -> int:
    model, _ = ktbin.load_bin(bin_path)
    print(summarize(model))
    return 0


def cmd_forward(bin_path: str, out_path: Optional[str]) -> int:
    from src.formats.serialize import serialize_model

    model, env = ktbin.load_bin(bin_path)
    payload = serialize_model(model)
    identical = payload == env.payload
    print(f"in   payload : {len(env.payload)} bytes  sha256={hashlib.sha256(env.payload).hexdigest()}")
    print(f"out  payload : {len(payload)} bytes  sha256={hashlib.sha256(payload).hexdigest()}")
    if out_path:
        # 写容器：载荷与源一致且源是 .gz ⇒ 信封复用；否则新压缩（mtime=0）。
        if identical and bin_path.lower().endswith(".gz"):
            data = env.container_bytes()
        else:
            data = ktbin.GzipEnvelope.for_payload(
                payload, fname=os.path.basename(out_path)).container_bytes() \
                if out_path.lower().endswith(".gz") else payload
        parent = os.path.dirname(os.path.abspath(out_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(out_path, "wb") as f:
            f.write(data)
        print(f"wrote        : {out_path}（{os.path.getsize(out_path):,} 字节）")
    if identical:
        print("OK: 载荷字节完全一致")
        return 0
    print("FAIL: 载荷字节不一致", file=sys.stderr)
    return 1


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python scripts/export_katago_bin.py",
        description="KataGo .bin.gz ↔ pth 转换（零 KataGo 依赖；官方模型 hash 保真）",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("import", help="官方 .bin/.bin.gz → pth 盒子")
    p.add_argument("--in", dest="in_path", required=True)
    p.add_argument("--out", dest="out_pth", required=True)

    p = sub.add_parser("export", help="pth 盒子 → 官方 .bin/.bin.gz")
    p.add_argument("--checkpoint", required=True, help="ktbin/1 pth 盒子")
    p.add_argument("--out", dest="out_path", required=True)

    p = sub.add_parser("roundtrip", help="验收：import→export→hash 逐字节比对")
    p.add_argument("--in", dest="in_path", required=True)
    p.add_argument("--workdir", default=os.path.join(REPO, "tmp", "ktbin-rt"))

    p = sub.add_parser("inspect", help="打印层清单与结构摘要")
    p.add_argument("--in", dest="in_path", required=True)

    p = sub.add_parser("forward", help="parse→serialize→payload byte-diff")
    p.add_argument("--in", dest="in_path", required=True)
    p.add_argument("--out", dest="out_path", default=None)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):  # pragma: no cover
            pass

    args = _build_parser().parse_args(list(argv) if argv is not None else None)

    try:
        if args.command == "import":
            return cmd_import(args.in_path, args.out_pth)
        if args.command == "export":
            return cmd_export(args.checkpoint, args.out_path)
        if args.command == "roundtrip":
            return cmd_roundtrip(args.in_path, args.workdir)
        if args.command == "inspect":
            return cmd_inspect(args.in_path)
        if args.command == "forward":
            return cmd_forward(args.in_path, args.out_path)
    except ktbin.KtBinError as e:
        print(f"转换失败：{e}", file=sys.stderr)
        return 2
    raise AssertionError(f"unreachable command {args.command!r}")  # pragma: no cover


if __name__ == "__main__":
    sys.exit(main())
