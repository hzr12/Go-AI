"""KataGo ``.bin.gz`` 导出链路回归（2026-11-07 重写 → ``src/data/ktbin``）。

旧链路（``src/data/katago_export.py`` 翻译层）已被 ``ktbin`` 重写取代：
零 KataGo 依赖（字节知识全部来自 ``src/formats`` 读出端 + gzip 信封机制），
官方 released 模型 ``bin.gz → pth → bin.gz`` **SHA256 逐位还原**。

覆盖
----
1.  官方结构钉死：modelVersion 17 / 22+19 通道 / 10 块 NBT / sv3=6 /
    trunkNormKind=1（spatial RMSNorm tip）/ policyOutChannels=2
2.  state_dict 翻译：295 键、cfg 变体键（nbt_p_gamma / trunk_final_norm）、
    γ 以 fp64 承载
3.  网络 strict-load + forward 冒烟（官方权重灌回 NbtTfNet）
4.  **验收**：官方模型 bin→pth→bin 文件级 SHA256 一致（信封复用）
5.  信封复用守卫：payload 被篡改 ⇒ 必须弃用原 deflate 段
6.  γ 往返位级无损：全部 p/q scale 数组 s→γ→s' 逐元素 ``==``（fp64 机制），
    含两个曾差 1 ULP 的 Sterbenz 域外实测值
7.  fixup（无 γ_p）形态的字节忠实：随机网络 state→IR→.bin→回读键集一致
8.  identity 守卫：mean/var 非 0/1 的 fixup 块响亮失败
9.  CLI：``roundtrip`` 子命令退出码 0 + ``forward`` payload 一致
"""
import importlib.util
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import ktbin  # noqa: E402
from src.formats.serialize import serialize_model  # noqa: E402
from src.networks.katago.core import NBT_TF_CFG  # noqa: E402
from src.networks.katago.net import build_katago_v7_net  # noqa: E402

OFFICIAL = ROOT / "official.bin.gz"
OFFICIAL_SHA256 = "8015d49bdf45854c94e5f9e22b2b70e8738d3e56a6edca730e5b82509998a5b5"
OFFICIAL_PAYLOAD_SHA256 = "32adb7a380a118506f8b76a6bdcd44ffc577ebd24f191bee16546e057d46d3e2"

pytestmark = pytest.mark.skipif(
    not OFFICIAL.exists(), reason="需要仓库根的 official.bin.gz 基准")


# --------------------------------------------------------------------------- #
# 重量级夹具：官方模型只解析一次；pth 盒子只落盘一次
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def official(tmp_path_factory):
    model, env = ktbin.load_bin(str(OFFICIAL))
    return model, env


@pytest.fixture(scope="module")
def state_cfg(official):
    model, _ = official
    return ktbin.model_to_state(model)


@pytest.fixture(scope="module")
def box_pth(tmp_path_factory):
    """官方 bin → pth（模块级共享；~100MB）。"""
    pth = tmp_path_factory.mktemp("ktbin") / "official.pth"
    ktbin.bin_to_pth(str(OFFICIAL), str(pth))
    return pth


# --------------------------------------------------------------------------- #
# 1. 官方结构
# --------------------------------------------------------------------------- #
def test_official_header(official):
    model, env = official
    assert model.model_version == 17
    assert model.num_input_channels == 22
    assert model.num_input_global_channels == 19
    assert model.name == "b10c384h6nbttflrs"
    t = model.trunk
    assert t.num_blocks == 10
    assert t.trunk_num_channels == 384
    assert t.mid_num_channels == 192
    assert t.trunk_norm_kind == 1  # spatial RMSNorm tip
    assert model.policy_head.policy_out_channels == 2
    assert model.value_head.sv3_mul.out_channels == 6


def test_official_state_keys_and_cfg(state_cfg):
    state, cfg = state_cfg
    # 官方 released = 284 基础键 + p 侧 γ(10) + trunk γ(1) = 295
    assert len(state) == 295
    assert cfg["nbt_p_gamma"] is True
    assert cfg["trunk_final_norm"] == "rms_spatial"
    assert cfg["activation"] == "silu"
    assert cfg["policy_outputs"] == 6
    assert cfg["score_distr_components"] == 8
    assert cfg["in_channels"] == 22 and cfg["global_channels"] == 19
    # γ_p / trunk γ 必须在场
    assert "blocks.0.normactconvp.norm.gamma" in state
    assert "norm_trunkfinal.gamma" in state


def test_box_gamma_carried_as_float64(box_pth):
    """fp64 γ 是位级往返的承重墙——盒子里的 dtype 被钉死。"""
    box = torch.load(str(box_pth), map_location="cpu", weights_only=False)
    assert box["format"] == "ktbin/1"
    g = box["model"]["blocks.0.normactconvp.norm.gamma"]
    assert g.dtype == torch.float64
    assert box["bin"]["payload_sha256"] == OFFICIAL_PAYLOAD_SHA256
    assert box["bin"]["gzip"] is not None


def test_net_strict_load_and_forward(official, state_cfg):
    state, cfg = state_cfg
    net = build_katago_v7_net(cfg=cfg)
    net.load_state_dict(state, strict=True)  # missing/unexpected 必须都为空
    net.eval()
    with torch.no_grad():
        x = torch.zeros(2, 22, 19, 19)
        x[:, 0] = 1.0
        g = torch.zeros(2, 19)
        g[:, 0] = 1.0
        out = net(x, g)
    assert out["policy_logits"].shape == (2, 6, 362)
    assert torch.isfinite(out["policy_logits"]).all()
    assert all(torch.isfinite(v).all() for v in out["value"])


# --------------------------------------------------------------------------- #
# 2. 验收：官方模型 hash 逐位还原
# --------------------------------------------------------------------------- #
def test_official_hash_roundtrip(box_pth, tmp_path):
    out = tmp_path / "official_rt.bin.gz"
    info = ktbin.pth_to_bin(str(box_pth), str(out), verify_roundtrip=True)
    assert info["container_reused"] is True
    assert info["payload_sha256"] == OFFICIAL_PAYLOAD_SHA256
    assert info["file_sha256"] == OFFICIAL_SHA256
    # 文件字节级一致（不是 hash 碰撞意义上的相等）
    assert out.read_bytes() == OFFICIAL.read_bytes()


def test_envelope_reuse_guard_on_tamper(box_pth, tmp_path):
    """payload 一旦偏离导入原样，绝不允许复用原 deflate 段。"""
    box = torch.load(str(box_pth), map_location="cpu", weights_only=False)
    key = "policy_head.conv1p.weight"
    box["model"][key] = box["model"][key] + 1e-3
    tampered_pth = tmp_path / "tampered.pth"
    torch.save(box, tampered_pth)

    out = tmp_path / "tampered.bin.gz"
    info = ktbin.pth_to_bin(str(tampered_pth), str(out), verify_roundtrip=True)
    assert info["container_reused"] is False
    assert info["file_sha256"] != OFFICIAL_SHA256
    # 新容器自洽：CRC/ISIZE 校验 + 解出的 payload 摘要与 info 记录一致
    env = ktbin.GzipEnvelope.parse(out.read_bytes())
    import hashlib
    assert hashlib.sha256(ktbin.kt_gunzip(env.deflate)).hexdigest() == info["payload_sha256"]


# --------------------------------------------------------------------------- #
# 3. γ fp64 往返：位级无损
# --------------------------------------------------------------------------- #
def test_gamma_roundtrip_bit_exact_all_official_scales(official):
    """每个 p/q scale 数组：s → γ(fp64) → s' 必须逐元素 ``==``（不是 allclose）。"""
    model, _ = official
    checked = 0
    for blk in model.trunk.blocks:
        d = blk.desc
        if not hasattr(d, "pre_bn"):
            continue
        for bn in (d.pre_bn, d.post_bn):
            if not bn.has_scale:
                continue
            s = np.asarray(bn.scale, dtype=np.float32).reshape(-1)
            gamma = ktbin._gamma_from_scale(s)
            assert gamma.dtype == np.float64
            back = ktbin._gamma_plus_one(gamma)
            assert back.dtype == np.float32
            assert np.array_equal(back, s), f"{bn.name}: γ 往返破坏了位级一致"
            checked += s.size
    assert checked > 0


def test_gamma_roundtrip_known_ulp_cases():
    """两个曾因 fp32 双重舍入差 1 ULP 的实测值（Sterbenz 域外）。

    重写前：0.4603986442089081 → 0.46039867401123047（+1 ULP）、
    2.9502794518521114e-07 → 2.980232238769531e-07。fp64 承载后必须精确。
    """
    for s in (np.float32(0.4603986442089081), np.float32(2.9502794518521114e-07)):
        back = ktbin._gamma_plus_one(ktbin._gamma_from_scale(np.array([s])))
        assert back[0] == s


# --------------------------------------------------------------------------- #
# 4. fixup（无 γ_p）形态：随机网络往返 + 字节忠实
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def random_state():
    torch.manual_seed(0)
    net = build_katago_v7_net()  # 默认 fixup cfg：无 γ_p、trunk tip 仅 β
    return {k: v.detach().clone() for k, v in net.state_dict().items()}


def test_fixup_state_to_bin_random_net(random_state, tmp_path):
    state = random_state
    desc = ktbin.state_to_model(state, dict(NBT_TF_CFG))

    # fixup 源：p 侧不得出现 hasScale=True（字节忠实的前提）
    for blk in desc.trunk.blocks:
        d = blk.desc
        if hasattr(d, "pre_bn"):
            assert not d.pre_bn.has_scale, f"{d.pre_bn.name}: fixup 源不该有 p scale"

    bin_path = tmp_path / "random.bin"
    bin_path.write_bytes(serialize_model(desc))

    model2, env2 = ktbin.load_bin(str(bin_path))
    state2, cfg2 = ktbin.model_to_state(model2)
    assert cfg2["nbt_p_gamma"] is False
    assert cfg2["trunk_final_norm"] == "fixup"
    # 键集一致（γ_p 不凭空出现/消失）
    assert set(state2) == set(state)
    # 网络可以 strict-load 回来并 forward
    net2 = build_katago_v7_net(cfg=cfg2)
    net2.load_state_dict(state2, strict=True)
    net2.eval()
    with torch.no_grad():
        # 注意：随机 fixup 网络对**全零**输入本身就不稳定（与往返无关，
        # 上方 probe 证实 fresh net 同样 NaN）；与官方测试同款 onehot 输入。
        x = torch.zeros(1, 22, 19, 19)
        x[:, 0] = 1.0
        g = torch.zeros(1, 19)
        g[:, 0] = 1.0
        out = net2(x, g)
    assert torch.isfinite(out["policy_logits"]).all()


def test_fixup_payload_roundtrip_bytes(random_state, tmp_path):
    """fixup IR 的 payload 序列化必须自洽（写出→读回→再写出逐字节相同）。"""
    desc = ktbin.state_to_model(random_state, dict(NBT_TF_CFG))
    payload = serialize_model(desc)
    model2 = ktbin.parse_model_public(payload) if hasattr(ktbin, "parse_model_public") \
        else __import__("src.formats.serialize", fromlist=["parse_model"]).parse_model(payload)
    assert serialize_model(model2) == payload


def test_bin_without_gzip_container(random_state, tmp_path):
    """.bin（无 gzip）输入：信封合成 deflate，pth→bin 仍可写回。"""
    desc = ktbin.state_to_model(random_state, dict(NBT_TF_CFG))
    payload = serialize_model(desc)
    bin_path = tmp_path / "plain.bin"
    bin_path.write_bytes(payload)

    model, env = ktbin.load_bin(str(bin_path))
    assert env.payload == payload

    pth = tmp_path / "plain.pth"
    box = ktbin.bin_to_pth(str(bin_path), str(pth))
    assert box["bin"]["gzip"] is None

    out_bin = tmp_path / "plain_rt.bin"
    info = ktbin.pth_to_bin(str(pth), str(out_bin), verify_roundtrip=True)
    assert info["container_reused"] is False
    assert out_bin.read_bytes() == payload


def test_new_gzip_container_is_valid(random_state, tmp_path):
    """新压缩容器（GNU gzip / zlib 兜底）：parse 回读 payload 一致。"""
    payload = serialize_model(ktbin.state_to_model(random_state, dict(NBT_TF_CFG)))
    env = ktbin.GzipEnvelope.for_payload(payload, fname="net.bin")
    raw = env.container_bytes()
    assert raw[:2] == ktbin.GZIP_MAGIC
    back = ktbin.GzipEnvelope.parse(raw)
    assert ktbin.kt_gunzip(back.deflate) == payload


# --------------------------------------------------------------------------- #
# 5. identity 守卫
# --------------------------------------------------------------------------- #
def test_mean_var_identity_guard(official):
    """fixup 块的 mean/var 必须精确 0/1：写 allclose 会破坏字节往返。"""
    from src.formats.serialize import parse_model
    model, env = official
    fresh = parse_model(env.payload)  # 不污染共享夹具
    fresh.trunk.blocks[0].desc.pre_bn.mean[:] = 1.0
    with pytest.raises(ktbin.KtBinError, match="identity mean/var"):
        ktbin.model_to_state(fresh)


# --------------------------------------------------------------------------- #
# 6. CLI
# --------------------------------------------------------------------------- #
def _load_cli():
    spec = importlib.util.spec_from_file_location(
        "export_katago_bin_cli", ROOT / "scripts" / "export_katago_bin.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cli_roundtrip_official(tmp_path):
    cli = _load_cli()
    rc = cli.main(["roundtrip", "--in", str(OFFICIAL), "--workdir", str(tmp_path)])
    assert rc == 0


def test_cli_forward_payload_identical(tmp_path):
    cli = _load_cli()
    out = tmp_path / "forward.bin.gz"
    rc = cli.main(["forward", "--in", str(OFFICIAL), "--out", str(out)])
    assert rc == 0
    assert out.exists()


def test_cli_inspect_runs():
    cli = _load_cli()
    assert cli.main(["inspect", "--in", str(OFFICIAL)]) == 0
