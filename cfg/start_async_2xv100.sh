#!/bin/bash
# =============================================================================
# start_async_2xv100.sh -- 异步启动命令的固化版(官方脚本原样, 不改 loop.sh)
# 环境: 2x Tesla V100S-32GB + 16核 + 100GB RAM, CUDA 12.x(sm_70)
# 仓库: /tmp/code/KataGo   配置: /tmp/code/cfg   数据: /tmp/code/basedir
# run名: b15c192_v100
# =============================================================================
set -uo pipefail

# ---- 0) 系统依赖(KataGo C++ 构建需要: libzip/OpenBLAS 等;已装则幂等跳过) ----
if command -v apt-get >/dev/null 2>&1; then
  apt-get update -y && apt-get install -y \
    libzip-dev zip zlib1g-dev libboost-all-dev libgoogle-perftools-dev \
    && ldconfig || echo "[warn] apt 依赖安装失败,若是无 root 的容器请手动解决 /tmp 依赖"
fi

REPO=/tmp/code/KataGo
CFGDIR=/tmp/code/cfg
BASEDIR=/tmp/code/basedir
SCRATCH=/tmp/code/shufflescratch
RUN=b15c192_v100
KATAGO_BIN="${KATAGO_BIN:-$REPO/cpp/katago}"
MODELKIND="${MODELKIND:-b15c192}"
BATCHSIZE=256
SHUF_THREADS=6
TRAIN_GPU=1

mkdir -p "$BASEDIR"/selfplay "$BASEDIR"/models "$BASEDIR"/modelstobetested \
         "$BASEDIR"/rejectedmodels "$BASEDIR"/gatekeepersgf \
         "$BASEDIR"/tfsavedmodels_toexport "$BASEDIR"/logs "$SCRATCH"

cd "$REPO"

echo "== [1/5] selfplay x2 =="
CUDA_VISIBLE_DEVICES=0 "$KATAGO_BIN" selfplay \
  -output-dir "$BASEDIR/selfplay" -models-dir "$BASEDIR/models" \
  -config "$CFGDIR/selfplay_b15_dual_v100.cfg" \
  >> "$BASEDIR/logs/sp0.log" 2>&1 &
echo "  sp0 pid=$!"

CUDA_VISIBLE_DEVICES=1 "$KATAGO_BIN" selfplay \
  -output-dir "$BASEDIR/selfplay" -models-dir "$BASEDIR/models" \
  -config "$CFGDIR/selfplay_b15_dual_v100.cfg" \
  >> "$BASEDIR/logs/sp1.log" 2>&1 &
echo "  sp1 pid=$!"

echo "== [2/5] shuffle+export loop =="
"$REPO/python/selfplay/shuffle_and_export_loop.sh" \
  "$RUN" "$BASEDIR" "$SCRATCH" "$SHUF_THREADS" "$BATCHSIZE" 1 \
  >> "$BASEDIR/logs/loopwrapper.log" 2>&1 &
echo "  shufexp pid=$!"

echo "== [3/5] train (GPU$TRAIN_GPU) =="
CUDA_VISIBLE_DEVICES=$TRAIN_GPU "$REPO/python/selfplay/train.sh" \
  "$BASEDIR" "$RUN" "$MODELKIND" "$BATCHSIZE" main \
  -max-train-bucket-per-new-data 4 \
  -max-train-bucket-size 5000000 \
  -lr-scale 1.0 -use-fp16 -no-repeat-files \
  >> "$BASEDIR/logs/train.log" 2>&1 &
echo "  train pid=$!"

echo "== [4/5] gatekeeper (GPU$TRAIN_GPU) =="
CUDA_VISIBLE_DEVICES=$TRAIN_GPU "$KATAGO_BIN" gatekeeper \
  -config "$CFGDIR/gatekeeper_b15_dual_v100.cfg" \
  -rejected-models-dir "$BASEDIR/rejectedmodels" \
  -accepted-models-dir "$BASEDIR/models/" \
  -sgf-output-dir "$BASEDIR/gatekeepersgf/" \
  -test-models-dir "$BASEDIR/modelstobetested/" \
  -selfplay-dir "$BASEDIR/selfplay/" \
  >> "$BASEDIR/logs/gate.log" 2>&1 &
echo "  gate pid=$!"

echo "== [5/5] done. 分进程确认 =="
echo "  数据:        watch -n60 'ls $BASEDIR/selfplay | wc -l'"
echo "  日志:        tail -f $BASEDIR/logs/sp0.log $BASEDIR/logs/sp1.log"
echo "  GPU/CPU:     nvidia-smi; top -1"
echo "  停止:        pkill -INT -f 'katago.*selfplay'  # 优雅落盘; 其余 pkill 即可"
