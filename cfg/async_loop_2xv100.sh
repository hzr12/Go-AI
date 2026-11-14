#!/bin/bash
# =============================================================================
# async_loop_2xv100.sh -- 替代官方 synchronous_loop.sh 的 2×V100S 版本
# 差异: selfplay 两个实例常驻不停(消死窗), shuffle/train/export/gatekeeper 常驻并行
# 目标: 中国规则 + 19x19, b15c192, 16核 Xeon + 100GB RAM
#
# 用法: ./async_loop_2xv100.sh NAMEPREFIX BASEDIR
# 停止: kill -INT <selfplay_pid>; 其余进程直接 kill
# 重启: 同命令再跑了一遍, BASEDIR 状态自恢复
# =============================================================================
set -uo pipefail

NAMEPREFIX="${1:?Usage: $0 NAMEPREFIX BASEDIR}"
BASEDIR="$(realpath "${2:?Usage: $0 NAMEPREFIX BASEDIR}")"

# ---- 可调参数(按实测调) ------------------------------------------------------
REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || echo "$(dirname "$0")/..")"
KATAGO_BIN="${KATAGO_BIN:-$REPO_ROOT/cpp/katago}"
SELFPLAY_CFG="${SELFPLAY_CFG:-$(dirname "$0")/selfplay_b15_dual_v100.cfg}"
GATE_CFG="${GATE_CFG:-$(dirname "$0")/gatekeeper_b15_dual_v100.cfg}"
MODELKIND="${MODELKIND:-b15c192}"
BATCHSIZE="${BATCHSIZE:-256}"
THREADS_SHUFFLE=6              # shuffle 线程数(16核给 selfplay 留 10)
TRAIN_GPU=1                    # train/gatekeeper 挂哪张卡(0/1)
MAX_TRAIN_PER_DATA=4           # 每行新数据最多训 4 次(过拟合再降)
# ------------------------------------------------------------------------------

LOGS="$BASEDIR/logs"; SCRATCH="$BASEDIR/shufflescratch"
for d in "$BASEDIR"/selfplay "$BASEDIR"/models "$BASEDIR"/modelstobetested \
         "$BASEDIR"/rejectedmodels "$BASEDIR"/gatekeepersgf \
         "$BASEDIR"/tfsavedmodels_toexport "$LOGS" "$SCRATCH"; do mkdir -p "$d"; done

# 归档当前代码与配置
datestamp=$(date +%Y%m%d-%H%M%S)
ARCHIVE="$BASEDIR/scripts/dated/$datestamp"
mkdir -p "$ARCHIVE"
cp -r "$REPO_ROOT/python"/*.py "$REPO_ROOT/python/selfplay"/*.py "$REPO_ROOT/python/selfplay"/*.sh "$ARCHIVE" 2>/dev/null || true
cp -r "$REPO_ROOT/python/katago" "$REPO_ROOT/python/muon" "$ARCHIVE" 2>/dev/null || true
cp "$SELFPLAY_CFG" "$ARCHIVE/selfplay.cfg"; cp "$GATE_CFG" "$ARCHIVE/gatekeeper.cfg"
[ -f "$KATAGO_BIN" ] && cp "$KATAGO_BIN" "$ARCHIVE/bin_katago"
git -C "$REPO_ROOT" show --no-patch > "$ARCHIVE/version.txt" 2>/dev/null || true

echo "[start] BASEDIR=$BASEDIR ARCHIVE=$ARCHIVE"
echo "[start] selfplay x2 (GPU0/GPU1), shuffle+export 并行, train on GPU$TRAIN_GPU"

# ---- 1) shuffle 常驻循环 ------------------------------------------------------
(
  cd "$ARCHIVE"
  while true; do
    SKIP_VALIDATE=1 ./shuffle.sh "$BASEDIR" "$SCRATCH" "$THREADS_SHUFFLE" \
        -keep-target-rows 600000 -taper-window-scale 50000 >> "$LOGS/outshuffle.txt" 2>&1
    sleep 20
  done
) & echo "shuffle    pid=$!"

# ---- 2) export 常驻循环 -------------------------------------------------------
(
  cd "$ARCHIVE"
  while true; do
    ./export_model_for_selfplay.sh "$NAMEPREFIX" "$BASEDIR" 1 >> "$LOGS/outexport.txt" 2>&1
    sleep 10
  done
) & echo "export     pid=$!"

# ---- 3) gatekeeper 常驻(可随时 kill,重跑时不再拉起即等效关闭) ------------------
(
  CUDA_VISIBLE_DEVICES=$TRAIN_GPU "$KATAGO_BIN" gatekeeper \
    -rejected-models-dir "$BASEDIR/rejectedmodels" \
    -accepted-models-dir "$BASEDIR/models/" \
    -sgf-output-dir "$BASEDIR/gatekeepersgf/" \
    -test-models-dir "$BASEDIR/modelstobetested/" \
    -selfplay-dir "$BASEDIR/selfplay/" \
    -config "$GATE_CFG" >> "$LOGS/outgatekeeper.txt" 2>&1
) & echo "gatekeeper pid=$!"

# ---- 4) selfplay x2 常驻 -------------------------------------------------------
(
  CUDA_VISIBLE_DEVICES=0 "$KATAGO_BIN" selfplay \
    -output-dir "$BASEDIR/selfplay" -models-dir "$BASEDIR/models" \
    -config "$SELFPLAY_CFG" >> "$LOGS/outselfplay0.txt" 2>&1
) & echo "selfplay0  pid=$!"

(
  CUDA_VISIBLE_DEVICES=1 "$KATAGO_BIN" selfplay \
    -output-dir "$BASEDIR/selfplay" -models-dir "$BASEDIR/models" \
    -config "$SELFPLAY_CFG" >> "$LOGS/outselfplay1.txt" 2>&1
) & echo "selfplay1  pid=$!"

# ---- 5) train 常驻(在归档目录里跑, 挂到 $TRAIN_GPU) -----------------------------
(
  cd "$ARCHIVE"
  CUDA_VISIBLE_DEVICES=$TRAIN_GPU ./train.sh "$BASEDIR" "$NAMEPREFIX" "$MODELKIND" "$BATCHSIZE" main \
    -samples-per-epoch 100000 \
    -swa-period-samples 80000 \
    -max-train-bucket-per-new-data "$MAX_TRAIN_PER_DATA" \
    -max-train-bucket-size 5000000 \
    -lr-scale 1.0 -use-fp16 -no-repeat-files >> "$LOGS/outtrain.txt" 2>&1
) & echo "train      pid=$!"

wait
