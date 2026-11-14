#!/bin/bash
# 单机(A100 40GB / V100 + 8 核 Xeon 6248R)b15c192 自对弈闭环
# 基于官方 python/selfplay/synchronous_loop.sh,针对单 GPU + 8 核做了参数收敛
#
# 用法: ./run_b15_loop.sh NAMEPREFIX BASEDIR [USEGATING]
#   NAMEPREFIX  全局唯一前缀(用于模型命名)
#   BASEDIR     数据/模型根目录(至少几百 GB)
#   USEGATING   1 = 启用 gatekeeper(调试期推荐), 0 = 跳过(省算力)
set -euo pipefail

NAMEPREFIX="${1:?Usage: $0 NAMEPREFIX BASEDIR [USEGATING]}"
BASEDIR="$(realpath "${2:?Usage: $0 NAMEPREFIX BASEDIR [USEGATING]}")"
USEGATING="${3:-1}"

REPO_ROOT="$(git rev-parse --show-toplevel)"
KATAGO_BIN="${KATAGO_BIN:-$REPO_ROOT/cpp/katago}"
SELFPLAY_CFG="${SELFPLAY_CFG:-$(dirname "$0")/selfplay_b15_single_gpu.cfg}"
GATE_CFG="${GATE_CFG:-$(dirname "$0")/gatekeeper_b15_single_gpu.cfg}"

# ── 单卡 8 核 tuned 参数(相比官方默认缩小了每轮工作量) ─────────────
NUM_GAMES_PER_CYCLE=300        # 每轮自对弈局数(官方默认 500;调小 → 轮换更快)
NUM_THREADS_FOR_SHUFFLING=6    # 留 2 核给训练/GPU 驱动
NUM_TRAIN_SAMPLES_PER_EPOCH=100000
MAX_TRAIN_PER_DATA=8           # 每行新数据最多训 8 次(同步模式常用值;过拟合时调小)
NUM_TRAIN_SAMPLES_PER_SWA=80000
BATCHSIZE=256                  # b15c192 在 A100 上 256 无压力;显存紧张改 128
SHUFFLE_MINROWS=100000         # 起跑前需要的最少数据行
MAX_TRAIN_SAMPLES_PER_CYCLE=300000
TAPER_WINDOW_SCALE=50000
SHUFFLE_KEEPROWS=600000
MODELKIND=b15c192              # 见 python/katago/train/modelconfigs.py

LOGSDIR="$BASEDIR/logs"
SCRATCHDIR="$BASEDIR/shufflescratch"
mkdir -p "$BASEDIR/selfplay" "$BASEDIR/models" "$BASEDIR/modelstobetested" \
         "$BASEDIR/rejectedmodels" "$BASEDIR/gatekeepersgf" "$LOGSDIR" "$SCRATCHDIR" \
         "$BASEDIR/tfsavedmodels_toexport"

# 归档脚本/配置,便于追溯
DATE_FOR_FILENAME=$(date "+%Y%m%d-%H%M%S")
DATED_ARCHIVE="$BASEDIR/scripts/dated/$DATE_FOR_FILENAME"
mkdir -p "$DATED_ARCHIVE/bin"
cp -r "$REPO_ROOT/python" "$DATED_ARCHIVE/"
cp "$KATAGO_BIN" "$DATED_ARCHIVE/bin/"
cp "$SELFPLAY_CFG" "$DATED_ARCHIVE/selfplay.cfg"
cp "$GATE_CFG" "$DATED_ARCHIVE/gatekeeper.cfg"
git -C "$REPO_ROOT" show --no-patch --no-color > "$DATED_ARCHIVE/version.txt" || true
cd "$DATED_ARCHIVE"

while true; do
  echo "=== [$(date)] Gatekeeper ==="
  if [[ "$USEGATING" == "1" ]]; then
    "$KATAGO_BIN" gatekeeper \
      -rejected-models-dir "$BASEDIR/rejectedmodels" \
      -accepted-models-dir "$BASEDIR/models/" \
      -sgf-output-dir "$BASEDIR/gatekeepersgf/" \
      -test-models-dir "$BASEDIR/modelstobetested/" \
      -selfplay-dir "$BASEDIR/selfplay/" \
      -config "$GATE_CFG" \
      -quit-if-no-nets-to-test 2>&1 | tee -a "$BASEDIR/gatekeepersgf/stdout.txt" || true
  fi

  echo "=== [$(date)] Selfplay ==="
  "$KATAGO_BIN" selfplay \
    -max-games-total "$NUM_GAMES_PER_CYCLE" \
    -output-dir "$BASEDIR/selfplay" \
    -models-dir "$BASEDIR/models" \
    -config "$SELFPLAY_CFG" 2>&1 | tee -a "$BASEDIR/selfplay/stdout.txt"

  echo "=== [$(date)] Shuffle ==="
  (
    cd "$REPO_ROOT/python"
    SKIP_VALIDATE=1 ./shuffle.sh "$BASEDIR" "$SCRATCHDIR" "$NUM_THREADS_FOR_SHUFFLING" \
      -min-rows "$SHUFFLE_MINROWS" \
      -keep-target-rows "$SHUFFLE_KEEPROWS" \
      -taper-window-scale "$TAPER_WINDOW_SCALE" 2>&1 | tee -a "$LOGSDIR/outshuffle.txt"
  )

  echo "=== [$(date)] Train ==="
  ./train.sh "$BASEDIR" "$NAMEPREFIX" "$MODELKIND" "$BATCHSIZE" main \
    -samples-per-epoch "$NUM_TRAIN_SAMPLES_PER_EPOCH" \
    -swa-period-samples "$NUM_TRAIN_SAMPLES_PER_SWA" \
    -quit-if-no-data \
    -stop-when-train-bucket-limited \
    -no-repeat-files \
    -max-train-bucket-per-new-data "$MAX_TRAIN_PER_DATA" \
    -max-train-bucket-size "$MAX_TRAIN_SAMPLES_PER_CYCLE" \
    2>&1 | tee -a "$LOGSDIR/outtrain.txt"

  echo "=== [$(date)] Export ==="
  ./export_model_for_selfplay.sh "$NAMEPREFIX" "$BASEDIR" "$USEGATING" 2>&1 | tee -a "$LOGSDIR/outexport.txt"
done
