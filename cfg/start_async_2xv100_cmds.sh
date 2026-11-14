# =============================================================================
# 异步启动命令(直接整段粘贴到容器终端)
# 环境: 2x V100S-32GB + 16核 + 100GB | 仓库 /tmp/code/KataGo | 配置 /tmp/code/cfg
# RUN=b15c192_v100   BASEDIR=/tmp/code/basedir
# =============================================================================
# 0) 系统依赖(构建/运行 KataGo 所需;幂等)
apt-get update -y && apt-get install -y \
  libzip-dev zip zlib1g-dev libboost-all-dev libgoogle-perftools-dev \
  && ldconfig || echo "[warn] apt 失败(可能无 root);libzip 缺失则 cmake 阶段会报 zip.h 找不到"
export REPO=/tmp/code/KataGo
export CFGDIR=/tmp/code/cfg
export BASEDIR=/tmp/code/basedir
export SCRATCH=/tmp/code/shufflescratch
export RUN=b15c192_v100
cd "$REPO"
mkdir -p "$BASEDIR"/selfplay "$BASEDIR"/models "$BASEDIR"/modelstobetested \
         "$BASEDIR"/rejectedmodels "$BASEDIR"/gatekeepersgf \
         "$BASEDIR"/tfsavedmodels_toexport "$BASEDIR"/logs "$SCRATCH"

# ① selfplay 卡0
CUDA_VISIBLE_DEVICES=0 "$REPO/cpp/katago" selfplay \
  -output-dir "$BASEDIR/selfplay" -models-dir "$BASEDIR/models" \
  -config "$CFGDIR/selfplay_b15_dual_v100.cfg" \
  >> "$BASEDIR/logs/sp0.log" 2>&1 &

# ② selfplay 卡1
CUDA_VISIBLE_DEVICES=1 "$REPO/cpp/katago" selfplay \
  -output-dir "$BASEDIR/selfplay" -models-dir "$BASEDIR/models" \
  -config "$CFGDIR/selfplay_b15_dual_v100.cfg" \
  >> "$BASEDIR/logs/sp1.log" 2>&1 &

# ③ shuffle + export 双循环(官方脚本原样; USEGATING=1)
"$REPO/python/selfplay/shuffle_and_export_loop.sh" \
  "$RUN" "$BASEDIR" "$SCRATCH" 6 256 1 \
  >> "$BASEDIR/logs/loopwrapper.log" 2>&1 &

# ④ train 常驻(卡1)
CUDA_VISIBLE_DEVICES=1 "$REPO/python/selfplay/train.sh" \
  "$BASEDIR" "$RUN" b15c192 256 main \
  -max-train-bucket-per-new-data 4 \
  -max-train-bucket-size 5000000 \
  -lr-scale 1.0 -use-fp16 -no-repeat-files \
  >> "$BASEDIR/logs/train.log" 2>&1 &

# ⑤ gatekeeper(卡1,与 train 错峰)
CUDA_VISIBLE_DEVICES=1 "$REPO/cpp/katago" gatekeeper \
  -config "$CFGDIR/gatekeeper_b15_dual_v100.cfg" \
  -rejected-models-dir "$BASEDIR/rejectedmodels" \
  -accepted-models-dir "$BASEDIR/models/" \
  -sgf-output-dir "$BASEDIR/gatekeepersgf/" \
  -test-models-dir "$BASEDIR/modelstobetested/" \
  -selfplay-dir "$BASEDIR/selfplay/" \
  >> "$BASEDIR/logs/gate.log" 2>&1 &

# —— 启动后检查 ——
sleep 60
jobs -l | grep -E "selfplay|gatekeeper|train"
tail -n 5 "$BASEDIR/logs/sp0.log" "$BASEDIR/logs/sp1.log"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv
