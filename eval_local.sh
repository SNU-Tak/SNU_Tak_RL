#!/bin/bash
# Local closed-loop eval of a PlanT / PlanT-Flow checkpoint on ONE route file (no SLURM).
# Usage: ./eval_local.sh <route.xml> <checkpoint.ckpt> [port_offset] [out_dir]
#   e.g. ./eval_local.sh leaderboard/data/longest6_split/longest6_00.xml PlanT/pretrained/epoch=029_final_1.ckpt
#   CPU only (keep GPU free): CUDA_VISIBLE_DEVICES="" ./eval_local.sh ...
#   record video: PLANT_VIZ=/path/to/viz ./eval_local.sh ...  -> <out_dir>/<route>.mp4 (camera + plan overlay, 10 fps)
set -e
ROUTE=$(realpath "$1"); export PLANT_CHECKPOINT=$(realpath "$2"); OFF=${3:-0}
OUT=$(realpath -m "${4:-results/eval/$(basename "$2" .ckpt)}")
export WORK_DIR=$(cd "$(dirname "$0")" && pwd)
export CARLA_ROOT=${CARLA_ROOT:-$WORK_DIR/carla}
export SCENARIO_RUNNER_ROOT=$WORK_DIR/scenario_runner_autopilot
export LEADERBOARD_ROOT=$WORK_DIR/leaderboard_autopilot
export PYTHONPATH=$CARLA_ROOT/PythonAPI:$CARLA_ROOT/PythonAPI/carla:$LEADERBOARD_ROOT:$SCENARIO_RUNNER_ROOT:$WORK_DIR/PlanT:$WORK_DIR/carla_garage
export PLANT_VIZ=${PLANT_VIZ:-}   # empty = no viz (and no RGB camera, so -nullrhi works)
unset DATAGEN SAVE_PATH            # PlanT_agent inherits the data agent; never write training data during eval

NAME=$(basename "$ROUTE" .xml); mkdir -p "$OUT"
if [ -n "$PLANT_VIZ" ]; then  # per-route frame dir (parallel routes never share one), 20 Hz / 2 = 10 fps
  export PLANT_VIZ=$(realpath -m "$PLANT_VIZ")/$NAME PLANT_VIZ_EVERY=${PLANT_VIZ_EVERY:-2}
  mkdir -p "$PLANT_VIZ"
fi
PORT=$((20000 + OFF)); TM=$((30000 + OFF)); STREAM=$((10000 + OFF))
RENDER=-nullrhi; [ -n "$PLANT_VIZ" ] && RENDER=-RenderOffScreen  # viz needs an RGB camera -> rendering

# A SIGKILLed server keeps its ports open for a few seconds while it tears down. Starting a new server on the same
# ports in that window connects the evaluator to the dying one, which then hangs for --timeout (600 s).
# -> free the port block before starting, and again on exit (fixed ports are reused by collect_many.sh slots).
free_ports() {
  pkill -9 -f "CarlaUE4-Linux-Shipping.*carla-rpc-port=$PORT " || true
  for _ in $(seq 60); do ss -ltn | grep -qE ":($PORT|$STREAM) " || break; sleep 1; done
}
free_ports
"$CARLA_ROOT/CarlaUE4.sh" $RENDER -nosound -carla-rpc-port=$PORT -carla-streaming-port=$STREAM > "$OUT/carla_$NAME.log" 2>&1 &
trap free_ports EXIT
until ss -ltn | grep -q ":$PORT "; do sleep 2; done

# hard wall-clock cap per route (a hung client once sat for 3.7 h); TERM lets the EXIT trap free the server
timeout "${ROUTE_TIMEOUT:-7200}" python "$LEADERBOARD_ROOT/leaderboard/leaderboard_evaluator_local.py" --port=$PORT \
  --traffic-manager-port=$TM --routes="$ROUTE" --repetitions=1 --track=MAP \
  --checkpoint="$OUT/$NAME.json" --agent="$WORK_DIR/PlanT/PlanT_agent.py" --debug=0 --resume=1 --timeout=600 \
  2>&1 | tee "$OUT/$NAME.log"

# frames -> mp4 (no ffmpeg on this machine; OpenCV mp4v plays in VLC / most players)
if [ -n "$PLANT_VIZ" ]; then
  python - "$PLANT_VIZ" "$OUT/$NAME.mp4" "$((20 / PLANT_VIZ_EVERY))" <<'EOF'
import cv2, glob, os, sys
frames = sorted(glob.glob(f"{sys.argv[1]}/*/*.jpg"), key=lambda f: int(os.path.basename(f)[:-4]))
if not frames:
    sys.exit(f"no frames in {sys.argv[1]}")
h, w = cv2.imread(frames[0]).shape[:2]
vw = cv2.VideoWriter(sys.argv[2], cv2.VideoWriter_fourcc(*"mp4v"), int(sys.argv[3]), (w, h))
for f in frames:
    vw.write(cv2.resize(cv2.imread(f), (w, h)))
vw.release()
print(f"video: {sys.argv[2]} ({len(frames)} frames)")
EOF
fi
