#!/bin/bash
# Local (no SLURM, no GPU) PlanT 2.0 data collection for ONE route.
# Usage: ./collect_local.sh <route.xml> [port_offset] [out_dir]
#   parallel: find data/50x36_Town13 -name '*.xml' | xargs -P 4 -I{} sh -c './collect_local.sh {} $(shuf -i 0-300 -n1)'
set -e
ROUTE=$(realpath "$1"); OFF=${2:-0}; OUT=$(realpath -m "${3:-results/data/PlanT_2_local}")
export WORK_DIR=$(cd "$(dirname "$0")" && pwd)
export CARLA_ROOT=${CARLA_ROOT:-$WORK_DIR/carla}
export SCENARIO_RUNNER_ROOT=$WORK_DIR/scenario_runner_autopilot
export LEADERBOARD_ROOT=$WORK_DIR/leaderboard_autopilot
export PYTHONPATH=$CARLA_ROOT/PythonAPI:$CARLA_ROOT/PythonAPI/carla:$LEADERBOARD_ROOT:$SCENARIO_RUNNER_ROOT:$WORK_DIR/carla_garage
export CUDA_VISIBLE_DEVICES=""   # object-level data only, keep GPU free

SCEN=$(basename "$(dirname "$ROUTE")"); NUM=$(basename "$ROUTE" .xml)
export TOWN=$(grep -o 'Town[0-9]*' "$ROUTE" | head -1) REPETITION=0 DATAGEN=1 DEBUG_CHALLENGE=0
export SAVE_PATH=$OUT/data/$SCEN
mkdir -p "$SAVE_PATH" "$OUT/results/$SCEN" "$OUT/logs" "$OUT/slurm/run_files/logs"
PORT=$((20000 + OFF)); TM=$((30000 + OFF)); STREAM=$((10000 + OFF))

# A SIGKILLed server keeps its ports open for a few seconds while it tears down. Starting a new server on the same
# ports in that window connects the evaluator to the dying one, which then hangs for --timeout (600 s).
# -> free the port block before starting, and again on exit (fixed ports are reused by collect_many.sh slots).
free_ports() {
  pkill -9 -f "CarlaUE4-Linux-Shipping.*carla-rpc-port=$PORT " || true
  for _ in $(seq 60); do ss -ltn | grep -qE ":($PORT|$STREAM) " || break; sleep 1; done
}
free_ports
# -nullrhi: no rendering at all (no GPU), same as the authors' collection setup
"$CARLA_ROOT/CarlaUE4.sh" -nullrhi -nosound -carla-rpc-port=$PORT -carla-streaming-port=$STREAM \
  > "$OUT/logs/carla_${SCEN}_${NUM}.log" 2>&1 &
# UE4 ignores SIGTERM under -nullrhi -> SIGKILL this port's server on exit
trap free_ports EXIT
until ss -ltn | grep -q ":$PORT "; do sleep 2; done

python "$LEADERBOARD_ROOT/leaderboard/leaderboard_evaluator_local.py" --port=$PORT \
  --traffic-manager-port=$TM --traffic-manager-seed=${TM_SEED:-0} --routes="$ROUTE" --repetitions=1 \
  --track=MAP --checkpoint="$OUT/results/$SCEN/${NUM}_result.json" \
  --agent="${AGENT:-$WORK_DIR/carla_garage/data_agent.py}" --agent-config="$ROUTE" --debug=0 --resume=1 --timeout=600 \
  2>&1 | tee -a "$OUT/slurm/run_files/logs/qsub_out${NUM}.log"  # dataset.py reads this path

# Batch files (several <route>s): split the batch log into the per-route logs dataset.py looks up
python "$WORK_DIR/tools/split_batch_log.py" "$ROUTE" "$OUT/slurm/run_files/logs/qsub_out${NUM}.log"
