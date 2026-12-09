#!/bin/bash
# BC -> teacher RL of the PlanT-Flow control policy in minisim (CARLA windows), on the GPU.
# Usage: ./run_sim_pipeline.sh [run name]           (outputs in ../runs/<run name>/{bc,rl}, logs bc.log / rl.log)
# Env: BC_STEPS (60000) BC_BATCH (256) RL_ITERS (900) ENVS (512) ROLLOUTS (32) MEM (30G)
#      BC_PICK=1 (RL from the best-SNU BC checkpoint, pick_bc.py)  BC_ARGS / RL_ARGS (extra train_bc.py / train_rl.py arguments)  SKIP_BC=1 (reuse <run>/bc/last.pt)  DATA (../datasets/sim_v3)  INIT (PlanT-Flow v2 checkpoint)
#      SNU_BUSES (2/3; 0 for data collected with real buses, snu_v3+)  SOURCES (plant; plant_snu = + SNU campus windows, needs DATA=../datasets/sim_v4)
set -eo pipefail
cd "$(dirname "$0")"
RUN=${1:-sim_$(date +%m%d_%H%M)}
OUT=../runs/$RUN
DATA=${DATA:-../datasets/sim_v3}
INIT=${INIT:-../checkpoints/init/plantflow_encoder.ckpt}
PY=${PY:-python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CAP="systemd-run --user --scope -q -p MemoryMax=${MEM:-30G}"   # host RAM cap (an OOM rebooted this machine once)
# already inside a systemd unit (systemd-run --unit ... -p MemoryMax=...): a nested scope would leave the trainer
# running when the unit is stopped (it did) -> use the unit's own cap
[ -n "$INVOCATION_ID" ] && CAP=""
mkdir -p "$OUT"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader | sed 's/^/GPU before start: /'
free -g | sed -n 2p | sed 's/^/RAM: /'

if [ -z "$SKIP_BC" ]; then
  $CAP $PY train_bc.py --data "$DATA" --init "$INIT" --out "$OUT/bc" --device cuda --amp \
    --steps "${BC_STEPS:-60000}" --batch "${BC_BATCH:-256}" --sources "${SOURCES:-plant}" --snu-buses "${SNU_BUSES:-0.6667}" ${BC_ARGS:-} 2>&1 | tee -a "$OUT/bc.log"
fi
BC_INIT="$OUT/bc/last.pt"
if [ -n "$BC_PICK" ]; then                       # RL from the BC checkpoint with the best SNU eval (pick_bc.py)
  [ -e "$OUT/bc/best.pt" ] || $CAP $PY pick_bc.py "$OUT" "$DATA" 2>&1 | tee -a "$OUT/bc.log"
  BC_INIT="$OUT/bc/best.pt"
fi
$CAP $PY train_rl.py --data "$DATA" --init "$BC_INIT" --out "$OUT/rl" --device cuda \
  --envs "${ENVS:-512}" --rollouts "${ROLLOUTS:-32}" --iters "${RL_ITERS:-900}" --sources "${SOURCES:-plant}" --snu-buses "${SNU_BUSES:-0.6667}" ${RL_ARGS:-} 2>&1 | tee -a "$OUT/rl.log"
