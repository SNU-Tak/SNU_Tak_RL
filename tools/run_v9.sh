#!/bin/bash
# v9 round on the GPU: wait until the GPU is free (< 2 GB used), BC from scratch + RL on sim_v9h (unit plant2-sim-v9),
# RL early stop on the SNU eval mean (500 / 200, as run_round_chain.py). Writes "v9 done: <verdict>" to runs/v9_chain.log.
# Env: RESUME=rl_XXXXX.pt (continue runs/$RUN/rl from that checkpoint: train_rl --resume), RUN (sim_v9), DATA (../datasets/sim_v9h), SKIP_BC=1 (RL from runs/$RUN/bc/last.pt), BC_ARGS / RL_ARGS (extra train_bc / train_rl args), ES_MIN / ES_PAT / ES_FROM (early stop 500 / 200, best counted from iter ES_FROM), BC_PICK=1
cd "$(dirname "$0")/../drivesim"
RUN=${RUN:-sim_v9}
PY=$HOME/miniconda3/envs/plant2/bin/python
L=../runs/v9_chain.log
log() { echo "$(date '+%F %T') $*" >> $L; }
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 2000 ]; do sleep 30; done
log "GPU free, starting plant2-sim-v9 ($RUN, SKIP_BC=${SKIP_BC:-})"
systemctl --user reset-failed plant2-sim-v9 2>/dev/null
if [ -n "$RESUME" ]; then
  CMD="$PY train_rl.py --data ${DATA:-../datasets/sim_v9h} --init ../runs/$RUN/rl/$RESUME --ref ../runs/$RUN/bc/$([ -e ../runs/$RUN/bc/best.pt ] && echo best.pt || echo last.pt) --resume \
--out ../runs/$RUN/rl --device cuda --envs ${ENVS:-512} --rollouts ${ROLLOUTS:-32} --iters ${RL_ITERS:-900} --sources plant_snu \
--snu-buses 0 ${RL_ARGS:-} >> ../runs/$RUN/rl.log 2>&1"
else
  CMD="DATA=${DATA:-../datasets/sim_v9h} SOURCES=plant_snu SNU_BUSES=0 SKIP_BC=${SKIP_BC:-} BC_PICK=${BC_PICK:-} BC_ARGS='${BC_ARGS:-}' RL_ARGS='${RL_ARGS:-}' PY=$PY ./run_sim_pipeline.sh $RUN >> ../runs/$RUN.pipeline.log 2>&1"
fi
systemd-run --user --unit plant2-sim-v9 -p MemoryMax=${UNIT_MEM:-30G} -p WorkingDirectory=$PWD \
  --setenv=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /bin/bash -c "$CMD"
until [ -f ../runs/$RUN/rl/log.jsonl ] || ! systemctl --user is-active -q plant2-sim-v9; do sleep 30; done
log "v9 done ($RUN): $($PY rl_early_stop.py ../runs/$RUN/rl/log.jsonl plant2-sim-v9 ${ES_MIN:-500} ${ES_PAT:-200} snu ${ES_FROM:-0})"
