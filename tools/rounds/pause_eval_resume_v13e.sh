#!/bin/bash
# User 12-06 23:20: the CPU baseline evals slowed the RL; instead pause sim_v13e at its iter-50 checkpoint, run the two
# baselines (DAgger BC, expert) on the GPU on the same eval-range val set, then resume the RL from rl_00050.pt.
# Log: runs/sim_v13e/pause_eval.log
cd "$(dirname "$0")/../../drivesim"
PY=$HOME/miniconda3/envs/plant2/bin/python
R=../runs/sim_v13e; L=$R/pause_eval.log
log() { echo "$(date '+%F %T') $*" >> $L; }
until [ -f $R/rl/rl_00050.pt ] && grep -q '"iter": 50,.*eval_snu' $R/rl/log.jsonl 2>/dev/null; do sleep 20; done
sleep 30                                               # let the checkpoint write finish
log "iter 50 saved; pausing RL and the CPU evals"
systemctl --user stop plant2-sim-v13e-chain plant2-sim-v9 plant2-evalbc plant2-evalexpert
sleep 10
log "BC baseline on the GPU"
$PY eval_compare.py --code . --ckpt ../runs/sim_v13/dg2/bc/bc_005000.pt --data ../datasets/sim_v12h --sources snu --chain on \
    --eval-range-only --device cuda 2>&1 | grep -v 'loaded\|Warn\|warn' > $R/bc_evalrange.log
log "expert baseline on the GPU"
$PY eval_expert.py --data ../datasets/sim_v12h --eval-range-only --batch 512 --device cuda 2>&1 | grep -v 'loaded\|Warn\|warn' > $R/expert_evalrange.log
log "baselines done; resuming RL from rl_00050.pt"
cd ..
systemctl --user reset-failed plant2-sim-v9 2>/dev/null
RUN=sim_v13e RESUME=rl_00050.pt DATA=../datasets/sim_v12h UNIT_MEM=44G \
  RL_ARGS='--window-stride 40 --sources snu --eval-range-only --task-bonus 0 --guide 0.03 --guide-min 0.01 --guide-decay 500 --guide-gpu --guide-every 1 --kl0 0.1 --kl-decay 300 --kl-min 0.05' \
  ./tools/run_v9.sh
