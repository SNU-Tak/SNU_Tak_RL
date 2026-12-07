#!/bin/bash
# Round f (12-07, after sim_v13e plateaued at 0.670 < hand-off 0.685). Per-category analysis (runs/analysis_1207):
# the BC-expert gap is almost all in plain logged windows (0.741 vs 0.823): BC is slower / hesitant (no_goal, rear-ended
# in replay) and has 2.5x the at-fault rate; walk / walkstop scenes are hard even for the expert (0.40 / 0.24).
# 1) expert filter: the sampling planner drives every hard training window of the RL pool (reactive), those it fails
#    leave the RL pool; 2) RL from the DAgger BC with a constant, sharper expert guide (0.03, sigma_a 0.1 = 0.8 m/s^2:
#    hesitation costs) and collisions x1.5, BC anchor 0.05. Val set unchanged (eval-range), baselines 0.662 / 0.707.
set -eo pipefail
cd "$(dirname "$0")/../../drivesim"
PY=$HOME/miniconda3/envs/plant2/bin/python
A=../runs/analysis_1207
if [ ! -f $A/expert_fail_train.json ]; then
  $PY eval_by_cat.py --data ../datasets/sim_v12h --ckpt expert --split train --hard-only --modes reactive \
      --out $A/expert_train_hard.json 2>&1 | grep -v 'loaded\|Warn\|warn\|time_steps\|0\.[0-9]000' > $A/expert_train_hard.log
  $PY -c "
import json; e=json.load(open('$A/expert_train_hard.json'))['episodes']['reactive']
f=[t for t, r in e.items() if r['strict'] < 1]; json.dump(f, open('$A/expert_fail_train.json', 'w'))
print(f'expert fails {len(f)} / {len(e)} hard training windows')" >> $A/expert_train_hard.log
fi
mkdir -p ../runs/sim_v13f/bc
ln -sfn "$(readlink -f ../runs/sim_v13/dg2/bc/bc_005000.pt)" ../runs/sim_v13f/bc/best.pt
cd ..
RUN=sim_v13f DATA=../datasets/sim_v12h SKIP_BC=1 BC_PICK=1 UNIT_MEM=44G \
  RL_ARGS='--window-stride 40 --sources snu --eval-range-only --task-bonus 0 --guide 0.03 --guide-min 0.03 --guide-gpu --guide-every 1 --guide-sig-a 0.1 --collision-scale 1.5 --kl0 0.1 --kl-decay 300 --kl-min 0.05 --drop-tokens ../runs/analysis_1207/expert_fail_train.json' \
  ./tools/run_v9.sh
