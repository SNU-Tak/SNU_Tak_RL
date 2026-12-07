#!/bin/bash
# Round g (12-07): DAgger on top of RL. sim_v13e / sim_v13f RL both plateaued at ~0.67 (hand-off 0.685); reward tweaks
# alone do not close the gap to the expert, which sits in plain driving (hesitation, at-fault). So:
# 1) DAgger round 4: the best RL checkpoint drives (beta 0.05) on eval-range training windows minus the hard scenes the
#    expert fails, the GPU planner labels (a, kappa, go);
# 2) BC fine-tune from the DAgger r2 BC on the original data + DAgger rounds 1-4, a larger DAgger share (0.5) and
#    20k steps; pick_bc 5k..20k (chain on);
# 3) RL from that BC with the sim_v13f settings (guide 0.03 constant, sigma_a 0.1, collisions x1.5, kl-min 0.05).
# Usage: RL_BEST=../runs/sim_v13f/rl/rl_00150.pt tools/rounds/round_v13g.sh   Log: runs/sim_v13g/round.log
set -eo pipefail
cd "$(dirname "$0")/../../drivesim"
PY=$HOME/miniconda3/envs/plant2/bin/python
R=../runs/sim_v13g; S=../runs/sim_v13; L=$R/round.log
mkdir -p $R
log() { echo "$(date '+%F %T') $*" >> $L; }
DROP=../runs/analysis_1207/expert_fail_train.json
if [ ! -f $R/dagger_r4.pt ]; then
  log "DAgger r4 with $RL_BEST"
  $PY dagger_minisim.py --data ../datasets/sim_v12h --policy $RL_BEST --out $R/dagger_r4.pt --beta 0.05 \
      --episodes 6000 --envs 512 --max-windows 12000 --device cuda --seed 4 --eval-range-only --drop-tokens $DROP \
      > $R/dagger_r4.log 2>&1
fi
if [ ! -f $R/bc/best.json ]; then
  log "BC fine-tune on r1-r4"
  $PY train_bc.py --data ../datasets/sim_v12h --init $S/dg2/bc/bc_005000.pt --out $R/bc --device cuda --amp --steps 20000 \
      --lr 5e-5 --batch 256 --sources plant_snu --snu-buses 0 --eval-every 5000 \
      --dagger $S/dagger_r1.pt $S/dagger_r2.pt $S/dagger_r3.pt $R/dagger_r4.pt --dagger-frac 0.5 \
      2>&1 | grep --line-buffered -v loaded > $R/bc.log
  rm -f $R/bc/best.pt
  $PY pick_bc.py $R ../datasets/sim_v12h 5000,10000,15000,20000 2>&1 | grep --line-buffered -v loaded >> $R/bc.log
fi
log "BC picked: $(grep -E '^bc |best BC' $R/bc.log | tr '\n' ' ')"
cd ..
RUN=sim_v13g DATA=../datasets/sim_v12h SKIP_BC=1 BC_PICK=1 UNIT_MEM=44G \
  RL_ARGS='--window-stride 40 --sources snu --eval-range-only --task-bonus 0 --guide 0.03 --guide-min 0.03 --guide-gpu --guide-every 1 --guide-sig-a 0.1 --collision-scale 1.5 --kl0 0.1 --kl-decay 300 --kl-min 0.05 --drop-tokens ../runs/analysis_1207/expert_fail_train.json' \
  ./tools/run_v9.sh
