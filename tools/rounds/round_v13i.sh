#!/bin/bash
# Round i (user 12-07): overtaking a lead car that stops for good (the eval's D3: G6 / G7 D3 STALL at 0.24 m behind
# it after only 1.3 m of lateral offset). In minisim only ~2 % of leads stop and stay; here the stop-and-stay leads are
# boosted (BRAKE_CAND 0.25, BRAKE_STAY 0.8, BRAKE_CRAWL 0.2 -> ~16 %) in the DAgger rollouts and in RL, so the
# expert's overtakes are labelled (DAgger r5, the handed-off RL policy drives) and kept by the guide in RL.
# 1) DAgger r5 from CKPT (beta 0.05, eval-range, expert-failed hard scenes out, boosted stays)
# 2) BC fine-tune from CKPT's actor on DAgger r1-r5 (share 0.5, 10k), pick 5k / 10k
# 3) RL with the guide (0.03, sigma_a 0.1), collisions x1.5, kl-min 0.05, boosted stays. Round h (guide / KL off) follows
#    if the CARLA D3 spot check passes.
# Usage: CKPT=../runs/sim_v13g/rl/rl_00050.pt tools/rounds/round_v13i.sh   Log: runs/sim_v13i/round.log
set -eo pipefail
cd "$(dirname "$0")/../../drivesim"
PY=$HOME/miniconda3/envs/plant2/bin/python
R=../runs/sim_v13i; S=../runs/sim_v13; G=../runs/sim_v13g; L=$R/round.log
mkdir -p $R
log() { echo "$(date '+%F %T') $*" >> $L; }
DROP=../runs/analysis_1207/expert_fail_train.json
STAY="--brake-cand 0.25 --brake-stay 0.8 --brake-crawl 0.2"
if [ ! -f $R/dagger_r5.pt ]; then
  log "DAgger r5 with $CKPT (boosted stop-and-stay leads)"
  $PY dagger_minisim.py --data ../datasets/sim_v12h --policy $CKPT --out $R/dagger_r5.pt --beta 0.05 \
      --episodes 6000 --envs 512 --max-windows 12000 --device cuda --seed 5 --eval-range-only --drop-tokens $DROP $STAY \
      > $R/dagger_r5.log 2>&1
fi
if [ ! -f $R/bc/best.json ]; then
  log "BC fine-tune from $CKPT on r1-r5"
  $PY train_bc.py --data ../datasets/sim_v12h --init $CKPT --out $R/bc --device cuda --amp --steps 10000 \
      --lr 5e-5 --batch 256 --sources plant_snu --snu-buses 0 --eval-every 5000 \
      --dagger $S/dagger_r1.pt $S/dagger_r2.pt $S/dagger_r3.pt $G/dagger_r4.pt $R/dagger_r5.pt --dagger-frac 0.5 \
      2>&1 | grep --line-buffered -v loaded > $R/bc.log
  rm -f $R/bc/best.pt
  $PY pick_bc.py $R ../datasets/sim_v12h 5000,10000 2>&1 | grep --line-buffered -v loaded >> $R/bc.log
fi
log "BC picked: $(grep -E '^bc |best BC' $R/bc.log | tr '\n' ' ')"
cd ..
RUN=sim_v13i DATA=../datasets/sim_v12h SKIP_BC=1 BC_PICK=1 UNIT_MEM=44G \
  RL_ARGS="--window-stride 40 --sources snu --eval-range-only --task-bonus 0 --guide 0.03 --guide-min 0.03 --guide-gpu --guide-every 1 --guide-sig-a 0.1 --collision-scale 1.5 --kl0 0.1 --kl-decay 300 --kl-min 0.05 --drop-tokens ../runs/analysis_1207/expert_fail_train.json $STAY" \
  ./tools/run_v9.sh
