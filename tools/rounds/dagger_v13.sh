#!/bin/bash
# DAgger before RL (user 12-06, after sim_v13 RL fell below its BC at iter 50). Start: the go-channel BC
# (runs/sim_v13/bc/best.pt, SNU strict 0.371). Round k: the current BC drives minisim on SNU training windows (expert
# share BETA[k] in 3 s segments), the GPU planner port labels every decision with (a, kappa, go)
# (dagger_minisim.py), BC is fine-tuned from the current BC on the original data + every round's samples, pick_bc
# (chain on, SNU strict) picks the next BC. Rounds go on until the pick gains < MIN_GAIN over the previous best
# (user 12-06: stop DAgger when it plateaus, then RL) or MAX_ROUNDS; then RL from the best pick, campus windows only
# (run_v9.sh, RUN=sim_v13d). Rounds already on disk are reused. Log: runs/sim_v13/dagger.log.
set -eo pipefail
cd "$(dirname "$0")/../../drivesim"
PY=$HOME/miniconda3/envs/plant2/bin/python
R=../runs/sim_v13; L=$R/dagger.log
MIN_GAIN=${MIN_GAIN:-0.02}; MAX_ROUNDS=${MAX_ROUNDS:-6}
log() { echo "$(date '+%F %T') $*" >> $L; }
score() { $PY -c "import json,sys; print(max(json.load(open(sys.argv[1]))['snu_mean'].values()))" $1/bc/best.json; }
POL=$R/bc/best.pt; BEST=$R/bc/best.pt; BEST_S=0.371; D=""
beta() { case $1 in 1) echo 0.3;; 2) echo 0.1;; *) echo 0.05;; esac; }
for k in $(seq 1 $MAX_ROUNDS); do
  if [ ! -f $R/dagger_r$k.pt ]; then
    log "round $k: collecting with $POL (beta $(beta $k))"
    $PY dagger_minisim.py --data ../datasets/sim_v12h --policy $POL --out $R/dagger_r$k.pt --beta $(beta $k) \
        --episodes ${EPISODES:-6000} --envs 512 --max-windows 12000 --device cuda --seed $k > $R/dagger_r$k.log 2>&1
  fi
  D="$D $R/dagger_r$k.pt"
  if [ ! -f $R/dg$k/bc/best.json ]; then
    mkdir -p $R/dg$k; log "round $k: BC fine-tune from $POL on$D"
    $PY train_bc.py --data ../datasets/sim_v12h --init $POL --out $R/dg$k/bc --device cuda --amp --steps ${BC_STEPS:-10000} \
        --lr 5e-5 --batch 256 --sources plant_snu --snu-buses 0 --eval-every 5000 --dagger $D --dagger-frac 0.3 \
        2>&1 | grep --line-buffered -v loaded > $R/dg$k/bc.log
    rm -f $R/dg$k/bc/best.pt
    $PY pick_bc.py $R/dg$k ../datasets/sim_v12h 5000,10000 2>&1 | grep --line-buffered -v loaded >> $R/dg$k/bc.log
  fi
  S=$(score $R/dg$k)
  log "round $k done: SNU strict $S (best so far $BEST_S): $(grep -E '^bc ' $R/dg$k/bc.log | tr '\n' ' ')"
  POL=$R/dg$k/bc/best.pt
  if $PY -c "import sys; sys.exit(0 if float(sys.argv[1]) >= float(sys.argv[2]) + float(sys.argv[3]) else 1)" $S $BEST_S $MIN_GAIN; then
    BEST=$POL; BEST_S=$S
  else
    if $PY -c "import sys; sys.exit(0 if float(sys.argv[1]) > float(sys.argv[2]) else 1)" $S $BEST_S; then BEST=$POL; BEST_S=$S; fi
    log "plateau after round $k (gain < $MIN_GAIN)"
    break
  fi
done
mkdir -p ../runs/sim_v13d/bc
ln -sfn "$(readlink -f $BEST)" ../runs/sim_v13d/bc/best.pt
log "DAgger done: RL from $(readlink -f $BEST) (SNU strict $BEST_S)"
cd ..
RUN=sim_v13d DATA=../datasets/sim_v12h SKIP_BC=1 BC_PICK=1 UNIT_MEM=44G \
  RL_ARGS='--window-stride 40 --sources snu --guide 0.03 --guide-min 0.01 --guide-decay 500 --guide-gpu --guide-every 1' ./tools/run_v9.sh
