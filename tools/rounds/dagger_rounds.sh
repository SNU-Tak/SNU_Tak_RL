#!/bin/bash
# DAgger rounds on sim_v12 (user 12-06: BC + DAgger, then RL). Round k: the current BC drives minisim (expert share
# beta_k), the sampling planner labels (dagger_minisim.py), then BC is fine-tuned from the current BC on the original
# data + every round's samples (train_bc --dagger). Round 1's samples come from unit plant2-dagger-r1 (BC 50k).
# Stops the RL v3 unit before the first BC (GPU). Log: runs/sim_v12/dagger_rounds.log.
set -e
cd "$(dirname "$0")/../../drivesim"
PY=$HOME/miniconda3/envs/plant2/bin/python
R=../runs/sim_v12; L=$R/dagger_rounds.log
log() { echo "$(date '+%F %T') $*" >> $L; }
while systemctl --user is-active -q plant2-dagger-r1; do sleep 60; done
[ -f $R/dagger_r1.pt ] || { log "round 1 samples missing"; exit 1; }
systemctl --user stop plant2-sim-v12-chain plant2-sim-v9 2>/dev/null || true
log "RL v3 stopped for the BC rounds"
POL=$R/bc/best.pt; D="$R/dagger_r1.pt"
BETA=(0 0.3 0.15 0.0)
for k in 1 2 3; do
  if [ $k -gt 1 ] && [ ! -f $R/dagger_r$k.pt ]; then
    log "round $k: collecting with $POL (beta ${BETA[$k]})"
    $PY dagger_minisim.py --data ../datasets/sim_v12h --policy $POL --out $R/dagger_r$k.pt --beta ${BETA[$k]} \
        --episodes ${EPISODES:-4000} --envs 256 --workers 12 --max-windows 12000 --device cuda --seed $k >> $R/dagger_r$k.log 2>&1
  fi
  [ $k -gt 1 ] && D="$D $R/dagger_r$k.pt"
  if [ ! -f $R/bc_d$k/last.pt ]; then
    log "round $k: BC fine-tune from $POL on $D"
    $PY train_bc.py --data ../datasets/sim_v12h --init $POL --out $R/bc_d$k --device cuda --amp --steps ${BC_STEPS:-15000} \
        --batch 256 --sources plant_snu --snu-buses 0 --eval-every 5000 --dagger $D --dagger-frac 0.3 >> $R/bc_d$k.log 2>&1
  fi
  POL=$R/bc_d$k/last.pt
  log "round $k done: $(tail -1 $R/bc_d$k/log.json 2>/dev/null | head -c 0)$(grep -o '"proj": {[^}]*}' $R/bc_d$k.log | tail -1 | head -c 220)"
done
log "DAgger rounds done: final BC $POL"
