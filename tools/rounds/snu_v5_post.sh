#!/bin/bash
# Data prep for the snu_v5 round (user 12-04), CPU only. Windows every 5 s (--stride 20, was 40) for every source:
#   PlanT 2.0 HF -> plant_s20,  snu_v4 -> snu_v4_s20  (start at once)
#   snu_v5 passes (after units plant2-snu-v5-p1 / plant2-snu-v5-focus end) -> snu_v5_s20
#   sim_v12 = symlinks of the three (walkers_v1 not used, as before), sim_v12h = + hard scenes (make_hard_scenes.py)
# Flags as the earlier extractions: PlanT default (sim_v3), SNU --contact-shrink 0.3 (snu_v4_sim).
# Progress / done line: datasets/snu_v5_chain.log ("sim_v12h ready"). Training (GPU) is started separately.
set -e
cd "$(dirname "$0")/../.."
D=datasets; LOG=$PWD/$D/snu_v5_chain.log
log() { echo "$(date '+%F %T') $*" >> $LOG; }
export CUDA_VISIBLE_DEVICES=
PY=$HOME/miniconda3/envs/plant2/bin/python
cd drivesim
X="minisim/scripts/extract_carla.py --stride 20 --workers ${WORKERS:-6}"
[ -d ../$D/plant_s20 ] || { $PY $X --data ../$D/PlanT_2_dataset/data --out ../$D/plant_s20.tmp && mv ../$D/plant_s20.tmp ../$D/plant_s20; log "plant_s20: $(ls ../$D/plant_s20 | wc -l)"; }
[ -d ../$D/snu_v4_s20 ] || { $PY $X --contact-shrink 0.3 --data ../$D/snu_v4/data --out ../$D/snu_v4_s20.tmp && mv ../$D/snu_v4_s20.tmp ../$D/snu_v4_s20; log "snu_v4_s20: $(ls ../$D/snu_v4_s20 | wc -l)"; }
while systemctl --user is-active -q plant2-snu-v5-p1 || systemctl --user is-active -q plant2-snu-v5-focus; do sleep 300; done
log "snu_v5 collection ended: $(ls ../$D/snu_v5/*/results/*/*.json 2>/dev/null | wc -l) route results"
if [ ! -d ../$D/snu_v5_s20 ]; then
  for p in ../$D/snu_v5/pass*; do $PY $X --contact-shrink 0.3 --data $p/data --out ../$D/snu_v5_s20.tmp; done
  mv ../$D/snu_v5_s20.tmp ../$D/snu_v5_s20; log "snu_v5_s20: $(ls ../$D/snu_v5_s20 | wc -l)"
fi
if [ ! -d ../$D/sim_v12 ]; then
  mkdir ../$D/sim_v12.tmp
  for s in plant_s20 snu_v4_s20 snu_v5_s20; do for f in ../$D/$s/*.npz; do ln -s ../$s/$(basename "$f") ../$D/sim_v12.tmp/; done; done
  mv ../$D/sim_v12.tmp ../$D/sim_v12
fi
[ -d ../$D/sim_v12h ] || $PY minisim/scripts/make_hard_scenes.py --data ../$D/sim_v12 --out ../$D/sim_v12h --workers ${WORKERS:-6}
log "sim_v12h ready: $(ls ../$D/sim_v12h | wc -l) windows"
