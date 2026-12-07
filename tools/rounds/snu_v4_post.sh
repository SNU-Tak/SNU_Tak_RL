#!/bin/bash
# After the snu_v4 collection (snu_v4_chain.sh writes "full done"): CPU-only data prep for the v9 round.
#   snu_v4 -> snu_v4_sim (minisim windows) -> sim_v9 (PlanT sim_v3 windows of sim_v8 + snu_v4_sim, symlinks)
#   -> sim_v9h (+ hard scenes). Training (GPU) is started separately: DATA=../datasets/sim_v9h ./run_sim_pipeline.sh sim_v9
set -e
# (12-02: an older sim_v9h built from sim_v8 existed and was kept by the [ -d ] guard; it is now sim_v9h_from_v8)
cd "$(dirname "$0")/../.."
D=datasets
until grep -q "full done" $D/snu_v4_chain.log 2>/dev/null; do sleep 300; done
export CUDA_VISIBLE_DEVICES=
PY=$HOME/miniconda3/envs/plant2/bin/python
cd drivesim
[ -d ../$D/snu_v4_sim ] || $PY minisim/scripts/extract_carla.py --data ../$D/snu_v4/data --out ../$D/snu_v4_sim \
    --workers 8 --contact-shrink 0.3
if [ ! -d ../$D/sim_v9 ]; then
  mkdir ../$D/sim_v9.tmp
  find ../$D/sim_v8 -maxdepth 1 -type l ! -name 'snu_eng*' -exec cp -P {} ../$D/sim_v9.tmp/ \;
  for f in ../$D/snu_v4_sim/*.npz; do ln -s ../snu_v4_sim/$(basename "$f") ../$D/sim_v9.tmp/; done
  mv ../$D/sim_v9.tmp ../$D/sim_v9
fi
[ -d ../$D/sim_v9h ] || $PY minisim/scripts/make_hard_scenes.py --data ../$D/sim_v9 --out ../$D/sim_v9h --workers 8
echo "$(date '+%F %T') sim_v9h ready: $(ls ../$D/sim_v9h | wc -l) windows ($(ls ../$D/snu_v4_sim | wc -l) snu_v4)" \
    >> ../$D/snu_v4_chain.log
