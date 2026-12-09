#!/usr/bin/env bash
# Training data of the final policy: datasets/sim_v12h (~116k windows of 15 s = 17.7k PlanT 2.0 + 58k SNU campus
# + 40k hard scenes built from them). Stages, in order (STAGES="plant snu windows" = all, the default):
#
#   plant    PlanT 2.0 dataset from Hugging Face (SimonGer/PlanT2_Dataset, PlanT2_DS.zip, 8.8 GB, ~4.9 M files)
#            -> datasets/PlanT_2_dataset/data. Needs ~20 GB and the file count on the disk (check `df -i`).
#   snu      our campus logs: CARLA on the SNU campus map, driven by the sampling planner through the eval's control
#            chain (carla_garage/sampling_agent.py). Needs
#              - the SNU CARLA package snu_upper_eng_v3.3 (CARLA 0.9.16 build with map snu_eng_upper and vehicle.snu.zoox;
#                distributed by the course team, not public) unpacked at SNU_CARLA (default ../snu_upper_eng_v3.3),
#              - a Python 3.10 env with its carla 0.9.16 wheel at SNU_PY_ENV (default ~/miniconda3/envs/plant2_016),
#              - tools/get_planner.sh (the sampling planner).
#            snu_v4: the 254 campus routes once (collect_snu_v4.sh); snu_v5: the same routes again with events, walkers
#            and buses (pass 1), the eval stretches three times (focus1-3) and the bus-stop bays (bay).
#            About 1.5 days on one PC with 2 CARLA servers. -> datasets/snu_v4, datasets/snu_v5/pass*
#   windows  15 s windows every 2 s (drivesim/minisim/scripts/extract_carla.py) and hard scenes
#            (make_hard_scenes.py), CPU, ~1 h with 6 workers -> datasets/sim_v12h
#
# Without CARLA: STAGES="plant windows" builds a PlanT-only set (the SNU part is what the campus policy learns from).
# Env: STAGES, WORKERS (6), N_PAR (CARLA servers in parallel, 2), PY (python).
set -eo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD; D=$ROOT/datasets
STAGES=${STAGES:-plant snu windows}
PY=${PY:-python}
mkdir -p "$D"
has() { [[ " $STAGES " == *" $1 "* ]]; }

if has plant && [ ! -d "$D/PlanT_2_dataset/data" ]; then
  $PY -c "from huggingface_hub import hf_hub_download as h; print(h('SimonGer/PlanT2_Dataset', 'PlanT2_DS.zip', repo_type='dataset', local_dir='$D'))"
  (cd "$D" && unzip -q PlanT2_DS.zip && rm PlanT2_DS.zip)       # -> datasets/PlanT_2_dataset/data/<scenario>/<route>
fi

if has snu; then
  [ -d third_party/snu_taxi/snu_taxi_sampling_planner ] || tools/get_planner.sh
  export SAMPLING_PLANNER_ROOT=${SAMPLING_PLANNER_ROOT:-$ROOT/third_party/snu_taxi}
  ls "$ROOT"/data/snu_eng_upper_train/*.xml > "$D/snu_train_routes.txt"          # 254 campus routes
  [ -d "$D/snu_v4" ] || ./collect_snu_v4.sh "$D/snu_train_routes.txt" "$D/snu_v4" "${N_PAR:-2}"
  export SNU_V5_ROOT=$D/snu_v5
  [ -d "$D/snu_v5/pass1" ] || tools/collect_snu_v5.sh 1 "${N_PAR:-2}" "$D/snu_train_routes.txt"
  for k in 1 2 3; do [ -d "$D/snu_v5/passfocus$k" ] || tools/collect_snu_v5.sh focus$k "${N_PAR:-2}" data/snu_focus_routes.txt; done
  [ -d "$D/snu_v5/passbay" ] || tools/collect_snu_v5.sh bay "${N_PAR:-2}" data/snu_bay_routes.txt
fi

if has windows; then
  cd drivesim
  export CUDA_VISIBLE_DEVICES=
  X="minisim/scripts/extract_carla.py --stride 20 --workers ${WORKERS:-6}"
  [ -d "$D/plant_s20" ] || { $PY $X --data "$D/PlanT_2_dataset/data" --out "$D/plant_s20.tmp" && mv "$D/plant_s20.tmp" "$D/plant_s20"; }
  if [ -d "$D/snu_v4/data" ] && [ ! -d "$D/snu_v4_s20" ]; then
    $PY $X --contact-shrink 0.3 --data "$D/snu_v4/data" --out "$D/snu_v4_s20.tmp" && mv "$D/snu_v4_s20.tmp" "$D/snu_v4_s20"
  fi
  if ls -d "$D"/snu_v5/pass*/data >/dev/null 2>&1 && [ ! -d "$D/snu_v5_s20" ]; then
    for p in "$D"/snu_v5/pass*; do $PY $X --contact-shrink 0.3 --data "$p/data" --out "$D/snu_v5_s20.tmp"; done
    mv "$D/snu_v5_s20.tmp" "$D/snu_v5_s20"
  fi
  if [ ! -d "$D/sim_v12" ]; then                                   # symlinks of every source
    mkdir "$D/sim_v12.tmp"
    for s in plant_s20 snu_v4_s20 snu_v5_s20; do
      [ -d "$D/$s" ] && for f in "$D/$s"/*.npz; do ln -s "../$s/$(basename "$f")" "$D/sim_v12.tmp/"; done
    done
    mv "$D/sim_v12.tmp" "$D/sim_v12"
  fi
  [ -d "$D/sim_v12h" ] || $PY minisim/scripts/make_hard_scenes.py --data "$D/sim_v12" --out "$D/sim_v12h" --workers "${WORKERS:-6}"
  echo "sim_v12h: $(ls "$D/sim_v12h" | wc -l) windows (report: 116,535)"
fi
