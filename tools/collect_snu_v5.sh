#!/bin/bash
# snu_v5 (2026-12-04, user: collect a lot more CARLA expert data, eval-like hard scenes first): the snu_v4 setup
# (sampling planner expert through the deploy chain, cruise 20 km/h, limit 30, map v3.3, eval event families) with
#   - denser parked rows on the parking lanes: PARKED_OCC 0.5-1.0 (v4 0-0.9); the CARLA eval lines narrow lanes with
#     parked cars 1.3-1.8 m from the ego, which v4 windows rarely had (2 % with >= 3 static cars within 4 m)
#   - more lead-stop / bus events: SNU_EVENT_W onc,lead,bus,jct = 1,1.6,1.6,1.2 (v4 1,1.2,1,1)
# Expert = snu_taxi_sampling_planner main (d09c0b4, PR #2: ped_commit_decel 6 m/s^2; 12-04 restart, the first hour
# with 3 m/s^2 moved to /home/ym/carla_data/snu_v5_old_ped3).
# Each pass re-drives the 254 training routes with fresh seeds (traffic, events, walkers, parked occupancy).
# Usage: tools/collect_snu_v5.sh <pass tag> [n_parallel=2] [routes.txt]   (PORT_BASE to run two at once, e.g. 700)
#   routes: default the 254 training routes; datasets/snu_focus_routes.txt = make_focus_routes.py (eval stretches)
# Output: $SNU_V5_ROOT/pass<k> (default /home/ym/carla_data/snu_v5, root disk; the data disk is ~90 % full)
set -e
cd "$(dirname "$0")/.."
WORK_DIR=$PWD
ROOT=${SNU_V5_ROOT:-/home/ym/carla_data/snu_v5}
export CARLA_ROOT=$(realpath "${SNU_CARLA:-$WORK_DIR/../snu_upper_eng_v3.3}")
export PATH=${SNU_PY_ENV:-$HOME/miniconda3/envs/plant2_016}/bin:$PATH
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
export AGENT=$WORK_DIR/carla_garage/sampling_agent.py SAMPLING_CHAIN=deploy EGO_BLUEPRINT=vehicle.snu.zoox
export SAMPLING_V_NOM=5.56 SPEED_LIMIT_MODE=random SPEED_LIMIT_P30=1.0
export SNU_EVENTS=1 SNU_EVENT_W=1,1.6,1.6,1.2 WALKER_EVAL=1 WALKER_FREEZE_P=0.15
export BG_BUS_FRAC=0,0.67 BG_SPEED=0.3,1.2 BG_SPAWN_DIST=10,30 PARKED_OCC=0.5,1.0 BG_STUCK_S=10
mkdir -p "$ROOT"
"$WORK_DIR/collect_many.sh" "${3:-datasets/snu_v2_train_routes.txt}" "$ROOT/pass$1" "${2:-2}"
echo "$(date '+%F %T') snu_v5 pass $1 done" >> "$ROOT/chain.log"
