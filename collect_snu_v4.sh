#!/bin/bash
# SNU recollection snu_v4 (2026-12-01): SNU sampling planner expert (carla_garage/sampling_agent.py) on vehicle.snu.zoox
# through the deploy chain, cruising at 20 km/h under a fixed 30 km/h limit (user / team decision 12-01; no speed
# randomisation on the SNU map), map v3.3, snu_v3 traffic
# + the eval scenario families as events (oncoming over the centre line, lead stop / crawl, bus A/B/D, junction cross,
# crosswalk / jaywalk walker profiles), also at the real stops / crosswalks.
# Usage: ./collect_snu_v4.sh <routes.txt> <out_dir> [n_parallel=2]
set -e
WORK_DIR=$(cd "$(dirname "$0")" && pwd)
export CARLA_ROOT=$(realpath "${SNU_CARLA:-$WORK_DIR/../snu_upper_eng_v3.3}")
export PATH=${SNU_PY_ENV:-$HOME/miniconda3/envs/plant2_016}/bin:$PATH
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6     # libcarla of the 0.9.16 wheel vs conda's libstdc++
export AGENT=$WORK_DIR/carla_garage/sampling_agent.py SAMPLING_CHAIN=deploy EGO_BLUEPRINT=vehicle.snu.zoox
export SAMPLING_V_NOM=5.56 SPEED_LIMIT_MODE=random SPEED_LIMIT_P30=1.0   # cruise 20 km/h, limit always 30 (user, 12-01)
export SNU_EVENTS=1 WALKER_EVAL=1 WALKER_FREEZE_P=0.15        # snu_taxi_eval variant families (snu_events.py, background_walkers.py)
export BG_BUS_FRAC=0,0.67 BG_SPEED=0.3,1.2 BG_SPAWN_DIST=10,30 PARKED_OCC=0,0.9 BG_STUCK_S=10   # 10 (was 20): fewer windows idling behind a stuck bus
exec "$WORK_DIR/collect_many.sh" "$1" "$2" "${3:-2}"
