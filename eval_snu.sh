#!/bin/bash
# Closed-loop eval of one checkpoint on the SNU validation routes (leaderboard/data/snu_eng_upper_drive, 6 routes) with
# the SNU CARLA build (snu_upper_eng_v2: same OpenDRIVE as v1, + campus buses, visual map fixes).
# Usage: ./eval_snu.sh <checkpoint.ckpt> [n_parallel=3] [out_dir]
# Env: SNU_CARLA (../snu_upper_eng_v2), SNU_PY_ENV (~/miniconda3/envs/plant2_016: the 0.9.15 client core-dumps on this build)
set -e
WORK_DIR=$(cd "$(dirname "$0")" && pwd)
export CARLA_ROOT=$(realpath "${SNU_CARLA:-$WORK_DIR/../snu_upper_eng_v2}")
export PATH=${SNU_PY_ENV:-$HOME/miniconda3/envs/plant2_016}/bin:$PATH
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6     # libcarla of the 0.9.16 wheel vs conda's libstdc++
exec "$WORK_DIR/eval_routes.sh" "$1" "$WORK_DIR/leaderboard/data/snu_eng_upper_drive" "${2:-3}" "${3:-}"
