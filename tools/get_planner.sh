#!/usr/bin/env bash
# The sampling planner (A0) and the pieces it needs, at the commits of the final report, into third_party/snu_taxi
# (git-ignored). Needed for: the planner row of tools/repro/reproduce.sh, DAgger labels, the RL expert guide,
# drivesim/test_sampling_gpu.py and CARLA collection (carla_garage/sampling_agent.py). Elsewhere: SAMPLING_PLANNER_ROOT.
#   tools/get_planner.sh                  (HTTPS; GIT_BASE=git@github.com:SNU-Tak for SSH)
set -eo pipefail
cd "$(dirname "$0")/.."
DST=third_party/snu_taxi
BASE=${GIT_BASE:-https://github.com/SNU-Tak}
mkdir -p "$DST"
while read -r repo commit; do
  [ -d "$DST/$repo/.git" ] || git clone -q "$BASE/$repo.git" "$DST/$repo"
  git -C "$DST/$repo" fetch -q origin && git -C "$DST/$repo" checkout -q "$commit"
  echo "$repo @ $(git -C "$DST/$repo" rev-parse --short HEAD)"
done <<'PINS'
snu_taxi_sampling_planner d09c0b4
snu_taxi_actuation 2c82415
snu_taxi_offline_route c0ea72c
snu_taxi_eval df8ff4e
PINS
