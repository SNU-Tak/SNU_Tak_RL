#!/bin/bash
# One command for the learned-policy numbers and GIFs in the final report (SNU-Tak, 2026-12-07):
#   tools/repro/reproduce.sh            (from the repository root, conda env "plant2", one CUDA GPU; ~35 min, ~45 min with the planner)
#
# 1. unpacks the 4,457 held-out campus windows (data/repro/sim_v12h_eval_windows.tar, git LFS) to datasets/sim_v12h_eval
# 2. evaluates every checkpoint of the report's stage table in the simulator (deploy chain on: launch threshold, grades;
#    log replay and reactive traffic; strict = goal reached, no collision, no off-road)  -> results/repro/<name>.json
# 3. evaluates the sampling planner (A0) on the same windows (fetched at its pinned commit by tools/get_planner.sh unless
#    SAMPLING_PLANNER_ROOT points at a folder holding snu_taxi_sampling_planner, snu_taxi_offline_route and snu_taxi_actuation)             -> results/repro/planner.json
# 4. writes the tables (results/repro/tables.md) and the per-category breakdown of the final policy
# 5. renders the qualitative clips: mid-term vs final policy on the same scene (results/repro/gif/*.gif)
# The CARLA eval-set-v2 numbers come from the snu_taxi_eval harness (see REPRODUCE.md); they are not rerun here.
# Env: DEVICE (cuda), SKIP_PLANNER=1, SKIP_GIF=1. Logs: results/repro/<name>.log. Install check first: tools/smoke_test.sh
set -eo pipefail
cd "$(dirname "$0")/../.."
ROOT=$PWD
PY=${PY:-python}
DEVICE=${DEVICE:-cuda}
OUT=$ROOT/results/repro
DATA=$ROOT/datasets/sim_v12h_eval
mkdir -p "$OUT"
if [ ! -d "$DATA" ]; then
  git lfs pull --include "data/repro/*,checkpoints/**" 2>/dev/null || true
  mkdir -p "$ROOT/datasets" && tar -xf data/repro/sim_v12h_eval_windows.tar -C "$ROOT/datasets"
fi
echo "eval windows: $(ls "$DATA" | wc -l)"
fail() { rm -f "$OUT/$1.json"; echo "$1 failed, last lines of $OUT/$1.log:"; tail -15 "$OUT/$1.log"; exit 1; }

cd drivesim
declare -A CK=(
  [midterm]=../checkpoints/midterm/v10d_rl_00550.pt
  [dagger_bc]=../checkpoints/dagger/sim_v13_dagger_r2_bc_005000.pt
  [rl_guide]=../checkpoints/sim_v13g/sim_v13g_rl_00050.pt
  [rl_overtake]=../checkpoints/sim_v13i/sim_v13i_rl_00050.pt
  [final]=../checkpoints/sim_v13h/sim_v13h_rl_00300.pt
)
for name in midterm dagger_bc rl_guide rl_overtake final; do
  [ -s "$OUT/$name.json" ] && continue
  echo "== $name"
  $PY eval_compare.py --code . --ckpt "${CK[$name]}" --data "$DATA" --sources snu --chain on --eval-range-only \
      --device "$DEVICE" 2> "$OUT/$name.log" | grep '^{' > "$OUT/$name.json" || fail "$name"
done
if [ -z "$SKIP_PLANNER" ] && [ -z "$SAMPLING_PLANNER_ROOT" ]; then         # the planner row needs the sampling planner
  [ -d "$ROOT/third_party/snu_taxi/snu_taxi_sampling_planner" ] || "$ROOT/tools/get_planner.sh"
  export SAMPLING_PLANNER_ROOT=$ROOT/third_party/snu_taxi
fi
if [ -z "$SKIP_PLANNER" ] && [ -n "$SAMPLING_PLANNER_ROOT" ] && [ ! -s "$OUT/planner.json" ]; then
  echo "== planner"
  $PY eval_expert.py --data "$DATA" --eval-range-only --batch 512 --device "$DEVICE" 2> "$OUT/planner.log" | grep '^{' > "$OUT/planner.json" || fail planner
fi
if [ ! -s "$OUT/final_by_category.json" ]; then
  echo "== final, per category"
  $PY eval_by_cat.py --data "$DATA" --ckpt "${CK[final]}" --device "$DEVICE" --out "$OUT/final_by_category.json" \
      2>/dev/null | grep -v '^time_steps\|^ *0\.' > "$OUT/final_by_category.txt" || true
fi
$PY ../tools/repro/make_tables.py "$OUT" > "$OUT/tables.md"
cat "$OUT/tables.md"

if [ -z "$SKIP_GIF" ]; then
  echo "== GIF: mid-term vs final, bus pulling out of a stop with walkers (8 random draws, a draw where the mid-term fails)"
  T=snu_eng_upper_focus___Rep0_snu_eng_upper_focus_P07_1_route0_12_05_13_17_10__0640+busgo0.5n0
  $PY render_compare.py --data "$DATA" --ckpt "Mid-term=${CK[midterm]}" --ckpt "Final=${CK[final]}" --reactive \
      --pick fail_first --n 1 --tokens $T $T $T $T $T $T $T $T --dpi 150 --english --gif --device "$DEVICE" \
      --out "$OUT/gif" 2>/dev/null | grep wrote || true
fi
echo "done: $OUT"
