#!/bin/bash
# Round h (user 12-07): continue from the handed-off RL checkpoint with the expert guide and the BC KL removed, the
# actor frozen for 10 iterations while its critic (from the same checkpoint) adapts to the guide-free reward.
# Everything else as sim_v13g (collisions x1.5, no task bonus, eval-range, expert-failed hard scenes out, campus only).
# Usage: CKPT=../runs/sim_v13g/rl/rl_00050.pt tools/rounds/round_v13h.sh   (CKPT relative to drivesim/)
set -eo pipefail
cd "$(dirname "$0")/../.."
mkdir -p runs/sim_v13h/bc
ln -sfn "$(cd drivesim && readlink -f $CKPT)" runs/sim_v13h/bc/best.pt
RUN=sim_v13h DATA=../datasets/sim_v12h SKIP_BC=1 BC_PICK=1 UNIT_MEM=44G \
  RL_ARGS="--window-stride 40 --sources snu --eval-range-only --task-bonus 0 --collision-scale 1.5 --kl0 0 --kl-min 0 --actor-freeze 10 --warmup 10 --critic-init $CKPT --drop-tokens ../runs/analysis_1207/expert_fail_train.json" \
  ./tools/run_v9.sh
