#!/bin/bash
# Pack the files that are too big for git (dataset, checkpoints) into tarballs for Google Drive, with sha256 sums.
# Usage: tools/pack_drive_assets.sh [out_dir (exports/drive)] [bundle ...]   bundles: sim_v3 init sim_v3_ckpt snu_v2 sim_v4_ckpt (default: the first three)
# Then upload <out_dir>/*.tar and put each Drive link into ASSETS.md (the sums are in <out_dir>/SHA256SUMS).
# RL8 (env): the round-8 checkpoint to ship (runs/sim_v3/rl8/last.pt).
set -eo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-exports/drive}; shift || true
BUNDLES=${*:-sim_v3 init sim_v3_ckpt}
mkdir -p "$OUT"
for b in $BUNDLES; do
  case $b in
    sim_v3) files="datasets/sim_v3" ;;
    init) files="runs/PlanTFlow_s1_1016_1354/last.ckpt" ;;
    sim_v3_ckpt) files="runs/sim_v3/bc/last.pt runs/sim_v3/bc.log runs/sim_v3/rl/rl_00900.pt runs/sim_v3/rl/log.jsonl
                        ${RL8:-runs/sim_v3/rl8/last.pt} runs/sim_v3/rl8/log.jsonl runs/sim_v3/videos" ;;
    snu_v2) files="datasets/snu_v2_sim" ;;
    sim_v4_ckpt) files="runs/sim_v4/bc/last.pt runs/sim_v4/bc.log runs/sim_v4/rl/rl_00450.pt runs/sim_v4/rl/log.jsonl
                        runs/sim_v3/rl12/rl_00600.pt runs/sim_v3/rl12/log.jsonl" ;;
    *) echo "unknown bundle $b"; exit 1 ;;
  esac
  echo "packing $b"
  tar -cf "$OUT/plant2_$b.tar" $files
done
(cd "$OUT" && sha256sum plant2_*.tar > SHA256SUMS && ls -lh plant2_*.tar && cat SHA256SUMS)
