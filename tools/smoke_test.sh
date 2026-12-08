#!/usr/bin/env bash
# Install check, CPU only (a few minutes): minisim unit tests, then the final policy on the first 16 windows of each
# held-out eval set (log replay + reactive). Prints one JSON line per set and "smoke test OK".
#   tools/smoke_test.sh                   (repository root, env from tools/setup_env.sh)
set -eo pipefail
cd "$(dirname "$0")/.."
DATA=datasets/sim_v12h_eval
if [ ! -d "$DATA" ]; then
  [ -s data/repro/sim_v12h_eval_windows.tar ] && head -c 100 data/repro/sim_v12h_eval_windows.tar | grep -q "git-lfs" \
    && { echo "data/repro/*.tar is an LFS pointer: run git lfs pull"; exit 1; }
  mkdir -p datasets && tar -xf data/repro/sim_v12h_eval_windows.tar -C datasets
fi
cd drivesim
export CUDA_VISIBLE_DEVICES=""
python -c "import plantsim, policyflow_torch, torch; print('torch', torch.__version__, '| policyflow', policyflow_torch.__file__)"
python -m pytest -q minisim/tests
python eval_compare.py --code . --ckpt ../checkpoints/sim_v13h/sim_v13h_rl_00300.pt --data "../$DATA" --sources snu \
    --chain on --eval-range-only --limit-eval 16 --device cpu 2> /tmp/plant2_smoke.log | grep '^{' \
  || { echo "eval failed, see /tmp/plant2_smoke.log:"; tail -20 /tmp/plant2_smoke.log; exit 1; }
echo "smoke test OK"
