#!/usr/bin/env bash
# One-shot environment for SNU_Tak_RL: simulator (minisim), BC / DAgger / RL training, the report reproduction.
#   tools/setup_env.sh                    conda env "plant2" (Python 3.10), torch with CUDA 12.4 wheels, then the smoke test
#   CUDA=cu118 tools/setup_env.sh         other CUDA wheels (cu118, cu121, cu124, cpu; cu128 = torch 2.7.1 for RTX 50 series)
#   ENV=myenv tools/setup_env.sh          other env name
#   PY_ONLY=1 tools/setup_env.sh          no conda: install into the active Python 3.10 (venv)
#   NO_SMOKE=1 tools/setup_env.sh         skip the smoke test
# Needs: git-lfs, internet (pip, the BERT config from Hugging Face on first use). CARLA / ROS are NOT installed here
# (only for CARLA data collection and the CARLA eval; see README_PlanT2.md and SNU-Tak/snu_taxi_eval).
set -eo pipefail
cd "$(dirname "$0")/.."
ENV=${ENV:-plant2}
CUDA=${CUDA:-cu124}
if [ -z "$PY_ONLY" ]; then
  command -v conda >/dev/null || { echo "conda not found: install Miniconda, or activate a Python 3.10 venv and use PY_ONLY=1"; exit 1; }
  eval "$(conda shell.bash hook)"
  conda env list | grep -qE "^$ENV[[:space:]]" || conda create -y -n "$ENV" python=3.10
  conda activate "$ENV"
fi
python -c 'import sys; v = sys.version_info[:2]; print("python", sys.version.split()[0]); v == (3, 10) or print("warning: tested with Python 3.10 only")'
python -m pip install --upgrade pip
TORCH="torch==2.6.0 torchvision==0.21.0"; [ "$CUDA" = cu128 ] && TORCH="torch==2.7.1 torchvision==0.22.1"
python -m pip install $TORCH --index-url "https://download.pytorch.org/whl/$CUDA"
python -m pip install -r drivesim/requirements-train.txt
python -m pip install -e third_party/policyflow          # vendored PolicyFlow (EWMA PPO, BC-reference KL, dual clip)
command -v git-lfs >/dev/null || { echo "git-lfs not found (apt install git-lfs), then: git lfs install && git lfs pull"; exit 1; }
git lfs install --local && git lfs pull                  # checkpoints + held-out eval windows (~600 MB)
[ -n "$NO_SMOKE" ] || tools/smoke_test.sh
echo "done. Next: conda activate $ENV && tools/repro/reproduce.sh   (see REPRODUCE.md)"
