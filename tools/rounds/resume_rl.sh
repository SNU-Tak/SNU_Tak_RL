#!/bin/bash
# Continue an RL run from one of its checkpoints (train_rl --resume: critic, optimizer, iteration count, KL schedule).
# Usage: tools/rounds/resume_rl.sh <run> <ckpt iter> <until iter> [data] [rl args]
#   e.g. tools/resume_rl.sh sim_v10d 500 800 ../datasets/sim_v10h "--intrude-curriculum 200 --pass-weight 3"
# Backs up runs/<run>/rl/log.jsonl, keeps its lines up to <ckpt iter>, then starts tools/run_v9.sh as unit plant2-v9-chain
# (waits for the GPU < 2 GB; the early stop is off until <until iter>). The end is logged as "v9 done (<run>)".
set -e
cd "$(dirname "$0")/../.."
RUN=$1; IT=$2; UNTIL=$3; DATA=${4:-../datasets/sim_v10h}; ARGS=${5:-"--intrude-curriculum 200 --pass-weight 3"}
CK=$(printf "rl_%05d.pt" "$IT")
[ -f "runs/$RUN/rl/$CK" ] || { echo "no runs/$RUN/rl/$CK"; exit 1; }
LOG=runs/$RUN/rl/log.jsonl
cp "$LOG" "$LOG.bak_$(date +%m%d_%H%M)"
python3 -c "import json,sys; L=[l for l in open('$LOG') if json.loads(l)['iter'] <= $IT]; open('$LOG','w').writelines(L); print('log kept to iter', json.loads(L[-1])['iter'])"
echo "$(date '+%F %T') resume $RUN from $CK until iter $UNTIL" >> runs/v9_chain.log
systemctl --user reset-failed plant2-v9-chain plant2-sim-v9 2>/dev/null || true
systemd-run --user --unit plant2-v9-chain -p WorkingDirectory=$PWD --setenv=RUN=$RUN --setenv=DATA=$DATA \
  --setenv=RESUME=$CK --setenv=RL_ITERS=$UNTIL --setenv=ES_MIN=$UNTIL "--setenv=RL_ARGS=$ARGS" tools/run_v9.sh
