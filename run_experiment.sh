#!/bin/bash
# Train (HF PlanT 2.0 dataset, single GPU) -> closed-loop eval of the final checkpoint -> score summary.
# Run inside `conda activate plant2`.
# Usage: ./run_experiment.sh [max_epochs] [extra hydra overrides...]
#   timing test:   ./run_experiment.sh 1          (1 epoch, then eval)
#   full run:      ./run_experiment.sh            (30 epochs, then eval)
#   baseline:      MODEL=PlanT ./run_experiment.sh
#   train only:    EVAL_ROUTES=none ./run_experiment.sh
#   resume crash:  RUN=<runs/ dir name> ./run_experiment.sh 30 resume_path=$PWD/PlanT/checkpoints/last_1.ckpt
# Env: MODEL (PlanTFlow) SEED (1) DS (datasets/PlanT_2_dataset) WANDB_MODE (online)
#      EVAL_ROUTES (bench2drive_unseen_towns:longest6_split, ':'-separated route dirs) EVAL_JOBS (4)
#      SPEED_LIMIT_MODE for eval: map (bucketed, old data) | true (models trained with the new random/true limits)
# Output: runs/<MODEL>_s<SEED>_<date>/{train.log, last.ckpt, epoch=*.ckpt, eval_*/summary.json}
set -eo pipefail
WORK_DIR=$(cd "$(dirname "$0")" && pwd)
MODEL=${MODEL:-PlanTFlow}
export SEED=${SEED:-1}
export DS=${DS:-$WORK_DIR/datasets/PlanT_2_dataset}
EPOCHS=${1:-30}; shift || true
RUN=${RUN:-${MODEL}_s${SEED}_$(date +%m%d_%H%M)}
RUN_DIR=$WORK_DIR/runs/$RUN
export CHECKPOINT_ADDON=$RUN   # unique epoch-checkpoint names per run
mkdir -p "$RUN_DIR"
echo "run: $RUN_DIR"
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader | sed 's/^/GPU before start: /'

# ---- train ----
cd "$WORK_DIR/PlanT"
# use_caching=False: the diskcache would write ~100-150GB of float BEV tensors; uncached loading (~7ms/sample) keeps up
/usr/bin/time -f "train wall time: %E" python lit_train.py model=$MODEL use_caching=False \
  model.training.max_epochs=$EPOCHS "$@" 2>&1 | tee -a "$RUN_DIR/train.log"

# lit_train writes into PlanT/checkpoints (last_<seed>.ckpt is shared by all runs) -> move this run's files
mv "$WORK_DIR/PlanT/checkpoints/last_$SEED.ckpt" "$RUN_DIR/last.ckpt"
mv "$WORK_DIR"/PlanT/checkpoints/*"_${RUN}_$SEED"*.ckpt "$RUN_DIR/" 2>/dev/null || true

# ---- eval ----
# default: Bench2Drive routes on towns never used for training (Town06/07/11/15), then Longest6
EVAL_ROUTES=${EVAL_ROUTES:-$WORK_DIR/leaderboard/data/bench2drive_unseen_towns:$WORK_DIR/leaderboard/data/longest6_split}
[ "$EVAL_ROUTES" = none ] && exit 0
IFS=: read -ra SETS <<< "$EVAL_ROUTES"
for ROUTES in "${SETS[@]}"; do  # each set -> $RUN_DIR/eval_<set name>/summary.json
  /usr/bin/time -f "eval wall time ($(basename "$ROUTES")): %E" "$WORK_DIR/eval_routes.sh" "$RUN_DIR/last.ckpt" "$ROUTES" \
    "${EVAL_JOBS:-4}" 2>&1 | tee -a "$RUN_DIR/eval.log"
done
