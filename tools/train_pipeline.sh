#!/usr/bin/env bash
# The training recipe of the final policy (checkpoints/sim_v13h/sim_v13h_rl_00300.pt), stage by stage, with the
# arguments stored in each checkpoint of the original lineage. Each stage is skipped when its output exists, so the
# script resumes after a stop. Outputs: runs/<RUN>/<stage>/ (default RUN=train).
#
#   tools/train_pipeline.sh                      all stages on datasets/sim_v12h (tools/build_dataset.sh), one GPU
#   STAGES="bc bc_go" tools/train_pipeline.sh    only these stages (their inputs must exist)
#   QUICK=1 tools/train_pipeline.sh              every stage for a few steps on the shipped sample windows, CPU,
#                                                ~45 min: checks the pipeline runs, trains nothing useful
#
# Stages (time on one RTX 3090 Ti), with the report's stage table row they end in:
#   bc        BC 60k steps from the PlanT-Flow encoder (checkpoints/init), picked by closed-loop SNU strict   ~2 h
#   bc_go     + go channel (3-dim action), BC 15k                                                            ~30 min
#   dagger    DAgger rounds 1-3: the policy drives minisim, the GPU planner port labels (a, kappa, go);
#             BC fine-tune after rounds 1 and 2 (dg2 bc_005000 = "BC + go signal + DAgger", 0.662)          ~3 h
#   filter    hard training scenes the planner itself fails (left out of RL and later DAgger)              ~20 min
#   rl_pre    RL with the expert guide from dg2, 150 iterations: only the policy that drives DAgger round 4
#             (in the original lineage that was sim_v13f rl_00150, an RL run from an earlier BC)             ~2 h
#   rl_guide  DAgger round 4 + BC 20k on rounds 1-4, then RL with guide and BC-KL, 50 iterations
#             (= sim_v13g rl_00050, "+ RL with guide", 0.703)                                                ~2.5 h
#   overtake  DAgger round 5 with 8x stopped-for-good leads + BC 10k on rounds 1-5, RL with guide, 50 iterations
#             (= sim_v13i rl_00050, "+ overtaking", 0.691)                                                    ~2.5 h
#   final     RL without guide and KL, 300 iterations from overtake (= sim_v13h rl_00300, final, 0.712)     ~2 h
# Evaluate any checkpoint like tools/repro/reproduce.sh does (drivesim/eval_compare.py ... --chain on --eval-range-only).
# RL is stochastic: a rerun lands near, not exactly on, the report's values; pick checkpoints by closed-loop strict
# success (drivesim/rl_early_stop.py), not by loss.
# Needs tools/get_planner.sh (DAgger labels, the expert guide, the filter). Env: RUN, DATA, DEVICE (cuda), PY (python).
set -eo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
PY=${PY:-python}
RUN=${RUN:-train}
STAGES=${STAGES:-bc bc_go dagger filter rl_pre rl_guide overtake final}
[ -z "$SAMPLING_PLANNER_ROOT" ] && [ -d third_party/snu_taxi/snu_taxi_sampling_planner ] && export SAMPLING_PLANNER_ROOT=$ROOT/third_party/snu_taxi
if [ -n "$QUICK" ]; then                       # smoke sizes
  DATA=${DATA:-$ROOT/datasets/sim_v12h_quick}; DEVICE=${DEVICE:-cpu}; RUN=${RUN/#train/quick}
  if [ ! -d "$DATA" ]; then     # the shipped 1,500 training windows + 200 held-out windows (git LFS, data/repro)
    mkdir -p datasets "$DATA"
    for t in train_sample eval_windows; do tar -xf data/repro/sim_v12h_$t.tar -C datasets; done
    (cd "$DATA" && set +o pipefail && ln -s ../sim_v12h_train_sample/*.npz . \
       && ls ../sim_v12h_eval | grep -v + | head -200 | sed "s|^|../sim_v12h_eval/|" | xargs ln -s -t .)
  fi
  BC_N=(--eval-every 10 --eval-num 16); BC60=20; BC15=20; BC10=20; BC20=20; PICK60=10,20; PICK10=10,20; PICK20=10,20
  DG=(--envs 8 --episodes 8 --max-windows 64); RLN=(--envs 8 --rollouts 4 --eval-every 1 --eval-num 8)
  IT150=2; IT50=2; IT300=2; FILT=(--max-windows 32)
else
  DATA=${DATA:-$ROOT/datasets/sim_v12h}; DEVICE=${DEVICE:-cuda}
  BC_N=(--amp --eval-every 5000); BC60=60000; BC15=15000; BC10=10000; BC20=20000
  PICK60=40000,45000,50000,55000,60000; PICK10=5000,10000; PICK20=5000,10000,15000,20000
  DG=(--envs 512 --episodes 6000 --max-windows 12000); RLN=(--envs 512 --rollouts 32)
  IT150=150; IT50=50; IT300=300; FILT=()
fi
R=$ROOT/runs/$RUN; mkdir -p "$R"; L=$R/pipeline.log
log() { echo "$(date '+%F %T') $*" | tee -a "$L"; }
has() { [[ " $STAGES " == *" $1 "* ]]; }
cd drivesim
BC=( $PY train_bc.py --data "$DATA" --device "$DEVICE" --batch 256 --sources plant_snu --snu-buses 0 "${BC_N[@]}" )
DAG=( $PY dagger_minisim.py --data "$DATA" --device "$DEVICE" "${DG[@]}" )
DROP=$R/filter/expert_fail_train.json
STAY=(--brake-cand 0.25 --brake-stay 0.8 --brake-crawl 0.2)
RL_COMMON=( --window-stride 40 --sources snu --eval-range-only --task-bonus 0 --collision-scale 1.5 --drop-tokens "$DROP" )
GUIDE=( --guide 0.03 --guide-min 0.03 --guide-gpu --guide-every 1 --guide-sig-a 0.1 --kl0 0.1 --kl-decay 300 --kl-min 0.05 )
rl() {   # rl <out> <init> <iters> [args...]
  local out=$1 init=$2 it=$3; shift 3
  [ -f "$out/rl_$(printf %05d "$it").pt" ] && return
  mkdir -p "$(dirname "$out")"
  $PY train_rl.py --data "$DATA" --init "$init" --out "$out" --device "$DEVICE" "${RLN[@]}" --iters "$it" \
      --snu-buses 0 "${RL_COMMON[@]}" "$@" 2>&1 | grep --line-buffered -v loaded >> "$out.log"
}
bcft() { # bcft <run dir> <init> <steps> <picks> <dagger frac> <dagger files...>
  local d=$1 init=$2 st=$3 picks=$4 fr=$5; shift 5
  [ -e "$d/bc/best.pt" ] && return
  "${BC[@]}" --init "$init" --out "$d/bc" --steps "$st" --lr 5e-5 --dagger "$@" --dagger-frac "$fr" 2>&1 | grep --line-buffered -v loaded >> "$d/bc.log"
  $PY pick_bc.py "$d" "$DATA" "$picks" 2>&1 | grep --line-buffered -v loaded >> "$d/bc.log"
}
dag() {  # dag <out .pt> <policy> <beta> <seed> [args...]
  [ -f "$1" ] || "${DAG[@]}" --out "$1" --policy "$2" --beta "$3" --seed "$4" "${@:5}" > "${1%.pt}.log" 2>&1
}

if has bc; then
  log "bc"; mkdir -p "$R/bc"
  [ -e "$R/bc/bc/best.pt" ] || { "${BC[@]}" --init ../checkpoints/init/plantflow_encoder.ckpt --out "$R/bc/bc" --steps $BC60 --lr 1e-4 \
      2>&1 | grep --line-buffered -v loaded >> "$R/bc/bc.log"; $PY pick_bc.py "$R/bc" "$DATA" $PICK60 >> "$R/bc/bc.log" 2>&1; }
fi
if has bc_go; then
  log "bc_go"; mkdir -p "$R/bc_go"
  [ -e "$R/bc_go/bc/best.pt" ] || { "${BC[@]}" --init "$R/bc/bc/best.pt" --out "$R/bc_go/bc" --steps $BC15 --lr 5e-5 --act-dim 3 \
      2>&1 | grep --line-buffered -v loaded >> "$R/bc_go/bc.log"; ln -sfn "bc_$(printf %06d $BC15).pt" "$R/bc_go/bc/best.pt"; }
fi
if has dagger; then
  log "dagger"; G=$R/dagger; mkdir -p "$G/dg1" "$G/dg2"
  dag "$G/dagger_r1.pt" "$R/bc_go/bc/best.pt" 0.3 1
  bcft "$G/dg1" "$R/bc_go/bc/best.pt" $BC10 $PICK10 0.3 "$G/dagger_r1.pt"
  dag "$G/dagger_r2.pt" "$G/dg1/bc/best.pt" 0.1 2
  [ -e "$G/dg2/bc/bc_005000.pt" ] || [ -e "$G/dg2/bc/best.pt" ] || \
    "${BC[@]}" --init "$G/dg1/bc/best.pt" --out "$G/dg2/bc" --steps $BC10 --lr 5e-5 --dagger "$G/dagger_r1.pt" "$G/dagger_r2.pt" \
      --dagger-frac 0.3 2>&1 | grep --line-buffered -v loaded >> "$G/dg2/bc.log"
  ln -sfn "$(cd "$G/dg2/bc" && ls bc_*.pt | head -1)" "$G/dg2/bc/best.pt"     # the first eval step (5k), as in the report
  dag "$G/dagger_r3.pt" "$G/dg2/bc/best.pt" 0.05 3
fi
if has filter; then
  log "filter"; mkdir -p "$R/filter"
  if [ ! -f "$DROP" ]; then
    $PY eval_by_cat.py --data "$DATA" --ckpt expert --split train --hard-only --modes reactive --device "$DEVICE" "${FILT[@]}" \
        --out "$R/filter/expert_train_hard.json" > "$R/filter/expert_train_hard.log" 2>&1
    $PY -c "import json,sys; e=json.load(open(sys.argv[1]))['episodes']['reactive']; json.dump([t for t, r in e.items() if r['strict'] < 1], open(sys.argv[2], 'w'))" \
        "$R/filter/expert_train_hard.json" "$DROP"
  fi
fi
G=$R/dagger
if has rl_pre; then
  log "rl_pre"; rl "$R/rl_pre/rl" "$G/dg2/bc/best.pt" $IT150 "${GUIDE[@]}"
fi
if has rl_guide; then
  log "rl_guide"; S=$R/rl_guide; mkdir -p "$S"
  dag "$S/dagger_r4.pt" "$R/rl_pre/rl/rl_$(printf %05d $IT150).pt" 0.05 4 --eval-range-only --drop-tokens "$DROP"
  bcft "$S" "$G/dg2/bc/best.pt" $BC20 $PICK20 0.5 "$G/dagger_r1.pt" "$G/dagger_r2.pt" "$G/dagger_r3.pt" "$S/dagger_r4.pt"
  rl "$S/rl" "$S/bc/best.pt" $IT50 "${GUIDE[@]}"
fi
if has overtake; then
  log "overtake"; S=$R/overtake; P=$R/rl_guide/rl/rl_$(printf %05d $IT50).pt; mkdir -p "$S"
  dag "$S/dagger_r5.pt" "$P" 0.05 5 --eval-range-only --drop-tokens "$DROP" "${STAY[@]}"
  bcft "$S" "$P" $BC10 $PICK10 0.5 "$G/dagger_r1.pt" "$G/dagger_r2.pt" "$G/dagger_r3.pt" "$R/rl_guide/dagger_r4.pt" "$S/dagger_r5.pt"
  rl "$S/rl" "$S/bc/best.pt" $IT50 "${GUIDE[@]}" "${STAY[@]}"
fi
if has final; then
  log "final"; P=$R/overtake/rl/rl_$(printf %05d $IT50).pt
  rl "$R/final/rl" "$P" $IT300 --kl0 0 --kl-min 0 --actor-freeze 10 --warmup 10 --critic-init "$P"
  log "done: $R/final/rl/rl_$(printf %05d $IT300).pt"
fi
