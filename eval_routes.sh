#!/bin/bash
# Closed-loop eval of one checkpoint on every route .xml under a folder, N routes in parallel, then a score summary.
# Usage: ./eval_routes.sh <checkpoint.ckpt> [routes_dir] [n_parallel] [out_dir]
#   default routes: leaderboard/data/longest6_split (36 routes, Town01-06), 4 parallel
#   rerun with the same out_dir to resume (finished routes are skipped by the evaluator)
set -e
WORK_DIR=$(cd "$(dirname "$0")" && pwd)
CKPT=$(realpath "$1"); ROUTES=${2:-$WORK_DIR/leaderboard/data/longest6_split}; JOBS=${3:-4}
OUT=$(realpath -m "${4:-$(dirname "$CKPT")/eval_$(basename "$ROUTES")}")
mkdir -p "$OUT"
echo "eval $CKPT on $ROUTES ($JOBS parallel) -> $OUT"

# each route gets its own port block (offset = 5 * index) so parallel CARLA servers never collide
# sh -c args: $0=eval_local.sh $1=ckpt $2=out, then xargs appends $3=index $4=route (per-route log: $OUT/<route>.log)
run_routes() {  # stdin: route paths; $1: port offset base
  nl -v "$1" | xargs -P "$JOBS" -L1 sh -c \
    '"$0" "$4" "$1" $(($3 * 5)) "$2" > /dev/null 2>&1 || echo "route failed: $4"' \
    "$WORK_DIR/eval_local.sh" "$CKPT" "$OUT" || true
}
no_result() {  # routes with no usable result: json missing/empty (TM port bind error) or infra failure (GPU OOM)
  for r in $(find "$ROUTES" -name '*.xml' | sort); do
    python -c "import json,sys; r=json.load(open(sys.argv[1]))['_checkpoint']['records']
sys.exit(0 if r and r[0]['status'] not in ('Failed - Agent couldn\'t be set up', 'Failed - Simulation crashed') else 1)" \
      "$OUT/$(basename "$r" .xml).json" 2>/dev/null || echo "$r"
  done
}
find "$ROUTES" -name '*.xml' | sort | run_routes 1
RETRY=$(no_result)
# ponytail: one retry pass on fresh ports; routes that still fail are only reported in status/route count
if [ -n "$RETRY" ]; then
  echo "retrying $(echo "$RETRY" | wc -l) route(s) without a result"
  for r in $RETRY; do rm -f "$OUT/$(basename "$r" .xml).json"; done  # else --resume skips the failed record
  echo "$RETRY" | run_routes 70
fi

python - "$OUT" <<'PY'
import json, glob, sys, collections
recs = []
for f in sorted(glob.glob(f"{sys.argv[1]}/*.json")):
    try:
        recs += json.load(open(f))["_checkpoint"]["records"]
    except (KeyError, json.JSONDecodeError):
        pass
if not recs:
    sys.exit("no results found")
mean = lambda k: sum(r["scores"][k] for r in recs) / len(recs)
summary = {"routes": len(recs), "driving_score": mean("score_composed"), "route_completion": mean("score_route"),
           "infraction_score": mean("score_penalty"), "status": dict(collections.Counter(r["status"] for r in recs))}
json.dump(summary, open(f"{sys.argv[1]}/summary.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
PY
