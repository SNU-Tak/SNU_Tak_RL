#!/bin/bash
# Parallel local data collection (CPU only, low priority) over a list of route .xml files.
# Usage: ./collect_many.sh <list.txt (one route or batch xml per line)> <out_dir> [n_parallel=4]
#   batched (map loaded once per batch, ~2x faster on Town12/13):
#     python tools/make_batches.py routes.txt <out_dir> && ./collect_many.sh <out_dir>/batches.txt <out_dir>
# Per route: SPEED_LIMIT_MODE=random, walkers drawn from BACKGROUND_WALKERS=0,4,6,8,10,12 and
#            WALKER_CROSS_PROB=0.2,...,0.6 (per route, seeded per route), fresh traffic seed per run.
#            Override any of these by exporting them before the call.
# SNU traffic (ours, off unless exported; "lo,hi" drawn per route): BG_BUS_FRAC (share of background vehicles that are
#            buses), BG_SPEED (per-vehicle target-speed factor), BG_SPAWN_DIST (vehicle gap [m], upstream 15),
#            PARKED_OCC (parked cars on the OpenDRIVE parking lanes), BG_STUCK_S (remove background vehicles still for this
#            long [s]). snu_v3 (2026-11-25): BG_BUS_FRAC=0,0.67 BG_SPEED=0.3,1.2 BG_SPAWN_DIST=10,30 PARKED_OCC=0,0.9
#            BG_STUCK_S=20, walkers 0-12. Pilot 2026-11-25, route 001 at 0.4 / 0.4-1.1 / 15 /
#            0.7: 25 buses + 39 cars + 41 parked, Completed; with 6 walkers the same route timed out (walkers block).
# Progress: <out_dir>/watchdog.log (collect_watchdog.sh) or the "progress" field of <out_dir>/results/*/*.json
# Rerun the same command to retry routes that have no result yet.
# Survive editor/terminal crashes: systemd-run --user --scope --quiet --unit=plant2-collect setsid nohup ./collect_many.sh ...
set -e
LIST=$(realpath "$1"); OUT=$(realpath -m "$2"); JOBS=${3:-4}
WORK_DIR=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"

# Each job (CARLA server + evaluator, normally ~5-10 GB) runs in its own cgroup capped at JOB_MEM: a runaway job is
# OOM-killed alone (and retried in pass 2) instead of taking down the desktop / other sessions' sims.
export OUT JOB_MEM=${JOB_MEM:-12G}

todo() {  # route/batch files not finished yet (progress incomplete). Single routes with an infra failure
          # (crash, agent setup) get their result deleted so --resume retries them; batches resume where they stopped.
  python - "$LIST" "$OUT" <<'EOF'
import json, os, sys
INFRA = ("Failed - Agent couldn't be set up", "Failed - Simulation crashed")
for r in filter(None, map(str.strip, open(sys.argv[1]))):
    f = f"{sys.argv[2]}/results/{os.path.basename(os.path.dirname(r))}/{os.path.basename(r)[:-4]}_result.json"
    try:
        ck = json.load(open(f))["_checkpoint"]; prog, rec = ck["progress"], ck["records"]
        if len(prog) == 2 and prog[1] > 0 and prog[0] >= prog[1]:
            if not (prog[1] == 1 and rec and rec[0]["status"] in INFRA):
                continue
            os.remove(f)
    except (OSError, ValueError, KeyError):
        pass
    print(r)
EOF
}

run_pass() {
  todo > "$OUT/todo.txt"
  echo "$(date '+%F %T') pass $1: $(wc -l < "$OUT/todo.txt") routes to collect" | tee -a "$OUT/collect.log"
  # each parallel slot owns a fixed port block (no collisions between concurrent CARLA servers);
  # PORT_BASE (default 600) separates two collect_many runs on one machine
  xargs -a "$OUT/todo.txt" -P "$JOBS" -I{} --process-slot-var=SLOT sh -c '
    SPEED_LIMIT_MODE=${SPEED_LIMIT_MODE:-random} \
    BACKGROUND_WALKERS=${BACKGROUND_WALKERS:-0,4,6,8,10,12} \
    WALKER_CROSS_PROB=${WALKER_CROSS_PROB:-0.2,0.3,0.4,0.5,0.6} \
    TM_SEED=$(shuf -n1 -i 0-100000) \
    systemd-run --user --scope --quiet -p MemoryMax=$JOB_MEM -p MemorySwapMax=0 \
      nice -n 19 "$0" "$1" $((${PORT_BASE:-600} + SLOT * 10)) "$OUT" > /dev/null 2>&1 || echo "route failed: $1" >> "$OUT/collect.log"
  ' "$WORK_DIR/collect_local.sh" {}
}
run_pass 1
run_pass 2  # retry routes without a result (crashes, port errors)
echo "$(date '+%F %T') done: $(ls "$OUT"/results/*/*.json 2>/dev/null | wc -l) results" | tee -a "$OUT/collect.log"
