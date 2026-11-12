#!/bin/bash
# Memory guard + progress log for a running collect_many.sh (protects other jobs, e.g. Isaac sims, from OOM).
# Pauses the route scheduler (xargs: no NEW routes start; running routes finish) while MemAvailable < LOW GB,
# resumes above HIGH GB. Logs progress every 10 min to <out_dir>/watchdog.log. Exits when collection ends.
# Usage: setsid -f nohup ./collect_watchdog.sh <out_dir> [low=4] [high=10] > /dev/null 2>&1
OUT=$(realpath "$1"); LOW=${2:-4}; HIGH=${3:-10}; LOG="$OUT/watchdog.log"; paused=0; n=0
xargs_pid() { pgrep -f "^xargs -a $OUT/todo.txt" | head -1; }
while pgrep -f "collect_many.sh .*$(basename "$OUT")" > /dev/null; do
  avail=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
  pid=$(xargs_pid)
  if [ -n "$pid" ] && [ "$paused" = 0 ] && [ "$avail" -lt "$LOW" ]; then
    kill -STOP "$pid" && paused=1 && echo "$(date '+%F %T') PAUSE new routes (MemAvailable ${avail} GB)" >> "$LOG"
  elif [ -n "$pid" ] && [ "$paused" = 1 ] && [ "$avail" -ge "$HIGH" ]; then
    kill -CONT "$pid" && paused=0 && echo "$(date '+%F %T') RESUME (MemAvailable ${avail} GB)" >> "$LOG"
  fi
  if [ $((n % 60)) = 0 ]; then
    # one results.json.gz per finished route (single or batched)
    echo "$(date '+%F %T') finished routes: $(find "$OUT/data" -name results.json.gz 2>/dev/null | wc -l), MemAvailable ${avail} GB, load $(cut -d' ' -f1 /proc/loadavg)" >> "$LOG"
  fi
  n=$((n + 1)); sleep 10
done
[ "$paused" = 1 ] && [ -n "$(xargs_pid)" ] && kill -CONT "$(xargs_pid)"
echo "$(date '+%F %T') collection ended, watchdog exit" >> "$LOG"
