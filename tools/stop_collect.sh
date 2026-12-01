#!/bin/bash
# Stop a collect_many.sh run completely: <unit> (systemd --user) + the per-route scopes it started (they survive the
# unit: each route runs in its own systemd-run --scope) + their CARLA servers. Matches on process names (pgrep -f on
# these patterns also hits the calling shell's own command line and kills it).
# Usage: tools/stop_collect.sh <unit> [<unit> ...]
for u in "$@"; do systemctl --user stop "$u"; systemctl --user reset-failed "$u" 2>/dev/null; done
ps -eo pid=,args= | awk '($2 ~ /python/ && $3 ~ /leaderboard_evaluator_local\.py$/) || ($2 == "/bin/bash" && $3 ~ /collect_local\.sh$/) || $2 ~ /CarlaUE4-Linux-Shipping$/ {print $1}' | xargs -r kill -9
sleep 2
echo "left: $(ps -eo args= | awk '$1 ~ /CarlaUE4-Linux-Shipping$/ || $2 ~ /leaderboard_evaluator_local\.py$/' | wc -l)"
