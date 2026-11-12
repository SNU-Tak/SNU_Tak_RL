#!/bin/bash
# Watch the sim_v1_rl unit. Exits (one line on stdout) when:
#   - the unit ends (finished or crashed),
#   - the critic diverges (value loss > VLOSS_MAX on 3 consecutive iterations) -> stops the unit,
#   - the policy KL blows up (> KL_MAX on 5 consecutive iterations) -> stops the unit,
#   - the heartbeat deadline passes (MAX_MIN minutes) -> the caller re-arms it.
# Usage: rl_watchdog.sh [log.jsonl] [max minutes]
LOG=${1:?usage: rl_watchdog.sh <log.jsonl> [max_min]}
MAX_MIN=${2:-110}
VLOSS_MAX=${VLOSS_MAX:-1.0}
KL_MAX=${KL_MAX:-1.0}
PY=~/miniconda3/envs/plant2/bin/python
UNIT=${UNIT:-sim_v1_rl}
end=$(( $(date +%s) + MAX_MIN * 60 ))
while [ "$(date +%s)" -lt "$end" ]; do
  if ! systemctl --user is-active -q "$UNIT"; then
    echo "UNIT_ENDED result=$(systemctl --user show -p Result --value "$UNIT") last=$(tail -1 "$LOG" 2>/dev/null | cut -c1-60)"
    exit 0
  fi
  if [ -f "$LOG" ]; then
    verdict=$($PY - "$LOG" "$VLOSS_MAX" "$KL_MAX" <<'EOF'
import json, sys
L = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
vmax, kmax = float(sys.argv[2]), float(sys.argv[3])
v = [d.get("Loss/value_loss", 0) for d in L[-3:]]
k = [d.get("Loss/kl", 0) for d in L[-5:]]
if len(v) == 3 and min(v) > vmax:
    print(f"VALUE_DIVERGED iter {L[-1]['iter']} value_loss {v}")
elif len(k) == 5 and min(k) > kmax:
    print(f"KL_DIVERGED iter {L[-1]['iter']} kl {k}")
EOF
)
    if [ -n "$verdict" ]; then
      systemctl --user stop "$UNIT"
      echo "STOPPED $verdict"
      exit 0
    fi
  fi
  sleep 60
done
echo "HEARTBEAT unit active, last=$(tail -1 "$LOG" 2>/dev/null | cut -c1-60)"
