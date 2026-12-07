"""Markdown tables of the report from tools/repro/reproduce.sh's JSON outputs (one eval line per file).
    python tools/repro/make_tables.py results/repro > results/repro/tables.md"""
import json
import os
import sys

out = sys.argv[1]
ROWS = [("midterm", "Mid-term (RL550, no go signal)"), ("dagger_bc", "BC + go signal + DAgger"),
        ("rl_guide", "+ RL with guide, DAgger on RL"), ("rl_overtake", "+ overtaking (more stopped leads)"),
        ("final", "**+ RL without guide / KL (final)**"), ("planner", "Sampling planner (A0) in the simulator")]
KEYS = ("strict", "goal", "at_fault", "collision", "offroad")


def load(name):
    p = os.path.join(out, name + ".json")
    if not os.path.exists(p) or not os.path.getsize(p):
        return None
    d = json.loads(open(p).read().strip().splitlines()[-1])
    a, b = d["eval_snu"], d["eval_snu_reactive"]
    return {k: (a[k] + b[k]) / 2 for k in KEYS}, d.get("n", {})


print("| Policy | Strict | Goal | At-fault | Any collision | Off-road |")
print("|---|---|---|---|---|---|")
n = None
for name, label in ROWS:
    r = load(name)
    if r is None:
        print(f"| {label} | (not run) | | | | |")
        continue
    m, n = r
    print(f"| {label} | " + " | ".join(f"{m[k]:.3f}" for k in KEYS) + " |")
print(f"\nSimulator, held-out SNU campus windows within the eval's range ({n}); mean of log-replay and reactive traffic; "
      "strict = goal reached, no collision, no off-road.")
cat = os.path.join(out, "final_by_category.json")
if os.path.exists(cat):
    t = json.load(open(cat))["table"]
    print("\n| Category (final policy) | Windows | Strict | Goal | At-fault | Off-road |\n|---|---|---|---|---|---|")
    for c in sorted(t, key=lambda c: -t[c]["n"]):
        r = t[c]
        print(f"| {c} | {r['n']} | {r['strict']:.3f} | {r['goal']:.3f} | {r['at_fault']:.3f} | {r['offroad']:.3f} |")
