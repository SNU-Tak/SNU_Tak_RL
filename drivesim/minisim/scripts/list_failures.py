#!/usr/bin/env python3
"""List the scenarios a policy failed, from an evaluate.py result.

    python scripts/list_failures.py --eval $RUNS/eval_a.json --policy bc

Pick one of these tokens for your video: ``render.py --token <token>``. The listing is sorted by
score, so the worst failures come first, and it reports the mix of scenario types among them --
which is usually the quickest clue to *why* a policy fails.
"""
import argparse
import json

ap = argparse.ArgumentParser()
ap.add_argument("--eval", required=True, help="a JSON written by evaluate.py")
ap.add_argument("--policy", required=True, help="which policy in that file, e.g. bc")
ap.add_argument("--reset-every", type=int, default=0, help="which k to look at (default closed loop)")
ap.add_argument("--limit", type=int, default=0, help="print at most N (0: all)")
ap.add_argument("--type", default="", help="only this scenario type")
ap.add_argument("--clean", action="store_true", help="list the scenarios it got right instead")
A = ap.parse_args()

with open(A.eval) as f:
    ev = json.load(f)
if A.policy not in ev["policies"]:
    raise SystemExit(f"{A.policy!r} is not in {A.eval}; it has: {', '.join(ev['policies'])}")
k = str(A.reset_every)
if k not in ev["policies"][A.policy]["k"]:
    have = ", ".join(ev["policies"][A.policy]["k"])
    raise SystemExit(f"k={k} was not evaluated in {A.eval}; it has k = {have}")

per = ev["policies"][A.policy]["k"][k]["per_scenario"]
toks = ev["tokens"]
types = ev.get("scenario_types", ["?"] * len(toks))
rows = []
for i, tok in enumerate(toks):
    bad = per["at_fault"][i] > 0 or per["offroad"][i] > 0
    if bad == (not A.clean) and (not A.type or types[i] == A.type):
        rows.append((per["score"][i], tok, types[i], per["at_fault"][i], per["offroad"][i],
                     per["collision"][i], per["length"][i], per["ade"][i]))
rows.sort()

what = "clean" if A.clean else "failures"
print(f"{A.policy}: {len(rows)} {what} out of {len(toks)} scenarios "
      f"({'closed loop' if k == '0' else f'reset every {k} steps'})")
mix = {}
for r in rows:
    mix[r[2]] = mix.get(r[2], 0) + 1
if mix:
    print("  by type: " + ", ".join(f"{t} {n}" for t, n in sorted(mix.items(), key=lambda kv: -kv[1])))
print()
# the token column follows the data: a long seed makes tokens longer than any fixed width
w = max(12, max((len(r[1]) for r in rows), default=12)) + 2
head = ("token".ljust(w) + "type".ljust(10) + "score".rjust(8) + "at-fault".rjust(10)
        + "off-road".rjust(10) + "ended".rjust(9) + "ADE [m]".rjust(10))
print(head)
print("-" * len(head))
for score, tok, ty, af, off, coll, length, ade in (rows[:A.limit] if A.limit else rows):
    print(tok.ljust(w) + ty.ljust(10) + f"{score:.3f}".rjust(8)
          + ("yes" if af else "no").rjust(10) + ("yes" if off else "no").rjust(10)
          + f"{length * 0.1:.1f}s".rjust(9) + f"{ade:.2f}".rjust(10))
if A.limit and len(rows) > A.limit:
    print(f"... {len(rows) - A.limit} more")
