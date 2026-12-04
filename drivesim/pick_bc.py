"""Pick the BC checkpoint RL starts from: SNU eval mean (log replay + reactive, chain on, train_rl's split) over
<run>/bc/bc_0{40..60}000.pt; writes <run>/bc/best.pt (symlink) and best.json. The last BC step is often not the best
on the SNU windows (sim_v10: 40k 0.437 vs 60k 0.371).
Usage: pick_bc.py <run dir> <data> [steps, default 40000,45000,50000,55000,60000]"""
import json
import os
import sys

import plantsim as P
from minisim import SimConfig
from minisim.data import load_subset

run, data = sys.argv[1], sys.argv[2]
steps = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "40000,45000,50000,55000,60000").split(",")]
cfg = SimConfig()
toks = P.select_tokens(data, "plant_snu", 0)
tr, va = P.route_split(toks)
bank = load_subset(data, [toks[i] for i in va], cfg, device="cuda")
P.use_ego_size(bank)
ids = [i for i in P.moving_ids(bank, list(range(len(bank.tokens)))) if P.is_snu(bank.tokens[i])]
res = {}
for st in steps:
    ck = os.path.join(run, "bc", f"bc_{st:06d}.pt")
    if not os.path.exists(ck):
        continue
    actor = P.make_actor("cuda", ck)
    s = [P.evaluate(actor, bank, cfg, ids, project=True, reactive=r, chain=True)["strict"] for r in (False, True)]   # strict success (12-04), was score
    res[st] = sum(s) / 2
    print(f"bc {st}: SNU replay {s[0]:.3f} reactive {s[1]:.3f} mean {res[st]:.3f}", flush=True)
best = max(res, key=res.get)
dst = os.path.join(run, "bc", "best.pt")
if os.path.lexists(dst):
    os.remove(dst)
os.symlink(f"bc_{best:06d}.pt", dst)
json.dump({"best_step": best, "snu_mean": res}, open(os.path.join(run, "bc", "best.json"), "w"))
print(f"best BC {best} -> {dst}", flush=True)
