#!/usr/bin/env python3
"""Split a scenario directory into training and test sets.

    python minisim/scripts/make_split.py --data data --sizes train=1000,test=300

The split is stratified by scenario type, so the test set has the same mix as the training set,
and it is deterministic given ``--seed``. The data seed is copied into ``split.json`` as well, so
the split names the dataset it belongs to.
"""
import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from minisim.data import scenario_files, write_split   # noqa: E402
from minisim.scenario import load_scenario             # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--sizes", default="train=1000,test=300")
ap.add_argument("--out", default="", help="default: <data>/split.json")
ap.add_argument("--seed", type=int, default=0)
A = ap.parse_args()

sizes = {}
for part in A.sizes.split(","):
    k, v = part.split("=")
    sizes[k.strip()] = int(v)
need = sum(sizes.values())

files = scenario_files(A.data)
if len(files) < need:
    raise SystemExit(f"the split needs {need} scenarios, {A.data} has {len(files)}. "
                     f"Raise --num-per-type (nuPlan) or --counts (synthetic), or use a larger split.")

by_type, datasets = {}, {}
for tok, path in files.items():
    meta = load_scenario(path)["meta"]
    by_type.setdefault(meta.get("scenario_type", "?"), []).append(tok)
    gen = meta.get("generator", "?")
    # identify the dataset, not the scenario: meta["seed"] is this scenario's own RNG seed, so the
    # dataset is named by its generator plus (for synthetic data) the shared token prefix
    if gen == "synth":
        key = f"synth, data seed {meta.get('data_seed') or tok.rsplit('_', 1)[0]}"
    else:
        key = gen
    datasets[key] = datasets.get(key, 0) + 1

# A split that straddles two generated datasets is not a split of anything, and the mixture is
# invisible afterwards -- so say so here rather than let it through.
if len(datasets) > 1:
    top = sorted(datasets.items(), key=lambda kv: -kv[1])[:5]
    listing = "\n".join(f"    {k}: {n} scenarios" for k, n in top)
    more = "" if len(datasets) <= 5 else f"\n    ... and {len(datasets) - 5} more"
    raise SystemExit(
        f"{A.data} holds more than one dataset:\n{listing}{more}\n"
        f"Regenerate with `make_synth.py --out {A.data} --overwrite` so there is only one, "
        f"or point --data at a directory holding a single dataset.")

# the manifest make_synth leaves behind; absent for a dataset made some other way, in which case
# the tokens still name it
manifest = {}
man_path = os.path.join(A.data, "dataset.json")
if os.path.exists(man_path):
    with open(man_path) as f:
        manifest = json.load(f)
    print(f"dataset seed {manifest.get('data_seed')}  ({manifest.get('num_scenarios')} scenarios, "
          f"from dataset.json)")

rng = random.Random(A.seed)
for v in by_type.values():
    v.sort()
    rng.shuffle(v)

# Take each set's share of every type, in proportion to how common that type is. The per-type
# take is capped at what the set still needs: without that cap, rounding can push one set over its
# quota, the surplus is then thrown away, and the other set is left short of scenarios that were
# available all along.
split = {k: [] for k in sizes}
total = sum(len(v) for v in by_type.values())
for name, n in sizes.items():
    for ty, toks in sorted(by_type.items()):
        take = min(round(n * len(toks) / total), len(toks), n - len(split[name]))
        split[name] += [toks.pop() for _ in range(max(0, take))]
# make up any rounding shortfall from whatever is still unassigned
left = [t for v in by_type.values() for t in v]
rng.shuffle(left)
for name, n in sizes.items():
    while len(split[name]) < n and left:
        split[name].append(left.pop())
    split[name].sort()
    if len(split[name]) != n:
        raise SystemExit(f"could only fill {len(split[name])} of {n} for {name!r}")

# Travel the seed with the split: every later command is given --split, so this is the one file
# that is always at hand when a result needs to say which dataset produced it.
split["meta"] = {"data_seed": manifest.get("data_seed"),
                 "dataset": list(datasets)[0],
                 "data_dir": os.path.abspath(A.data),
                 "sizes": sizes,
                 "split_seed": A.seed,
                 "created": time.strftime("%Y-%m-%d %H:%M:%S")}

out = A.out or os.path.join(A.data, "split.json")
write_split(out, split)
print(f"wrote {out}")
for name in sizes:
    types = {}
    for t in split[name]:
        ty = load_scenario(files[t])["meta"].get("scenario_type", "?")
        types[ty] = types.get(ty, 0) + 1
    print(f"  {name}: {len(split[name])}  " + ", ".join(f"{k} {v}" for k, v in sorted(types.items())))
overlap = set(split.get("train", [])) & set(split.get("test", []))
print(f"  overlap: {len(overlap)}")
if overlap:
    raise SystemExit("train and test overlap")
