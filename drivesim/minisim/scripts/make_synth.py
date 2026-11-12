#!/usr/bin/env python3
"""Write the synthetic scenario set used by the demonstration and the lab.

    python minisim/scripts/make_synth.py --out data

Five situations in fixed proportions (follow 400, stop 270, cut-in 220, overtake 210, free 200),
15 s each at 10 Hz. Every scenario is resampled until the logged ego touches nobody and stays on
the drivable area, so ``validate_data.py`` has something it can pass.

Each run is a new dataset: the seed is drawn at random unless ``--seed`` is given. It is written to
``<out>/dataset.json`` and carried in every scenario token, so the dataset a result came from can
always be named afterwards, and ``--seed <that seed>`` regenerates it exactly.
"""
import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from minisim.synth import DEFAULT_COUNTS, TYPES, generate   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True, help="directory to write the .npz scenarios into")
ap.add_argument("--seed", type=int, default=-1,
                help="data seed; the default draws a fresh one, so every run is a new dataset. "
                     "Pass the seed printed below to regenerate that dataset exactly.")
ap.add_argument("--counts", default="", help="override, e.g. follow=40,stop=27,cutin=22,"
                                             "overtake=21,free=20")
ap.add_argument("--prefix", default="", help="token prefix (default: synth_s<seed>)")
ap.add_argument("--overwrite", action="store_true",
                help="replace scenarios already in --out instead of refusing")
ap.add_argument("--quiet", action="store_true")
A = ap.parse_args()

# Generating into a directory that already holds scenarios would leave two datasets side by side,
# and make_split would then build a split that straddles both. Refuse instead.
existing = sorted(glob.glob(os.path.join(A.out, "*.npz")))
if existing and not A.overwrite:
    raise SystemExit(
        f"{A.out} already holds {len(existing)} scenarios.\n"
        f"Generating again would add a second dataset beside the first, and every later command "
        f"would silently mix them.\n"
        f"Pass --overwrite to replace what is there, or choose an empty --out.")
if existing:
    for p in existing:
        os.remove(p)
    for stale in ("split.json", "dataset.json"):
        # a split over the replaced scenarios means nothing, and the old manifest names a dataset
        # that is no longer here
        if os.path.exists(os.path.join(A.out, stale)):
            os.remove(os.path.join(A.out, stale))
    print(f"replaced {len(existing)} existing scenarios")

counts = dict(DEFAULT_COUNTS)
if A.counts:
    counts = {}
    for part in A.counts.split(","):
        k, v = part.split("=")
        if k.strip() not in TYPES:
            raise SystemExit(f"unknown scenario type {k!r}; known: {', '.join(TYPES)}")
        counts[k.strip()] = int(v)

seed = A.seed if A.seed >= 0 else int.from_bytes(os.urandom(3), "big")
print(f"data seed {seed}" + ("" if A.seed >= 0 else "  (drawn at random)"))

os.makedirs(A.out, exist_ok=True)
prefix = A.prefix or f"synth_s{seed}"
t0 = time.time()
toks = generate(A.out, counts=counts, seed=seed, prefix=prefix, verbose=not A.quiet)
print(f"wrote {len(toks)} scenarios to {A.out} in {time.time() - t0:.1f}s")

# Save the seed beside the scenarios. A random seed exists only in this terminal otherwise, and a
# scrolled-away or closed window would leave the dataset unnameable and unreproducible.
manifest = {"generator": "synth",
            "data_seed": int(seed),
            "seed_source": "given on the command line" if A.seed >= 0 else "drawn at random",
            "num_scenarios": len(toks),
            "counts": counts,
            "token_prefix": prefix,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "regenerate": f"python minisim/scripts/make_synth.py --out {A.out} --seed {seed}"}
with open(os.path.join(A.out, "dataset.json"), "w") as f:
    json.dump(manifest, f, indent=1)
print(f"wrote {os.path.join(A.out, 'dataset.json')}  (the seed, so you can quote it later)")
print("  " + ", ".join(f"{k} {v}" for k, v in counts.items()))
size = sum(os.path.getsize(os.path.join(A.out, t + ".npz")) for t in toks)
print(f"  {size / 1e6:.1f} MB on disk ({size / max(1, len(toks)) / 1e3:.1f} kB per scenario)")
print(f"\nThis dataset is seed {seed}. It is saved in dataset.json, the scenario tokens carry it,")
print(f"and `--seed {seed}` regenerates these {len(toks)} scenarios exactly. Quote it when you hand in:")
print("your numbers are your dataset's, and nobody else's will match them.")
