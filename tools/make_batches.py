"""Group single-route xml files into multi-route batch files (one town per batch) for collect_many.sh.

One CARLA server + evaluator then runs a whole batch and loads the (large) map once instead of per route.
Duplicate route contents (data/*/<n>_0.xml, <n>_1.xml, ... are identical copies) are collapsed; routes that
already have a finished result in <out_dir> are skipped.
Batch files are named <Town>_b<k>.xml so the evaluator's route ids become <Town>_b<k>_route<i>, which is the
per-route log name dataset.py looks up (qsub_out<Town>_b<k>_route<i>.log, split from the batch log).

  python tools/make_batches.py <routes.txt> <out_dir> [--size 10]   -> <out_dir>/batches/*.xml, <out_dir>/batches.txt
"""
import argparse
import collections
import hashlib
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path


def finished(out, xml_path):
    f = Path(out) / "results" / Path(xml_path).parent.name / (Path(xml_path).stem + "_result.json")
    try:
        prog = json.load(open(f))["_checkpoint"]["progress"]
        return len(prog) == 2 and prog[1] > 0 and prog[0] >= prog[1]
    except (OSError, ValueError, KeyError):
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("routes")
    ap.add_argument("out")
    ap.add_argument("--size", type=int, default=10)
    args = ap.parse_args()

    seen, by_town, n_dup, n_done = set(), collections.defaultdict(list), 0, 0
    for p in filter(None, map(str.strip, open(args.routes))):
        h = hashlib.md5(open(p, "rb").read()).hexdigest()
        if h in seen:
            n_dup += 1
            continue
        seen.add(h)
        if finished(args.out, p):
            n_done += 1
            continue
        route = ET.parse(p).getroot().find("route")
        by_town[route.get("town")].append((Path(p).stem, route))

    bdir = Path(args.out) / "batches"
    bdir.mkdir(parents=True, exist_ok=True)
    batches = []
    for town, routes in sorted(by_town.items()):
        for k in range(0, len(routes), args.size):
            root = ET.Element("routes")
            for stem, route in routes[k:k + args.size]:
                route.set("id", stem)  # unique, traceable to the source xml
                root.append(route)
            f = bdir / f"{town}_b{k // args.size:04d}.xml"
            ET.ElementTree(root).write(f)
            batches.append(str(f.resolve()))
    Path(args.out, "batches.txt").write_text("\n".join(batches) + "\n")
    print(f"{len(seen)} unique routes ({n_dup} duplicate copies dropped, {n_done} already collected) -> "
          f"{len(batches)} batches of <= {args.size}: " + ", ".join(f"{t} {len(r)}" for t, r in sorted(by_town.items())))


if __name__ == "__main__":
    main()
