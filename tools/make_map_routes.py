"""Plain driving routes (no scenarios) on the CURRENT map of a running server, for a general-driving benchmark.

Start/end = spawn points; the road path is traced with GlobalRoutePlanner and written every `--spacing` m, never
within `--junction_margin` m of a junction and never at the raw spawn points (nearby junction / other lanes made the
evaluator snap a point to another lane: detour loops / no path). Each route is re-traced exactly like the evaluator
does (GRP between consecutive points, from the rounded values written to the xml) and dropped if that fails or runs
>10 % longer. Routes are picked greedily to cover as many road lanes as possible.

  python tools/make_map_routes.py --port 2000 --out leaderboard/data/snu_eng_upper_drive --n 12
"""
import argparse
import itertools
import xml.etree.ElementTree as ET
from pathlib import Path

import carla
import networkx as nx
import numpy as np
from agents.navigation.global_route_planner import GlobalRoutePlanner

WEATHER = dict(cloudiness="5.0", precipitation="0.0", precipitation_deposits="0.0", wetness="0.0",
               wind_intensity="10.0", sun_azimuth_angle="-1.0", sun_altitude_angle="45.0", fog_density="2.0")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--min_len", type=float, default=300.0)
    ap.add_argument("--max_len", type=float, default=1000.0)
    ap.add_argument("--spacing", type=float, default=30.0)
    ap.add_argument("--junction_margin", type=float, default=10.0)
    ap.add_argument("--past_coverage", action="store_true",
                    help="keep adding routes once every lane is covered (training data), up to --n")
    ap.add_argument("--exclude", default="", help="dir of route xmls whose start/end pairs are skipped (held-out eval)")
    args = ap.parse_args()

    client = carla.Client("127.0.0.1", args.port)
    client.set_timeout(600)
    carla_map = client.get_world().get_map()
    town = carla_map.name.split("/")[-1]
    grp = GlobalRoutePlanner(carla_map, 1.0)
    spawns = carla_map.get_spawn_points()

    candidates = []
    for a, b in itertools.permutations(range(len(spawns)), 2):
        try:
            trace = grp.trace_route(spawns[a].location, spawns[b].location)
        except nx.NetworkXNoPath:  # one-way streets / disconnected parts
            continue
        pts = np.array([[w.transform.location.x, w.transform.location.y, w.transform.location.z] for w, _ in trace])
        if len(pts) < 2:
            continue
        cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1))])
        if not args.min_len <= cum[-1] <= args.max_len:
            continue
        junc = cum[[i for i, (w, _) in enumerate(trace) if w.is_junction]]
        free = [i for i in range(len(pts)) if not len(junc) or np.abs(junc - cum[i]).min() >= args.junction_margin]
        free = [i for i in free if 5.0 <= cum[i] <= cum[-1] - 5.0]  # not the raw spawn points
        if len(free) < 2:
            continue
        keep, nxt = [free[0]], cum[free[0]] + args.spacing
        for i in free[1:-1]:
            if cum[i] >= nxt and cum[free[-1]] - cum[i] > args.spacing / 2:
                keep.append(i)
                nxt = cum[i] + args.spacing
        keep.append(free[-1])
        candidates.append((np.round(pts[keep], 1), cum[-1], {(w.road_id, w.lane_id) for w, _ in trace}))

    def evaluator_length(points):  # what leaderboard's interpolate_trajectory will drive
        total = 0.0
        for a, b in zip(points[:-1], points[1:]):
            try:
                tr = grp.trace_route(carla.Location(*a), carla.Location(*b))
            except nx.NetworkXNoPath:
                return None
            q = np.array([[w.transform.location.x, w.transform.location.y] for w, _ in tr])
            total += np.linalg.norm(np.diff(q, axis=0), axis=1).sum() if len(q) > 1 else 0.0
        return total

    held = []
    for f in sorted(Path(args.exclude).glob("*.xml")) if args.exclude else []:
        p = [(float(e.get("x")), float(e.get("y"))) for e in ET.parse(f).iter("position")]
        held.append((np.array(p[0]), np.array(p[-1])))
    candidates = [c for c in candidates if not any(np.linalg.norm(c[0][0, :2] - a) < 10.0 and
                                                   np.linalg.norm(c[0][-1, :2] - b) < 10.0 for a, b in held)]
    chosen, covered, dropped = [], set(), 0
    while len(chosen) < args.n:  # greedy: the route adding the most not-yet-driven road lanes
        best = max(candidates, key=lambda c: len(c[2] - covered), default=None)
        if best is None or (not best[2] - covered and not args.past_coverage):
            break
        candidates = [c for c in candidates if c is not best]  # (tuples hold arrays: no ==)
        driven = evaluator_length(best[0])
        if driven is None or driven > 1.1 * best[1]:
            dropped += 1
            continue
        chosen.append(best)
        covered |= best[2]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for i, (pts, length, _) in enumerate(chosen):
        root = ET.Element("routes")
        r = ET.SubElement(root, "route", id=str(i), town=town)
        ws = ET.SubElement(r, "weathers")
        for pct in ("0.0", "100.0"):
            ET.SubElement(ws, "weather", route_percentage=pct, **WEATHER)
        wp = ET.SubElement(r, "waypoints")
        for x, y, z in pts:
            ET.SubElement(wp, "position", x=f"{x:.1f}", y=f"{y:.1f}", z=f"{z:.1f}")
        ET.SubElement(r, "scenarios")
        ET.ElementTree(root).write(out / f"{town}_drive_{i:03d}.xml" if args.n > 100 else out / f"{town}_drive_{i:02d}.xml")
    total = sum(c[1] for c in chosen)
    print(f"{len(chosen)} routes, {total / 1000:.1f} km, covering {len(covered)} road lanes -> {out} "
          f"({dropped} candidates dropped by the evaluator re-trace check)")


if __name__ == "__main__":
    main()
