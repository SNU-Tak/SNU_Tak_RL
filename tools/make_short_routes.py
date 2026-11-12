"""Cut short single-scenario routes (like data/50x38_Town12/*) out of long Leaderboard 2.0 route files.

Each output xml = one scenario, route from `--before` m ahead of its trigger point to `--after` m past it,
traced on the road with GlobalRoutePlanner (long LB2 routes only have a waypoint every ~160 m).
Needs a running CARLA server (CPU is fine: CarlaUE4.sh -nullrhi).

  python tools/make_short_routes.py --port 2000 --routes leaderboard/data/routes_training.xml \
      --types PedestrianCrossing DynamicObjectCrossing ParkingCrossingPedestrian VehicleTurningRoutePedestrian \
      --exclude data/50x38_Town12 --out data/ped_Town12 --reps 2
"""
import argparse
import copy
import glob
import xml.etree.ElementTree as ET
from pathlib import Path

import carla
import numpy as np
from agents.navigation.global_route_planner import GlobalRoutePlanner


def trigger_key(scenario):
    t = scenario.find("trigger_point")
    return scenario.get("type"), round(float(t.get("x")), 1), round(float(t.get("y")), 1)


def dense_route(grp, carla_map, waypoints):
    """Long route waypoints -> on-road points every ~1 m (x, y, z)."""
    pts = []
    for a, b in zip(waypoints[:-1], waypoints[1:]):
        for wp, _ in grp.trace_route(carla.Location(*a), carla.Location(*b)):
            loc = wp.transform.location
            pts.append((loc.x, loc.y, loc.z))
    return np.array(pts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--routes", required=True)
    ap.add_argument("--types", nargs="+", required=True)
    ap.add_argument("--exclude", nargs="*", default=[], help="folders of existing short routes to skip (same trigger)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--before", type=float, default=20.0)
    ap.add_argument("--after", type=float, default=180.0)
    ap.add_argument("--spacing", type=float, default=30.0, help="m between written waypoints (keeps turns on route)")
    ap.add_argument("--reps", type=int, default=1, help="copies <n>_0..<n>_{reps-1}; collection uses a new traffic seed per copy")
    args = ap.parse_args()

    skip = set()
    for d in args.exclude:
        for f in glob.glob(f"{d}/**/*.xml", recursive=True):
            skip.update(trigger_key(s) for s in ET.parse(f).getroot().iter("scenario"))

    routes = ET.parse(args.routes).getroot().findall("route")
    client = carla.Client(args.host, args.port)
    client.set_timeout(600)
    town = routes[0].get("town")
    assert all(r.get("town") == town for r in routes), "one town per routes file"
    world = client.load_world(town)
    carla_map = world.get_map()
    grp = GlobalRoutePlanner(carla_map, 1.0)

    out = Path(args.out)
    done, n = set(), 0
    for route in routes:
        wanted = [s for s in route.find("scenarios") if s.get("type") in args.types
                  and trigger_key(s) not in skip and trigger_key(s) not in done]
        if not wanted:
            continue
        wps = [[float(p.get(k)) for k in "xyz"] for p in route.find("waypoints")]
        pts = dense_route(grp, carla_map, wps)
        cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1))])
        for s in wanted:
            t = s.find("trigger_point")
            i = np.argmin(np.linalg.norm(pts[:, :2] - [float(t.get("x")), float(t.get("y"))], axis=1))
            lo = np.searchsorted(cum, max(cum[i] - args.before, 0.0))
            hi = np.searchsorted(cum, min(cum[i] + args.after, cum[-1]))
            keep = np.searchsorted(cum, np.arange(cum[lo], cum[hi], args.spacing))
            seg = pts[np.unique(np.append(keep, hi))]
            if len(seg) < 2:
                continue

            new = ET.Element("routes")
            r = ET.SubElement(new, "route", id=route.get("id"), town=town)
            r.append(copy.deepcopy(route.find("weathers")))
            w = ET.SubElement(r, "waypoints")
            for x, y, z in seg:
                ET.SubElement(w, "position", x=f"{x:.1f}", y=f"{y:.1f}", z=f"{z:.1f}")
            ET.SubElement(r, "scenarios").append(copy.deepcopy(s))

            d = out / s.get("type")
            d.mkdir(parents=True, exist_ok=True)
            for k in range(args.reps):
                ET.ElementTree(new).write(d / f"{route.get('id')}{n:04d}_{k}.xml")
            done.add(trigger_key(s))
            n += 1
    print(f"{n} new scenarios x {args.reps} reps -> {out} (skipped {len(skip)} existing triggers)")


if __name__ == "__main__":
    main()
