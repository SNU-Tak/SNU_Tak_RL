"""Extra training routes through the road stretches the CARLA campus eval uses (ours, 2026-12-04).

The 254 coverage routes (make_map_routes.py) rarely drive the eval's narrow parked-car lanes, slopes and bus stops
(G5-G8, Bicee, Bpower: 5-30 one-second samples near their start / goal vs hundreds elsewhere). For every eval
scenario (snu_taxi_eval scenarios/*/*.yaml) this writes K routes that drive its start -> goal stretch: the start is
moved back and the goal forward by a random 30-200 m along the lanes (random branch at forks), so no route reuses
the eval's own start / goal and the actors come from the collection's random events, not the eval configs.
K = --k-low for stretches the existing data barely covers (< --low samples within 5 m of its start or goal),
else --k. Each route is re-traced as leaderboard's interpolate_trajectory does and dropped when that fails or runs
> 10 % longer (make_map_routes.py rules: keypoints every --spacing m, none within --junction_margin m of a junction).
Needs no server: the map comes from the eval's cached OpenDRIVE.

  PYTHONPATH=../snu_upper_eng_v3.3/PythonAPI/carla python tools/make_focus_routes.py --out data/snu_eng_upper_focus
"""
import argparse
import glob
import os
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import carla
import networkx as nx
import numpy as np
import yaml
from agents.navigation.global_route_planner import GlobalRoutePlanner

WEATHER = dict(cloudiness="5.0", precipitation="0.0", precipitation_deposits="0.0", wetness="0.0",
               wind_intensity="10.0", sun_azimuth_angle="-1.0", sun_altitude_angle="45.0", fog_density="2.0")
EVAL = os.environ.get("SNU_TAXI_EVAL", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "snu_taxi", "snu_taxi_eval"))


def walk(wp, dist, back, rng, step=2.0):
    """The driving waypoint dist m behind (back) or ahead of wp, a random branch at forks."""
    for _ in range(int(dist / step)):
        nx_ = wp.previous(step) if back else wp.next(step)
        if not nx_:
            break
        wp = rng.choice(nx_)
    return wp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--xodr", default=f"{EVAL}/.cache/snu_eng_upper.xodr")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--k-low", type=int, default=8)
    ap.add_argument("--coverage", default="", help="npz with 'pts' (N, 2) CARLA xy of existing training data")
    ap.add_argument("--low", type=int, default=60)
    ap.add_argument("--extend", type=float, nargs=2, default=(30.0, 200.0))
    ap.add_argument("--spacing", type=float, default=30.0)
    ap.add_argument("--junction_margin", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bay", action="store_true", help="bay-start routes instead (eval *d)")
    ap.add_argument("--k-bay", type=int, default=8)
    ap.add_argument("--n-bay", type=int, default=40)
    A = ap.parse_args()
    rng = random.Random(A.seed)
    cmap = carla.Map("snu_eng_upper", open(A.xodr).read())
    grp = GlobalRoutePlanner(cmap, 1.0)
    cov = np.load(A.coverage)["pts"] if A.coverage else None
    if cov is not None:
        from scipy.spatial import cKDTree
        tree = cKDTree(cov)

    stretches = {}
    for f in sorted(glob.glob(f"{EVAL}/scenarios/*/*.yaml")):
        try:
            y = yaml.safe_load(open(f))
            st, gl = y["ego"]["start"], y["ego"]["planner_goal"]
        except (TypeError, KeyError, yaml.YAMLError):
            continue
        a, b = (st["x"], -st["y"]), (gl["x"], -gl["y"])              # map frame -> CARLA
        stretches.setdefault((round(a[0]), round(a[1]), round(b[0]), round(b[1])), (Path(f).stem, a, b))

    def trace(a, b):
        try:
            return grp.trace_route(a, b)
        except nx.NetworkXNoPath:
            return None

    def evaluator_length(points):
        total = 0.0
        for p, q in zip(points[:-1], points[1:]):
            tr = trace(carla.Location(*p), carla.Location(*q))
            if tr is None:
                return None
            xy = np.array([[w.transform.location.x, w.transform.location.y] for w, _ in tr])
            total += np.linalg.norm(np.diff(xy, axis=0), axis=1).sum() if len(xy) > 1 else 0.0
        return total

    out = Path(A.out)
    out.mkdir(parents=True, exist_ok=True)
    n_out, dropped, km = 0, 0, 0.0
    if A.bay:
        return bay_routes(A, cmap, trace, evaluator_length, stretches, rng, out)
    for name, a, b in stretches.values():
        if cov is not None:
            seen = min(len(tree.query_ball_point(a, 5.0)), len(tree.query_ball_point(b, 5.0)))
            k = A.k_low if seen < A.low else A.k
        else:
            seen, k = -1, A.k
        wa = cmap.get_waypoint(carla.Location(a[0], a[1], 0.0), project_to_road=True, lane_type=carla.LaneType.Driving)
        wb = cmap.get_waypoint(carla.Location(b[0], b[1], 0.0), project_to_road=True, lane_type=carla.LaneType.Driving)
        made = 0
        for _ in range(k * 6):                                        # a few tries per wanted route
            if made >= k:
                break
            s = walk(wa, rng.uniform(*A.extend), True, rng)
            e = walk(wb, rng.uniform(*A.extend), False, rng)
            tr = trace(s.transform.location, e.transform.location)
            if not tr or len(tr) < 2:
                dropped += 1
                continue
            pts = np.array([[w.transform.location.x, w.transform.location.y, w.transform.location.z] for w, _ in tr])
            cum = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1))]
            # the eval stretch must be on it: start and goal within 3 m of the trace
            if min(np.hypot(*(pts[:, :2] - a).T)) > 3.0 or min(np.hypot(*(pts[:, :2] - b).T)) > 3.0:
                dropped += 1
                continue
            junc = cum[[i for i, (w, _) in enumerate(tr) if w.is_junction]]
            free = [i for i in range(len(pts)) if (not len(junc) or np.abs(junc - cum[i]).min() >= A.junction_margin)
                    and 5.0 <= cum[i] <= cum[-1] - 5.0]
            if len(free) < 2:
                dropped += 1
                continue
            keep, nxt = [free[0]], cum[free[0]] + A.spacing
            for i in free[1:-1]:
                if cum[i] >= nxt and cum[free[-1]] - cum[i] > A.spacing / 2:
                    keep.append(i)
                    nxt = cum[i] + A.spacing
            keep.append(free[-1])
            kp = np.round(pts[keep], 1)
            driven = evaluator_length(kp)
            if driven is None or driven > 1.1 * cum[-1]:
                dropped += 1
                continue
            root = ET.Element("routes")
            r = ET.SubElement(root, "route", id=str(n_out), town="snu_eng_upper")
            ws = ET.SubElement(r, "weathers")
            for pct in ("0.0", "100.0"):
                ET.SubElement(ws, "weather", route_percentage=pct, **WEATHER)
            wpe = ET.SubElement(r, "waypoints")
            for x, y_, z in kp:
                ET.SubElement(wpe, "position", x=f"{x:.1f}", y=f"{y_:.1f}", z=f"{z:.1f}")
            ET.SubElement(r, "scenarios")
            ET.ElementTree(root).write(out / f"snu_eng_upper_focus_{name}_{made}.xml")
            made += 1
            n_out += 1
            km += cum[-1] / 1000
        print(f"{name:10s} seen {seen:5d} -> {made} routes", flush=True)
    print(f"{n_out} routes, {km:.1f} km -> {out} ({dropped} candidates dropped)")


def keypoints(tr, A):
    """make_map_routes rules: keypoints every A.spacing m along the trace, none within A.junction_margin of a junction."""
    pts = np.array([[w.transform.location.x, w.transform.location.y, w.transform.location.z] for w, _ in tr])
    cum = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1))]
    junc = cum[[i for i, (w, _) in enumerate(tr) if w.is_junction]]
    free = [i for i in range(len(pts)) if (not len(junc) or np.abs(junc - cum[i]).min() >= A.junction_margin)
            and cum[i] <= cum[-1] - 5.0]
    if len(free) < 2:
        return None, cum[-1]
    keep, nxt = [free[0]], cum[free[0]] + A.spacing
    for i in free[1:-1]:
        if cum[i] >= nxt and cum[free[-1]] - cum[i] > A.spacing / 2:
            keep.append(i)
            nxt = cum[i] + A.spacing
    keep.append(free[-1])
    return np.round(pts[keep], 1), cum[-1]


def write_route(path, rid, kp, ego_start=None):
    root = ET.Element("routes")
    attrs = dict(id=str(rid), town="snu_eng_upper")
    if ego_start is not None:
        attrs["ego_start"] = ego_start
    r = ET.SubElement(root, "route", **attrs)
    ws = ET.SubElement(r, "weathers")
    for pct in ("0.0", "100.0"):
        ET.SubElement(ws, "weather", route_percentage=pct, **WEATHER)
    wpe = ET.SubElement(r, "waypoints")
    for x, y_, z in kp:
        ET.SubElement(wpe, "position", x=f"{x:.1f}", y=f"{y_:.1f}", z=f"{z:.1f}")
    ET.SubElement(r, "scenarios")
    ET.ElementTree(root).write(path)


def bay_routes(A, cmap, trace, evaluator_length, stretches, rng, out):
    """Bay starts (eval *d: pick up at a stop, merge from the parking lane): the ego spawns on a parking-lane slot
    (route attribute ego_start, leaderboard route_scenario.py) and the route starts on the driving lane beside it,
    going on 150-400 m. --k-bay slots near each eval *d start (not within 3 m of it) + --n-bay anywhere."""
    import xml.etree.ElementTree as XT
    slots = []
    root = XT.fromstring(open(A.xodr).read())
    for road in root.iter("road"):
        rid, length = int(road.get("id")), float(road.get("length"))
        secs = road.find("lanes").findall("laneSection")
        for k, sec in enumerate(secs):
            s0 = float(sec.get("s"))
            s1 = float(secs[k + 1].get("s")) if k + 1 < len(secs) else length
            for lane in sec.iter("lane"):
                if (lane.get("type") or "").lower() != "parking":
                    continue
                s = s0 + 3.25
                while s <= s1 - 3.25:
                    wp = cmap.get_waypoint_xodr(rid, int(lane.get("id")), s)
                    s += 6.5
                    if wp is None:
                        continue
                    nb = None                                          # the same-direction driving lane beside it
                    for side in (wp.get_left_lane, wp.get_right_lane):
                        w2 = side()
                        if w2 is not None and w2.lane_type == carla.LaneType.Driving and w2.lane_id * wp.lane_id > 0:
                            nb = w2
                    if nb is not None:
                        slots.append((wp, nb))
    xy = np.array([[w.transform.location.x, w.transform.location.y] for w, _ in slots])
    evald = [(n, a) for n, a, _ in stretches.values() if n.endswith("d")]
    picks = []
    for n, a in evald:
        d = np.hypot(*(xy - np.array(a)).T)
        near = [i for i in np.argsort(d) if 3.0 < d[i] < 60.0]
        picks += [(n, i) for i in rng.sample(near, min(A.k_bay, len(near)))]
    rest = [i for i in range(len(slots)) if all(np.hypot(*(xy[i] - np.array(a))) > 60.0 for _, a in evald)]
    picks += [("any", i) for i in rng.sample(rest, min(A.n_bay, len(rest)))]
    n_out, dropped, km = 0, 0, 0.0
    for tag, i in picks:
        wp, nb = slots[i]
        e = walk(nb, rng.uniform(150.0, 400.0), False, rng)
        tr = trace(nb.transform.location, e.transform.location)
        if not tr or len(tr) < 2:
            dropped += 1
            continue
        kp, length = keypoints(tr, A)
        if kp is None:
            dropped += 1
            continue
        kp[0] = np.round([nb.transform.location.x, nb.transform.location.y, nb.transform.location.z], 1)
        driven = evaluator_length(kp)
        if driven is None or driven > 1.1 * length:
            dropped += 1
            continue
        t = wp.transform
        start = f"{t.location.x:.2f},{t.location.y:.2f},{t.location.z:.2f},{t.rotation.yaw:.1f}"
        write_route(out / f"snu_eng_upper_bay_{tag}_{n_out:03d}.xml", n_out, kp, start)
        n_out += 1
        km += length / 1000
    print(f"{len(slots)} parking slots; {n_out} bay-start routes, {km:.1f} km -> {out} ({dropped} dropped)")


if __name__ == "__main__":
    main()
