#!/usr/bin/env python3
"""Export nuPlan scenarios to minisim's format (instructor; needs nuplan-devkit, Python 3.9).

    python scripts/extract_nuplan.py --map-root $NUPLAN_MAPS_ROOT --out /data/lab --workers 8 \
        --data-root $NUPLAN_DATA_ROOT/nuplan-v1.1/splits/mini --num-per-type 100

Run inside the nuplan-devkit environment. The script uses nuPlan's own scenario windows (15 s at
10 Hz) and its drivable-area layer, and writes one .npz per scenario in exactly the format
``make_synth.py`` writes, so everything downstream is unchanged.

The route is taken to be the logged ego's own path, lightly smoothed: that is the trajectory
progress is measured against, and it needs no assumption about nuPlan's route-lane API.

Always run ``validate_data.py`` on the result and use the data only if it passes. The supplied
dataset uses synthetic scenarios. Treat the first use of this separate conversion path as a
validation exercise.
"""
import argparse
import importlib.util
import os
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from minisim.scenario import save_scenario   # noqa: E402
from minisim.synth import H_PX, RES, W_PX, X0, X1, Y0, Y1   # noqa: E402

T_STEPS = 151
DT = 0.1
MAX_AGENTS = 24
TYPE_INDEX = {"vehicle": 0, "pedestrian": 1, "bicycle": 2, "generic_object": 3,
              "traffic_cone": 3, "barrier": 3, "czone_sign": 3}


def _require_devkit():
    if importlib.util.find_spec("nuplan") is None:
        raise SystemExit(
            "nuplan-devkit is not importable. Run this inside the nuplan-devkit environment\n"
            "(Python 3.9): pip install nuplan-devkit, and set NUPLAN_DATA_ROOT / NUPLAN_MAPS_ROOT.")


def _smooth(xy, win=9):
    if len(xy) < win:
        return xy
    k = np.ones(win) / win
    pad = win // 2
    out = np.empty_like(xy)
    for c in (0, 1):
        v = np.pad(xy[:, c], pad, mode="edge")
        out[:, c] = np.convolve(v, k, mode="valid")
    return out


def _rasterise_drivable(map_api, cx, cy, yaw0):
    """The drivable area near the scenario, in the scenario's own frame, as a 0/1/2 raster."""
    from matplotlib.path import Path as MplPath
    from nuplan.common.actor_state.state_representation import Point2D
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer

    radius = max(X1 - X0, Y1 - Y0)
    layers = map_api.get_proximal_map_objects(
        Point2D(cx, cy), radius,
        [SemanticMapLayer.DRIVABLE_AREA, SemanticMapLayer.LANE,
         SemanticMapLayer.LANE_CONNECTOR])
    c, s = np.cos(-yaw0), np.sin(-yaw0)

    def to_local(pts):
        p = np.asarray(pts, np.float64) - np.array([cx, cy])
        return np.stack([p[:, 0] * c - p[:, 1] * s, p[:, 0] * s + p[:, 1] * c], 1)

    gx = X0 + (np.arange(W_PX) + 0.5) * RES
    gy = Y0 + (np.arange(H_PX) + 0.5) * RES
    grid = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)
    raster = np.zeros((H_PX, W_PX), np.uint8)
    for layer, val in ((SemanticMapLayer.DRIVABLE_AREA, 1), (SemanticMapLayer.LANE, 2)):
        for obj in layers.get(layer, []):
            poly = obj.polygon
            ext = to_local(np.asarray(poly.exterior.coords))
            if ext[:, 0].max() < X0 or ext[:, 0].min() > X1:
                continue
            inside = MplPath(ext).contains_points(grid).reshape(H_PX, W_PX)
            raster[inside] = val

    lanes = []
    for obj in layers.get(SemanticMapLayer.LANE, [])[:24]:
        bl = obj.baseline_path.discrete_path
        lanes.append(to_local([(p.x, p.y) for p in bl]).astype(np.float32))
    return raster, lanes


def extract_one(args):
    token, out_dir, data_root, map_root, map_version = args
    try:
        scenario = _load_scenario(token, data_root, map_root, map_version)
        n = min(T_STEPS, scenario.get_number_of_iterations())
        if n < T_STEPS:
            return token, "too short"

        ego = scenario.get_ego_state_at_iteration(0)
        cx, cy, yaw0 = ego.rear_axle.x, ego.rear_axle.y, ego.rear_axle.heading
        c, s = np.cos(-yaw0), np.sin(-yaw0)

        def local(px, py, pyaw=None):
            dx, dy = px - cx, py - cy
            lx, ly = dx * c - dy * s, dx * s + dy * c
            return (lx, ly) if pyaw is None else (lx, ly, pyaw - yaw0)

        egolog = np.zeros((T_STEPS, 4), np.float32)
        for t in range(T_STEPS):
            st = scenario.get_ego_state_at_iteration(t)
            cc = st.car_footprint.oriented_box.center
            lx, ly, lyaw = local(cc.x, cc.y, cc.heading)
            egolog[t] = (lx, ly, lyaw, float(np.hypot(st.dynamic_car_state.rear_axle_velocity_2d.x,
                                                      st.dynamic_car_state.rear_axle_velocity_2d.y)))
        size = ego.car_footprint.oriented_box
        ego_size = (float(size.length), float(size.width))

        tracks = {}
        for t in range(T_STEPS):
            for obj in scenario.get_tracked_objects_at_iteration(t).tracked_objects:
                tracks.setdefault(obj.track_token, {})[t] = obj
        order = sorted(tracks, key=lambda k: -len(tracks[k]))[:MAX_AGENTS]
        A = len(order)
        agents = np.zeros((A, T_STEPS, 5), np.float32)
        valid = np.zeros((A, T_STEPS), np.bool_)
        asize = np.zeros((A, 2), np.float32)
        atype = np.zeros(A, np.int8)
        for j, tk in enumerate(order):
            for t, obj in tracks[tk].items():
                b = obj.box
                lx, ly, lyaw = local(b.center.x, b.center.y, b.center.heading)
                vel = getattr(obj, "velocity", None)
                vx, vy = (vel.x, vel.y) if vel is not None else (0.0, 0.0)
                agents[j, t] = (lx, ly, lyaw, vx * c - vy * s, vx * s + vy * c)
                valid[j, t] = True
                asize[j] = (float(b.length), float(b.width))
                atype[j] = TYPE_INDEX.get(obj.tracked_object_type.fullname, 0)
            # velocities in the world frame, from the stored positions, where nuPlan gives none
            if not np.any(agents[j, :, 3:5]):
                vv = np.gradient(agents[j, :, :2], DT, axis=0)
                agents[j, :, 3:5] = np.where(valid[j][:, None], vv, 0.0)

        raster, lanes = _rasterise_drivable(scenario.map_api, cx, cy, yaw0)
        route = _smooth(egolog[:, :2].astype(np.float64))
        L = max((len(l) for l in lanes), default=0)
        lane_arr = np.zeros((len(lanes), L, 2), np.float32)
        lane_len = np.zeros(len(lanes), np.int32)
        for j, l in enumerate(lanes):
            lane_arr[j, :len(l)] = l
            lane_len[j] = len(l)

        meta = {"token": token, "scenario_type": scenario.scenario_type, "dt": DT, "T": T_STEPS,
                "road_key": token, "generator": "nuplan", "log_name": scenario.log_name}
        save_scenario(os.path.join(out_dir, token + ".npz"), meta, egolog, ego_size,
                      route.astype(np.float32), agents, valid, asize, atype,
                      lane_arr, lane_len, raster, (X0, Y0), RES)
        return token, "ok"
    except Exception as e:                                    # noqa: BLE001
        return token, f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=2)}"


def _load_scenario(token, data_root, map_root, map_version):
    from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_utils import ScenarioExtractionInfo
    from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario import NuPlanScenario
    log_name, lidar_token = token.split("/", 1)
    return NuPlanScenario(
        data_root=data_root, log_file_load_path=os.path.join(data_root, log_name + ".db"),
        initial_lidar_token=lidar_token, initial_lidar_timestamp=0,
        scenario_type="unknown", map_root=map_root, map_version=map_version, map_name=None,
        scenario_extraction_info=ScenarioExtractionInfo("minisim", 15.0, 10.0, 0.0),
        ego_vehicle_parameters=None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--map-root", required=True)
    ap.add_argument("--map-version", default="nuplan-maps-v1.0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--num-per-type", type=int, default=100)
    ap.add_argument("--types", default="", help="comma-separated scenario types (default: all)")
    ap.add_argument("--limit", type=int, default=0)
    A = ap.parse_args()
    _require_devkit()
    os.makedirs(A.out, exist_ok=True)

    from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import NuPlanScenarioBuilder
    from nuplan.planning.scenario_builder.scenario_filter import ScenarioFilter
    from nuplan.planning.utils.multithreading.worker_sequential import Sequential

    builder = NuPlanScenarioBuilder(A.data_root, A.map_root, None, None, A.map_version)
    flt = ScenarioFilter(
        scenario_types=(A.types.split(",") if A.types else None),
        scenario_tokens=None, log_names=None, map_names=None,
        num_scenarios_per_type=A.num_per_type, limit_total_scenarios=A.limit or None,
        timestamp_threshold_s=15.0, ego_displacement_minimum_m=1.0,
        expand_scenarios=False, remove_invalid_goals=True, shuffle=False)
    scenarios = builder.get_scenarios(flt, Sequential())
    print(f"{len(scenarios)} scenarios from the filter")
    jobs = [(f"{s.log_name}/{s.token}", A.out, A.data_root, A.map_root, A.map_version)
            for s in scenarios]

    ok, bad = 0, {}
    with ProcessPoolExecutor(max_workers=A.workers) as ex:
        futs = {ex.submit(extract_one, j): j[0] for j in jobs}
        for n, fut in enumerate(as_completed(futs), 1):
            token, status = fut.result()
            if status == "ok":
                ok += 1
            else:
                bad[token] = status
            if n % 25 == 0:
                print(f"  {n}/{len(jobs)}  ok {ok}  failed {len(bad)}")
    print(f"\nwrote {ok} scenarios to {A.out}; {len(bad)} failed")
    for t, why in list(bad.items())[:5]:
        print(f"  {t}: {why.splitlines()[0]}")
    if ok:
        print(f"\nNext: python scripts/validate_data.py --data {A.out} --csv validate.csv")
        print(f"      python scripts/make_split.py --data {A.out} --sizes train=1000,test=300")


if __name__ == "__main__":
    main()
