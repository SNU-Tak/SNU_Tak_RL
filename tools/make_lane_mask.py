"""CARLA-lane mask on the BEV h5 grid (ours, 2026-12-04): what the snu_taxi_eval judge counts as on the road.

The judge (snu_taxi_eval harness/scenario_client.lane_under) calls a corner off-road when no Driving / Shoulder /
Parking lane is under it (map.get_waypoint(project_to_road=False)), with judge_map_fixes.yaml patches and seams.
minisim's drivable raster is the h5's road | shoulder | parking, which also covers junction pavement between the
connecting lanes, so corner-cutting a junction was free in training and OFFROAD in the eval (Bmat 9/9, 12-04).
This writes <h5 dir>/<town>_lanes.npy (bool, the h5's shape and pixel grid): pixel centre inside such a lane or a
patch. minisim (scenario.py) uses it for the off-road judge of CARLA windows of that town.

  PYTHONPATH=../snu_upper_eng_v3.3/PythonAPI/carla python tools/make_lane_mask.py
"""
import argparse
import os

import carla
import h5py
import numpy as np
import yaml

EVAL = os.environ.get("SNU_TAXI_EVAL", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "snu_taxi", "snu_taxi_eval"))
H5_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "carla_garage", "birds_eye_view", "maps_2ppm_cv")


def in_polygon(x, y, poly):
    poly = np.asarray(poly)
    x0, y0 = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    cross = ((y0[None] > y[:, None]) != (y1[None] > y[:, None])) & (
        x[:, None] < x0[None] + (y[:, None] - y0[None]) * (x1 - x0)[None] / np.where(y1 == y0, 1e-9, y1 - y0)[None])
    return cross.sum(1) % 2 == 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--town", default="snu_eng_upper")
    ap.add_argument("--xodr", default=f"{EVAL}/.cache/snu_eng_upper.xodr")
    ap.add_argument("--fixes", default=f"{EVAL}/harness/judge_map_fixes.yaml")
    A = ap.parse_args()
    cmap = carla.Map(A.town, open(A.xodr).read())
    f = h5py.File(os.path.join(H5_DIR, f"{A.town}.h5"), "r")
    ppm, (ox, oy) = float(f.attrs["pixels_per_meter"]), f.attrs["world_offset_in_meters"]
    drv = (f["road"][:] > 0) | (f["shoulder"][:] > 0) | (f["parking"][:] > 0)
    cand = np.zeros_like(drv)                                   # drivable + a 2-px ring (lanes wider than the paint)
    for dj in range(-2, 3):
        for di in range(-2, 3):
            cand |= np.roll(np.roll(drv, dj, 0), di, 1)
    jj, ii = np.nonzero(cand)
    X, Y = ox + (ii + 0.5) / ppm, oy + (jj + 0.5) / ppm          # CARLA world (left-handed), as h5_bank
    types = carla.LaneType.Driving | carla.LaneType.Shoulder | carla.LaneType.Parking
    lane = np.zeros(len(X), bool)
    for k, (x, y) in enumerate(zip(X, Y)):
        near = cmap.get_waypoint(carla.Location(float(x), float(y), 0.0), project_to_road=True, lane_type=types)
        z = near.transform.location.z if near is not None else 0.0     # the road's height there (60 m of relief)
        lane[k] = cmap.get_waypoint(carla.Location(float(x), float(y), z), project_to_road=False,
                                    lane_type=types) is not None
    fx = yaml.safe_load(open(A.fixes)) if os.path.exists(A.fixes) else {}
    for p in fx.get("patches", []):                             # map frame (x, -y_carla)
        lane |= in_polygon(X, -Y, p["polygon"])
    out = np.zeros(drv.shape, bool)
    out[jj[lane], ii[lane]] = True
    path = os.path.join(H5_DIR, f"{A.town}_lanes.npy")
    np.save(path, out)
    print(f"{path}: {out.sum()} lane px; h5 drivable {drv.sum()}, drivable but no lane {int((drv & ~out).sum())}")


if __name__ == "__main__":
    main()
