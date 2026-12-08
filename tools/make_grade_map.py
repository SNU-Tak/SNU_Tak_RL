"""Road height map on the BEV h5 grid (ours, 2026-12-06): minisim is flat, the campus is not (-26 .. +28 %).

For every pixel of the h5 drivable area (+ a 2 px ring) the height of the nearest Driving / Shoulder / Parking lane
point (carla.Map from the eval's cached OpenDRIVE, no server); other pixels get the nearest known height. Writes
<h5 dir>/<town>_z.npy (float32, the h5's shape, CARLA world grid as plantsim.h5_bank). plantsim reads it for the
grade term of the deploy chain (front / rear axle heights -> pitch).

  PYTHONPATH=../snu_upper_eng_v3.3/PythonAPI/carla python tools/make_grade_map.py
"""
import argparse
import os

import carla
import h5py
import numpy as np
from scipy import ndimage

EVAL = os.environ.get("SNU_TAXI_EVAL", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "snu_taxi", "snu_taxi_eval"))
H5_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "carla_garage", "birds_eye_view", "maps_2ppm_cv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--town", default="snu_eng_upper")
    ap.add_argument("--xodr", default=f"{EVAL}/.cache/snu_eng_upper.xodr")
    A = ap.parse_args()
    cmap = carla.Map(A.town, open(A.xodr).read())
    f = h5py.File(os.path.join(H5_DIR, f"{A.town}.h5"), "r")
    ppm, (ox, oy) = float(f.attrs["pixels_per_meter"]), f.attrs["world_offset_in_meters"]
    drv = (f["road"][:] > 0) | (f["shoulder"][:] > 0) | (f["parking"][:] > 0)
    cand = ndimage.binary_dilation(drv, iterations=2)
    jj, ii = np.nonzero(cand)
    X, Y = ox + (ii + 0.5) / ppm, oy + (jj + 0.5) / ppm
    types = carla.LaneType.Driving | carla.LaneType.Shoulder | carla.LaneType.Parking
    z = np.full(drv.shape, np.nan, np.float32)
    for x, y, j, i in zip(X, Y, jj, ii):
        w = cmap.get_waypoint(carla.Location(float(x), float(y), 0.0), project_to_road=True, lane_type=types)
        if w is not None:
            z[j, i] = w.transform.location.z
    known = ~np.isnan(z)
    _, (nj, ni) = ndimage.distance_transform_edt(~known, return_indices=True)
    z = z[nj, ni]
    path = os.path.join(H5_DIR, f"{A.town}_z.npy")
    np.save(path, z)
    gy, gx = np.gradient(z, 1.0 / ppm)
    g = np.hypot(gx, gy)[drv]
    print(f"{path}: z {z[drv].min():.1f} .. {z[drv].max():.1f} m; |grade| on road p50 {np.percentile(g, 50):.3f} "
          f"p95 {np.percentile(g, 95):.3f} max {g.max():.2f}")


if __name__ == "__main__":
    main()
