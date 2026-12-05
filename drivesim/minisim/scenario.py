"""The scenario file format, and the preprocessing every scenario needs before it can be stepped.

A scenario is one ``.npz`` file, written either by ``scripts/make_synth.py`` or by
``scripts/extract_nuplan.py``. The arrays are plain and unpickled, so a file can be inspected with
``numpy.load`` alone:

    meta           0-d str   JSON: token, scenario_type, dt, T, road_key
    ego            (T, 4)    x, y, yaw, v of the logged ego, at the box centre
    ego_size       (2,)      length, width
    route          (P, 2)    the route the expert followed (a lane centreline, lane change included);
                             CARLA: the planner route (route_original), not the driven path
    expert_path    (P2, 2)   CARLA only, optional: the smoothed driven path the ego log was rebuilt along
    agents         (A, T, 5) x, y, yaw, vx, vy of every other agent
    agents_valid   (A, T)    whether that agent is present at that step
    agents_size    (A, 2)    length, width
    agents_type    (A,)      0 vehicle, 1 pedestrian, 2 bicycle, 3 static object
    lanes          (L, P2, 2) lane centrelines, for drawing
    lanes_len      (L,)      valid samples per lane
    drivable       (H, W)    low 2 bits: 0 outside, 1 shoulder, 2 carriageway; + 4: solid lane marking (CARLA)
    raster_origin  (2,)      world coordinates of pixel (0, 0)
    raster_res     ()        metres per pixel (0.25)

``road_key`` names the road geometry. Scenarios that share a road share one raster in memory, which
is what keeps a 1,300-scenario bank small; nuPlan exports give every scenario its own key.
"""
import json
import os

import numpy as np

from .geometry import polyline_frame, resample_polyline, wrap_angle

ROUTE_DS = 0.5                  # route samples are 0.5 m apart, so a lookup by arclength is O(1)
AGENT_TYPES = ("vehicle", "pedestrian", "bicycle", "static")


def load_scenario(path):
    """Read one scenario file into a dict of numpy arrays, with ``meta`` already decoded."""
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    d["meta"] = json.loads(str(d["meta"]))
    return d


def save_scenario(path, meta, ego, ego_size, route, agents, agents_valid, agents_size, agents_type,
                  lanes, lanes_len, drivable, raster_origin, raster_res, **extra):
    """Write one scenario file. Compressed: the raster is nearly uniform and shrinks by ~50x.
    ``extra`` arrays are stored as they are (the loader keeps them, ScenarioProc ignores them)."""
    np.savez_compressed(
        path,
        meta=np.array(json.dumps(meta)),
        ego=ego.astype(np.float32), ego_size=np.asarray(ego_size, np.float32),
        route=route.astype(np.float32),
        agents=agents.astype(np.float32), agents_valid=agents_valid.astype(np.bool_),
        agents_size=agents_size.astype(np.float32), agents_type=agents_type.astype(np.int8),
        lanes=lanes.astype(np.float32), lanes_len=np.asarray(lanes_len, np.int32),
        drivable=drivable.astype(np.uint8),
        raster_origin=np.asarray(raster_origin, np.float32),
        raster_res=np.asarray(raster_res, np.float32), **extra)


def dilate(mask, radius=1):
    """Grow a mask by ``radius`` pixels. This is the off-road judge's tolerance."""
    H, W = mask.shape
    p = np.pad(mask, radius, constant_values=False)
    out = np.zeros_like(mask)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            out |= p[dy:dy + H, dx:dx + W]
    return out


H5_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                      "carla_garage", "birds_eye_view", "maps_2ppm_cv")
_H5 = {}


def bev_classes(meta, raster, raster_origin, res):
    """PlanT's BEV classes over the scenario raster's pixels (chauffeurnet.py: 0 none, 1 road, 2 sidewalk, 3 lane
    marking, 4 white broken marking; later ones paint over earlier). CARLA windows: cropped from the same 0.5 m h5
    the drivable raster came from, so the pixels line up exactly. Others: road from the drivable bits, solid
    markings as class 3."""
    town = meta.get("town")
    if town is None or not os.path.exists(os.path.join(H5_DIR, f"{town}.h5")):
        c = np.where((raster & 3) >= 2, 1, 0).astype(np.uint8)
        c[(raster & 4) > 0] = 3
        return c
    import h5py
    if town not in _H5:
        _H5[town] = h5py.File(os.path.join(H5_DIR, f"{town}.h5"), "r")
    f = _H5[town]
    ppm, (ox, oy) = float(f.attrs["pixels_per_meter"]), f.attrs["world_offset_in_meters"]
    assert abs(ppm * res - 1.0) < 1e-6, (ppm, res)
    i0 = int(round((raster_origin[0] + meta["origin"][0] - ox) * ppm))
    j0 = int(round((raster_origin[1] + meta["origin"][1] - oy) * ppm))
    H, W = raster.shape
    c = np.zeros((H, W), np.uint8)
    for k, name in enumerate(("road", "sidewalk", "lane_marking_all", "lane_marking_white_broken"), 1):
        c[f[name][j0:j0 + H, i0:i0 + W] > 0] = k
    return c


_LANES = {}


def lane_mask(meta, raster, raster_origin, res):
    """The snu_taxi_eval judge's on-road area (a CARLA Driving / Shoulder / Parking lane or a judge patch) over the
    scenario raster's pixels, from <H5_DIR>/<town>_lanes.npy (tools/make_lane_mask.py, the h5's pixel grid), or
    None for a town without one. The judge calls junction pavement between the connecting lanes off-road; the h5
    drivable mask does not (12-04: corner-cutting a junction was free in training, OFFROAD in the eval)."""
    town = meta.get("town")
    path = os.path.join(H5_DIR, f"{town}_lanes.npy") if town else ""
    if not town or not os.path.exists(path):
        return None
    if town not in _LANES:
        import h5py
        with h5py.File(os.path.join(H5_DIR, f"{town}.h5"), "r") as f:
            ppm, (ox, oy) = float(f.attrs["pixels_per_meter"]), f.attrs["world_offset_in_meters"]
        _LANES[town] = (np.load(path), ppm, ox, oy)
    m, ppm, ox, oy = _LANES[town]
    assert abs(ppm * res - 1.0) < 1e-6, (ppm, res)
    i0 = int(round((raster_origin[0] + meta["origin"][0] - ox) * ppm))
    j0 = int(round((raster_origin[1] + meta["origin"][1] - oy) * ppm))
    H, W = raster.shape
    out = np.zeros((H, W), bool)
    js, is_ = max(j0, 0), max(i0, 0)
    je, ie = min(j0 + H, m.shape[0]), min(i0 + W, m.shape[1])
    if je > js and ie > is_:
        out[js - j0:je - j0, is_ - i0:ie - i0] = m[js:je, is_:ie]
    return out


class ScenarioProc:
    """One scenario, preprocessed: route frame, expert actions, the logged ego's progress.

    The expensive parts (the drivable masks) are shared between scenarios with the same
    ``road_key`` via the ``roads`` cache that ``load_subset`` passes in.
    """

    def __init__(self, d, cfg, roads=None):
        self.meta = d["meta"]
        self.token = self.meta["token"]
        self.scenario_type = self.meta.get("scenario_type", "?")
        self.dt = float(self.meta.get("dt", cfg.dt))
        self.ego_kin = d["ego"].astype(np.float32)
        self.T = int(self.ego_kin.shape[0])
        self.ego_size = d["ego_size"].astype(np.float32)
        self.raster = d["drivable"]
        self.raster_origin = tuple(float(v) for v in d["raster_origin"])
        self.raster_res = float(d["raster_res"])
        self.lanes = d["lanes"] if d["lanes"].size else None
        self.lanes_len = d["lanes_len"]
        self.agents = d["agents"].astype(np.float32)
        self.agents_valid = d["agents_valid"].astype(bool)
        self.agents_size = d["agents_size"].astype(np.float32)
        self.agents_type = d["agents_type"].astype(np.int64)

        # drivable masks, shared per road
        key = self.meta.get("road_key", self.token)
        if roads is not None and key in roads:
            self.packed = roads[key]
        else:
            drv = (self.raster & 3) >= 1
            lanes = lane_mask(self.meta, self.raster, self.raster_origin, self.raster_res)
            # the off-road judge (bit 1) tests the eval judge's lanes where the town has them (12-04), else the
            # drivable area; bit 0 (rays, the curb term, walkers) stays the drivable area
            tol = dilate(lanes if lanes is not None else drv, cfg.offroad_tol_px)
            bev = bev_classes(self.meta, self.raster, self.raster_origin, self.raster_res)
            # one uint8 per pixel, the bank's layout (12-05: four separate masks per window were ~5 bytes / pixel and
            # sim_v12's 76k windows ran out of RAM while loading): bit 0 drivable, 1 with tolerance, 2 solid, 3-5 BEV
            self.packed = (drv.astype(np.uint8) | (tol.astype(np.uint8) << 1)
                           | (((self.raster & 4) > 0).astype(np.uint8) << 2) | (bev.astype(np.uint8) << 3))
            if roads is not None:
                roads[key] = self.packed

        # route frame, uniformly spaced
        self.route = resample_polyline(d["route"].astype(np.float64), ROUTE_DS).astype(np.float32)
        self.route_yaw, self.route_curv = polyline_frame(self.route.astype(np.float64), ROUTE_DS)
        self.R = int(self.route.shape[0])

        self._expert()
        self.stats = {"agents_kept": int(self.agents_valid.any(1).sum())}

    # ------------------------------------------------------------------ expert actions
    def _expert(self):
        """Invert the motion model on the log; also the logged ego's arclength and lateral offset.

        a_t = (v_{t+1} - v_t) / dt and kappa_t = (psi_{t+1} - psi_t) / d_t.
        Where the car barely moves, d_t is tiny and the curvature is taken as zero.
        """
        x, y, psi, v = (self.ego_kin[:, i].astype(np.float64) for i in range(4))
        dt = self.dt
        a = np.zeros(self.T, np.float64)
        k = np.zeros(self.T, np.float64)
        a[:-1] = (v[1:] - v[:-1]) / dt
        d = 0.5 * (v[:-1] + v[1:]) * dt
        moving = d > 1e-3
        k[:-1] = np.where(moving, wrap_angle(psi[1:] - psi[:-1]) / np.maximum(d, 1e-9), 0.0)
        self.expert_act = np.stack([a, k], 1).astype(np.float32)

        s, lat = project_numpy(self.route, x, y)
        self.ego_s = s.astype(np.float32)
        self.ego_lat = lat.astype(np.float32)
        self.s_end = float(self.ego_s[-1])



    # unpacked views of the packed per-road raster (render_plant, viz)
    drivable = property(lambda self: (self.packed & 1).astype(bool))
    drivable_tol = property(lambda self: (self.packed & 2).astype(bool))
    solid = property(lambda self: (self.packed & 4).astype(bool))
    bev = property(lambda self: (self.packed >> 3) & 7)

def project_numpy(route, x, y):
    """Project points onto a polyline; returns arclength and signed lateral offset.

    Only used at load time (once per scenario), so a full search is fine.
    """
    seg = np.diff(route, axis=0).astype(np.float64)
    p0 = route[:-1].astype(np.float64)
    L2 = np.maximum((seg ** 2).sum(1), 1e-9)
    s0 = np.arange(len(seg)) * ROUTE_DS
    wx = x[:, None] - p0[None, :, 0]
    wy = y[:, None] - p0[None, :, 1]
    t = np.clip((wx * seg[None, :, 0] + wy * seg[None, :, 1]) / L2[None, :], 0.0, 1.0)
    qx = p0[None, :, 0] + t * seg[None, :, 0]
    qy = p0[None, :, 1] + t * seg[None, :, 1]
    d2 = (x[:, None] - qx) ** 2 + (y[:, None] - qy) ** 2
    j = d2.argmin(1)
    i = np.arange(len(x))
    yaw = np.arctan2(seg[j, 1], seg[j, 0])
    s = s0[j] + t[i, j] * np.sqrt(L2[j])
    lat = -(x - qx[i, j]) * np.sin(yaw) + (y - qy[i, j]) * np.cos(yaw)
    return s, lat
