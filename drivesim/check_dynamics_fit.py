"""Compare the minisim motion model (plantsim.CHAIN + minisim's kinematic step, 5 Hz decisions of two 0.1 s steps)
with CARLA recordings of the deploy chain (carla_garage/check_dynamics.py).
Usage: check_dynamics_fit.py <rec.npz> [k_gain_table]

One-step test: at every decision the model starts from the recorded CARLA pose and speed (the chain's internal
state -- lagged accel, launch timer -- runs on through the recorded commands, as in training) and predicts the pose
0.2 s later. Open loop: from each decision the model runs 2 s on the recorded commands alone.
Reported by regime, with the "ideal" model (no chain: a and kappa as commanded) for reference.
"""
import math
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from plantsim import CHAIN, V_MAX_FACTOR  # noqa: E402,F401

R = np.load(sys.argv[1])
cols = list(R["cols"])
rec = R["rec"]
C = {c: rec[:, i] for i, c in enumerate(cols)}
DT_C, HOLD, DT = 0.05, 4, 0.1
CAP = {}                                   # actuation v_max per run (check_dynamics: brake/launch 8.33, steer 12, else 10)


def run_ids():
    return np.unique(C["rid"]).astype(int)


def model_decision(st, a_cmd, k_cmd, cap, chain=True, k_gain=None):
    """st: dict x, y, yaw, v, a_real, launch_t, k_real -> st after one 0.2 s decision (= plantsim.PlantEnv._chain +
    minisim VecEnv.step)."""
    st = dict(st)
    a_u = min(a_cmd, 0.0) if st["v"] >= cap else a_cmd
    a_u = float(np.clip(a_u, -8.0, 8.0))                 # the policy action range
    k = float(np.clip(k_cmd, -0.46, 0.46))
    for _ in range(2):
        v = st["v"]
        if chain:
            a = min(a_u, CHAIN["a_max"])
            a = CHAIN["a_min"] if a <= CHAIN["hard_brake"] else a
            rest = v < CHAIN["hold_v"]
            wait = rest and a > 0 and st["launch_t"] < CHAIN["launch_dead"] + CHAIN["hold_v"] / max(a, 1e-3)
            st["launch_t"] = st["launch_t"] + DT if (rest and a > 0) else 0.0
            tau = CHAIN["tau_hard"] if a <= CHAIN["hard_brake"] else CHAIN["tau"]
            lag = st["a_real"] + ((0.0 if wait else a) - st["a_real"]) * (DT / (tau + DT))
            st["a_real"] = a if (rest and a > 0 and not wait) else lag
            g = k_gain(v) if k_gain else (CHAIN["k_gain_slow"] if v < CHAIN["k_slow_v"] else 1.0)
            st["k_real"] += (k * g - st["k_real"]) * (DT / (CHAIN["tau_k"] + DT))
            ae, ke = st["a_real"], st["k_real"]
        else:
            ae, ke = a_u, k
        v2 = min(max(v + ae * DT, 0.0), 30.0)
        d = 0.5 * (v + v2) * DT
        mid = st["yaw"] + 0.5 * ke * d
        st["x"] += d * math.cos(mid)
        st["y"] += d * math.sin(mid)
        st["yaw"] += ke * d
        st["v"] = v2
    return st


def decisions(rid):
    """Indices (ticks) where a decision starts within run rid, plus the final tick."""
    idx = np.nonzero(C["rid"] == rid)[0]
    return idx[::HOLD]


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def label(v, a, k):
    if v < 0.05 and a <= 0:
        return "stand"
    if v < 0.5 and a > 0:
        return "launch"
    if a <= -5:
        return "hard<=-5"
    if a < -0.3:
        return "brake"
    if a > 2.2:
        return "high>2.2"
    if a > 0.3:
        return "accel"
    return "cruise"


def kind(rid):
    return ["brake"] * 7 + ["launch"] * 4 + ["vmax"] + ["steer"] * 15 + ["random"] * 4 + ["slope"] * 3


KIND = kind(0)
for r_ in range(len(KIND)):
    CAP[r_] = {"brake": 8.33, "launch": 8.33, "vmax": 10.0, "steer": 12.0}.get(KIND[r_], 10.0)


def evaluate(chain=True, k_gain=None, horizon=10, kinds=None):
    rows = []                              # (rid, kind, label, v, a, k, dv, dyaw, d_along, d_cross, open-loop pos err)
    for rid in run_ids():
        if kinds and KIND[rid] not in kinds:
            continue
        di = decisions(rid)
        st = None
        for j in range(len(di) - 1):
            i0, i1 = di[j], di[j + 1]
            if np.isnan(C["a_cmd"][i0]) or C["hit"][i1] > 0:
                break
            true0 = dict(x=C["x"][i0], y=C["y"][i0], yaw=C["yaw"][i0], v=max(C["v"][i0], 0.0))
            if st is None:
                st = dict(true0, a_real=0.0, launch_t=0.0, k_real=C["k_cmd"][i0])
            st = dict(st, **true0)                       # pose and speed from CARLA, chain state carried on
            a, k = C["a_cmd"][i0], C["k_cmd"][i0]
            nxt = model_decision(st, a, k, CAP[rid], chain, k_gain)
            ex, ey = nxt["x"] - C["x"][i1], nxt["y"] - C["y"][i1]
            yaw1 = C["yaw"][i1]
            along = ex * math.cos(yaw1) + ey * math.sin(yaw1)
            cross = -ex * math.sin(yaw1) + ey * math.cos(yaw1)
            ol = np.nan                                  # open loop over `horizon` decisions
            if j + horizon < len(di) and not np.isnan(C["a_cmd"][di[j:j + horizon]]).any() and C["hit"][di[j + horizon]] == 0:
                s2 = dict(st)
                for h in range(horizon):
                    s2 = model_decision(s2, C["a_cmd"][di[j + h]], C["k_cmd"][di[j + h]], CAP[rid], chain, k_gain)
                ie = di[j + horizon]
                ol = math.hypot(s2["x"] - C["x"][ie], s2["y"] - C["y"][ie])
            rows.append((rid, KIND[rid], label(true0["v"], a, k), true0["v"], a, k, nxt["v"] - max(C["v"][i1], 0.0),
                         wrap(nxt["yaw"] - yaw1), along, cross, ol))
            st = dict(nxt)                               # chain state for the next decision
    return rows


def table(rows, title):
    print(f"\n== {title}")
    print(f"{'regime':10s} {'n':>5s} {'|dv| p50/p90 [m/s]':>20s} {'|dyaw| p90 [deg]':>17s} {'|along| p90':>12s} "
          f"{'|cross| p90':>12s} {'open-loop 2 s p50/p90 [m]':>27s}")
    labs = ["stand", "launch", "cruise", "accel", "high>2.2", "brake", "hard<=-5", "ALL"]
    for lb in labs:
        rr = [r for r in rows if lb == "ALL" or r[2] == lb]
        if not rr:
            continue
        A = np.array([r[6:] for r in rr], np.float64)
        ol = A[:, 4][~np.isnan(A[:, 4])]
        print(f"{lb:10s} {len(rr):5d} {np.percentile(abs(A[:, 0]), 50):9.3f} / {np.percentile(abs(A[:, 0]), 90):6.3f}"
              f" {np.degrees(np.percentile(abs(A[:, 1]), 90)):17.2f} {np.percentile(abs(A[:, 2]), 90):12.3f}"
              f" {np.percentile(abs(A[:, 3]), 90):12.3f} "
              + (f"{np.percentile(ol, 50):13.2f} / {np.percentile(ol, 90):6.2f}" if len(ol) else "     -"))


def steer_gain():
    """Realized / commanded curvature in the steady part of each steer step (ticks 2..3 of each decision), by speed."""
    print("\n== curvature gain (realized yaw rate / v / commanded k), decisions 3-5 of each 1 s step")
    out = {}
    for rid in run_ids():
        if KIND[rid] not in ("steer", "random"):
            continue
        di = decisions(rid)
        for j in range(1, len(di) - 1):
            i0 = di[j]
            k = C["k_cmd"][i0]
            if np.isnan(k) or abs(k) < 0.02 or C["k_cmd"][di[j - 1]] != k:      # same k as the previous decision
                continue
            seg = np.arange(i0, i0 + HOLD + 1)
            v = C["v"][seg]
            if v.min() < 1.0:
                continue
            yr = wrap(np.diff(C["yaw"][seg])) / DT_C
            kr = float(np.mean(yr / (0.5 * (v[1:] + v[:-1]))))
            vb = int(round(float(v.mean()) / 2.0) * 2)
            out.setdefault(vb, []).append(kr / k)
    for vb in sorted(out):
        g = np.array(out[vb])
        print(f"  v ~ {vb:2d} m/s: n {len(g):4d}  gain median {np.median(g):.3f}  p10 {np.percentile(g, 10):.3f}"
              f"  p90 {np.percentile(g, 90):.3f}")
    return {vb: float(np.median(g)) for vb, g in out.items()}


if __name__ == "__main__":
    print("runs:", {k_: KIND.count(k_) for k_ in dict.fromkeys(KIND)}, " ticks", len(rec),
          " collisions in runs", sorted(set(C["rid"][C["hit"] > 0].astype(int))))
    flat = ("brake", "launch", "vmax", "steer", "random")
    table(evaluate(True, kinds=flat), "minisim model (CHAIN), flat runs")
    table(evaluate(False, kinds=flat), "ideal model (no chain), flat runs")
    table(evaluate(True, kinds=("slope",)), "minisim model (CHAIN), slope runs 4-15 deg (sim is flat)")
    g = steer_gain()
    # brake: realized deceleration per command (mean over the braking phase above 1 m/s)
    print("\n== brake steps: realized decel [m/s^2] above 1 m/s (deploy: <= -5 -> stop_request, brake 1.0)")
    for rid in run_ids():
        if KIND[rid] != "brake":
            continue
        sel = (C["rid"] == rid) & (C["a_cmd"] < -0.5) & (C["v"] > 1.0)
        ii = np.nonzero(sel)[0]
        if len(ii) > 4:
            ii = ii[4:]                                          # past the first 0.2 s
            acc = np.diff(C["v"][ii[0]:ii[-1] + 1]) / DT_C
            print(f"  cmd {C['a_cmd'][ii[0]]:5.1f}: realized {acc.mean():6.2f}  (brake pedal {C['brk'][ii].mean():.2f})")
    print("\n== v_max run (rl launch v_max 10 m/s, a = 2): speed after 6 / 9 / 12 s, minisim caps positive accel at 10")
    ii = np.nonzero(C["rid"] == KIND.index("vmax"))[0]
    for ts in (6.0, 9.0, 12.0):
        j = ii[min(len(ii) - 1, int(ts / DT_C))]
        print(f"  t {ts:4.1f}: v {C['v'][j]:.2f}")
