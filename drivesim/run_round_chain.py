"""Unattended round chain (user plan 2026-11-26), run as a systemd unit so it survives the Claude session:
  1. wait for the running RL unit (sim_v5) to end (rl_early_stop.py ... 500 200 snu stops it on a plateau);
     still improving at the end (best SNU eval within the last PATIENCE iters) -> continue from rl/last.pt (rl_ext)
  2. compare on the same SNU / PlanT val windows, chain on and off: sim_v4 best (its own code, worktree), sim_v5 BC,
     sim_v5 best RL  -> runs/<run>/compare.jsonl; videos BC vs RL (BC fails & RL ok, RL fails) -> runs/<run>/videos
  3. next round sim_v6 with the current code: BC from scratch + RL, same early stop / extension, same compare + videos
  4. touch runs/ROUND_CHAIN_DONE (the session then reports and hands the GPU over)
Log: runs/round_chain.log. Every step is skipped when its output already exists, so a restart resumes."""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "runs")
PY = "/home/ym/miniconda3/envs/plant2/bin/python"
FFMPEG = "/home/ym/miniconda3/envs/isaac_curobo/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"
V4 = ("../../plant2_v4code/drivesim", "../runs/sim_v4/rl/rl_00500.pt")
DATA = os.environ.get("ROUND_DATA", "../datasets/sim_v5")   # sim_v8: SNU re-extracted (stuck ends kept, contact shrink 0.3)
COMMON = ["--data", DATA, "--sources", "plant_snu", "--snu-buses", "0"]
MIN_IT, PAT, EXT_ITERS = 500, 200, 600
sys.path.insert(0, HERE)
import rl_early_stop as R  # noqa: E402


def log(*a):
    print(time.strftime("%m-%d %H:%M:%S"), *a, flush=True)


def sh(cmd, **kw):
    log("$", " ".join(cmd) if isinstance(cmd, list) else cmd)
    return subprocess.run(cmd, cwd=HERE, **kw)


def active(unit):
    return subprocess.run(["systemctl", "--user", "is-active", "-q", unit]).returncode == 0


def snu_curve(rl_dir):
    L = R.read(os.path.join(rl_dir, "log.jsonl")) if os.path.exists(os.path.join(rl_dir, "log.jsonl")) else []
    return [(d["iter"], (d["eval_snu"]["score"] + d["eval_snu_reactive"]["score"]) / 2) for d in L if "eval_snu" in d]


def best_ckpt(run):
    """(path, iter, score) of the best SNU-eval checkpoint over rl/ and rl_ext/."""
    out = []
    for sub in ("rl", "rl_ext", "rl_ext2"):
        for it, s in snu_curve(os.path.join(RUNS, run, sub)):
            p = os.path.join(RUNS, run, sub, f"rl_{it:05d}.pt")
            if os.path.exists(p):
                out.append((p, f"{sub}:{it}", s))
    return max(out, key=lambda x: x[2])


def gpu_unit(unit, cmd, mem="30G"):
    sh(["systemctl", "--user", "reset-failed", unit], stderr=subprocess.DEVNULL)
    sh(["systemd-run", "--user", "--unit", unit, "-p", f"MemoryMax={mem}", "-p", f"WorkingDirectory={HERE}",
        "--setenv=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True", "/bin/bash", "-c", cmd])


def watch_rl(unit, log_path, min_it):
    """Block until the RL unit ends; the early stop stops it on a plateau / divergence."""
    while not os.path.exists(log_path) and active(unit):
        time.sleep(30)
    r = sh([PY, "rl_early_stop.py", log_path, unit, str(min_it), str(PAT), "snu"], capture_output=True, text=True)
    log("early stop:", r.stdout.strip())
    return r.stdout


def rl_round(run, bc=True):
    """BC (optional) + RL + extension for runs/<run>; returns when done."""
    out = os.path.join(RUNS, run)
    unit = f"plant2-{run.replace('_', '-')}"
    if not os.path.exists(os.path.join(out, "rl", "log.jsonl")):
        env = "" if bc else "SKIP_BC=1 "
        gpu_unit(unit, f"{env}DATA={DATA} SOURCES=plant_snu SNU_BUSES=0 PY={PY} ./run_sim_pipeline.sh {run} "
                       f">> ../runs/{run}.pipeline.log 2>&1")
        time.sleep(60)
        while active(unit) and not os.path.exists(os.path.join(out, "rl")):
            time.sleep(60)                                     # BC
    verdict = watch_rl(unit, os.path.join(out, "rl", "log.jsonl"), MIN_IT) if active(unit) else "UNIT_ENDED"
    curve = snu_curve(os.path.join(out, "rl"))
    if not curve:
        raise SystemExit(f"{run}: no RL evals; see runs/{run}.pipeline.log")
    last = curve[-1][0]
    bi = max(curve, key=lambda x: x[1])[0]
    ok_end = "UNIT_ENDED success" in verdict or (verdict == "UNIT_ENDED" and last >= 900)   # ran to the end, no crash
    if ok_end and last - bi < PAT and not os.path.exists(os.path.join(out, "rl_ext")):
        log(f"{run}: still improving at {last} (best {bi}) -> extension {EXT_ITERS} iters")
        gpu_unit(unit + "-ext", f"{PY} train_rl.py --init ../runs/{run}/rl/last.pt --ref ../runs/{run}/bc/last.pt "
                                f"--out ../runs/{run}/rl_ext --device cuda --iters {EXT_ITERS} {' '.join(COMMON)} "
                                f">> ../runs/{run}/rl_ext.log 2>&1")
        time.sleep(60)
        watch_rl(unit + "-ext", os.path.join(out, "rl_ext", "log.jsonl"), 0)


def compare(run, prev=None):
    out = os.path.join(RUNS, run)
    path, tag, s = best_ckpt(run)
    log(f"{run} best {tag} SNU {s:.4f}")
    res = os.path.join(out, "compare.jsonl")
    if not os.path.exists(res):
        jobs = [(V4[0], V4[1], "both"), (".", f"../runs/{run}/bc/last.pt", "on"), (".", path, "both")]
        if prev:
            jobs.insert(2, (".", best_ckpt(prev)[0], "both"))
        with open(res + ".tmp", "w") as f:
            for code, ck, ch in jobs:
                r = sh(["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=30G", PY, "eval_compare.py",
                        "--code", code, "--ckpt", ck, "--data", DATA, "--chain", ch], capture_output=True, text=True)
                for line in r.stdout.splitlines():
                    if line.startswith("{"):
                        f.write(line + "\n")
                if r.returncode:
                    log("eval failed", ck, r.stderr[-800:])
        os.replace(res + ".tmp", res)
    vids = os.path.join(out, "videos")
    if not os.path.exists(vids):
        for pick in ("fail_first", "last_fails"):
            sh(["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=30G", f"--setenv=FFMPEG={FFMPEG}", PY,
                "render_compare.py", "--data", DATA, "--ckpt", f"BC=../runs/{run}/bc/last.pt", "--ckpt", f"RL={path}",
                "--reactive", "--pick", pick, "--n", "3", "--out", vids])
    json.dump({"best": path, "tag": tag, "snu": s}, open(os.path.join(out, "best.json"), "w"))


if __name__ == "__main__":
    if len(sys.argv) > 1:                 # one round: run_round_chain.py <run> [prev]  -> runs/<run>/ROUND_DONE
        run, prev = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else None)
        rl_round(run, bc=True)
        compare(run, prev=prev)
        open(os.path.join(RUNS, run, "ROUND_DONE"), "w").write(time.strftime("%F %T\n"))
        log(f"ROUND {run} DONE")
        sys.exit()
    rl_round("sim_v5", bc=False)          # 2026-11-26 chain (done)
    compare("sim_v5")
    rl_round("sim_v6", bc=True)
    compare("sim_v6", prev="sim_v5")
    open(os.path.join(RUNS, "ROUND_CHAIN_DONE"), "w").write(time.strftime("%F %T\n"))
    log("ROUND CHAIN DONE")
