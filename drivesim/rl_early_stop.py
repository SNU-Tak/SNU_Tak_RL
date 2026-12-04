"""Stop the RL unit when: past MIN_IT and no new best mean eval strict success (else score; eval, eval_reactive, eval_snu, eval_snu_reactive)
for PATIENCE iters; value loss > 1 on 3 consecutive iters; KL > 1 on 5 consecutive iters; or the unit ends.
Prints one verdict line and exits. Defaults from sim_v4 (best @500, longest gap between new bests 150).
Usage: rl_early_stop.py <log.jsonl> <unit> [min_it 500] [patience 150] [metric all|snu]
(snu = mean of eval_snu, eval_snu_reactive: the deploy map; sim_v4 on it: best @500, longest gap 200 -> use 500 200 snu)      self-check: rl_early_stop.py --selftest"""
import json
import os
import subprocess
import sys
import time

KS = ("eval", "eval_reactive", "eval_snu", "eval_snu_reactive")


def verdict(L, min_it=500, pat=150, ks=KS, from_it=0):
    # strict success when the log has it (12-04: goal reached, no collision, no off-road = the CARLA eval's unit), else score
    m = lambda e: e.get("strict", e["score"])  # noqa: E731
    ev = [(d["iter"], sum(m(d[k]) for k in ks if k in d) / max(1, sum(k in d for k in ks))) for d in L
          if any(k in d for k in ks) and d["iter"] >= from_it]     # from_it: ignore evals before (curriculum)
    v = [d.get("Loss/value_loss", 0) for d in L[-3:]]
    k = [d.get("Loss/kl", 0) for d in L[-5:]]
    if len(v) == 3 and min(v) > 1.0:
        return f"VALUE_DIVERGED iter {L[-1]['iter']} {v}"
    if len(k) == 5 and min(k) > 1.0:
        return f"KL_DIVERGED iter {L[-1]['iter']} {k}"
    if ev:
        bi, bs = max(ev, key=lambda x: x[1])
        if ev[-1][0] >= min_it and ev[-1][0] - bi >= pat:
            return f"PLATEAU at iter {ev[-1][0]}: best mean eval score {bs:.4f} at iter {bi}"


def read(log):
    out = []
    for line in open(log):
        line = line.replace("\0", "").strip()       # a crash can leave NUL padding
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


if __name__ == "__main__":
    if sys.argv[1] == "--selftest":
        mk = lambda it, s: {"iter": it, **{k: {"score": s} for k in KS}}   # noqa: E731
        assert verdict([mk(i, 0.8 + 0.001 * min(i, 500)) for i in range(50, 651, 50)]).startswith("PLATEAU at iter 650")
        assert verdict([mk(i, 0.8 + 0.001 * min(i, 500)) for i in range(50, 601, 50)]) is None
        assert verdict([mk(i, 0.8 + 0.001 * min(i, 100)) for i in range(50, 401, 50)]) is None   # before min_it
        assert verdict([{"iter": i, "Loss/value_loss": 2.0} for i in range(3)]).startswith("VALUE")
        assert verdict([mk(i, 0.8 + 0.001 * min(i, 500)) for i in range(50, 701, 50)], 500, 200, KS[2:]).startswith("PLATEAU at iter 700")
        assert verdict([mk(i, 0.9 if i == 100 else 0.5 + 0.0002 * i) for i in range(50, 701, 50)], 500, 200, KS, 250) is None
        assert verdict([{"iter": i, **{k: {"score": 0.9, "strict": 0.1 + 0.001 * min(i, 300)} for k in KS}}
                        for i in range(50, 701, 50)], 500, 200).startswith("PLATEAU at iter 700: best mean eval score 0.4000 at iter 300")
        print("selftest ok")
        sys.exit()
    log, unit = sys.argv[1], sys.argv[2]
    min_it = int(sys.argv[3]) if len(sys.argv) > 3 else 500
    from_it = int(sys.argv[6]) if len(sys.argv) > 6 else 0
    pat = int(sys.argv[4]) if len(sys.argv) > 4 else 150
    ks = KS[2:] if len(sys.argv) > 5 and sys.argv[5] == "snu" else KS
    while True:
        if subprocess.run(["systemctl", "--user", "is-active", "-q", unit]).returncode != 0:
            res = subprocess.run(["systemctl", "--user", "show", "-p", "Result", "--value", unit],
                                 capture_output=True, text=True).stdout.strip()
            print("UNIT_ENDED", res)
            break
        r = verdict(read(log), min_it, pat, ks, from_it) if os.path.exists(log) else None
        if r:
            subprocess.run(["systemctl", "--user", "stop", unit])
            print("STOPPED", r)
            break
        time.sleep(60)
