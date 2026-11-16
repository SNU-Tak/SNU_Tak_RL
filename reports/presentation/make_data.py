"""Numbers for build_deck.js -> data.json.
    python make_data.py --eval <eval log> --rl-log ../../runs/sim_v3/rl12/log.jsonl --rl-name "라운드 12 RL 600"
The eval log is reeval.py output: lines "<ckpt> replay|reactive score .. / at_fault .. / collision .. / offroad ..
/ progress_ratio .. / goal ..", BC first, RL second.
"""
import argparse
import collections
import datetime
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "drivesim"))
import plantsim as P  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--eval", required=True)
ap.add_argument("--rl-log", required=True)
ap.add_argument("--rl-name", required=True)
ap.add_argument("--snu-moving", type=int, default=4719)
ap.add_argument("--next-snu", default="PlanT + SNU 15,051개 창으로 BC를 다시 학습한 뒤 같은 RL 설정으로 학습 중. "
                                      "SNU 검증 창을 따로 평가하고, 배포 입력 30 km/h가 학습 분포 안으로 들어옴")
ap.add_argument("--videos", default="videos.json")
ap.add_argument("--frame", default="")
ap.add_argument("--snu-val", type=int, default=118)
A = ap.parse_args()

toks = P.select_tokens(os.path.join(HERE, "..", "..", "datasets", "sim_v4"), "plant_snu")
types = collections.Counter(t.split("__")[0] for t in toks if not P.is_snu(t))

res = {}                       # split -> ckpt -> mode; lines "plant:<ckpt> ..." / "snu:<ckpt> ..." (no prefix = plant)
for line in open(A.eval):
    m = re.match(r"(?:(plant|snu):)?(\S+) (replay|reactive)\s+(.*)", line.strip())
    if not m:
        continue
    kv = dict(re.findall(r"(\w+) ([\d.]+)", m.group(4)))
    res.setdefault(m.group(1) or "plant", {}).setdefault(m.group(2), {})[m.group(3)] = {
        "goal": round(100 * float(kv["goal"]), 1), "progress": round(100 * float(kv["progress_ratio"]), 1),
        "at_fault": round(100 * float(kv["at_fault"]), 1), "offroad": round(100 * float(kv["offroad"]), 1),
        "collision": round(100 * float(kv["collision"]), 1), "score": float(kv["score"])}
bc, rl = list(res["plant"].values())[:2]
snu = list(res["snu"].values())[:2] if "snu" in res else None

curve = {"name": A.rl_name.split(" RL")[0], "iters": [], "reac_fault": [], "rep_fault": []}
for line in open(A.rl_log):
    d = json.loads(line)
    if "eval" in d:
        curve["iters"].append(str(d["iter"]))
        curve["reac_fault"].append(round(100 * d["eval_reactive"]["at_fault"], 1))
        curve["rep_fault"].append(round(100 * d["eval"]["at_fault"], 1))
        if "eval_snu_reactive" in d:
            curve.setdefault("snu_reac_fault", []).append(round(100 * d["eval_snu_reactive"]["at_fault"], 1))

def delta(k, key, unit="%p"):
    return f"{rl[k][key] - bc[k][key]:+.1f} {unit}"

out = {
    "date": datetime.date.today().isoformat(),
    "data": {"plant_windows": sum(types.values()), "snu_windows": sum(P.is_snu(t) for t in toks),
             "snu_moving": A.snu_moving, "top_types": types.most_common(12)},
    "curve": curve,
    "results": {"rl_name": A.rl_name, "n_windows": 273, "bc": bc, "rl": rl, "notes": [
        f"반응형 과실 충돌 {bc['reactive']['at_fault']:.1f} → {rl['reactive']['at_fault']:.1f} %, "
        f"로그 재생 {bc['replay']['at_fault']:.1f} → {rl['replay']['at_fault']:.1f} % (검증 창 1개 = 0.37 %p)",
        f"목표 도달은 로그 재생 {delta('replay', 'goal')}, 반응형 {delta('reactive', 'goal')}; "
        f"오프로드 {bc['reactive']['offroad']:.1f} → {rl['reactive']['offroad']:.1f} % (반응형)",
    ]},
    "results_snu": None if snu is None else {"n_windows": A.snu_val, "bc": snu[0], "rl": snu[1]},
    "videos": json.load(open(os.path.join(HERE, A.videos))),
    "frame": A.frame,
    "next_snu": A.next_snu,
}
json.dump(out, open(os.path.join(HERE, "data.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps(out["results"], ensure_ascii=False)[:600])
