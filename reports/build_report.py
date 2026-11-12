#!/usr/bin/env python3
"""Progress report (Korean) -> HTML -> PDF via headless Chrome.

    python reports/build_report.py
reads runs/sim_v1/{bc/log.json, r*/log.jsonl, rl/log.jsonl (live round 6)}, reports/extra.json
writes reports/sim_policy_report.html and reports/sim_policy_report_20261111.pdf
(the 2026-11-10 PDF was made by the previous version of this script).
"""
import base64
import datetime
import io
import json
import os
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports")
RUNS = os.path.join(ROOT, "runs", "sim_v1")
for f in font_manager.findSystemFonts():
    if "NotoSansCJK-Regular" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 8.5, "axes.spines.top": False,
                     "axes.spines.right": False})
C_REP, C_REA = "#1f5fa8", "#c07a12"


def load(p, lines=False):
    p = os.path.join(ROOT, p)
    if not os.path.exists(p):
        return [] if lines else {}
    with open(p) as f:
        return [json.loads(x) for x in f if x.strip()] if lines else json.load(f)


extra = load("reports/extra.json")
ROUNDS = {k: load(f"runs/sim_v1/{k}/log.jsonl", lines=True)
          for k in ("r1_critic1e3", "r2_dones_bug", "r3_lr5e5", "r4_lr2e5", "r5_fault2", "rl")}
TRIES = {k: load(f"runs/sim_v1/{k}/log.jsonl", lines=True)
         for k in ("rl_try1_epochs4", "rl_try2_klsched", "rl_try3_critic_norm", "rl_try4_gamma998",
                   "rl_try5_uncapped", "rl_try6_from_rl250")}
R6 = ROUNDS["rl"]
R6_TIME = datetime.datetime.fromtimestamp(os.path.getmtime(os.path.join(RUNS, "rl", "log.jsonl")))


def pct(x):
    return f"{100 * x:.1f}%"


def evals(log):
    return [r for r in log if "eval" in r]


def select(log):
    """Selection rule (ITERATION_LOG round 4): reactive at-fault <= 3.0 % and replay at-fault <= 5.5 %,
    highest mean of replay and reactive score. Returns (row, True) or (last eval row, False)."""
    ok = [r for r in evals(log) if "eval_reactive" in r and r["eval_reactive"]["at_fault"] <= 0.030
          and r["eval"]["at_fault"] <= 0.055]
    if ok:
        return max(ok, key=lambda r: r["eval"]["score"] + r["eval_reactive"]["score"]), True
    ev = evals(log)
    return (ev[-1] if ev else None), False


def fig_png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def eval_figure():
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.4))
    for row, (key, name) in enumerate((("r4_lr2e5", "4라운드 (512개 창, sim_v1)"),
                                       ("rl", f"6라운드 (646개 창, sim_v2, 진행 중 {R6[-1]['iter']}회)"))):
        ev = evals(ROUNDS[key])
        it = [r["iter"] for r in ev]
        sel, _ = select(ROUNDS[key])
        for col, m in enumerate(("score", "at_fault")):
            ax = axs[row, col]
            k = 100 if m == "at_fault" else 1
            ax.plot(it, [k * r["eval"][m] for r in ev], "o-", ms=2.5, lw=1.2, color=C_REP, label="로그 재생")
            ax.plot(it, [k * r["eval_reactive"][m] for r in ev], "s-", ms=2.5, lw=1.2, color=C_REA,
                    label="반응형(IDM)")
            if m == "at_fault":
                ax.axhline(5.5, color=C_REP, ls=":", lw=0.8)
                ax.axhline(3.0, color=C_REA, ls=":", lw=0.8)
                ax.set_ylabel("과실 충돌 [%]")
                ax.set_ylim(0, 11)
            else:
                ax.set_ylabel("점수")
                ax.set_ylim(0.68, 0.9)
            if sel:
                ax.axvline(sel["iter"], color="#888", lw=0.8, ls="--")
            ax.set_title(f"{name}: {'점수' if m == 'score' else '과실 충돌률'}", fontsize=8.5)
            ax.set_xlabel("PPO 반복")
            ax.set_xlim(0, 1500 if key == "r4_lr2e5" else 900)
        axs[row, 0].legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    return f'<img src="{fig_png(fig)}" style="width:100%">'


def train_figure():
    """Round 6 training episodes (stochastic policy, random starts, 50 % reactive), 10-iteration moving mean."""
    it = [r["iter"] for r in R6]

    def ma(xs, n=10):
        return [sum(xs[max(0, i - n + 1):i + 1]) / len(xs[max(0, i - n + 1):i + 1]) for i in range(len(xs))]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 1.9))
    for ax, k, t, s in zip(axs, ("ep/return", "ep/at_fault", "Loss/value_loss"),
                           ("에피소드 반환값", "과실 충돌률 [%]", "value loss (로그 값)"), (1, 100, 1)):
        ys = [s * r[k] for r in R6]
        ax.plot(it, ys, color="#bbb", lw=0.6)
        ax.plot(it, ma(ys), color=C_REP, lw=1.3)
        ax.set_title(t, fontsize=8.5)
        ax.set_xlabel("PPO 반복")
    axs[0].set_ylim(-1, 0.8)
    axs[1].set_ylim(0, 25)
    fig.tight_layout()
    return f'<img src="{fig_png(fig)}" style="width:100%">'


# ----------------------------------------------------------------------------- tables from the logs
def extra_table():
    ev = extra.get("clean_eval", {})
    rows = "".join(
        f"<tr><td>{n}</td><td>{m['score']:.3f}</td><td>{pct(m['at_fault'])}</td><td>{pct(m['collision'])}</td>"
        f"<td>{pct(m['offroad'])}</td><td>{m['progress_ratio']:.2f}</td><td>{pct(m['goal'])}</td>"
        f"<td>{pct(m.get('interventions', 0))}</td></tr>" for n, m in ev.items())
    return ("<table class='num'><tr><th>정책</th><th>점수</th><th>과실 충돌</th><th>전체 충돌</th><th>오프로드</th>"
            "<th>진행률</th><th>목표 도달</th><th>투영 개입</th></tr>" + rows + "</table>")


def m5(e):
    return f"{e['score']:.3f} / {pct(e['at_fault'])}"


ROUND_TEXT = {
    "r1_critic1e3": ("1", "기본 설정: grasp/insertion PolicyFlow cfg, critic lr 1e-3", "value loss 발산 (86회 21, 131회 63) → 수동 중단"),
    "r2_dones_bug": ("2", "critic lr 1e-3 → 3e-4", "watchdog 중단 (122회부터 value loss &gt; 1). 원인: dones 버그"),
    "r3_lr5e5": ("3", "dones = term | time_out (버그 수정)", "critic 정상. 95회 충돌: 모든 미니배치 KL-skip (actor lr 5e-5 과대)"),
    "r4_lr2e5": ("4", "actor lr 5e-5 → 2e-5, 전부 skip돼도 계속", "1,500회 완주 (368분). ~850회부터 과실 충돌 상승"),
    "r5_fault2": ("5", "과실 충돌 벌점 −1 → −2", "~500회에서 중단: 같은 반복의 4라운드보다 나쁨"),
    "rl": ("6", "논문 그대로의 DriveRL 보상, sim_v2, 646개 창", f"진행 중 ({R6[-1]['iter'] if R6 else 0}회째)"),
}


def round_table():
    rows = ""
    for key, log in ROUNDS.items():
        n, change, stop = ROUND_TEXT[key]
        sel, ok = select(log)
        if sel is None:
            continue
        e, q = sel["eval"], sel.get("eval_reactive")
        tag = f"{sel['iter']}{' ★' if ok else ' (마지막)'}"
        rows += (f"<tr><td>{n}</td><td>{change}</td><td>{tag}</td><td>{m5(e)}</td><td>{m5(q) if q else '-'}</td>"
                 f"<td>{e['progress_ratio']:.2f}</td><td>{pct(e['goal'])}</td><td>{log[-1]['iter']}</td>"
                 f"<td>{stop}</td></tr>")
    t = TRIES
    vl = max(max(r.get("Loss/value_loss", 0) for r in v) for v in t.values() if v)
    its = ", ".join(f"{k.split('_', 2)[2]} {v[-1]['iter']}" for k, v in t.items() if v)
    rows += (f"<tr class='old'><td>사전</td><td>rl_try1~6 (버그 수정 전, dones 버그 포함): epoch 4, KL 스케줄, "
             f"critic 정규화, γ 0.998, 진행 상한 제거, RL 250에서 재개</td><td colspan=3>재생 평가만 있음. 최고 "
             f"try5 250회 0.807 / 2.0%, 그러나 가치 추정이 1.6 → 6.4로 표류. 최대 value loss {vl:.1f}</td>"
             f"<td colspan=2>-</td><td>{its}</td><td>모두 폐기 (BC 60k에서 다시 시작)</td></tr>")
    return ("<table class='num'><tr><th style='width:4%'>R</th><th style='width:21%'>바꾼 것</th><th>선택 eval (반복)</th><th>재생 점수 / 과실</th>"
            "<th>반응형 점수 / 과실</th><th>진행률</th><th>목표</th><th>총 반복</th><th style='width:19%'>종료 사유</th></tr>"
            + rows + "</table>")


def r6_table():
    rows = "".join(
        f"<tr><td>{r['iter']}</td><td>{m5(r['eval'])}</td><td>{pct(r['eval']['collision'])}</td>"
        f"<td>{r['eval']['progress_ratio']:.2f}</td><td>{pct(r['eval']['goal'])}</td>"
        f"<td>{m5(r['eval_reactive'])}</td><td>{pct(r['eval_reactive']['collision'])}</td>"
        f"<td>{r['eval_reactive']['progress_ratio']:.2f}</td><td>{pct(r['eval_reactive']['goal'])}</td></tr>"
        for r in evals(R6))
    return ("<table class='num'><tr><th rowspan=2>반복</th><th colspan=4>로그 재생</th><th colspan=4>반응형 (IDM)</th></tr>"
            "<tr><th>점수 / 과실</th><th>전체 충돌</th><th>진행률</th><th>목표</th><th>점수 / 과실</th><th>전체 충돌</th>"
            "<th>진행률</th><th>목표</th></tr>" + rows + "</table>")


def r6_status():
    if not R6:
        return "<p>6라운드 로그 없음.</p>"
    last = R6[-1]
    sel, ok = select(R6)
    tail = R6[-20:]
    avg = lambda k: sum(r[k] for r in tail) / len(tail)  # noqa: E731
    skipped = sum(r["Loss/kl_skipped_steps"] for r in R6)
    return (f"<p><b>진행 중, {last['iter']}회째</b> (로그 기준 {R6_TIME:%Y-%m-%d %H:%M} KST, 경과 {last['min']:.0f}분, "
            f"900회 예정). 최근 20회 평균: 학습 에피소드 반환값 {avg('ep/return'):.2f}, 과실 충돌 {pct(avg('ep/at_fault'))}, "
            f"목표 도달 {pct(avg('ep/goal'))}, value loss {avg('Loss/value_loss'):.1e}, 근사 KL {avg('Loss/kl'):.3f}, "
            f"BC 참조 KL 계수 {last['Loss/bc_ref_kl_coef']}, 탐색 σ {last['Policy/mean_noise_std']:.4f}. "
            f"KL-skip된 미니배치 누적 {skipped:.0f}개. "
            + (f"현재 선택 규칙상 최선은 <b>rl_{sel['iter']:05d}</b>(재생 {m5(sel['eval'])}, 반응형 {m5(sel['eval_reactive'])})."
               if ok else "") + "</p>")


# ----------------------------------------------------------------------------- static content
ARCH_SVG = """
<svg viewBox="0 0 720 250" width="100%" font-family="Noto Sans CJK KR" font-size="11">
 <defs><marker id="a" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
 <g fill="#eef3fa" stroke="#1f5fa8">
  <rect x="10" y="20" width="150" height="34" rx="4"/><rect x="10" y="62" width="150" height="34" rx="4"/>
  <rect x="10" y="104" width="150" height="34" rx="4"/><rect x="10" y="146" width="150" height="34" rx="4"/>
  <rect x="10" y="188" width="150" height="34" rx="4"/>
 </g>
 <g text-anchor="middle"><text x="85" y="36">계획 토큰 2개</text><text x="85" y="49" font-size="9" fill="#555">학습 파라미터 (v2)</text>
  <text x="85" y="78">지도 토큰 (레이 32개)</text><text x="85" y="91" font-size="9" fill="#555">BEV 자리 · 신규 Linear</text>
  <text x="85" y="120">속도 토큰</text><text x="85" y="133" font-size="9" fill="#555">제한속도 + ego 속도(0 초기화)</text>
  <text x="85" y="162">경로 토큰 (20점)</text><text x="85" y="175" font-size="9" fill="#555">+ 목적지 거리(0 초기화)</text>
  <text x="85" y="204">객체 토큰 ≤40개</text><text x="85" y="217" font-size="9" fill="#555">차량·보행자·정적, 클래스별 Linear</text></g>
 <rect x="210" y="70" width="150" height="100" rx="6" fill="#fdf3e3" stroke="#c07a12"/>
 <text x="285" y="105" text-anchor="middle">BERT-medium 인코더</text><text x="285" y="122" text-anchor="middle" font-size="9" fill="#555">8층 · 512차원 · head 8</text>
 <text x="285" y="137" text-anchor="middle" font-size="9" fill="#555">BC에서 미세조정, RL에서 고정</text>
 <rect x="405" y="95" width="110" height="50" rx="6" fill="#eef3fa" stroke="#1f5fa8"/>
 <text x="460" y="116" text-anchor="middle">계획 토큰 → proj</text><text x="460" y="131" text-anchor="middle" font-size="9" fill="#555">조건 벡터 256</text>
 <rect x="560" y="40" width="150" height="70" rx="6" fill="#e8f5e9" stroke="#2e7d32"/>
 <text x="635" y="62" text-anchor="middle">PolicyFlow flow head</text><text x="635" y="78" text-anchor="middle" font-size="9" fill="#555">MLP 512×3 · rectified flow</text>
 <text x="635" y="93" text-anchor="middle" font-size="9" fill="#555">→ u = (a/8, κ/0.25), 5 Hz</text>
 <rect x="560" y="140" width="150" height="70" rx="6" fill="#fbe9e7" stroke="#b23c17"/>
 <text x="635" y="162" text-anchor="middle">안전 투영 (환경 측)</text><text x="635" y="178" text-anchor="middle" font-size="9" fill="#555">경로 통로 TTC &lt; 2 s →</text>
 <text x="635" y="192" text-anchor="middle" font-size="9" fill="#555">가속도 상한</text>
 <g stroke="#555" fill="none" marker-end="url(#a)">
  <path d="M160,37 L210,95"/><path d="M160,79 L210,105"/><path d="M160,121 L210,120"/><path d="M160,163 L210,135"/><path d="M160,205 L210,150"/>
  <path d="M360,120 L405,120"/><path d="M515,110 L560,80"/><path d="M635,110 L635,140"/></g>
 <text x="460" y="235" text-anchor="middle" font-size="9" fill="#2e7d32">RL에서 학습: proj + flow head = 0.92 M</text>
</svg>"""

CSS = """
@page { size: A4; margin: 15mm 14mm; }
body { font-family: 'Noto Sans CJK KR', sans-serif; font-size: 9.3pt; line-height: 1.5; color: #1b1b1b; }
h1 { font-size: 17pt; margin: 0 0 2px; } h2 { font-size: 12.5pt; margin: 16px 0 6px; border-bottom: 1.5px solid #1f5fa8; padding-bottom: 2px; }
h3 { font-size: 10.3pt; margin: 10px 0 4px; } .sub { color: #555; margin-bottom: 10px; }
table { border-collapse: collapse; width: 100%; margin: 5px 0 9px; font-size: 8.2pt; page-break-inside: avoid; }
th, td { border: 1px solid #cfd6df; padding: 2px 4px; text-align: left; vertical-align: top; } th { background: #eef3fa; }
table.num td { white-space: normal; } tr.old td { color: #666; background: #fafafa; }
.box { background: #f6f8fb; border-left: 3px solid #1f5fa8; padding: 5px 10px; margin: 7px 0; page-break-inside: avoid; }
.warn { background: #fff7ec; border-left: 3px solid #c07a12; padding: 5px 10px; margin: 7px 0; page-break-inside: avoid; }
code { font-family: 'NanumGothicCoding', monospace; font-size: 8pt; background: #f2f2f2; padding: 0 2px; }
ul, ol { margin: 3px 0 5px; padding-left: 20px; } li { margin: 1px 0; } .pb { page-break-before: always; }
.small { font-size: 8pt; color: #555; }
"""

ev = extra.get("clean_eval", {})
EXP = ev.get("expert", {})
BC60 = next((m for n, m in ev.items() if "6만" in n), {})
R4SEL, _ = select(ROUNDS["r4_lr2e5"])
R6SEL, R6OK = select(R6)


def summary():
    s = ("<ul>"
         "<li><b>무엇이 있나.</b> CARLA 로그(PlanT 2.0 공개 데이터 + 자체 수집 walkers_v1)를 15초 시나리오 "
         f"{extra.get('n_windows', 18670):,}개로 바꾼 GPU 배치 시뮬레이터(MiniSim 기반), 제어 명령 (a, κ)을 5 Hz로 내는 "
         "PlanT 인코더 + PolicyFlow flow head 정책(2,647만 파라미터), BC → PPO 학습 파이프라인, 결정적 평가(로그 재생·반응형 IDM).</li>")
    if EXP and BC60 and R4SEL:
        s += (f"<li><b>지금까지 최선 (같은 512개 창 재생 평가).</b> 4라운드 <code>r4_lr2e5/rl_00750</code>: 점수 "
              f"{R4SEL['eval']['score']:.3f}, 과실 충돌 {pct(R4SEL['eval']['at_fault'])}. BC 6만 스텝은 {BC60['score']:.3f} / "
              f"{pct(BC60['at_fault'])}, expert 재생은 {EXP['score']:.3f} / {pct(EXP['at_fault'])}. 반응형 평가에서는 "
              f"{R4SEL['eval_reactive']['score']:.3f} / {pct(R4SEL['eval_reactive']['at_fault'])}.</li>")
    if R6SEL:
        s += (f"<li><b>6라운드 진행 중 ({R6[-1]['iter']}/900회).</b> DriveRL 논문 보상을 그대로 쓰고 평가를 646개 창으로 늘렸다. "
              f"{R6SEL['iter']}회 체크포인트가 재생 과실 충돌 {pct(R6SEL['eval']['at_fault'])}, 반응형 "
              f"{pct(R6SEL['eval_reactive']['at_fault'])}로 지금까지 가장 낮다. 대신 진행률이 {R6SEL['eval']['progress_ratio']:.2f}로 "
              f"4라운드(0.90)보다 느리다. 목표 정의와 평가 창이 달라 점수는 직접 비교하지 않는다.</li>")
    s += ("<li><b>가장 큰 교훈은 버그였다.</b> RL의 <code>dones</code>에 시간 초과가 빠져 critic이 이중 bootstrap으로 발산했다. "
          "3라운드 이전의 모든 실행이 영향을 받았고, 하이퍼파라미터로 오해했었다. 수정 후 value loss는 2~3e-5로 평탄하다.</li>"
          "<li><b>결정.</b> 학생 증류는 하지 않는다(인지 = 가림 없는 정답 박스, PlanT 2.0 MAP 트랙과 같은 가정). 최종 정책은 RL 정책이다. "
          "모든 라운드는 BC 6만 스텝에서 새로 시작한다(RL 체크포인트를 이어받지 않음). 체크포인트 선택 규칙을 4라운드부터 고정했다.</li>"
          "<li><b>남은 큰 일.</b> 목적지 정차 시나리오, CARLA 에이전트 이식과 A1/A2/B 평가, 가치 기반 탐색. 재현성(재개, 데이터 manifest, git 커밋)도 아직이다.</li>"
          "</ul>")
    return s


HTML = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>주행 제어 정책 진행 보고</title><style>{CSS}</style></head><body>
<h1>관악캠퍼스 로보택시 주행 제어 정책: 진행 보고</h1>
<div class="sub">2026-11-11 · 배치 시뮬레이터, BC, PolicyFlow PPO 6라운드 · 수치는 모두 학습 로그와 <code>ITERATION_LOG.md</code>에서 생성</div>

<h2>1. 요약</h2>
{summary()}

<h2>2. 전체 구성과 진행 상태</h2>
<table><tr><th>단계</th><th>내용</th><th>상태</th></tr>
<tr><td>데이터 변환</td><td>CARLA 4 Hz 로그 → 15 s·10 Hz 시나리오, ego 재구성, 지도 crop, 실선 차선 비트(sim_v2)</td><td>완료</td></tr>
<tr><td>BC</td><td>flow matching, PlanT-Flow v2 인코더 미세조정, 6만 스텝 (<code>runs/sim_v1/bc/last.pt</code>)</td><td>완료</td></tr>
<tr><td>RL (교사 = 최종 정책)</td><td>PolicyFlow PPO, 인코더 고정, 투영 포함, 50% 반응형 환경</td><td>6라운드 진행 중 (4라운드 결과 확보)</td></tr>
<tr><td>평가 (시뮬레이터)</td><td>검증 경로의 움직이는 창, 결정적(flow x<sub>0</sub> = 0), 로그 재생 + 전부 반응형</td><td>매 50회 자동</td></tr>
<tr><td>목적지 정차</td><td>목적지 ±1 m 정차, 5 s 후 출발 (계획서 시나리오)</td><td>미착수 (관측에 거리 입력만 있음)</td></tr>
<tr><td>CARLA 에이전트·평가</td><td>(a, κ) → throttle·brake·조향 변환, A1 캠퍼스 시나리오, A2 캠퍼스 주행 점수, B Longest6·Bench2Drive</td><td>미착수</td></tr>
<tr><td>가치 기반 탐색</td><td>후보 N개를 짧게 굴려 critic으로 선택 (추론 시 안전 계층)</td><td>미착수</td></tr>
<tr class="old"><td>학생 증류·RL</td><td>시야 안 객체만 보는 학생</td><td><b>제외</b> (아래)</td></tr></table>
<div class="box"><b>학생 증류를 뺀 이유.</b> 인지는 가림 없는 정답 박스로 가정한다. PlanT 2.0의 MAP 트랙과 같은 가정이다.
<code>PlanT/dataset.py</code>는 <code>num_points</code>(라이다 점 수)를 쓰지 않고, <code>PlanT_agent.py</code>는 시뮬레이터 actor에서 박스를 만든다.
carla_garage가 라이다 점 ≤1개인 박스를 버리는 것은 TransFuser++의 인지 라벨용이다(<code>carla_garage/data.py:1011</code>, <code>config.py:387-388</code>).
그래서 교사와 학생의 입력이 같아지고, 최종 정책은 RL 정책이다. 실제 인지 스택을 붙일 때 증류를 다시 검토한다.</div>

<h2>3. 데이터</h2>
<h3>원천과 변환 (<code>drivesim/minisim/scripts/extract_carla.py</code>)</h3>
<table><tr><th>항목</th><th>내용</th></tr>
<tr><td>원천</td><td>PlanT 2.0 공개 데이터(HF, 학습 샘플 505,385개)와 자체 수집 walkers_v1(421,908개: 배경 보행자·무단횡단, 경로별 보행자 밀도와 제한 속도 무작위). expert는 carla_garage autopilot.</td></tr>
<tr><td>창</td><td>15 s, 10 s 간격, 4 Hz → 10 Hz 3차 보간(선형 보간은 곡률 스파이크를 만든다). 좌표는 창 시작점만큼 평행이동한 CARLA 월드 좌표(회전 없음).</td></tr>
<tr><td>지도</td><td>carla_garage BEV h5(0.5 m/px)를 ego 경로와 전체 경로 주위 40 m로 crop. 차도 2, 갓길·주차 1, +4 = 실선 차선(sim_v2).</td></tr>
<tr><td>객체</td><td>차량(주차 차량 포함), 보행자, 정적 물체, 최대 32개(약 130 m). 대기 위치에서 순간이동하는 시나리오 차량은 프레임당 10 m 넘는 점프에서 궤적을 끊는다.</td></tr>
<tr><td>경로·제한 속도</td><td>경로 = 창 끝 60 m 뒤까지의 로그 ego 경로(평활, 모자라면 직선 연장). 창마다 expert가 따른 제한 속도(20~120 km/h).</td></tr>
<tr><td>미포함</td><td>신호등·정지 표지 상태(MiniSim에 신호 상태가 없음), 목적지.</td></tr></table>
<div class="box"><b>ego 재구성.</b> 두 데이터셋 모두 경로의 약 절반에서 expert 속도가 ~1.25초 주기로 ±2 m/s 출렁인다(4 Hz 기준 가속도 최대 ~20 m/s²).
그대로 재생하면 오차 중앙값이 2~3 m였다. 경로 위 진행거리를 1.1초로 평활하고 피드포워드 + 진행 오차 PD로 시뮬레이터 운동 모델에 다시 적분했다.
재생 오차는 0이 되고 BC 라벨도 매끄러워졌다. 재구성이 원본에서 2 m 넘게 벗어나면 창을 버린다.</div>
<table class="num"><tr><th>제외 사유</th><th>PlanT 2.0</th><th>walkers_v1</th></tr>
<tr><td>로그상 ego와 객체가 겹침 (정체 중 끼어 있는 차 등)</td><td>2,601</td><td>2,299</td></tr>
<tr><td>재구성 ego가 원본에서 2 m 넘게 벗어남</td><td>225</td><td>148</td></tr>
<tr><td>경로 부족 (끝 직선 연장 후에도)</td><td>1,009</td><td>5,869</td></tr>
<tr><th>사용한 창</th><th>8,911</th><th>9,759</th></tr></table>
<h3>데이터셋 버전과 분할</h3>
<table><tr><th>버전</th><th>차이</th><th>사용처</th></tr>
<tr><td><code>sim_v1_oldcrop</code></td><td>지도를 expert 경로 주위로만 crop (버그: 정책이 expert보다 앞서가면 지도 밖 = 오프로드)</td><td>BC 학습</td></tr>
<tr><td><code>sim_v1</code></td><td>지도를 ego 경로 + 전체 경로 주위로 crop</td><td>BC 공정 비교, RL 1~5라운드</td></tr>
<tr><td><code>sim_v2</code></td><td>sim_v1 + 실선 차선 비트(래스터 bit 2, 흰색·노란색 실선). 창 수는 같은 18,670개</td><td>RL 6라운드 (cross-lane 항)</td></tr></table>
<ul><li>분할: CARLA 경로 단위 5%를 검증으로(같은 경로의 창은 5초씩 겹친다). RL 학습 풀 13,871개, 검증 중 expert가 5 m 이상 움직이는 창 646개.</li>
<li>창의 28%는 expert가 15초 동안 1 m도 움직이지 않는 정체 구간이다. 평가에서 빼고, RL 학습 풀에는 4분의 1만 남긴다.</li>
<li>무작위 500개 검증(<code>validate_data.py</code>) 모두 통과: 재생 오차 0, 로그 상태의 충돌·오프로드 0, 객체 속도와 위치 미분 일치.</li></ul>

<h2>4. 시뮬레이터와 환경 (<code>drivesim/plantsim.py</code>)</h2>
<table><tr><th>구성</th><th>내용</th></tr>
<tr><td>MiniSim (수업 HW4 키트)</td><td>박스 중심 운동학: v' = clip(v + a·dt, 0, 30), d = (v+v')·dt/2, ψ' = ψ + κd. dt 0.1 s, |κ| ≤ 0.25 1/m. nuPlan식 과실 충돌 판정, 차체 꼭짓점 기준 오프로드(1 px 허용).</td></tr>
<tr><td>바꾼 점</td><td>|a| ≤ 8 m/s²(원래 6), 지도 래스터를 패딩 없이 이어 붙임(16.6 GB → 3.1 GB), 제한 속도 텐서, 실선 비트, CARLA 변환기, 스폰·소멸 경계의 속도 검사 제외.</td></tr>
<tr><td>반응형 차량 (IDM)</td><td>에피소드마다 1:1(로그 재생 / 반응형, <code>--reactive-frac 0.5</code>). 움직이는 차량이 자기 로그 경로를 따라 로그 속도·위치를 추종하고, 앞에 ego나 다른 차가 있으면 IDM으로 감속(a<sub>max</sub> 2, b 3 m/s², 최소 간격 1 m, headway 1.5 s, 50 m 탐색). 보행자·정적 물체는 재생.</td></tr>
<tr><td>앞차 급제동 (학습만)</td><td>시작 시 ego 앞 3 m 폭 통로의 차량이 확률 3%로 후보, 후보는 결정마다 5%로 발동해 −10 m/s²로 정지까지 제동한 뒤 원래 주행으로 복귀.</td></tr>
<tr><td>장면 일관 삽입 (전부)</td><td>시작 시 없던 객체는 로그에 있고, ego가 로그 자세의 5 m·0.35 rad 안이고, ego·보이는 객체와 겹치지 않을 때만 등장.</td></tr>
<tr><td>무작위 시작 (학습만)</td><td>창의 처음 7 s 중 무작위 시작 스텝, 로그 상태 그대로(6라운드부터 위치·속도 잡음 없음). 평가는 로그 시작, 급제동 없음.</td></tr>
<tr><td>안전 투영 (환경의 일부)</td><td>경로를 따라 휘는 통로에서 가장 가까운 물체를 찾고(1 m/s 넘게 역행하는 대향차 제외) TTC &lt; 2 s이면 a ≤ −v<sub>closing</sub>²/(2(gap − 1 m)). 곡률은 투영하지 않는다. PPO는 정책이 낸 원래 행동으로 계산한다.</td></tr></table>
<div class="box"><b>투영이 expert를 얼마나 막나.</b> 로그 expert 결정의 <b>0.3%</b>에만 걸린다. 폐루프 expert 재생에서는 결정의 {pct(EXP.get('interventions', 0))}에 개입했다(공정 비교 표).
시행착오: 직선 통로는 곡선에서 대향차를 잡아 expert 결정의 31%에 개입했고, 주행 영역 기반 곡률 보정은 개입 0.3%에서도 다른 차 쪽으로 꺾어 과실 충돌 12.5%를 만들었다.</div>

<h2 class="pb">5. 정책 모델</h2>
<h3>계보</h3>
<table><tr><th>단계</th><th>초기화</th><th>데이터</th><th>학습</th><th>출력</th></tr>
<tr><td>PlanT-Flow v2<br><span class="small">runs/PlanTFlow_s1_1016_1354</span></td><td>BERT-medium <b>무작위 초기화</b> (<code>PlanT/model.py:38</code>: AutoConfig + AutoModel.from_config, 공식 PlanT 체크포인트는 불러온 적 없음). ResNet18 BEV는 ImageNet 사전학습</td><td>PlanT 2.0 HF 505,385 + walkers_v1 421,908 샘플</td><td>30 epoch, 객체 미래 예측 보조 손실 포함</td><td>flow head: 경로 20점 + waypoint 8점</td></tr>
<tr><td>Sim BC<br><span class="small">runs/sim_v1/bc</span></td><td>v2 인코더를 lr 1e-4로 미세조정. BEV 제거, 레이 토큰을 BEV 자리에, ego 속도·목적지 층 0 초기화, 2차원 flow head 신규</td><td>sim_v1_oldcrop</td><td>6만 스텝, batch 256, bf16, <b>예측 보조 손실 없음</b></td><td>(a/8, κ/0.25), 5 Hz</td></tr>
<tr><td>RL<br><span class="small">runs/sim_v1/r*, rl</span></td><td>매 라운드 BC 6만 스텝에서 시작. 인코더 고정</td><td>sim_v1 (1~5), sim_v2 (6)</td><td>PolicyFlow PPO, 0.92 M 파라미터만 학습</td><td>같음</td></tr></table>
{ARCH_SVG}
<table class="num"><tr><th>구성 요소</th><th>구조</th><th style="width:11%">파라미터</th><th style="width:9%">BC</th><th style="width:11%">RL</th></tr>
<tr><td>Transformer 인코더 + 토큰 임베딩</td><td>BERT-medium (8층, hidden 512, head 8, FFN 2048), 클래스별 객체 Linear, 경로·속도·레이 Linear</td><td>25.48 M</td><td>미세조정</td><td>고정</td></tr>
<tr><td>조건 투영</td><td>계획 토큰 2개 → 256</td><td>0.26 M</td><td>학습</td><td>학습</td></tr>
<tr><td>Flow head</td><td>PolicyFlow FlowMlp: [x(2), t-emb + cond(256)] → 512×3 ELU → 2</td><td>0.66 M</td><td>학습</td><td>학습</td></tr>
<tr><td>탐색 분산</td><td>행동별 log σ</td><td>2</td><td>-</td><td>학습</td></tr>
<tr><th>정책 합계</th><th></th><th>26.47 M</th><th></th><th>0.92 M 학습</th></tr>
<tr><td>Critic</td><td>MLP 355 → 512·256·128 (ELU) → 1, 고정 스케일 입력</td><td>0.35 M</td><td>-</td><td>매 라운드 새로</td></tr></table>
<h3>관측 (고정 355차원, ego 좌표계: x 전방)</h3>
<table><tr><th>항목</th><th>차원</th><th>내용</th></tr>
<tr><td>ego</td><td>3</td><td>속도 [m/s], 제한 속도 [m/s], 목적지까지 거리 [m] (데이터에 목적지가 없어 항상 100 = 멀다)</td></tr>
<tr><td>경로</td><td>20×2</td><td>전방 2.5~21.5 m, 1 m 간격 (PlanT route_original)</td></tr>
<tr><td>레이</td><td>32</td><td>전 방향 주행 영역 경계까지 거리, 최대 30 m (PlanT의 BEV 자리)</td></tr>
<tr><td>객체</td><td>40×7</td><td>[PlanT 클래스, x, y, 상대 yaw°, 속도 km/h, 폭, 길이]. PlanT 범위 타원(전방 100 m, 후방·측면 50 m), 가까운 순</td></tr></table>
<h3>행동과 flow</h3>
<ul><li>u = (a/8, κ/0.25) ∈ [−1, 1]². 5 Hz로 결정하고 시뮬레이터 2스텝(0.2 s) 유지(CARLA 20 Hz에서는 4 tick). tanh 압축 없이 환경에서 자른다.</li>
<li>Rectified flow: x<sub>t</sub> = (1−t)x<sub>0</sub> + t·x<sub>1</sub>, 손실 ‖v(x<sub>t</sub>, t, c) − (x<sub>1</sub> − x<sub>0</sub>)‖². 10단계 중점법 샘플링. 평가는 x<sub>0</sub> = 0으로 결정적. 같은 장면의 여러 행동(대기·통과)을 평균 내지 않고 분포로 둔다.</li>
<li>RL 탐색은 ODE 결과 + N(0, σ²). PolicyFlow는 속도장 변화로 정책 비율을 계산한다(그래서 dropout을 끈다, 9절).</li></ul>

<h2>6. 학습 설정</h2>
<h3>BC (<code>drivesim/train_bc.py</code>)</h3>
<table><tr><th>항목</th><th>값</th></tr>
<tr><td>표본</td><td>배치마다 (시나리오, 짝수 스텝)을 무작위로 뽑아 로그 상태에서 관측을 즉석 생성. 라벨은 expert의 2스텝 평균 행동</td></tr>
<tr><td>최적화</td><td>AdamW, 인코더 lr 1e-4(weight decay 0.01), 신규 층 3e-4, OneCycle(warm-up 3%), 6만 스텝, batch 256, bf16, grad clip 1.0</td></tr>
<tr><td>평가·시간</td><td>5,000 스텝마다 폐루프 평가(투영 켬/끔). 64 ms/step</td></tr></table>
<h3>RL PPO (<code>drivesim/train_rl.py</code>, 6라운드 실행값)</h3>
<table><tr><th>항목</th><th>값</th><th>출처 / 바꾼 이유</th></tr>
<tr><td>알고리즘</td><td>PolicyFlow PPO, PPO-EWMA (β<sub>prox</sub> 0.941), KL 적응 lr 없음</td><td>grasp/insertion cfg 그대로</td></tr>
<tr><td>미니배치 / epoch</td><td>16 / 1</td><td>grasp/insertion cfg 그대로</td></tr>
<tr><td>clip, λ, value clip</td><td>0.2, 0.95, 0.2, grad clip 1.0</td><td>PolicyFlow 기본</td></tr>
<tr><td>γ</td><td>0.99</td><td>변경 (grasp 0.998). 0.998에서 critic 발산(실은 dones 버그 탓, 9절)</td></tr>
<tr><td>actor lr</td><td>2e-5</td><td>변경 (grasp 5e-5). 3라운드에서 5e-5는 ~90회에 업데이트 전체가 KL-skip</td></tr>
<tr><td>critic lr</td><td>3e-4 (<code>--critic-lr</code>)</td><td>변경 (grasp 1e-3). 2라운드부터</td></tr>
<tr><td>BC 참조 KL</td><td>계수 0.1 → 100회 감쇠, 하한 0.01</td><td>grasp의 감쇠 + 계획서의 하한</td></tr>
<tr><td>KL-skip</td><td>근사 KL &gt; 0.5인 미니배치 건너뜀</td><td>추가</td></tr>
<tr><td>인코더</td><td>고정 (0.92 M만 학습)</td><td>변경. 26 M 인코더는 grasp lr에서 발산(5e-5에서 KL 83), 17 GB 필요</td></tr>
<tr><td>시작</td><td>actor 30회 동결(critic 먼저 적합) + 10회 lr 선형 증가</td><td>추가 (새 critic)</td></tr>
<tr><td>critic 입력</td><td>고정 스케일 (running 정규화 없음)</td><td>변경, 9절</td></tr>
<tr><td>dropout</td><td>정책 전체에서 끔</td><td>변경, 9절</td></tr>
<tr><td>규모</td><td>환경 512 × 32결정(6.4 s), 900회 예정 (1~4라운드 1,500회)</td><td>반복당 ~0.25분</td></tr>
<tr><td>탐색 σ</td><td>로그 기준 0.100에서 시작 (4라운드 1,500회 후 0.092)</td><td>BC 체크포인트</td></tr></table>

<h2>7. 보상 함수 (6라운드: DriveRL 논문 그대로)</h2>
<p>DriveZero/DriveRL(arXiv 2609.06055) 부록 A.4의 값과 공개 참조 코드의 식을 따른다. 결정(0.2 s)마다</p>
<div class="box" style="text-align:center"><b>r = h + (1 − d)·g + (1/H)·∏<sub>k</sub> q<sub>k</sub></b>, &nbsp; H = 75, &nbsp; d = [이번 결정에 중대 사건]</div>
<table><tr><th>항</th><th>정의</th></tr>
<tr><td>h 충돌</td><td>ego가 0.05 m/s 넘게 움직이는 중 <b>새로 생긴 모든 접촉</b>(과실 여부 무관, 추돌당함 포함) −1. 종료. MiniSim의 과실 플래그는 지표용으로만 남긴다.</td></tr>
<tr><td>h 오프로드</td><td>−2(1 + 5 tanh(2·clamp(v/40, 0, 1))). 종료. 종료 스텝은 h만 받는다.</td></tr>
<tr><td>g 목표</td><td>목표 1.5 m 안에 처음 들어오면 +0.5 (0.1 s 스텝마다 검사, 종료 없음). 목표 = expert의 미래 로그 위치 τ ∈ (t<sub>start</sub>, T−1], P(τ) ∝ τ − t<sub>start</sub> + 1</td></tr>
<tr><td>q cross_lane</td><td>차체가 실선 차선에 닿으면 0.4 (판정용 박스를 각 변 0.25 m 줄임: h5 차선이 0.5~1 m로 굵어 과다 검출)</td></tr>
<tr><td>q centerline</td><td>1 − 0.25·clamp(d/(d + 1.75 − w/2), 0, 1), d = 경로로부터 횡 오프셋. cross_lane 발동 중엔 1</td></tr>
<tr><td>q curb</td><td>차체를 0.7 m 키운 박스 둘레가 주행 영역 밖이면 0.5·clamp(1 − 0.7√(v/11.11), 0.3, 1)</td></tr>
<tr><td>q comfort</td><td>nuPlan 6개 관문(종가속 (−4.05, 2.4), |v²κ| &lt; 4.89, |종 jerk| &lt; 4.13, |jerk| &lt; 8.37, |yaw rate| &lt; 0.95, |yaw acc| &lt; 1.93) 실패 시 0.5. 첫 위반 이후 매 결정 ×0.75 (sticky)</td></tr>
<tr><td>q ttc</td><td>clamp((ttc − 0.95)/2.05, 0, 1), 3 s 등속 전파(0.1 s 간격), 전방 150° 객체. 첫 ttc ≤ 0.95 이후 ×0.5 (sticky)</td></tr>
<tr><td>q overspeed</td><td>clamp(1 − (v − v<sub>limit</sub>)/2.23, 0, 1)</td></tr></table>
<p class="small">논문과 다른 점(의도): BC 초기화 + PolicyFlow, 환경 안의 안전 투영(보상 비용 없음), 처음 7 s 무작위 시작, 반응형 환경 50%. 구현상 차이: comfort의 Savitzky-Golay 평활 생략(0.2 s 유한차분), cross-lane 박스 0.25 m 축소. 이 환경에서 expert 재생: 반환값 1.09, 목표 98%, q 평균 overspeed 1.00 / cross-lane 0.95 / centerline 0.99 / curb 0.96 / comfort 0.71 / ttc 0.92.</p>
<h3>보상 버전 이력</h3>
<table><tr><th>라운드</th><th>보상</th><th>바꾼 이유</th></tr>
<tr><td>1~4</td><td>DriveRL 형태: 과실 충돌 −1, 오프로드 −2·max(1, v/10), 목표 +0.5 1회(expert의 창 끝 지점), (1/H)·∏(과속, TTC, 차선 중심, curb, 승차감, 보행자) + 진행 항(expert 속도의 1.2배 상한) + 투영 페널티. 시작 상태 잡음 ±0.5 m / ±5° / ±20% 속도</td><td>초기 설계(진행 항은 계획서의 "+progress factor")</td></tr>
<tr><td>5</td><td>위와 같고 과실 충돌 −1 → −2 (<code>W_FAULT</code>)</td><td>4라운드 후반 과실 충돌 상승. 사용자: KL 앵커가 아니라 보상을 고친다</td></tr>
<tr><td>6~</td><td>위 식 그대로. 진행 항·보행자 항·투영 페널티·시작 잡음 제거, 실선 cross-lane·전체 접촉 충돌·속도 비례 오프로드·sticky TTC/comfort, 목표 = 표본 미래 위치. 급제동 주입·장면 일관 삽입 추가</td><td>5라운드가 나아지지 않음. 사용자: "논문을 정확히 따른다"</td></tr></table>

<h2 class="pb">8. 결과</h2>
<h3>(a) BC 공정 비교 (sim_v1 지도, expert가 5 m 이상 움직이는 검증 창 512개, 로그 재생, 투영 켬)</h3>
{extra_table()}
<ul><li>expert도 0.952다. 5 Hz로 묶은 행동과 반응하지 않는 로그 재생에서 오는 바닥값이다(과실 충돌 2.0%).</li>
<li>BC는 4만 스텝 이후 0.78~0.83에서 출렁인다. RL 시작점 6만 스텝은 0.80 / 과실 7.2%. 과실 충돌이 expert의 3~4배이고, 진행이 느려 목표 도달이 낮다.</li></ul>
<h3>(b) 라운드별 RL 결과</h3>
<p class="small">★ = 선택 규칙(반응형 과실 ≤ 3.0%, 재생 과실 ≤ 5.5% 중 재생·반응형 점수 평균 최대)을 만족한 최선. 규칙을 만족한 체크포인트가 없으면 마지막 eval. 1~5라운드는 512개 창, 6라운드는 646개 창과 다른 목표 정의라 6라운드의 점수·목표는 앞 라운드와 직접 비교하지 않는다. 진행률·목표는 재생 평가.</p>
{round_table()}
<h3>(c) 평가 곡선: 4라운드와 6라운드</h3>
{eval_figure()}
<p class="small">점선 가로선: 선택 규칙의 상한(재생 5.5%, 반응형 3.0%). 세로 파선: 선택된 체크포인트.</p>
<div class="box"><b>4라운드 해석.</b> 학습 에피소드 반환값과 과실 충돌은 ~400회부터 평탄했다(1.50 → 1.54, 12.5% → 12.2%).
~850회 이후의 과실 충돌 상승은 결정적 평가에서만 보인다. 반환값이 거의 같은 방향으로 표류한 것이다: 보상이 그 거래(+0.07 진행·목표 vs −0.09 추가 충돌 비용)에 거의 무관심했다.
BC 참조 KL 계수는 ~40회부터 하한 0.01에 붙어 있었고(벌점 6e-4 vs 정책 손실 ~4e-3), 꺾이는 ~850회는 BC 대비 KL ~0.04와 겹친다.
탐색 σ 0.100 → 0.092(붕괴 없음), 투영 개입 1.5% → 1.9%(투영 의존 증가).</div>
<h3>(d) 6라운드 현재 상태</h3>
{r6_status()}
{r6_table()}
{train_figure()}
<p class="small">위: 학습 에피소드(확률적 정책, 무작위 시작, 50% 반응형), 회색 = 반복별, 파랑 = 10회 이동평균.</p>
<div class="warn"><b>읽을 때 주의.</b> 6라운드는 과실 충돌이 가장 낮지만 진행률(0.73~0.82)이 4라운드(~0.90)보다 낮다. 재생 평가의 <b>전체</b> 충돌은 20~30%로 높은데,
대부분 반응하지 않는 로그 차량이 느린 ego를 뒤에서 받는 경우로 보인다(반응형 평가의 전체 충돌은 5% 안팎). 6라운드 보상은 이 접촉도 −1로 벌한다.
같은 646개 창에서 BC와 expert를 다시 평가한 값은 아직 없다.</div>

<h2>9. 발견한 버그와 교훈</h2>
<table><tr><th>버그</th><th>증상</th><th>수정</th><th>효과</th></tr>
<tr><td><b>RL dones에 시간 초과 누락</b> (가장 중요)</td><td>PolicyFlow는 시간 초과에서 이미 γV(s)를 더하는데, GAE가 다음 에피소드의 첫 가치로 계속 이어짐 → 이득 γ<sup>L+1</sup>/(1−γ) ≫ 1인 되먹임. 로그 상태의 V가 50회 ~10, 100회 ~90(실제 반환 ~1). 1라운드 value loss 63, 2라운드 watchdog 중단, rl_try1~6 전부</td><td><code>dones = term | time_out</code> (train_rl.py, test_plantsim.py)</td><td>3라운드부터 value loss 2~3e-5로 평탄. "critic lr 1e-3이 너무 크다", "γ 0.998이 문제"라는 이전 결론은 오독이었다</td></tr>
<tr><td>BERT dropout</td><td>PolicyFlow 비율 = 학습 모드 모델 vs 평가 모드 이전 모델. dropout 0.1이 같은 가중치에서도 출력을 다르게 만들어 lr ≈ 0에서 KL 1.5~4</td><td>RL에서 정책 dropout 전부 끔</td><td>KL 0.03~0.05</td></tr>
<tr><td>critic running 정규화</td><td>먼 객체 슬롯은 거의 늘 비어 std ≈ 0 → 객체가 나타나면 입력 폭증, scaled loss 0.005 → 0.3 (3 업데이트)</td><td>고정 스케일 입력</td><td>정규화 관련 폭주 없음</td></tr>
<tr><td>객체 범위 필터의 연산자 우선순위</td><td>PlanT 범위 타원(전방/후방) 판정이 의도와 다르게 계산</td><td>전방·후방을 <code>torch.where</code>로 나눠 명시</td><td>PlanT와 같은 범위</td></tr>
<tr><td>expert 경로 주위로만 지도 crop</td><td>정책이 expert보다 앞서가면 지도 밖 → BC 오프로드 과대</td><td>ego 경로 + 전체 경로 주위 40 m crop (sim_v1)</td><td>BC 판단은 공정 비교로</td></tr>
<tr><td>CARLA expert 속도 진동</td><td>±2 m/s, 가속도 ~20 m/s², 재생 오차 2~3 m</td><td>ego 재구성 (평활 + PD 재적분)</td><td>재생 오차 0, 매끄러운 라벨</td></tr>
<tr><td>순간이동하는 시나리오 차량</td><td>대기 위치에서 30~40 m 점프 → 가짜 속도·충돌</td><td>프레임당 10 m 넘는 점프에서 궤적 분리</td><td>검증 통과</td></tr>
<tr><td>systemd 중첩 scope</td><td>유닛을 멈춰도 내부 scope의 학습 프로세스가 살아남음</td><td>유닛 안에서는 scope를 만들지 않고 유닛의 메모리 상한 사용</td><td>중단이 확실해짐</td></tr>
<tr><td>모든 미니배치 KL-skip 시 PolicyFlow 충돌</td><td>3라운드 95회에서 <code>.item()</code> 오류로 종료</td><td>train_rl이 잡아서 기록하고 계속</td><td>4라운드는 1,500회 완주</td></tr></table>
<p class="small">감시: <code>drivesim/rl_watchdog.sh</code>가 value loss &gt; 1이 3회 연속이거나 KL &gt; 1이 5회 연속이면 유닛을 멈춘다(1라운드 이후 추가).</p>

<h2>10. 남은 과제</h2>
<ol><li><b>목적지 정차 시나리오</b>: 데이터에 목적지가 없다(거리 입력은 100 고정). expert가 목적지에서 5 s 정차 후 출발하는 창을 만들고 판정(±1 m, 정차 직전 감속 ≤ 3 m/s²)을 넣는다.</li>
<li><b>CARLA 에이전트와 평가</b>: 같은 관측·투영 구현, (a, κ) → throttle·brake·조향 변환과 단독 검증. A1 캠퍼스 시나리오 성공률, A2 캠퍼스 주행 점수, B Longest6·Bench2Drive 미학습 맵. 기준선은 PlanT 2.0 공식 모델.</li>
<li><b>가치 기반 탐색</b>: 추론 시 후보 N개를 짧게 굴려 critic + 보상으로 고르는 안전 계층.</li>
<li><b>BC에 PlanT 예측 보조 손실</b>: v2에는 있었고 Sim BC에서는 뺐다. 인코더를 RL에서 고정하므로 표현 품질은 BC에서 정해진다.</li>
<li><b>재현성</b>: 체크포인트 선택은 규칙이 생겼지만 최종 선택은 미정. optimizer 상태 재개 없음, 데이터 manifest·해시 없음, <code>drivesim/</code>와 <code>reports/</code>는 git에 커밋되지 않음(untracked).</li>
<li><b>계획서와 구현의 불일치</b> (계획서 10/27판 · 설계 리뷰 11/10판 기준, 문서 갱신 필요):
<table><tr><th>계획서</th><th>현재 구현</th></tr>
<tr><td>4 Hz, 가가속도·곡률 변화율 Beta 분포 + 정지 확률 p<sub>stop</sub></td><td>5 Hz, (a, κ) flow head, 정지 flag 없음</td></tr>
<tr><td>BC → 교사 RL → 학생 증류 → 학생 RL (최종 = 학생)</td><td>학생 제외, 최종 = RL 정책</td></tr>
<tr><td>인코더를 PlanT 2.0 체크포인트로 초기화</td><td>PlanT-Flow v2 (무작위 초기화로 학습한 자체 모델)</td></tr>
<tr><td>입력: BEV 지도, 현재 가속도·곡률</td><td>레이 32개, 가속도·곡률 입력 없음</td></tr>
<tr><td>보상: 100 m 청크, 시간 계수, 실패 −1</td><td>DriveRL 논문 보상 (7절)</td></tr>
<tr><td>11/10판: 주변 차량은 로그 재생만, RL 시작 t = 0</td><td>50% IDM 반응형, 처음 7 s 무작위 시작, 급제동 주입</td></tr>
<tr><td>11/10판: 인코더 BC·RL 모두 학습, 환경 1,024, 4 epoch, actor 3e-5, KL 1.0 하한 0.05, 2,000회</td><td>RL에서 인코더 고정, 환경 512, 1 epoch, 2e-5, KL 0.1 하한 0.01, 900~1,500회</td></tr>
<tr><td>11/10판: 투영 페널티 −0.02‖Δu‖<sub>1</sub>, 체크포인트 선택 규칙 없음</td><td>6라운드부터 페널티 없음, 4라운드부터 선택 규칙</td></tr>
<tr><td>비판자를 보상 항목별 채널로</td><td>단일 critic</td></tr></table></li></ol>

<h2>부록: 파일 경로 (plant2/ 기준)</h2>
<table><tr><th>경로</th><th>내용</th></tr>
<tr><td><code>drivesim/minisim/</code></td><td>MiniSim 수정본 (data.py 래스터 패킹·실선 비트, obs.py, config.py a ≤ 8)</td></tr>
<tr><td><code>drivesim/minisim/scripts/extract_carla.py</code>, <code>validate_data.py</code></td><td>CARLA 로그 → 시나리오 변환, 검증</td></tr>
<tr><td><code>drivesim/plantsim.py</code></td><td>관측, 정책·critic, 보상, IDM·급제동·삽입, 투영, 5 Hz 환경, 평가</td></tr>
<tr><td><code>drivesim/train_bc.py</code>, <code>train_rl.py</code>, <code>run_sim_pipeline.sh</code>, <code>rl_watchdog.sh</code></td><td>BC, RL, 일괄 실행, 감시</td></tr>
<tr><td><code>drivesim/test_plantsim.py</code>, <code>eval_clean.py</code></td><td>CPU 자체 점검, 공정 비교 평가</td></tr>
<tr><td><code>datasets/sim_v1_oldcrop</code>, <code>sim_v1</code>, <code>sim_v2</code></td><td>각 18,670개 창 (3절)</td></tr>
<tr><td><code>runs/PlanTFlow_s1_1016_1354/</code></td><td>PlanT-Flow v2 (인코더 출처)</td></tr>
<tr><td><code>runs/sim_v1/bc/</code></td><td>BC 체크포인트(<code>last.pt</code> = 6만 스텝)와 로그</td></tr>
<tr><td><code>runs/sim_v1/r1_critic1e3</code> … <code>r5_fault2</code>, <code>rl</code></td><td>RL 1~5라운드(보관), 6라운드(진행 중). 4라운드 선택: <code>r4_lr2e5/rl_00750.pt</code></td></tr>
<tr><td><code>runs/sim_v1/rl_try1_epochs4</code> … <code>rl_try6_from_rl250</code></td><td>버그 수정 전 시도 (폐기)</td></tr>
<tr><td><code>runs/sim_v1/ITERATION_LOG.md</code></td><td>라운드별 변경·분석·결정 기록</td></tr>
<tr><td><code>reports/build_report.py</code>, <code>extra.json</code></td><td>이 보고서 생성기, BC 공정 비교 수치</td></tr></table>
</body></html>"""

html_path = os.path.join(OUT, "sim_policy_report.html")
pdf_path = os.path.join(OUT, "sim_policy_report_20261111.pdf")
with open(html_path, "w") as f:
    f.write(HTML)
subprocess.run(["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_path}", "file://" + html_path], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print(pdf_path)
