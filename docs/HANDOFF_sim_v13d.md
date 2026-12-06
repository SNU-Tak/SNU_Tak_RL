# sim_v13d 체크포인트 인수인계 (2026-12-06)

CARLA eval set v2(snu_taxi_eval)용 PlanT RL 체크포인트입니다. 아래 버전을 그대로 맞춰서 돌려 주세요.

## 1. 버전 (반드시 일치)

| 항목 | 값 |
|---|---|
| 체크포인트 | `checkpoints/sim_v13d/sim_v13d_rl_00050.pt` (이 레포, git LFS) |
| sha256 | `0af583a49ea26b8395a3818c2dd8ce4666838d557da0f252531660e57ac42230` |
| 학습 코드 (plant2_root) | SNU-Tak/SNU_Tak_RL `bev-history` 커밋 **`c13a12c`** (`c13a12cf4c818e7d21e2db8934df24af94313b76`) |
| RL planner 노드 | SNU-Tak/snu_taxi_rl_planner 브랜치 `go-channel`, 커밋 **`74f6090`** (`74f6090ed39063cb4d7fc6a3303ef781f2e2a15c`) |

- 이 문서와 체크포인트를 넣은 커밋은 `c13a12c` 위에 문서와 체크포인트만 추가한 것이라, drivesim 코드는 `c13a12c`와 같습니다. 이 커밋을 체크아웃해도 됩니다.
- `bev-history`의 이후 커밋으로 돌리면 결과가 달라질 수 있습니다.
- **노드는 `74f6090`이 꼭 필요합니다.** 이 체크포인트는 action이 3차원이라, 이전 노드로 돌리면 shape 오류가 나거나 출발을 하지 않습니다.

체크포인트 받기:
```bash
git lfs install            # 처음 한 번
git fetch origin && git checkout <이 문서가 들어간 커밋>
git lfs pull               # 안 하면 .pt 자리에 포인터 텍스트(약 130 B)만 있음
sha256sum checkpoints/sim_v13d/sim_v13d_rl_00050.pt
```

## 2. arms.yaml 항목 예시

```yaml
  P9_sim_v13d:
    checkpoint_path: <SNU_Tak_RL 경로>/checkpoints/sim_v13d/sim_v13d_rl_00050.pt
    args: {planner: rl, rl_checkpoint: checkpoints/sim_v13d/sim_v13d_rl_00050.pt, plant2_root: <SNU_Tak_RL 경로 (c13a12c)>}
```
`rl_python`은 각자 환경의 plant2 venv입니다. 실행은 README의 `harness/run_all.sh OUT_DIR P9_sim_v13d`와 같습니다. 여기서는 GPU=0(nullrhi, 정책 CPU)으로만 확인했으니, GPU 세팅에서 돌려 주시면 됩니다.

## 3. 이전 체크포인트(sim_v12 rl_00050, v10d RL550) 대비 바뀐 점

1. **출발 신호(go channel), action 3차원 (accel, curvature, go).**
   - 원인: BC 라벨이 planner 명령이 아니라 로그의 실제 움직임에서 역산한 값이라, CARLA 출발 지연 동안 라벨이 0이었습니다. 그래서 정책이 정지 상태에서 0.01~0.03 m/s²만 밟았고, 평가 스택의 출발 문턱(약 0.15 m/s², actuation 속도 PI가 꺼져 있음) 아래라 출발을 못 했습니다. 첫 eval의 TIMEOUT 170건이 이것 때문입니다.
   - 규칙(`plantsim.go_rule`): 정지(v < 0.05 m/s)이고 go > 0이면 accel ≥ 1.5 m/s²(`A_LAUNCH`, sampling planner 출발값). go ≤ 0이면 accel ≤ 0(대기). 주행 중에는 go를 무시합니다.
   - 노드(`74f6090`)가 같은 함수를 projection 전에 적용합니다.
2. **minisim을 평가 스택에 맞춤.** 출발 문턱 0.15 m/s², 경사(CARLA 맵 높이, feed-forward 0.78·g·sinθ), 정지 유지 브레이크, 평가와 같은 차선 지도 기준 이탈 판정.
3. **DAgger(minisim).** BC가 주행하고, GPU로 포팅한 sampling planner(원본과 명령 100 % 일치, 3,089 결정)가 매 결정마다 (a, κ, go)를 라벨링했습니다. 3라운드 후 정체.
4. **RL.** 캠퍼스 창만 사용(PlanT 2.0 로그 제외). 보상은 과제 성공 보너스(전문가 진행 50 %부터, 80 %에서 3, 100 %에서 4)와 매 결정 expert guide(0.03 → 0.01). 200 iteration부터 떨어져서 50 iteration을 골랐습니다.
5. **데이터.** snu_v5(평가 구간 경로 428, 정류장 베이 출발 193 포함), 캠퍼스 58k 창과 어려운 장면 40k.

## 4. minisim 수치 (SNU 검증 창, 출발 문턱과 경사 포함, log replay와 reactive 평균)

strict = 목표 도달, 충돌 없음, 이탈 없음.

| 정책 | strict | goal | at-fault |
|---|---|---|---|
| 출발 신호 전 BC | 0.205* | | |
| 출발 신호 BC | 0.371 | | |
| DAgger 1라운드 | 0.594 | | |
| DAgger 2라운드 (RL 시작점) | 0.633 | | |
| **RL 50 (이 체크포인트)** | **0.638** | 0.750 | 0.090 |
| RL 100 | 0.642 | 0.753 | 0.109 |
| RL 200 | 0.605 | 0.747 | 0.123 |

\*는 같은 조건, 검증 창 200개 기준입니다.

CARLA 스모크 테스트(출발 신호 BC, DAgger 전, GPU=0): G6 기본은 출발했다가 OFFROAD, G8 기본(+19 % 오르막)은 출발 안 함(STALL). 이 체크포인트로는 CARLA를 돌려 보지 않았습니다.
