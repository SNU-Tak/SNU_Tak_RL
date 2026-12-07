# sim_v13h 체크포인트 인수인계 (2026-12-07 15:00, 최종 확정본, sim_v13i 대체)

CARLA eval set v2(snu_taxi_eval)용 PlanT RL 체크포인트입니다. 아래 버전을 그대로 맞춰서 돌려 주세요. 12시에 보낸 sim_v13i를 대체하는 **최종 확정본**입니다. sim_v13i에서 이어서, expert guide와 BC KL을 빼고 RL을 300 iteration 더 학습했습니다. 버전 고정 방식은 같습니다.

## 1. 버전 (반드시 일치)

| 항목 | 값 |
|---|---|
| 체크포인트 | `checkpoints/sim_v13h/sim_v13h_rl_00300.pt` (이 레포, git LFS, actor만 남긴 경량본) |
| sha256 | `26d2fb769c4ca2b1914efe51828d4cc0fd4b4f0c40b90336acc9754199f716b6` |
| 학습 코드 (plant2_root) | SNU-Tak/SNU_Tak_RL `bev-history` 커밋 **`e93ebd8`** |
| RL planner 노드 | SNU-Tak/snu_taxi_rl_planner 브랜치 `go-channel`, 커밋 **`74f6090`** (`74f6090ed39063cb4d7fc6a3303ef781f2e2a15c`) |

- 이 문서와 체크포인트가 들어간 커밋을 그대로 체크아웃해도 됩니다. 배포에 쓰는 `drivesim/plantsim.py`와 `expert_guide.py`는 sim_v13g 때(`11c367d`)와 같습니다. 이후 커밋은 학습용 옵션만 추가했습니다.
- `bev-history`의 이후 커밋은 다시 달라질 수 있으니, 이 커밋을 기준으로 해 주세요.
- **노드는 `74f6090`이 꼭 필요합니다.** 이 체크포인트는 action이 3차원이라, 이전 노드로 돌리면 shape 오류가 나거나 출발을 하지 않습니다.

체크포인트 받기:
```bash
git lfs install            # 처음 한 번
git fetch origin && git checkout <이 문서가 들어간 커밋>
git lfs pull               # 안 하면 .pt 자리에 포인터 텍스트(약 130 B)만 있음
sha256sum checkpoints/sim_v13h/sim_v13h_rl_00300.pt
```

## 2. arms.yaml 항목 예시

```yaml
  P9_sim_v13h:
    checkpoint_path: <SNU_Tak_RL 경로>/checkpoints/sim_v13h/sim_v13h_rl_00300.pt
    args: {planner: rl, rl_checkpoint: checkpoints/sim_v13h/sim_v13h_rl_00300.pt, plant2_root: <SNU_Tak_RL 경로>}
```
`rl_python`은 각자 환경의 plant2 venv입니다. 실행은 README의 `harness/run_all.sh OUT_DIR P9_sim_v13h`와 같습니다.

## 3. 이전 체크포인트(sim_v12 rl_00050, v10d RL550) 대비 바뀐 점

1. **출발 신호(go channel), action 3차원 (accel, curvature, go).**
   - 원인: BC 라벨이 로그의 실제 움직임에서 역산한 값이라, CARLA 출발 지연 동안 라벨이 0이었습니다. 그래서 정책이 정지 상태에서 0.01~0.03 m/s²만 밟았고, 평가 스택의 출발 문턱(약 0.15 m/s²) 아래라 출발을 못 했습니다. 첫 eval의 TIMEOUT 대부분이 이것 때문입니다.
   - 규칙(`plantsim.go_rule`): 정지(v < 0.05 m/s)이고 go > 0이면 accel ≥ 1.5 m/s²(`A_LAUNCH`). go ≤ 0이면 accel ≤ 0. 주행 중에는 go를 무시합니다.
   - 노드(`74f6090`)가 같은 함수를 projection 전에 적용합니다.
2. **minisim을 평가 스택에 맞춤.** 출발 문턱 0.15 m/s², 경사(feed-forward 0.78·g·sinθ), 정지 유지 브레이크, 평가와 같은 차선 지도 기준 이탈 판정.
3. **DAgger(minisim, 5라운드).** 정책이 주행하고, GPU로 포팅한 sampling planner(원본과 명령 100 % 일치)가 매 결정마다 (a, κ, go)를 라벨링했습니다. 4·5라운드는 RL 정책이 주행했습니다. 5라운드는 앞차가 서서 계속 머무는 장면을 약 8배로 늘려, planner가 중앙선을 넘어 추월하는 라벨을 받았습니다(평가의 D3).
4. **RL.**
   - 캠퍼스 창만 사용합니다(PlanT 2.0 로그 제외).
   - 평가 세트보다 어려운 장면은 뺐습니다: 대향차 침범 ≥ 1 m, 버스 ≥ 1.5 m.
   - expert도 실패하는 어려운 장면은 학습에서 뺐습니다.
   - 보상: expert guide(0.03, σ_a 0.1), 충돌 벌점 1.5배, BC KL 0.05.

## 4. minisim 수치

SNU 검증 창 3,520개(평가 범위), log replay와 reactive 평균입니다. strict = 목표 도달, 충돌 없음, 이탈 없음.

| 정책 | strict | goal | at-fault | 이탈 |
|---|---|---|---|---|
| DAgger BC | 0.662 | 0.749 | 0.060 | 0.010 |
| expert (sampling planner, minisim) | 0.707 | 0.751 | 0.028 | 0.001 |
| sim_v13i (12시에 보낸 것) | 0.689 | 0.769 | 0.050 | 0.007 |
| sim_v13h RL 250 | 0.708 | 0.788 | 0.059 | 0.005 |
| **이 체크포인트 (sim_v13h RL 300)** | **0.718** | **0.793** | 0.054 | 0.004 |

## 5. CARLA 점검 (이쪽, GPU=0, config 10개)

| | sim_v13g | sim_v13i | **sim_v13h RL 300 (이것)** |
|---|---|---|---|
| G6 D3 / G7 D3 (멈춘 앞차 추월) | STALL / STALL | SUCCESS | **SUCCESS** |
| G6 / G7 / G8 기본 | SUCCESS | SUCCESS | **SUCCESS** |
| Bmat ×5 | 4 / 5 | 5 / 5 | **5 / 5** |
| 합계 | 7 / 10 | 10 / 10 | **10 / 10** |

- 두 에피소드에 판정기의 "CHECK VIDEO: box contact" 표시가 있지만, README대로 표시일 뿐 라벨은 SUCCESS입니다.
- 같은 라운드의 100 iteration은 주차 차량을 스쳐 6/10이었고, 250과 300은 10/10입니다.
