# sim_v13g 체크포인트 인수인계 (2026-12-07)

CARLA eval set v2(snu_taxi_eval)용 PlanT RL 체크포인트입니다. 아래 버전을 그대로 맞춰서 돌려 주세요. 이 문서가 `docs/HANDOFF_sim_v13d.md`(알리지 않았던 이전 후보)를 대체합니다.

## 1. 버전 (반드시 일치)

| 항목 | 값 |
|---|---|
| 체크포인트 | `checkpoints/sim_v13g/sim_v13g_rl_00050.pt` (이 레포, git LFS, actor만 남긴 경량본) |
| sha256 | `5f7735d3a7af6eee60ca67f23753ebe137668ef1b83170550b66b87259e374e1` |
| 학습 코드 (plant2_root) | SNU-Tak/SNU_Tak_RL `bev-history` 커밋 **`11c367d`** (`11c367d9204e8019dc02ce34db37c6a9369ea1cc`) |
| RL planner 노드 | SNU-Tak/snu_taxi_rl_planner 브랜치 `go-channel`, 커밋 **`74f6090`** (`74f6090ed39063cb4d7fc6a3303ef781f2e2a15c`) |

- 이 문서와 체크포인트가 들어간 커밋을 그대로 체크아웃해도 됩니다. `11c367d` 이후로는 학습용 옵션(train_rl, dagger_minisim)만 추가돼서, 배포에 쓰는 `drivesim/plantsim.py`와 `expert_guide.py`는 `11c367d`와 같습니다.
- `bev-history`의 이후 커밋은 다시 달라질 수 있으니, 이 커밋을 기준으로 해 주세요.
- **노드는 `74f6090`이 꼭 필요합니다.** 이 체크포인트는 action이 3차원이라, 이전 노드로 돌리면 shape 오류가 나거나 출발을 하지 않습니다.

체크포인트 받기:
```bash
git lfs install            # 처음 한 번
git fetch origin && git checkout <이 문서가 들어간 커밋>
git lfs pull               # 안 하면 .pt 자리에 포인터 텍스트(약 130 B)만 있음
sha256sum checkpoints/sim_v13g/sim_v13g_rl_00050.pt
```

## 2. arms.yaml 항목 예시

```yaml
  P9_sim_v13g:
    checkpoint_path: <SNU_Tak_RL 경로>/checkpoints/sim_v13g/sim_v13g_rl_00050.pt
    args: {planner: rl, rl_checkpoint: checkpoints/sim_v13g/sim_v13g_rl_00050.pt, plant2_root: <SNU_Tak_RL 경로>}
```
`rl_python`은 각자 환경의 plant2 venv입니다. 실행은 README의 `harness/run_all.sh OUT_DIR P9_sim_v13g`와 같습니다.

## 3. 이전 체크포인트(sim_v12 rl_00050, v10d RL550) 대비 바뀐 점

1. **출발 신호(go channel), action 3차원 (accel, curvature, go).**
   - 원인: BC 라벨이 로그의 실제 움직임에서 역산한 값이라, CARLA 출발 지연 동안 라벨이 0이었습니다. 그래서 정책이 정지 상태에서 0.01~0.03 m/s²만 밟았고, 평가 스택의 출발 문턱(약 0.15 m/s²) 아래라 출발을 못 했습니다. 첫 eval의 TIMEOUT 대부분이 이것 때문입니다.
   - 규칙(`plantsim.go_rule`): 정지(v < 0.05 m/s)이고 go > 0이면 accel ≥ 1.5 m/s²(`A_LAUNCH`). go ≤ 0이면 accel ≤ 0. 주행 중에는 go를 무시합니다.
   - 노드(`74f6090`)가 같은 함수를 projection 전에 적용합니다.
2. **minisim을 평가 스택에 맞춤.** 출발 문턱 0.15 m/s², 경사(feed-forward 0.78·g·sinθ), 정지 유지 브레이크, 평가와 같은 차선 지도 기준 이탈 판정.
3. **DAgger(minisim, 4라운드).** 정책이 주행하고, GPU로 포팅한 sampling planner(원본과 명령 100 % 일치)가 매 결정마다 (a, κ, go)를 라벨링했습니다. 4라운드는 RL 정책이 주행했습니다.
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
| **이 체크포인트 (RL 50)** | **0.692** | 0.773 | 0.049 | 0.001 |

minisim의 목표는 "로그 속 expert 위치"라서 expert도 0.7 근처이고, 이 값이 사실상 상한입니다.

## 5. CARLA 점검 (이쪽, GPU=0, config 10개)

| | 결과 |
|---|---|
| 성공 | G6 기본, G7 기본, G8 기본(+19 % 오르막), Bmat B, Bmat D ttc 3/5, Bmat Bonc dt −3 |
| 실패 | Bmat Bonc dt −6 (OFFROAD), **G6 D3 / G7 D3 (STALL)** |

- 10개 중 7개 성공입니다. 이전 체크포인트(sim_v12)는 같은 10개 중 1개였습니다.
- **D3**(앞차가 서서 계속 머묾)는 추월하려고 옆으로 1.3 m 비켜난 뒤 앞차 0.24 m 앞에서 멈춥니다. 다음 라운드에서 보강 중입니다.
