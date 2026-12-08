# 최종 보고서 재현 (SNU-Tak, 2026-12-07)

최종 보고서의 학습 정책 수치와 그림을 다시 만드는 방법입니다. 최종 정책은 `checkpoints/sim_v13h/sim_v13h_rl_00300.pt`
(RL iter 300, sha256 `26d2fb76…16b6`)이고, 배포 노드는 `snu_taxi_rl_planner` `main`(go channel 포함)입니다.

## 0. 준비
```bash
git clone https://github.com/SNU-Tak/SNU_Tak_RL.git plant2 && cd plant2
tools/setup_env.sh                       # conda env plant2 + PolicyFlow + git lfs pull(체크포인트, 평가 창 146 MB) + 설치 점검
```
자세한 설치 옵션은 [README.md](README.md)의 "설치"에 있습니다. 재현에는 CUDA GPU 하나(8 GB 이상)가 필요합니다.

## 1. 한 번에: 시뮬레이터 표 + GIF
```bash
conda activate plant2
tools/repro/reproduce.sh                 # 결과: results/repro/
```
| 단계 | 내용 | 출력 |
|---|---|---|
| 1 | 평가 창 4,457개(SNU 캠퍼스, 학습에 쓰지 않은 경로)를 `datasets/sim_v12h_eval`에 풂 | |
| 2 | 단계별 체크포인트 5개를 시뮬레이터에서 평가. 배포 체인 켬(출발 임계값, 경사), 로그 재생 + 반응형 교통, eval 범위 안의 3,520 창 | `results/repro/<name>.json` |
| 3 | sampling planner(A0)를 같은 창에서 평가 (`tools/get_planner.sh`를 돌렸을 때만) | `planner.json` |
| 4 | 표와 최종 정책의 장면 종류별 분해 | `tables.md`, `final_by_category.json` |
| 5 | 같은 장면에서 mid-term vs 최종 정책 GIF | `gif/*.gif` |

단계별 체크포인트 (보고서 5.2 표의 행):

| 행 | 체크포인트 |
|---|---|
| Mid-term (RL550, go 신호 없음) | `checkpoints/midterm/v10d_rl_00550.pt` |
| BC + go 신호 + DAgger | `checkpoints/dagger/sim_v13_dagger_r2_bc_005000.pt` |
| + RL (expert guide), RL 위 DAgger | `checkpoints/sim_v13g/sim_v13g_rl_00050.pt` |
| + 추월 (멈춘 앞차 장면 8배) | `checkpoints/sim_v13i/sim_v13i_rl_00050.pt` |
| + guide / KL 없는 RL (최종) | `checkpoints/sim_v13h/sim_v13h_rl_00300.pt` |

- planner 행까지 만들려면 먼저 `tools/get_planner.sh`를 한 번 돌립니다. sampling planner, actuation, offline route, eval 저장소를
  보고서 때의 커밋으로 `third_party/snu_taxi/`에 받아 오고, `reproduce.sh`가 이 폴더를 자동으로 씁니다.
  다른 곳에 받아 둔 경우는 `SAMPLING_PLANNER_ROOT=/path/to/src tools/repro/reproduce.sh`처럼 넘깁니다.
- 옵션: `SKIP_PLANNER=1`, `SKIP_GIF=1`, `DEVICE=cpu`(느림). 이미 있는 JSON은 건너뛰므로 중간에 끊겨도 다시 실행하면 이어집니다.
- 시드가 고정되어 있어 같은 GPU에서는 보고서 값이 그대로 나옵니다 (확인: mid-term strict 0.447).
  GPU 종류가 다르면 소수 셋째 자리가 조금 다를 수 있습니다.

## 2. CARLA 평가 (eval set v2)
CARLA 수치는 팀 평가 하네스 [SNU-Tak/snu_taxi_eval](https://github.com/SNU-Tak/snu_taxi_eval)로 냅니다.
ROS 2 Humble + CARLA 0.9.16(SNU 지도 v3.3)이 필요하며, 설치는 그 저장소의 README를 따릅니다.

1. `harness/arms.yaml`에 최종 정책 arm을 추가합니다 (README 맨 아래 `P9` 틀).
   ```yaml
   P9_sim_v13h:
     checkpoint_path: <plant2>/checkpoints/sim_v13h/sim_v13h_rl_00300.pt
     args: {planner: rl, rl_checkpoint: checkpoints/sim_v13h/sim_v13h_rl_00300.pt, plant2_root: <plant2>, rl_python: <plant2 env python>}
   ```
2. 전체 세트를 돌립니다 (영상 포함 약 4–5시간).
   ```bash
   harness/run_all.sh results/final_v13h P9_sim_v13h --record-video
   ```
3. 일부만: `SETS="bus_stop" harness/run_all.sh results/bonc P9_sim_v13h --only Bonc` (보고서 5.3의 Bonc 15개).
   결과는 세트별 `episodes.csv`의 `label` 열(SUCCESS / COLLISION / OFFROAD / TIMEOUT / STALL / ROUTE)입니다.
4. 후방 TTC 필터를 켜려면 같은 명령 앞에 `PLANTSIM_REAR_GUARD=1`을 붙입니다(배포 노드가 환경 변수를 물려받음).
   보고서 값: 필터 없이 192 / 205 (93.7 %), 필터 켜고 196 / 205 (95.6 %).

## 3. 학습을 처음부터 다시 하려면
학습 데이터 `datasets/sim_v12h`(CARLA 로그에서 만든 시뮬레이터 창 약 10만 개)는 크기 때문에 배포하지 않습니다.
CARLA에서 다시 모으려면 `tools/collect_snu_v5.sh`(샘플링 플래너 주행 로그) → `drivesim/minisim/scripts/extract_carla.py`(창 자르기)
순서이며, 이전 라운드 데이터는 [ASSETS.md](ASSETS.md)에 있습니다. 라운드별 실제 명령은 `tools/rounds/`에 그대로 남겨 두었습니다
(경로는 저장소 기준으로 맞춤).

| 단계 | 스크립트 | 결과 |
|---|---|---|
| BC + go 신호 | `drivesim/train_bc.py` (`docs/history/HANDOFF_sim_v13d.md` 3절) | `runs/sim_v12/bc` |
| DAgger 5 라운드 | `tools/rounds/dagger_rounds.sh`, `tools/rounds/dagger_v13.sh` | `runs/sim_v13*/dagger` |
| RL (guide) | `tools/rounds/round_v13g.sh` | `runs/sim_v13g/rl/rl_00050.pt` |
| 추월 DAgger + RL | `tools/rounds/round_v13i.sh` | `runs/sim_v13i/rl/rl_00050.pt` |
| guide / KL 없는 RL (최종) | `CKPT=../runs/sim_v13g/rl/rl_00050.pt tools/rounds/round_v13h.sh` | `runs/sim_v13h/rl/rl_00300.pt` |

RTX 3090 Ti 한 장 기준: BC 약 2시간, DAgger 라운드당 약 1시간, RL 300회 약 2시간(guide 없음, 회당 22 s).
체크포인트는 손실이 아니라 held-out 창의 closed-loop strict success로 고릅니다 (`drivesim/rl_early_stop.py`).
