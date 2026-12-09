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
| 3 | sampling planner(A0)를 같은 창에서 평가 (`tools/get_planner.sh`로 자동으로 받아 옴) | `planner.json` |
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

- planner 행에 필요한 sampling planner는 `reproduce.sh`가 `tools/get_planner.sh`로 보고서 때 커밋을 `third_party/snu_taxi/`에 자동으로 받아 옵니다.
  다른 곳에 받아 둔 경우는 `SAMPLING_PLANNER_ROOT=/path/to/src tools/repro/reproduce.sh`처럼 넘깁니다.
- 옵션: `SKIP_PLANNER=1`, `SKIP_GIF=1`, `DEVICE=cpu`(느림). 이미 있는 JSON은 건너뛰므로 중간에 끊겨도 다시 실행하면 이어집니다.
- 시드가 고정되어 있어 같은 GPU·torch에서는 보고서 값이 그대로 나옵니다. 보고서 값은 RTX 3090 Ti(torch 2.6.0, cu124)에서 나온 것입니다.
  GPU·torch가 다르면 부동소수점 순서가 달라 closed-loop 결과가 최대 0.02 정도 달라집니다.
  예: RTX 5090(torch 2.7.1, cu128)에서 mid-term 0.447 → 0.428, final 0.712 → 0.707 (planner 0.707은 동일).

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

## 3. 처음부터 학습하기

### 3.1 데이터 만들기 (`tools/build_dataset.sh`)
최종 정책의 학습 데이터 `datasets/sim_v12h`는 15초짜리 창 116,535개입니다(2026-12-05 고정). 크기 때문에 배포하지 않고 직접 만듭니다.
창 목록은 `data/manifests/sim_v12h_windows.txt.gz`에 있습니다. 공개 PlanT 2.0 17,693 + 캠퍼스 58,444 + 어려운 장면 40,398이고,
압축을 푼 목록의 sha256은 `589d8ef26a04def6a38e98fb1e9abcc7e36bc3c2ce7154c11be6aa38758b0ab0`입니다(`gzip -dc … | sha256sum`).

| 단계 (`STAGES`) | 내용 | 필요한 것 | 결과 |
|---|---|---|---|
| `plant` | PlanT 2.0 공개 데이터 다운로드 ([Hugging Face: SimonGer/PlanT2_Dataset](https://huggingface.co/datasets/SimonGer/PlanT2_Dataset), `PlanT2_DS.zip` 8.8 GB, 파일 약 490만 개) | 디스크 약 20 GB와 inode 여유(`df -i`) | `datasets/PlanT_2_dataset/data` |
| `snu` | SNU 캠퍼스 주행 로그 수집. sampling planner가 평가 스택과 같은 제어 체인으로 운전합니다. snu_v4(캠퍼스 경로 254개 1회)와 snu_v5(같은 경로 + 이벤트·보행자·버스, 평가 구간 3회, 정류장 베이)입니다 | SNU CARLA 패키지 `snu_upper_eng_v3.3`(CARLA 0.9.16, 지도 `snu_eng_upper`, 차량 `vehicle.snu.zoox`; 수업 팀 배포, 비공개)를 `SNU_CARLA`에 풀어 두기, 그 패키지의 carla 0.9.16 wheel이 깔린 Python 3.10 환경(`SNU_PY_ENV`), `tools/get_planner.sh` | `datasets/snu_v4`, `datasets/snu_v5/pass*` (PC 한 대, CARLA 서버 2개로 약 1.5일) |
| `windows` | 15초 창 자르기(`extract_carla.py`, 2초 간격)와 어려운 장면 합성(`make_hard_scenes.py`) | CPU | `datasets/sim_v12h` (CPU 6개로 약 1시간) |

```bash
tools/build_dataset.sh                          # 세 단계 모두
STAGES="plant windows" tools/build_dataset.sh   # CARLA 없이: PlanT 창만 (캠퍼스 정책 학습에는 SNU 창이 필요)
```

### 3.2 학습 (`tools/train_pipeline.sh`)
최종 체크포인트까지의 단계를, 원래 체크포인트들에 저장된 학습 인자 그대로 순서대로 돌립니다.
각 단계는 결과가 있으면 건너뛰므로, 끊겨도 다시 실행하면 이어집니다. 결과는 `runs/train/<단계>/`에 쌓입니다.

```bash
tools/get_planner.sh                            # DAgger 라벨, expert guide, 장면 필터에 필요
tools/train_pipeline.sh                         # 전체 (GPU 1장, 약 15시간)
QUICK=1 tools/train_pipeline.sh                 # 모든 단계를 몇 스텝씩 (CPU, 약 45분): 데이터 없이 파이프라인 점검
```
`QUICK=1`은 저장소에 들어 있는 학습 창 1,500개(`data/repro/sim_v12h_train_sample.tar`)와 평가 창 200개로 돕니다.

| 단계 | 내용 | 원래 계보의 체크포인트 (보고서 표의 행) |
|---|---|---|
| `bc` | PlanT-Flow 인코더(`checkpoints/init/plantflow_encoder.ckpt`)에서 BC 6만 스텝, 폐루프 SNU strict로 체크포인트 선택 | sim_v12 BC |
| `bc_go` | go 신호(행동 3차원) 추가, BC 1.5만 스텝 | sim_v13 BC |
| `dagger` | DAgger 1~3라운드: 정책이 minisim을 주행하고 GPU planner가 (a, κ, go)를 라벨링, 1·2라운드 뒤 BC 미세조정 | dg2 bc_005000 (BC + go + DAgger, 0.662) |
| `filter` | planner 자신도 실패하는 어려운 학습 장면 목록 (이후 RL·DAgger에서 제외) | analysis_1207/expert_fail_train.json |
| `rl_pre` | dg2에서 guide RL 150회. 4라운드 DAgger를 운전할 정책일 뿐입니다 (원래는 sim_v13f rl_00150) | – |
| `rl_guide` | DAgger 4라운드 + BC 2만 스텝(1~4라운드), guide·BC-KL RL 50회 | sim_v13g rl_00050 (+ RL with guide, 0.703) |
| `overtake` | 멈춘 앞차 장면 8배로 DAgger 5라운드 + BC 1만 스텝(1~5라운드), guide RL 50회 | sim_v13i rl_00050 (+ overtaking, 0.691) |
| `final` | guide·KL 없이 RL 300회 | **sim_v13h rl_00300 (최종, 0.712)** |

- 원래 계보는 체크포인트의 `args`로 확인할 수 있습니다: `python -c "import torch; print(torch.load('checkpoints/sim_v13h/sim_v13h_rl_00300.pt', weights_only=False)['args'])"`.
  라운드 당시 실제로 쓴 스크립트는 `tools/rounds/`에 그대로 있습니다.
- RL은 확률적이라 다시 돌리면 보고서 값 근처에 오지만 같지는 않습니다. 체크포인트는 손실이 아니라 held-out 창의 폐루프 strict success로 고릅니다 (`drivesim/rl_early_stop.py`, `drivesim/eval_compare.py`).
- PlanT-Flow 인코더 자체를 다시 학습하려면 PlanT 2.0 데이터로 `run_experiment.sh`(PlanT/lit_train.py, model=PlanTFlow, 30 epoch)를 돌립니다.
- 한 장(RTX 3090 Ti) 기준 시간: BC 6만 스텝 약 2시간, DAgger 라운드당 약 1시간, RL 회당 22 s(guide 없음) / 45 s(guide 있음).
