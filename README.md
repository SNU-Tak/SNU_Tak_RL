# SNU 로보택시 주행 정책 학습 (PlanT 2.0 기반)

SNU 관악 캠퍼스(윗공대–아랫공대) 로보택시의 주행 정책을 학습하는 저장소입니다.
[PlanT 2.0](https://github.com/autonomousvision/plant2)을 기반으로 하며, 원본 사용법은 [README_PlanT2.md](README_PlanT2.md)에 있습니다.

> **최종 보고서 (2026-12-07):** 최종 정책 `checkpoints/sim_v13h/sim_v13h_rl_00300.pt` (git LFS).
> 보고서의 표와 GIF는 `tools/repro/reproduce.sh` 한 번으로 다시 만들 수 있습니다. 자세한 방법은 [REPRODUCE.md](REPRODUCE.md).

## 구성
- **정책:** PlanT 2.0 객체 토큰 인코더(BERT-medium) + PolicyFlow 흐름 헤드. 5 Hz로 (가속도 a, 곡률 κ, 출발 신호 go)를 출력하고, 전방 TTC 안전 투영을 거칩니다.
- **차량:** zoox 3.63 × 1.90 m, 대칭 4륜 조향 가정 (최대 곡률 0.46 1/m).
- **시뮬레이터:** `drivesim/minisim`. CARLA 로그로 만든 배치 운동학 시뮬레이터이며 GPU에서 수백 개 환경을 돌립니다.
- **학습:** BC(sampling planner 모방) → DAgger 5라운드 → RL(PolicyFlow PPO, DriveRL 보상 + expert guide, 마지막 단계는 guide 없이).
- **인지:** GT 박스, 가림 없음 (PlanT MAP 트랙과 같음).

| 경로 | 내용 |
|---|---|
| `drivesim/plantsim.py` | 관측(PlanT 토큰), 정책, 보상, 안전 투영, 5 Hz 환경 |
| `drivesim/train_bc.py`, `drivesim/train_rl.py` | BC / RL 학습 |
| `drivesim/run_sim_pipeline.sh` | BC → RL 한 번에 |
| `drivesim/test_plantsim.py` | CPU 자체 점검 |
| `drivesim/eval_clean.py`, `drivesim/render_plant.py` | 평가 / 주행 영상 |
| `drivesim/rl_watchdog.sh` | RL 발산 감시 (value loss, KL) |
| `drivesim/eval_compare.py`, `eval_expert.py`, `eval_by_cat.py` | 체크포인트 / sampling planner / 장면 종류별 closed-loop 평가 |
| `drivesim/sampling_gpu.py`, `dagger_minisim.py`, `expert_guide.py` | GPU로 옮긴 sampling planner, DAgger 수집, RL expert guide |
| `drivesim/render_compare.py`, `tools/recviz/` | 정책 비교 영상·GIF / CARLA 평가 기록의 top-view 영상 |
| `tools/repro/` | 보고서 재현 ([REPRODUCE.md](REPRODUCE.md)) |
| `tools/rounds/` | 라운드별 실제 학습 명령 (DAgger, sim_v13 f/g/h/i) |
| `checkpoints/`, `docs/HANDOFF_sim_v13h.md` | 인수인계한 체크포인트(git LFS)와 최종본 설명. 이전 후보는 `docs/history/` |
| `drivesim/minisim/` | 시뮬레이터. `scripts/extract_carla.py`는 CARLA 로그를 시나리오 창으로 변환 |
| `third_party/policyflow/` | PolicyFlow 복사본 (EWMA PPO, BC 참조 KL 등 수정 포함, `ORIGIN.txt` 참고) |
| `PlanT/` | PlanT 2.0 (+ PlanT-Flow 모델 `flow_model.py`, `config/model/PlanTFlow.yaml`) |
| `reports/training/` | 라운드별 결과와 분석 (`ITERATION_LOG.md`, `ROUND7_RESULTS.md`) |
| `README_PlanT2.md` | PlanT 2.0 원본 README (CARLA 평가, PlanT 학습, 데이터 수집) |
| `ASSETS.md` | git에 없는 데이터·체크포인트의 Drive 링크 |

## 설치 (Ubuntu, Python 3.10, CUDA GPU)
```bash
git clone https://github.com/SNU-Tak/SNU_Tak_RL.git plant2 && cd plant2
conda create -n plant2 python=3.10 -y && conda activate plant2
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r drivesim/requirements-train.txt
pip install -e third_party/policyflow
export PLANT2_ROOT=$PWD        # PlanT/lit_train.py만 사용 (PlanT-Flow 인코더를 직접 학습할 때)
```
- BERT 설정(`prajjwal1/bert-medium`)은 처음 실행할 때 Hugging Face에서 받습니다. 인터넷 연결이 필요합니다.
- CPU만 쓰는 환경이면 `--index-url https://download.pytorch.org/whl/cpu`로 torch를 설치하세요. 자체 점검과 시각화는 CPU로도 됩니다.
- CARLA 평가와 데이터 수집에는 CARLA 0.9.15와 원본 README의 설치(`setup_carla.sh`, `environment.yml`)가 추가로 필요합니다.

## 데이터와 체크포인트
[ASSETS.md](ASSETS.md)의 Drive 링크에서 받아 저장소 루트에서 풉니다.
- BC부터 학습: `plant2_sim_v3.tar`, `plant2_init.tar`
- RL만, 또는 평가와 시각화: `plant2_sim_v3.tar`, `plant2_sim_v3_ckpt.tar`
- **v9 (PlanT + SNU v3.3)**: `plant2_sim_v9h.tar`, `plant2_init.tar`

## 실행
```bash
cd drivesim
# 1) 자체 점검 (CPU, 몇 분). 마지막 줄이 "plantsim self-check OK"이면 정상
CUDA_VISIBLE_DEVICES="" python test_plantsim.py ../datasets/sim_v3 ../runs/PlanTFlow_s1_1016_1354/last.ckpt 96

# 2) BC → RL (결과: ../runs/<이름>/{bc,rl})
./run_sim_pipeline.sh my_run                          # BC 6만 스텝 + RL 900회
SKIP_BC=1 ./run_sim_pipeline.sh sim_v3                # 받은 BC(runs/sim_v3/bc/last.pt)에서 RL만
DATA=../datasets/sim_v9h SOURCES=plant_snu SNU_BUSES=0 ./run_sim_pipeline.sh sim_v9   # v9 라운드와 같은 설정

# 3) 발산 감시 (다른 터미널, 선택)
./rl_watchdog.sh ../runs/my_run/rl/log.jsonl 120

# 4) 주행 영상 (BC vs RL 나란히, 반응 차량)
CUDA_VISIBLE_DEVICES="" python render_plant.py --data ../datasets/sim_v3 \
    --ckpt BC=../runs/sim_v3/bc/last.pt --ckpt RL=../runs/sim_v3/rl8/rl_00700.pt --out ../runs/sim_v3/videos
```
- 측정 환경: RTX 3090 Ti 24 GB, RAM 62 GB. RL(512 환경 × 32 결정) 900회에 약 3.5~4시간 걸렸습니다.
- `run_sim_pipeline.sh`는 RAM 상한(`MEM`, 기본 30G)을 `systemd-run --user`로 겁니다. systemd가 없으면 스크립트의 `CAP`을 비우세요.
- 환경 변수: `BC_STEPS`, `RL_ITERS`, `ENVS`, `ROLLOUTS`, `DATA`, `INIT`, `PY`.
- RL은 매 라운드 BC 체크포인트에서 새로 시작합니다. 이전 RL 체크포인트를 이어 쓰지 않습니다.

## 좌표계 주의
CARLA는 왼손 좌표계(ego 기준 x 앞, y 오른쪽)이고 데이터는 우측 통행입니다. 시각화는 CARLA 화면과 같게 y축을 뒤집어 그립니다.
ROS(map, 오른손 좌표계)와 연결할 때는 y와 yaw 부호를 바꿔야 합니다.

## 결과 (최종, 2026-12-07)
최종 정책 `checkpoints/sim_v13h/sim_v13h_rl_00300.pt`. 표는 `tools/repro/reproduce.sh`로 다시 만들 수 있습니다([REPRODUCE.md](REPRODUCE.md)).

minisim, 학습에 쓰지 않은 캠퍼스 창 3,520개 (제어 체인 켬, batch 512, seed 0):

| 단계 | Strict ↑ | 목표 도달 | 과실 충돌 ↓ | CARLA 실패 장면 10개 |
|---|---|---|---|---|
| 중간 발표 (RL550) | 0.447 | 0.555 | 0.080 | 1 / 10 |
| BC + go 신호 + DAgger | 0.662 | 0.749 | 0.060 | 7 / 10 |
| + RL (expert guide) | 0.703 | 0.777 | 0.050 | 7 / 10 |
| + 추월 장면 보강 | 0.691 | 0.764 | 0.051 | 10 / 10 |
| **+ RL (guide 없이), 최종** | **0.712** | **0.789** | 0.056 | **10 / 10** |
| sampling planner (expert) | 0.707 | 0.751 | 0.028 | 10 / 10 |

CARLA eval set v2 (snu_taxi_eval, 205개, 1회씩): 최종 정책 192 / 205 (93.7 %), sampling planner 206 / 207.

**후방 TTC 필터 (인수인계 이후 추가, 기본 꺼짐):** `PLANTSIM_REAR_GUARD=1`이면 `plantsim.project_action`이 뒤·옆에서 오는 차와
3초 안에 겹치는 출발·저속 가속을 막습니다(정책은 그대로). minisim strict 0.710 / 과실 충돌 0.048,
CARLA 196 / 205 (95.6 %, 정류장 출발 3 / 9 → 7 / 9). CARLA 배포 노드는 같은 환경 변수로 켭니다.

<details><summary>이전 라운드 기록 (v4 ~ v10, 참고용)</summary>

**v9 라운드 최고 (2026-12-03): `runs/sim_v10d/rl/rl_00550.pt`** ([ASSETS.md](ASSETS.md)에 Drive 링크). 제어 체인 켬, sim_v10h 검증 창 기준:

| 정책 | SNU 로그 재생 / 반응 | SNU 평균 | SNU 과실 충돌 | SNU 목표 도달 | PlanT 로그 재생 / 반응 |
|---|---|---|---|---|---|
| v9 RL 150 (sim_v9, 이전 최고) | 0.535 / 0.639 | 0.587 | 0.135 | 0.54 | 0.414 / 0.547 |
| **v9 RL 550 (sim_v10d)** | **0.655 / 0.685** | **0.670** | **0.12** | **0.67** | 0.698 / 0.775 |
| v9 RL 1000 (sim_v10d) | 0.614 / 0.645 | 0.630 | 0.13 | 0.62 | 0.741 / 0.798 |

SNU 검증 창은 sim_v10h(물리적으로 피할 수 있는 이벤트만)라 v9 RL 150의 SNU 숫자와 직접 비교는 어렵고, PlanT 창은 같습니다. 남은 약점: 1 m 이상 침범한 버스 추월(약 25~30 %), 중앙선을 넘는 마주오는 차를 오른쪽으로 피하지 않음.

이전 라운드 기록:
같은 검증 창 273개, 안전 투영 켬, 반응 차량 버그 수정(2026-11-12) 후 평가:

| 정책 | 조건 | 점수 | 과실 충돌 | 전체 충돌 | 오프로드 | 진행률 | 목표 도달 |
|---|---|---|---|---|---|---|---|
| BC 6만 | 로그 재생 | 0.857 | 3.3 % | 13.2 % | 1.8 % | 0.90 | 85 % |
| BC 6만 | 반응 차량 | 0.813 | 4.8 % | 8.1 % | 2.6 % | 0.87 | 79 % |
| **라운드 13 RL 450 (PlanT + SNU)** | 로그 재생 | 0.871 | 2.6 % | 13.9 % | 0.4 % | 0.89 | 85 % |
| **라운드 13 RL 450 (PlanT + SNU)** | 반응 차량 | 0.857 | 2.9 % | 4.4 % | 0.7 % | 0.89 | 83 % |

라운드 13 RL 450(`runs/sim_v4/rl/rl_00450.pt`, PlanT + SNU 캠퍼스 데이터)이 당시 최고 체크포인트였습니다.
SNU 검증 창 118개: 반응 차량 0.834 / 과실 충돌 2.5 % / 오프로드 0 %, 로그 재생 0.791 / 5.1 % / 0 %.
BC 행은 수정 전 환경 기준입니다. 라운드 13 체크포인트는 아직 Drive 묶음에 없습니다.
자세한 내용:
[reports/training/REWARD_AND_SCORE.md](reports/training/REWARD_AND_SCORE.md)(보상·평가 점수 정의), [reports/training/ROUNDS_6_TO_10.md](reports/training/ROUNDS_6_TO_10.md)(라운드 6~10 정리), [reports/training/ITERATION_LOG.md](reports/training/ITERATION_LOG.md)(전체 기록),
[reports/training/ROUND7_RESULTS.md](reports/training/ROUND7_RESULTS.md).
선택 규칙: 반응 차량 과실 충돌 3.0 % 이하, 로그 재생 과실 충돌 5.5 % 이하, 오프로드 2.6 % 이하(라운드 10부터)인 체크포인트 중 두 조건의 평균 점수가 가장 높은 것.

</details>
