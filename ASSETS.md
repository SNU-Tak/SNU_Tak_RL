# git에 없는 파일 (Google Drive)

`tools/pack_drive_assets.sh`로 만든 tar 파일입니다. 저장소 루트에서 풀면 원래 경로(`datasets/...`, `runs/...`)에 그대로 들어갑니다.

```bash
cd plant2                      # 저장소 루트
tar -xf plant2_sim_v3.tar && tar -xf plant2_init.tar && tar -xf plant2_sim_v3_ckpt.tar
tar -xf plant2_snu_v2.tar && tar -xf plant2_sim_v4_ckpt.tar
tar -xf plant2_sim_v9h.tar      # v9 (sim_v9h): 이것과 plant2_init.tar만 있으면 됩니다
# sim_v4 (PlanT + SNU) = 두 데이터 폴더의 심볼릭 링크 모음
mkdir -p datasets/sim_v4 && (cd datasets/sim_v4 && ln -sf ../sim_v3/*.npz ../snu_v2_sim/*.npz .)
```

| 파일 | 크기 | 풀리는 경로 | 내용 | 필요한 단계 | Drive 링크 |
|---|---|---|---|---|---|
| `plant2_sim_v3.tar` | 566 MB | `datasets/sim_v3/` | minisim 시나리오 창 (CARLA 로그 15 s / 10 Hz, 계획기 경로) | BC, RL, 평가 | [Drive](https://drive.google.com/file/d/1B7XmuTGcc9Hrnen1zXhLacNOTt-Cwfvc/view?usp=sharing) |
| `plant2_init.tar` | 437 MB | `runs/PlanTFlow_s1_1016_1354/last.ckpt` | PlanT-Flow v2 (BC 인코더 초기값) | BC | [Drive](https://drive.google.com/file/d/1HrIQtM_eFpkWoZIfIuKobSr-uy0QV7ve/view?usp=sharing) |
| `plant2_sim_v3_ckpt.tar` | 311 MB | `runs/sim_v3/{bc,rl,rl8,videos}` | BC 6만 스텝, 라운드 7 RL 900, 라운드 8 RL 700, 로그, 영상 | RL, 평가, 시각화 | [Drive](https://drive.google.com/file/d/1xKJFxd--twLm1jKWnr9cQj53OFmslmEC/view?usp=sharing) |
| `plant2_snu_v2.tar` | 223 MB | `datasets/snu_v2_sim/` | SNU 캠퍼스 시나리오 창 6,140개 (snu_eng_upper v2, 254경로) | sim_v4 학습, SNU 평가 | TODO |
| `plant2_sim_v4_ckpt.tar` | 308 MB | `runs/sim_v4/{bc,rl}`, `runs/sim_v3/rl12` | **라운드 13 RL 450 (현재 최고)**, 라운드 13 BC, 라운드 12 RL 600, 로그 | RL, 평가, 배포 | [Drive](https://drive.google.com/file/d/1FKUvJZMz7pszQjcsL28p5PqJoSaKlyvb/view?usp=sharing) |
| `plant2_sim_v9h.tar` | 868 MB | `datasets/sim_v9h/` | **v9 학습 데이터**: PlanT 창 + SNU 캠퍼스 창(맵 v3.3, 샘플링 플래너 + 배포 제어 체인, 순항 20 km/h, 이벤트) + 어려운 장면, 학습에 쓰는 25,803개만 (심볼릭 링크 풀림) | v9 BC, RL, 평가 | [Drive](https://drive.google.com/file/d/1n0VVj_w-zXNjEZCscIsmtxVi-Qk1PWUq/view?usp=sharing) |

`plant2_sim_v9h.tar` sha256: `ca2599f9e521b5318712f74b01c17fb2b4b4062b2adead110469320e7a83856f` (`sha256sum plant2_sim_v9h.tar`로 확인)

### v9 RL 체크포인트 (현재 최고)
| 파일 | 크기 | 받을 경로 | 내용 | Drive 링크 |
|---|---|---|---|---|
| `rl_00550.pt` | 213 MB | `runs/sim_v10d/rl/rl_00550.pt` | v9 라운드 RL 550 iter (sim_v10d: BC 40k 시작, sim_v10h, 침범 커리큘럼, 버스 x3, IDM 정지물체 수정, 회피 횡방향 제한, idle 벌점). SNU 평가 평균 0.670 (replay 0.655 / reactive 0.685), PlanT 0.698 / 0.775, SNU at-fault 0.12 | [Drive](https://drive.google.com/file/d/1O2ajb82LRsheLbE3nvAGCiOrFdwlC1HI/view?usp=sharing) |

`rl_00550.pt` sha256: `09b5abf01f8ee39819c1812d8bc7daada4435eb03fcb2bdcfd22cff66481915c`. 받은 파일은 `runs/sim_v10d/rl/`에 두면 됩니다 (zip/tar 아님). 평가: `python eval_compare.py --code . --ckpt ../runs/sim_v10d/rl/rl_00550.pt --data ../datasets/sim_v10h --chain on`

## Drive에 올리지 않는 것 (공개 원본에서 받기)
- PlanT 2.0 학습 데이터 (15 GB, `sim_v3`를 다시 만들 때만 필요):
  https://huggingface.co/datasets/SimonGer/PlanT2_Dataset → `datasets/PlanT_2_dataset/`에 압축 해제.
- PlanT 2.0 공개 모델: https://huggingface.co/SimonGer/PlanT2 (원본 README 참고. 우리 학습에는 쓰지 않음).
- CARLA 0.9.15 (`carla/`, 36 GB): CARLA 평가와 데이터 수집에만 필요합니다. 학습에는 필요 없습니다.
