# git에 없는 파일 (Google Drive)

`tools/pack_drive_assets.sh`로 만든 tar 파일입니다. 저장소 루트에서 풀면 원래 경로(`datasets/...`, `runs/...`)에 그대로 들어갑니다.

```bash
cd plant2                      # 저장소 루트
sha256sum -c SHA256SUMS        # 받은 tar와 같은 폴더에 아래 SHA256SUMS 내용을 저장한 경우
tar -xf plant2_sim_v3.tar && tar -xf plant2_init.tar && tar -xf plant2_sim_v3_ckpt.tar
tar -xf plant2_snu_v2.tar && tar -xf plant2_sim_v4_ckpt.tar
# sim_v4 (PlanT + SNU) = 두 데이터 폴더의 심볼릭 링크 모음
mkdir -p datasets/sim_v4 && (cd datasets/sim_v4 && ln -sf ../sim_v3/*.npz ../snu_v2_sim/*.npz .)
```

| 파일 | 크기 | 풀리는 경로 | 내용 | 필요한 단계 | Drive 링크 |
|---|---|---|---|---|---|
| `plant2_sim_v3.tar` | 566 MB | `datasets/sim_v3/` | minisim 시나리오 창 (CARLA 로그 15 s / 10 Hz, 계획기 경로) | BC, RL, 평가 | [Drive](https://drive.google.com/file/d/1B7XmuTGcc9Hrnen1zXhLacNOTt-Cwfvc/view?usp=sharing) |
| `plant2_init.tar` | 437 MB | `runs/PlanTFlow_s1_1016_1354/last.ckpt` | PlanT-Flow v2 (BC 인코더 초기값) | BC | [Drive](https://drive.google.com/file/d/1HrIQtM_eFpkWoZIfIuKobSr-uy0QV7ve/view?usp=sharing) |
| `plant2_sim_v3_ckpt.tar` | 311 MB | `runs/sim_v3/{bc,rl,rl8,videos}` | BC 6만 스텝, 라운드 7 RL 900, 라운드 8 RL 700, 로그, 영상 | RL, 평가, 시각화 | [Drive](https://drive.google.com/file/d/1xKJFxd--twLm1jKWnr9cQj53OFmslmEC/view?usp=sharing) |
| `plant2_snu_v2.tar` | 223 MB | `datasets/snu_v2_sim/` | SNU 캠퍼스 시나리오 창 6,140개 (snu_eng_upper v2, 254경로) | sim_v4 학습, SNU 평가 | TODO |
| `plant2_sim_v4_ckpt.tar` | 308 MB | `runs/sim_v4/{bc,rl}`, `runs/sim_v3/rl12` | **라운드 13 RL 450 (현재 최고)**, 라운드 13 BC, 라운드 12 RL 600, 로그 | RL, 평가, 배포 | TODO |

SHA256SUMS (5개 파일, [Drive](https://drive.google.com/file/d/1Vit-SglDVKum_r5GwhK_kCyuOc30tjpz/view?usp=sharing)):
```
e7a8dc298f168e34518cff28b14d856e950747d0cb8461b750acb3c7e7d8c028  plant2_sim_v3.tar
f5b91a68e9965d935b14532c75bf005a7d771fe9aa489687e4b24a661d7a048b  plant2_init.tar
f66b299ce353a876ad715e5f4f3cfe9ea44443950c0836ba1460ddee04c6243c  plant2_sim_v3_ckpt.tar
546ff32a13f20477e67154e77fe3c6795ae7399df53b18128ddd5a6de9d80789  plant2_sim_v4_ckpt.tar
3dc810e9ba69e23e697bd6609e4e4ce459afe19082a97e2293855b7aade20211  plant2_snu_v2.tar
```

## Drive에 올리지 않는 것 (공개 원본에서 받기)
- PlanT 2.0 학습 데이터 (15 GB, `sim_v3`를 다시 만들 때만 필요):
  https://huggingface.co/datasets/SimonGer/PlanT2_Dataset → `datasets/PlanT_2_dataset/`에 압축 해제.
- PlanT 2.0 공개 모델: https://huggingface.co/SimonGer/PlanT2 (원본 README 참고. 우리 학습에는 쓰지 않음).
- CARLA 0.9.15 (`carla/`, 36 GB): CARLA 평가와 데이터 수집에만 필요합니다. 학습에는 필요 없습니다.
