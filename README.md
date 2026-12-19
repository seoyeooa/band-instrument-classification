# 관절 움직임만으로 밴드 악기 맞히기

인공지능과 머신러닝 기말 프로젝트입니다.
연주하는 사람의 영상에서 MediaPipe로 관절 33개의 3D 좌표만 뽑아서, 그 사람이 **기타 / 베이스 / 드럼 / 건반** 중 무엇을 치고 있는지 분류해 봤어요. 모델은 악기를 전혀 보지 못하고 몸 움직임만 봅니다.

## 1. 설치

Python 3.10에서 돌렸어요.

```bash
conda create -n instrument python=3.10
conda activate instrument
pip install -r requirements.txt
```

아래 명령은 전부 이 레포 폴더(README.md가 있는 곳)에서 실행하면 돼요. 코드 안의 경로는 다 이 폴더 기준 상대경로라서 따로 고칠 건 없어요.

## 2. 폴더 구성

```
├─ README.md, requirements.txt
├─ scripts/
│   ├─ p1_instruments.py    영상 → 키포인트(.npz)   ※ 원본 영상이 있을 때만
│   ├─ p2_create_dataset.py 키포인트 → 1초 윈도우, train/val/test 데이터셋
│   ├─ p3_train_mlp.py      학습 (MLP 또는 1D CNN)
│   ├─ p4_predict.py        데모: 키포인트 파일 하나 예측 + 3D로 재생
│   ├─ p5_evaluate.py       test 평가, 혼동 행렬 저장
│   ├─ p6_selftest.py       직접 찍은 test 영상으로 평가 (시험 후 추가)
│   ├─ make_demo.py         데모 영상 만들기 ※ 원본 영상이 있을 때만
│   └─ make_figures.py      보고서용 그래프
├─ utils/viser_test.py      3D 스켈레톤 뷰어 (p4에서 사용)
├─ data/
│   ├─ raw_keypoints/<악기>/*.npz    학습용 영상 34개 (train + val)
│   ├─ test_keypoints/<악기>/*.npz   test 영상 8개 (악기당 2개, 학습에 안 씀)
│   ├─ demo_keypoints/Guitar/G8.npz  데모용 영상 1개
│   ├─ selftest_keypoints/<악기>/*.npz  동아리방에서 직접 찍은 test 12개 (악기당 3개)
│   └─ dataset/labels.json           {"Bass": 0, "Drum": 1, "Guitar": 2, "Key": 3}
├─ checkpoints/   학습된 모델 (.pth)
└─ results/       혼동 행렬, 정확도, 실험 기록
```

원본 영상은 개인정보랑 저작권 문제가 있고 용량도 커서 안 올렸어요. 대신 영상에서 뽑은 키포인트(.npz)를 올렸기 때문에 **p2부터** 다시 돌리면 같은 결과가 나와요.

## 3. 학습 방법

### 다시 돌리는 순서

```bash
python scripts/p2_create_dataset.py              # 1. 데이터셋 만들기 (data/dataset/)
python scripts/p3_train_mlp.py --arch cnn        # 2. 최종 모델(1D CNN) 학습 → checkpoints/best_cnn.pth
python scripts/p5_evaluate.py --model best_cnn.pth   # 3. test 평가 → results/
```

- 데이터는 영상 단위로 나눠요. test 8개는 처음부터 폴더가 따로 있고, val은 train 폴더 영상 중 20%를 영상째로 떼어 내요 (seed 42).
- 입력은 1초(30프레임) 윈도우이고 모양은 `(30, 99)` = 30프레임 × 관절 33개 × xyz 예요.
- 학습 설정: Adam, lr 0.001, batch 16, 30 epoch. val 정확도가 가장 높은 epoch의 모델을 저장해요.

### 보고서의 실험 전부 재현하기

모든 실험은 seed 42, 1, 2로 세 번씩 돌렸어요. `--seed`를 바꿔서 세 번 돌리면 돼요.

| 실험 | 명령 |
| --- | --- |
| 0. 베이스라인 MLP | `p2_create_dataset.py` → `p3_train_mlp.py --seed 42` → `p5_evaluate.py --model best_mlp.pth` |
| 1. 상체만 + 어깨 정규화 | `p2_create_dataset.py --feature upper` → `p3_train_mlp.py --data dataset_upper` → `p5_evaluate.py --data dataset_upper --model best_mlp_upper.pth` |
| 2. 1D CNN (최종) | `p3_train_mlp.py --arch cnn` → `p5_evaluate.py --model best_cnn.pth` |
| 3. 카메라 각도 정렬 | `p2_create_dataset.py --feature rot` → `p3_train_mlp.py --data dataset_rot --arch cnn` → `p5_evaluate.py --data dataset_rot --model best_cnn_rot.pth` |

seed 42가 아니면 모델 이름 뒤에 `_seed1`, `_seed2`가 붙어요 (예: `best_cnn_seed1.pth`).
그래프는 `python scripts/make_figures.py`로 다시 그릴 수 있어요.

### 직접 찍은 영상으로 평가 (시험 후 추가)

```bash
python scripts/p6_selftest.py
```

동아리방에서 직접 찍은 12개(악기당 3개: 정면, 대각선, 앉거나 선 자세 바꾸기)로 이미 학습한 모델 4종 × seed 3개를 평가해요. 다시 학습하지는 않아요. 결과는 `results/selftest_summary.txt`랑 `results/confusion_matrix_selftest_*.png`에 저장돼요.

### 원본 영상부터 돌리고 싶다면

영상 폴더가 `<영상폴더>/<악기>/train|test|demo/*.mov` 구조로 있어야 해요.

```bash
python scripts/p1_instruments.py --imr <영상폴더>
```

영상을 30fps로 맞춘 뒤 MediaPipe Pose(model_complexity=1)로 키포인트를 뽑고, 사람이 안 잡힌 프레임 비율을 `results/detection_stats.csv`에 저장해요. `<악기>/selftest/` 폴더가 있으면 직접 찍은 영상도 같이 처리해요.

## 4. 데모 실행

```bash
python scripts/p4_predict.py                  # 데모 영상(G8)을 최종 모델로 예측하고 3D로 재생
python scripts/p4_predict.py --input data/test_keypoints/Drum/D1.npz   # 다른 영상
python scripts/p4_predict.py --no-view        # 3D 뷰어 없이 결과만 출력
```

실행하면 1초 윈도우마다 예측한 악기와, 평균 확률로 낸 최종 예측·확신도가 나와요.

제출한 데모 영상(MP4)은 `python scripts/make_demo.py --imr <영상폴더> --out demo.mp4`로 만들었어요. 직접 찍은 영상 4개(악기마다 하나) 위에 최종 모델 예측을 0.5초마다 띄우고, 맞으면 초록색, 틀리면 빨간색으로 표시해요. 원본 영상이 필요해서 레포만으로는 못 돌리고, 영상은 E-class에만 올렸어요.
뷰어를 켜면 터미널에 viser 주소(`http://localhost:8080`)가 뜨니까 브라우저로 열면 스켈레톤이 재생되고, 옆 패널에 예측 악기와 확신도가 보여요. 끌 때는 Ctrl + C.

## 5. 결과 요약

test 영상 8개(1초 윈도우 164개)에서 잰 정확도예요. 세 번(seed 42, 1, 2) 돌린 평균 ± 표준편차이고, 4개 중 찍으면 0.25예요.

| 실험 | 입력 | 모델 | val 정확도 (평균) | test 정확도 |
| --- | --- | --- | --- | --- |
| 0. 베이스라인 | 전신 33관절 | MLP | 0.422 | 0.386 ± 0.052 |
| 1. 상체 + 정규화 | 상체 12관절 | MLP | 0.487 | 0.331 ± 0.104 |
| **2. 최종** | 전신 33관절 | **1D CNN** | 0.432 | **0.407 ± 0.040** |
| 3. 각도 정렬 | 전신, 영상별 회전 | 1D CNN | 0.626 | 0.169 ± 0.019 |

- 최종 모델은 1D CNN이에요. 평균이 제일 높고 흔들림도 제일 작고, 파라미터가 52,548개로 MLP(388,804개)의 1/7 정도예요. 다만 베이스라인과의 차이(0.021)가 표준편차보다 작아서 확실히 좋아졌다고 말하긴 어려워요.
- 가장 큰 실패는 **드럼을 기타로 예측하는 것**이에요. 최종 모델(seed 42)에서 드럼 test 윈도우 41개 중 40개가 기타로 갔어요. test 드럼 영상이 둘 다 정면인데 학습용 드럼은 옆모습이 많아서, 촬영 각도나 자세 차이 때문이라고 보고 있어요.
- 기타 ↔ 베이스도 자주 헷갈려요 (19개 / 12개). 관절만으로는 넥 길이나 손가락 위치가 안 보여서 그런 것 같아요.
- 혼동 행렬: `results/confusion_matrix_best_cnn.png` (최종), `results/confusion_matrix.png` (베이스라인)
- 정확도 그래프: `results/figs/experiments.png`
- 실험마다 진단·바꾼 것·결과·해석은 `results/experiment_log.md`에 정리했어요.

### 시험 후 추가: 직접 찍은 영상으로 다시 평가

유튜브 test가 악기당 2개뿐이라 믿기 어렵다는 게 실험 3의 결론이었어서, 동아리방에서 12개를 직접 찍어서 다시 평가해 봤어요 (연주자 1명, 1초 윈도우 860개).

> 12/17 서술형 평가는 이 추가 실험 전의 결과(유튜브 test 기준)로 답했어요. 이 부분은 시험이 끝난 뒤 12/19에 직접 찍고 평가해서 추가한 내용이에요.

| 실험 | 유튜브 test | 직접 찍은 test |
| --- | --- | --- |
| 0. 베이스라인 MLP | 0.386 ± 0.052 | 0.255 ± 0.056 |
| 1. 상체 + 정규화 | 0.331 ± 0.104 | 0.304 ± 0.098 |
| 2. 1D CNN (최종) | **0.407 ± 0.040** | 0.231 ± 0.044 |
| 3. 각도 정렬 | 0.169 ± 0.019 | **0.354 ± 0.032** |

- 최종 모델은 새로운 사람·장소에서는 찍는 수준(0.25)이었어요. 유튜브 test 점수는 실제보다 높게 나온 거였어요.
- 순위가 뒤집혀서, 유튜브 test에서 꼴찌였던 각도 정렬(실험 3)이 여기서는 1등이에요. test가 작으면 결론이 쉽게 바뀐다는 걸 직접 확인한 셈이에요.
- 새로운 사람에게는 드럼·건반을 거의 예측하지 않고 베이스·기타로만 답해요. 앉아서 친 기타는 맞혀서, "앉아 있으면 드럼"으로 배운 건 아니었어요.
- 최종 모델은 시험 때 제출한 1D CNN으로 그대로 두고, 각도 정렬을 다음 후보로 남겼어요. 연주자가 1명뿐이라 여러 사람·장소로 더 찍어서 확인해야 해요.

## 6. 참고

- 실행 환경: Linux, Python 3.10.12, mediapipe 0.10.18 (model_complexity=1), torch 2.5.1 CPU
- 데이터 출처: 학습용과 유튜브 test 영상은 유튜브 공연 직캠·쇼츠·드럼캠·키즈캠을 휴대폰으로 화면 녹화해서 모았어요. 모으면서 영상별 원본 링크를 기록하지 못한 게 아쉬운 점이에요. 다음에는 링크도 표로 같이 남겨 둘 거예요.
- 직접 찍은 test 영상은 연주자 동의를 받고 찍었고, 원본 영상은 올리지 않았어요.
