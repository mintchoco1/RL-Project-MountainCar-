# MountainCar-v0: Q-learning과 DQN 비교, 보상 함수 재설계

고급프로그래밍실습 강화학습 개인 프로젝트 코드입니다.
Gymnasium의 MountainCar-v0 환경에 Q-learning과 DQN을 적용해 학습 성능을 비교하고,
보상 함수를 수정했을 때 학습이 어떻게 달라지는지 실험했습니다.

## 환경

MountainCar-v0는 골짜기에 있는 자동차를 오른쪽 언덕 위의 깃발까지 올리는 문제입니다.

| 요소 | 내용 |
|---|---|
| 상태 | 위치(−1.2 ~ 0.6), 속도(−0.07 ~ 0.07) |
| 행동 | 0 = 왼쪽 가속, 1 = 가속 없음, 2 = 오른쪽 가속 |
| 보상 | 매 스텝 −1 |
| 종료 | 위치 ≥ 0.5이면 성공, 200스텝이 지나면 중단 |

## 파일 구성

| 파일 | 설명 |
|---|---|
| `q_learning.py` | Q-learning 학습 (원래 보상) |
| `dqn.py` | DQN 학습 (원래 보상) |
| `reward_wrappers.py` | 보상 함수를 수정한 환경 (속도 보너스, 높이 보너스) |
| `q_learning_reward.py` | 수정한 보상으로 Q-learning 학습 |
| `evaluate.py` | 학습된 Q-table과 신경망을 탐험 없이 100 에피소드 평가 |
| `summary.py` | Q-learning 학습 기록을 보상별, 시드별로 요약 출력 |
| `plot.py` | 학습 곡선 그래프 생성 |
| `watch.py` | 학습된 Q-table로 한 판을 플레이해 GIF로 저장 |
| `requirements.txt` | 사용한 라이브러리 목록 |
| `results/` | 실행 결과 (CSV, Q-table, 신경망, 그래프) |

## 설치 방법

Python 3.12에서 실행했습니다.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

주요 라이브러리는 gymnasium, numpy, tensorflow, matplotlib, imageio입니다.

## 실행 방법

모든 학습 코드는 `--seed` 옵션으로 시드를 지정합니다. 실험에서는 0, 1, 2, 3을 사용했습니다.
결과는 `results/` 폴더에 저장됩니다.

### 1. Q-learning 학습

```bash
python q_learning.py --seed 0
```

- 출력: `results/q_learning_seed0.csv` (에피소드별 기록), `results/q_table_seed0.npy` (Q-table)
- 실행 시간: 1분 이내

### 2. DQN 학습

```bash
python dqn.py --seed 0
```

- 출력: `results/dqn_seed0.csv`, `results/dqn_seed0.keras` (신경망)
- 실행 시간: 약 18분 (CPU 기준)

### 3. 보상 함수를 수정한 Q-learning 학습

```bash
python q_learning_reward.py --seed 0 --reward velocity
python q_learning_reward.py --seed 0 --reward height
```

- `--reward velocity`: 속도 보너스, r' = r + 10 × |속도|
- `--reward height`: 높이 보너스, r' = r + sin(3 × 위치)
- 출력: `results/q_learning_velocity_seed0.csv`, `results/q_table_velocity_seed0.npy` 등

### 4. 결과 정리

위 학습을 시드 0 ~ 3으로 모두 실행한 뒤에 사용합니다.

```bash
python summary.py     # Q-learning 학습 기록 요약
python evaluate.py    # 탐험 없이 100 에피소드 평가, results/evaluation.csv 저장
python plot.py        # results/fig_algorithms.png, results/fig_rewards.png 저장
python watch.py --seed 0   # results/q_learning_seed0.gif 저장
```

## 주요 하이퍼파라미터

각 파일의 맨 위에서 수정할 수 있습니다.

| 항목 | Q-learning | DQN |
|---|---|---|
| 상태 표현 | 20 × 20 이산화 | 연속 상태 (−1 ~ 1 정규화) |
| Q값 저장 | 표 (20 × 20 × 3) | MLP (2 - 64 - 64 - 3) |
| 학습률 | 0.1 | Adam, 0.001 |
| 감가율 | 0.99 | 0.99 |
| ε (시작 → 최소) | 1.0 → 0.01 | 1.0 → 0.05 |
| ε 감소 (에피소드마다) | × 0.999 | × 0.995 |
| 학습 에피소드 수 | 5,000 | 600 |
| 리플레이 메모리 / 배치 | - | 20,000 / 64 |
| 목표 신경망 복사 주기 | - | 500스텝 |

## 실험 결과 요약

시드 4개의 평균이며, 평가는 탐험 없이 100 에피소드를 실행한 결과입니다.

| | 평가 성공률 | 평가 평균 길이 |
|---|---|---|
| Q-learning (원래 보상) | 98.2% | 162.9 |
| Q-learning (속도 보너스) | 92.0% | 154.4 |
| Q-learning (높이 보너스) | 88.8% | 158.2 |
| DQN (원래 보상) | 75.0% | 138.4 |

- DQN은 시드 0, 1, 3에서 성공률 100%였고 시드 2는 평가에서 모두 실패했습니다.
- 보상을 수정하면 Q-learning의 학습 중간 구간(2,001 ~ 3,000 에피소드)의 성공률이
  43%에서 62%(속도 보너스), 77%(높이 보너스)로 올랐습니다.

자세한 분석은 최종 보고서에 있습니다.

## 참고

- Gymnasium Mountain Car 문서: https://gymnasium.farama.org/environments/classic_control/mountain_car/
- DQN 코드는 수업 자료의 [프로그램 7-2]를 MountainCar에 맞게 수정했습니다.