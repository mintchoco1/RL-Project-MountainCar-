# ============================================================
# evaluate.py
# 학습이 끝난 Q-table과 DQN 신경망을 불러와, 탐험 없이 100판을 플레이해서
# 최종 성능을 같은 조건으로 측정하는 코드
# 실행: python evaluate.py
# 결과: 화면 출력 + results/evaluation.csv
# ============================================================

import csv
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"   # 텐서플로의 불필요한 안내 문구를 숨긴다

import gymnasium as gym
import numpy as np

BINS = 20              # q_learning.py와 같은 값
SEEDS = [0, 1, 2, 3]
EVAL_EPISODES = 100    # 평가에 쓸 판 수
EVAL_SEED = 10000      # 학습 때 쓰지 않은 시작 위치로 평가하기 위한 시드

# 평가는 항상 원래 환경(보상 -1)에서 한다
# 보상을 바꿔 학습한 에이전트도 같은 기준(성공 여부, 길이)으로 비교하기 위해서다
env = gym.make("MountainCar-v0")
low = env.observation_space.low
high = env.observation_space.high


def discretize(state):
    """q_learning.py와 같은 이산화"""
    ratio = (state - low) / (high - low)
    idx = (ratio * BINS).astype(int)
    return tuple(np.clip(idx, 0, BINS - 1))


def normalize(state):
    """dqn.py와 같은 정규화"""
    return ((state - low) / (high - low) * 2 - 1).astype(np.float32)


def run(policy):
    """policy(상태 -> 행동)로 100판을 플레이하고 (성공률 %, 평균 길이)를 돌려준다."""
    successes, lengths = 0, []
    for episode in range(EVAL_EPISODES):
        state, _ = env.reset(seed=EVAL_SEED + episode)   # 모든 에이전트가 같은 시작 위치 100개로 평가받는다
        steps = 0
        while True:
            state, _, terminated, truncated, _ = env.step(policy(state))
            steps += 1
            if terminated or truncated:
                break
        successes += int(terminated)
        lengths.append(steps)
    return successes / EVAL_EPISODES * 100, float(np.mean(lengths))


results = []


def report(name, seed, rate, length):
    print(f"  seed {seed}: 성공률 {rate:.0f}%, 평균 길이 {length:.1f}")
    results.append([name, seed, rate, length])


# ---------- Q-learning (보상 3종) ----------
for name, tag in [("Q-learning 원래 보상", ""),
                  ("Q-learning 속도 보너스", "_velocity"),
                  ("Q-learning 높이 보너스", "_height")]:
    print(f"\n[{name}]")
    for seed in SEEDS:
        path = f"results/q_table{tag}_seed{seed}.npy"
        if not os.path.exists(path):
            print(f"  seed {seed}: 파일 없음 ({path})")
            continue
        Q = np.load(path)                                   # 저장된 표를 불러온다
        # 탐험 없이 표에서 점수가 가장 높은 행동만 고른다
        rate, length = run(lambda s: int(np.argmax(Q[discretize(s)])))
        report(name, seed, rate, length)

# ---------- DQN ----------
print("\n[DQN 원래 보상]")
from tensorflow.keras.models import load_model   # 신경망이 필요한 부분에서만 불러온다

for seed in SEEDS:
    path = f"results/dqn_seed{seed}.keras"
    if not os.path.exists(path):
        print(f"  seed {seed}: 파일 없음 ({path})")
        continue
    model = load_model(path)                                # 저장된 신경망을 불러온다
    # 탐험 없이 신경망이 낸 점수가 가장 높은 행동만 고른다
    rate, length = run(lambda s: int(np.argmax(
        model(normalize(s).reshape(1, -1), training=False).numpy()[0])))
    report("DQN 원래 보상", seed, rate, length)

# ---------- 평균과 저장 ----------
print("\n[평균]")
for name in dict.fromkeys(r[0] for r in results):           # 이름을 나온 순서대로
    rows = [r for r in results if r[0] == name]
    print(f"  {name}: 성공률 {np.mean([r[2] for r in rows]):.1f}%, "
          f"평균 길이 {np.mean([r[3] for r in rows]):.1f} ({len(rows)}개 시드)")

with open("results/evaluation.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["agent", "seed", "success_rate", "mean_length"])
    writer.writerows(results)
print("\n저장 완료: results/evaluation.csv")