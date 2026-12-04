# ============================================================
# watch.py
# 학습된 Q-table로 한 판을 플레이하고 GIF 영상으로 저장하는 코드
# 실행: python watch.py --seed 0
# ============================================================

import argparse

import gymnasium as gym
import imageio          # 이미지 여러 장을 GIF로 묶어 주는 라이브러리
import numpy as np

BINS = 20               # q_learning.py와 같은 값이어야 한다

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=0)      # 어느 시드의 표를 불러올지
parser.add_argument("--random", action="store_true")    # 이 옵션을 주면 학습 전(무작위) 모습을 저장
args = parser.parse_args()

# render_mode="rgb_array": 화면에 띄우지 않고 그림(이미지)으로 돌려받는다
# 학교 VM은 모니터가 없으므로 이 방식을 써야 한다
env = gym.make("MountainCar-v0", render_mode="rgb_array")
low = env.observation_space.low
high = env.observation_space.high


def discretize(state):
    """q_learning.py와 같은 이산화 함수"""
    ratio = (state - low) / (high - low)
    idx = (ratio * BINS).astype(int)
    return tuple(np.clip(idx, 0, BINS - 1))


# 저장해 둔 Q-table(바둑판)을 불러온다
Q = np.load(f"results/q_table_seed{args.seed}.npy")

state, _ = env.reset(seed=1000)     # 학습 때 쓰지 않은 시작 위치로 시험
frames = [env.render()]             # 첫 장면 저장
steps = 0

while True:
    if args.random:
        action = env.action_space.sample()              # 무작위 행동
    else:
        action = int(np.argmax(Q[discretize(state)]))   # 탐험 없이 표대로만 행동
    state, reward, terminated, truncated, _ = env.step(action)
    frames.append(env.render())     # 매 스텝의 장면을 한 장씩 모은다
    steps += 1
    if terminated or truncated:
        break

env.close()

name = "random" if args.random else f"q_learning_seed{args.seed}"
path = f"results/{name}.gif"
imageio.mimsave(path, frames, fps=30, loop=0)   # 모은 장면을 GIF로 저장
print(f"{'성공' if terminated else '실패'}: {steps}스텝, 저장 완료: {path}")