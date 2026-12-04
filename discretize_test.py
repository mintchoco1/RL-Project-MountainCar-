import gymnasium as gym
import numpy as np

BINS = 20
env = gym.make("MountainCar-v0")
low = env.observation_space.low
high = env.observation_space.high

def discretize(state):
    ratio = (state - low) / (high - low)
    idx = (ratio * BINS).astype(int)
    return tuple(np.clip(idx, 0, BINS - 1))

# 1) 손으로 계산한 예시가 맞는지 확인
print("[-0.5, 0.01] ->", discretize(np.array([-0.5, 0.01])))   # (7, 11) 나와야 함
print("[-1.2, -0.07] ->", discretize(np.array([-1.2, -0.07]))) # (0, 0) 왼쪽 아래 끝
print("[0.6, 0.07] ->", discretize(np.array([0.6, 0.07])))     # (19, 19) 오른쪽 위 끝

# 2) 실제 환경에서 몇 스텝 돌리며 상태 -> 칸 번호 출력
state, _ = env.reset(seed=0)
for step in range(10):
    action = env.action_space.sample()
    print(f"스텝 {step}: 상태 {np.round(state, 4)} -> 칸 {discretize(state)}")
    state, reward, terminated, truncated, _ = env.step(action)

# 3) Q-table 모양 확인
Q = np.zeros((BINS, BINS, env.action_space.n))
print("Q-table 모양:", Q.shape)               # (20, 20, 3)
print("칸 (7, 11)의 행동 점수:", Q[7, 11])     # [0. 0. 0.] 아직 학습 전
env.close()