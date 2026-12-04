# ============================================================
# reward_wrappers.py
# MountainCar-v0의 보상 함수를 수정한 환경을 만드는 코드
# 원래 보상: 매 스텝 -1 (깃발에 닿기 전까지 힌트가 없다)
# ============================================================

import math

import gymnasium as gym


class VelocityBonus(gym.Wrapper):
    """속도 보너스: 빠르게 움직일수록 보상을 더 준다.
    수정 보상 = 원래 보상(-1) + scale x |속도|
    속도의 최댓값이 0.07이므로 scale=10이면 보너스는 0 ~ 0.7
    """

    def __init__(self, env, scale=10.0):
        super().__init__(env)
        self.scale = scale

    def step(self, action):
        # 원래 환경을 한 스텝 진행시키고 결과를 받는다
        state, reward, terminated, truncated, info = self.env.step(action)
        info["original_reward"] = reward              # 비교를 위해 원래 보상을 따로 남긴다
        velocity = float(state[1])                    # 상태의 두 번째 값이 속도
        new_reward = reward + self.scale * abs(velocity)   # 방향과 무관하게 속도의 크기만 본다
        return state, new_reward, terminated, truncated, info


class HeightBonus(gym.Wrapper):
    """높이 보너스: 높은 곳에 있을수록 보상을 더 준다.
    수정 보상 = 원래 보상(-1) + scale x 높이
    높이 = sin(3 x 위치): 골짜기 바닥 -1, 깃발 근처 약 +1
    """

    def __init__(self, env, scale=1.0):
        super().__init__(env)
        self.scale = scale

    def step(self, action):
        state, reward, terminated, truncated, info = self.env.step(action)
        info["original_reward"] = reward
        position = float(state[0])                    # 상태의 첫 번째 값이 위치
        height = math.sin(3 * position)               # 언덕 모양이 sin(3x) 곡선이다
        new_reward = reward + self.scale * height
        return state, new_reward, terminated, truncated, info


def make_env(reward="original"):
    """보상 종류에 맞는 환경을 만들어 돌려준다."""
    env = gym.make("MountainCar-v0")
    if reward == "velocity":
        env = VelocityBonus(env)      # 원래 환경을 감싸서 보상만 바꾼다
    elif reward == "height":
        env = HeightBonus(env)
    return env                        # "original"이면 그대로 돌려준다