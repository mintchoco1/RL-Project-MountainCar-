# ============================================================
# q_learning_reward.py
# MountainCar-v0 환경을 Q-learning으로 학습하는 코드
# 실행: python q_learning_reward.py --seed 0
#       python q_learning_reward.py --seed 0 --reward velocity   (수정 보상으로 학습)
# ============================================================

import argparse   # 터미널에서 --seed 같은 옵션을 받기 위한 모듈
import csv        # 학습 기록을 CSV 파일로 저장하기 위한 모듈
import os         # 폴더(results/)를 만들기 위한 모듈

import numpy as np        # 배열(Q-table) 계산 라이브러리

from reward_wrappers import make_env   # [변경 1] 보상 종류에 맞는 환경을 만들어 주는 함수

# ---------- 하이퍼파라미터 (사람이 직접 정하는 설정값) ----------
BINS = 20             # 이산화 칸 수: 위치와 속도를 각각 20칸으로 나눈다
ALPHA = 0.1           # 학습률: Q값을 목표 쪽으로 한 번에 10%씩만 옮긴다
GAMMA = 0.99          # 감가율: 미래 보상을 얼마나 중요하게 볼지
EPS_START = 1.0       # 탐험 비율 시작값
EPS_END = 0.01        # 탐험 비율 최솟값
EPS_DECAY = 0.999     # 매 에피소드가 끝날 때 탐험 비율에 곱하는 값
EPISODES = 5000       # 학습할 에피소드(판) 수


def make_discretizer(env):
    """연속 상태 [위치, 속도]를 칸 번호 (i, j)로 바꾸는 함수를 만들어 돌려준다."""
    low = env.observation_space.low     # 상태의 최솟값 [-1.2, -0.07]
    high = env.observation_space.high   # 상태의 최댓값 [ 0.6,  0.07]

    def discretize(state):
        ratio = (state - low) / (high - low)          # 전체 범위 중 몇 % 지점인가
        idx = (ratio * BINS).astype(int)              # 몇 번째 칸인가
        return tuple(np.clip(idx, 0, BINS - 1))       # 0~19 범위로 제한

    return discretize


def train(seed, reward_type):
    """Q-learning으로 학습하고, 학습된 Q-table과 에피소드별 기록을 돌려준다."""
    env = make_env(reward_type)             # [변경 2] 보상 종류에 맞는 환경 생성
    discretize = make_discretizer(env)
    rng = np.random.default_rng(seed)

    Q = np.zeros((BINS, BINS, env.action_space.n))   # (20, 20, 3) 표, 처음에는 전부 0
    epsilon = EPS_START
    log = []

    for episode in range(EPISODES):
        state, _ = env.reset(seed=seed + episode)
        s = discretize(state)
        total_reward, steps = 0.0, 0        # total_reward는 항상 원래 보상(-1)의 합

        while True:
            # ----- 1) 행동 선택: epsilon-greedy -----
            if rng.random() < epsilon:
                action = int(rng.integers(env.action_space.n))   # 탐험
            else:
                action = int(np.argmax(Q[s]))                    # 활용

            # ----- 2) 환경에 행동 전달 -----
            # reward는 수정 보상일 수 있다 (학습에는 이 값을 쓴다)
            next_state, reward, terminated, truncated, info = env.step(action)
            s_next = discretize(next_state)

            # ----- 3) Q값 갱신 -----
            if terminated:
                target = reward
            else:
                target = reward + GAMMA * np.max(Q[s_next])
            Q[s][action] += ALPHA * (target - Q[s][action])

            # ----- 4) 다음 스텝 준비 -----
            s = s_next
            # [변경 3] 기록에는 원래 보상을 쓴다
            # 보상 함수가 달라도 같은 기준(원래 보상, 성공 여부, 길이)으로 비교하기 위해서
            total_reward += info.get("original_reward", reward)
            steps += 1
            if terminated or truncated:
                break

        epsilon = max(EPS_END, epsilon * EPS_DECAY)
        log.append([episode, total_reward, steps, int(terminated), epsilon])

        if (episode + 1) % 500 == 0:
            recent = log[-100:]
            success = np.mean([r[3] for r in recent]) * 100
            length = np.mean([r[2] for r in recent])
            print(f"에피소드 {episode + 1}: 최근 100판 성공률 {success:.0f}%, "
                  f"평균 길이 {length:.1f}, epsilon {epsilon:.3f}")

    env.close()
    return Q, log


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    # [변경 4] 보상 종류 옵션: original(기본), velocity, height
    parser.add_argument("--reward", default="original",
                        choices=["original", "velocity", "height"])
    args = parser.parse_args()

    Q, log = train(args.seed, args.reward)

    os.makedirs("results", exist_ok=True)
    # 원래 보상이면 기존 파일 이름 그대로, 수정 보상이면 이름에 보상 종류를 붙인다
    tag = "" if args.reward == "original" else f"_{args.reward}"
    table_path = f"results/q_table{tag}_seed{args.seed}.npy"
    csv_path = f"results/q_learning{tag}_seed{args.seed}.csv"

    np.save(table_path, Q)
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "reward", "length", "success", "epsilon"])
        writer.writerows(log)
    print(f"저장 완료: {table_path}, {csv_path}")