# ============================================================
# q_learning.py
# MountainCar-v0 환경을 Q-learning으로 학습하는 코드
# 실행: python q_learning.py --seed 0
# ============================================================

import argparse   # 터미널에서 --seed 같은 옵션을 받기 위한 모듈
import csv        # 학습 기록을 CSV 파일로 저장하기 위한 모듈
import os         # 폴더(results/)를 만들기 위한 모듈

import gymnasium as gym   # 강화학습 환경 라이브러리
import numpy as np        # 배열(Q-table) 계산 라이브러리

# ---------- 하이퍼파라미터 ----------
BINS = 20             # 이산화 칸 수: 위치와 속도를 각각 20칸으로 나눈다
ALPHA = 0.1           # 학습률: Q값을 목표 쪽으로 한 번에 10%씩만 옮긴다
GAMMA = 0.99          # 감가율: 미래 보상을 얼마나 중요하게 볼지 (1에 가까울수록 멀리 본다)
EPS_START = 1.0       # 탐험 비율 시작값: 처음에는 100% 무작위로 행동한다
EPS_END = 0.01        # 탐험 비율 최솟값: 학습 후반에도 1%는 무작위로 행동한다
EPS_DECAY = 0.999     # 매 에피소드가 끝날 때 탐험 비율에 곱하는 값 (서서히 줄어든다)
EPISODES = 5000       # 학습할 에피소드(판) 수


def make_discretizer(env):
    """연속 상태 [위치, 속도]를 칸 번호 (i, j)로 바꾸는 함수를 만들어 돌려준다."""
    low = env.observation_space.low     # 상태의 최솟값 [-1.2, -0.07]
    high = env.observation_space.high   # 상태의 최댓값 [ 0.6,  0.07]

    def discretize(state):
        # (state - low): 최솟값에서 얼마나 떨어져 있는가
        # / (high - low): 전체 범위 중 몇 % 지점인가 (0~1 사이 값)
        ratio = (state - low) / (high - low)
        # 비율에 칸 수를 곱하고 소수점을 버리면 몇 번째 칸인지 나온다
        idx = (ratio * BINS).astype(int)
        # 상태가 정확히 최댓값이면 20이 나오므로 0~19 범위로 제한한다
        # tuple로 바꾸는 이유: Q[(7, 11)]처럼 표의 주소로 쓰기 위해서
        return tuple(np.clip(idx, 0, BINS - 1))

    return discretize


def train(seed):
    """Q-learning으로 학습하고, 학습된 Q-table과 에피소드별 기록을 돌려준다."""
    env = gym.make("MountainCar-v0")        # 환경 생성
    discretize = make_discretizer(env)      # 이산화 함수 준비
    rng = np.random.default_rng(seed)       # 난수 생성기 (시드가 같으면 결과가 재현된다)

    # Q-table: (위치 20칸, 속도 20칸, 행동 3개) 모양의 배열, 처음에는 전부 0
    # Q[i, j, a] = 위치 i칸, 속도 j칸에서 행동 a를 했을 때의 점수
    Q = np.zeros((BINS, BINS, env.action_space.n))
    epsilon = EPS_START                     # 현재 탐험 비율
    log = []                                # 에피소드별 기록을 담을 리스트

    for episode in range(EPISODES):         # 5000판 반복
        # 환경 초기화: 차를 골짜기 바닥 근처에 놓고 첫 상태를 받는다
        # 에피소드마다 시드를 다르게 줘서 시작 위치가 매번 달라지게 한다
        state, _ = env.reset(seed=seed + episode)
        s = discretize(state)               # 첫 상태를 칸 번호로 변환
        total_reward, steps = 0.0, 0        # 이번 판의 누적 보상과 스텝 수

        while True:                         # 한 판이 끝날 때까지 반복
            # ----- 1) 행동 선택: epsilon-greedy -----
            # epsilon 확률로 무작위 행동(탐험), 나머지는 표에서 점수가 가장 높은 행동(활용)
            if rng.random() < epsilon:
                action = int(rng.integers(env.action_space.n))   # 0, 1, 2 중 무작위
            else:
                action = int(np.argmax(Q[s]))    # Q[s]의 값 3개 중 가장 큰 것의 번호

            # ----- 2) 환경에 행동 전달 -----
            # next_state: 다음 상태 [위치, 속도]
            # reward: 보상 (항상 -1)
            # terminated: 깃발에 도착했으면 True
            # truncated: 200스텝이 지나 강제 종료됐으면 True
            next_state, reward, terminated, truncated, _ = env.step(action)
            s_next = discretize(next_state)      # 다음 상태도 칸 번호로 변환

            # ----- 3) Q값 갱신 (Q-learning의 핵심) -----
            # 목표값(target) = 방금 받은 보상 + 감가율 × 다음 칸에서 기대되는 최고 점수
            # 깃발에 도착했으면 그 뒤가 없으므로 보상만 목표값으로 쓴다
            # (시간 초과는 진짜 끝이 아니므로 다음 칸의 점수를 그대로 반영한다)
            if terminated:
                target = reward
            else:
                target = reward + GAMMA * np.max(Q[s_next])
            # 현재 점수를 목표값 쪽으로 ALPHA(10%)만큼 옮긴다
            # (target - Q[s][action])은 "목표와 현재 점수의 차이"
            Q[s][action] += ALPHA * (target - Q[s][action])

            # ----- 4) 다음 스텝 준비 -----
            s = s_next                  # 다음 상태가 이제 현재 상태가 된다
            total_reward += reward      # 누적 보상 더하기
            steps += 1                  # 스텝 수 세기
            if terminated or truncated: # 성공했거나 시간 초과면 이번 판 종료
                break

        # 한 판이 끝날 때마다 탐험 비율을 조금 줄인다 (최솟값 아래로는 내려가지 않는다)
        epsilon = max(EPS_END, epsilon * EPS_DECAY)
        # 이번 판의 기록 저장: [에피소드 번호, 누적 보상, 길이, 성공 여부(1/0), 탐험 비율]
        log.append([episode, total_reward, steps, int(terminated), epsilon])

        # 500판마다 최근 100판의 성적을 출력해서 학습 진행 상황을 확인한다
        if (episode + 1) % 500 == 0:
            recent = log[-100:]                                  # 최근 100판 기록
            success = np.mean([r[3] for r in recent]) * 100      # 성공률(%)
            length = np.mean([r[2] for r in recent])             # 평균 에피소드 길이
            print(f"에피소드 {episode + 1}: 최근 100판 성공률 {success:.0f}%, "
                  f"평균 길이 {length:.1f}, epsilon {epsilon:.3f}")

    env.close()         # 환경 정리
    return Q, log       # 학습된 표와 기록을 돌려준다


# 이 파일을 직접 실행했을 때만 아래 코드가 동작한다
if __name__ == "__main__":
    # 터미널 옵션 읽기: python q_learning.py --seed 3 처럼 시드를 지정할 수 있다
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)   # 지정하지 않으면 0
    args = parser.parse_args()

    Q, log = train(args.seed)       # 학습 실행

    # results 폴더가 없으면 만든다 (있으면 그대로 둔다)
    os.makedirs("results", exist_ok=True)

    # 학습된 Q-table을 파일로 저장 (나중에 np.load로 다시 불러올 수 있다)
    np.save(f"results/q_table_seed{args.seed}.npy", Q)

    # 에피소드별 기록을 CSV로 저장 (그래프를 그릴 때 사용한다)
    with open(f"results/q_learning_seed{args.seed}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "reward", "length", "success", "epsilon"])  # 첫 줄: 열 이름
        writer.writerows(log)                                                   # 나머지: 기록

    print(f"저장 완료: results/q_table_seed{args.seed}.npy, "
          f"results/q_learning_seed{args.seed}.csv")