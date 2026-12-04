# ============================================================
# dqn.py
# MountainCar-v0 환경을 DQN으로 학습하는 코드
# 수업 자료 [프로그램 7-2] (행위 신경망을 가진 DQN, CartPole)를
# MountainCar에 맞게 수정한 것
# 실행: python dqn.py --seed 0
# ============================================================

import argparse   # 터미널에서 --seed 같은 옵션을 받기 위한 모듈
import csv        # 학습 기록을 CSV 파일로 저장하기 위한 모듈
import os         # 폴더 생성, 환경 변수 설정
import random     # 리플레이 메모리에서 무작위로 꺼내기 위한 모듈
import time       # 실행 시간 측정
from collections import deque   # 리플레이 메모리로 쓸 자료구조

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"   # 텐서플로의 불필요한 안내 문구를 숨긴다

import gymnasium as gym
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

# ---------- 하이퍼파라미터 ----------
GAMMA = 0.99                 # 감가율 (수업 코드와 동일)
EPS_START = 1.0              # 탐험 비율 시작값 (수업 코드와 동일)
EPS_DECAY = 0.995            # 매 에피소드가 끝날 때 탐험 비율에 곱하는 값
EPS_MIN = 0.05               # 탐험 비율 최솟값 (수업 코드와 동일)
REPLAY_MEMORY_SIZE = 20000   # 리플레이 메모리 크기 (수업 코드 2000 -> 20000)
BATCH_SIZE = 64              # 한 번 학습할 때 꺼내는 경험 수 (수업 코드와 동일)
COPY_INTERVAL = 500          # 행위 신경망을 목표 신경망에 복사하는 주기 (수업 코드 50 -> 500 스텝)
HIDDEN = 64                  # 은닉층의 노드 수 (수업 코드 32 -> 64)
LEARNING_RATE = 0.001        # 신경망 학습률 (수업 코드와 동일)
EPISODES = 600               # 학습할 에피소드(판) 수


def build_network(s_dim, a_dim):
    """신경망 만들기: 상태 2개를 넣으면 행동 3개의 점수(Q값)가 나온다."""
    mlp = Sequential()
    mlp.add(Input(shape=(s_dim,)))                 # 입력: [위치, 속도] 2개
    mlp.add(Dense(HIDDEN, activation="relu"))      # 은닉층 1
    mlp.add(Dense(HIDDEN, activation="relu"))      # 은닉층 2
    mlp.add(Dense(a_dim, activation="linear"))     # 출력: 행동 3개의 점수
    mlp.compile(loss="mse", optimizer=Adam(learning_rate=LEARNING_RATE))
    return mlp


def train(seed):
    # 시드를 고정해서 같은 시드면 비슷한 결과가 재현되게 한다
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

    env = gym.make("MountainCar-v0")
    s_dim = env.observation_space.shape[0]   # 상태 공간 차원 = 2
    a_dim = int(env.action_space.n)          # 행동 공간 차원 = 3
    low = env.observation_space.low          # 상태 최솟값 [-1.2, -0.07]
    high = env.observation_space.high        # 상태 최댓값 [ 0.6,  0.07]

    def normalize(state):
        # 상태를 -1 ~ 1 범위로 바꾼다 (정규화)
        # 속도(최대 0.07)가 위치(최대 1.2)보다 훨씬 작아서, 그대로 넣으면
        # 신경망이 속도 변화를 거의 느끼지 못한다
        # Q-learning의 이산화와 달리 칸으로 묶지 않으므로 연속값은 그대로 유지된다
        return ((state - low) / (high - low) * 2 - 1).astype(np.float32)

    model_behavior = build_network(s_dim, a_dim)   # 행위 신경망: 행동을 고르고 학습되는 신경망
    model_target = build_network(s_dim, a_dim)     # 목표 신경망: 목표값 계산에만 쓰는 복사본
    model_target.set_weights(model_behavior.get_weights())   # 처음에는 둘을 똑같이 맞춘다

    R = deque(maxlen=REPLAY_MEMORY_SIZE)   # 리플레이 메모리: 꽉 차면 가장 오래된 경험부터 버린다
    eps = EPS_START                        # 현재 탐험 비율
    n_update = 0                           # 지금까지 진행한 전체 스텝 수
    log = []                               # 에피소드별 기록
    start = time.time()

    def model_learning():
        """리플레이 메모리에서 경험을 꺼내 행위 신경망을 한 번 학습시킨다."""
        mini_batch = random.sample(R, BATCH_SIZE)   # 저장된 경험 중 64개를 무작위로 뽑는다
        s = np.asarray([sample[0] for sample in mini_batch])            # 상태들
        a = np.asarray([sample[1] for sample in mini_batch])            # 행동들
        r = np.asarray([sample[2] for sample in mini_batch], dtype=np.float32)   # 보상들
        s1 = np.asarray([sample[3] for sample in mini_batch])           # 다음 상태들
        terminated = np.asarray([sample[4] for sample in mini_batch])   # 깃발 도착 여부

        # Y: 행위 신경망이 지금 예측하는 점수 (64개 상태 x 행동 3개)
        Y = model_behavior(s, training=False).numpy()
        # y1: 목표 신경망이 예측하는 다음 상태의 점수
        y1 = model_target(s1, training=False).numpy()

        # 실제로 한 행동의 점수만 목표값으로 바꾼다 (Q-learning의 갱신 공식과 같다)
        # 목표값 = 보상 + 감가율 x 다음 상태의 최고 점수
        # 깃발에 도착한 경우(terminated)는 그 뒤가 없으므로 보상만 쓴다
        target = r + GAMMA * np.max(y1, axis=1) * (~terminated)
        Y[np.arange(BATCH_SIZE), a] = target

        # 신경망의 예측이 목표값에 가까워지도록 가중치를 한 번 수정한다
        model_behavior.train_on_batch(s, Y)

    for episode in range(EPISODES):
        state, _ = env.reset(seed=seed + episode)   # 환경 초기화
        s = normalize(state)
        length = 0

        while True:
            # ----- 1) 행동 선택: epsilon-greedy -----
            if np.random.random() < eps:
                a = np.random.randint(0, a_dim)     # 탐험: 무작위 행동
            else:
                # 활용: 신경망에 상태를 넣어 점수 3개를 받고 가장 큰 행동을 고른다
                # (Q-learning에서 표의 한 칸을 읽던 자리를 신경망 계산이 대신한다)
                q = model_behavior(s.reshape(1, s_dim), training=False).numpy()[0]
                a = int(np.argmax(q))

            # ----- 2) 환경에 행동 전달 -----
            next_state, r, terminated, truncated, _ = env.step(a)
            s1 = normalize(next_state)

            # ----- 3) 경험을 리플레이 메모리에 저장 -----
            # Q-learning은 경험을 한 번 쓰고 버리지만, DQN은 저장해 두고 여러 번 재사용한다
            R.append((s, a, r, s1, terminated))

            # ----- 4) 경험이 어느 정도 쌓이면 매 스텝 학습 -----
            if len(R) > BATCH_SIZE * 3:
                model_learning()

            # ----- 5) 일정 주기마다 행위 신경망을 목표 신경망에 복사 -----
            # 목표값을 만드는 신경망이 매 스텝 바뀌면 학습이 흔들리므로 가끔씩만 갱신한다
            n_update += 1
            if n_update % COPY_INTERVAL == 0:
                model_target.set_weights(model_behavior.get_weights())

            s = s1
            length += 1
            if terminated or truncated:
                break

        # 한 판이 끝날 때마다 탐험 비율을 조금 줄인다
        eps = max(EPS_MIN, eps * EPS_DECAY)
        # 기록: [에피소드 번호, 누적 보상, 길이, 성공 여부, 탐험 비율] (Q-learning과 같은 형식)
        log.append([episode, -float(length), length, int(terminated), eps])

        # 50판마다 최근 50판의 성적을 출력한다
        if (episode + 1) % 50 == 0:
            recent = log[-50:]
            success = np.mean([x[3] for x in recent]) * 100
            avg_len = np.mean([x[2] for x in recent])
            print(f"에피소드 {episode + 1}: 최근 50판 성공률 {success:.0f}%, "
                  f"평균 길이 {avg_len:.1f}, epsilon {eps:.3f}, "
                  f"경과 시간 {time.time() - start:.0f}초", flush=True)

    env.close()
    return model_behavior, log


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=EPISODES)
    args = parser.parse_args()
    EPISODES = args.episodes

    model, log = train(args.seed)

    os.makedirs("results", exist_ok=True)
    model.save(f"results/dqn_seed{args.seed}.keras")   # 학습된 신경망 저장 (Q-learning의 .npy에 해당)
    with open(f"results/dqn_seed{args.seed}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "reward", "length", "success", "epsilon"])
        writer.writerows(log)
    print(f"저장 완료: results/dqn_seed{args.seed}.keras, results/dqn_seed{args.seed}.csv")