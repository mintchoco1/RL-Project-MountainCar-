# ============================================================
# plot.py
# results/ 폴더의 CSV를 읽어 학습 곡선 그래프를 그리는 코드
# 실행: python plot.py
# 결과: results/fig_algorithms.png  (Q-learning과 DQN 비교)
#       results/fig_rewards.png     (보상 함수 변경 전후 비교)
# ============================================================

import csv
import os

import matplotlib
matplotlib.use("Agg")              # 모니터가 없는 서버에서도 그림 파일로 저장할 수 있게 한다
import matplotlib.pyplot as plt
import numpy as np

SEEDS = [0, 1, 2, 3]


def load(prefix):
    """prefix로 시작하는 시드별 CSV를 읽어 (성공 여부, 길이) 배열을 돌려준다."""
    success, length = [], []
    for seed in SEEDS:
        path = f"results/{prefix}_seed{seed}.csv"
        if not os.path.exists(path):          # 없는 파일은 건너뛴다
            print("파일 없음:", path)
            continue
        rows = list(csv.DictReader(open(path)))
        success.append([int(r["success"]) for r in rows])
        length.append([int(r["length"]) for r in rows])
    return np.array(success, dtype=float), np.array(length, dtype=float)


def moving_average(data, window):
    """각 시드의 기록을 window판 이동 평균으로 부드럽게 만든다.
    판마다의 성공 여부는 0 또는 1이라 그대로 그리면 알아볼 수 없기 때문이다."""
    kernel = np.ones(window) / window
    return np.array([np.convolve(row, kernel, mode="valid") for row in data])


def draw(ax, data, window, label, scale=1.0):
    """시드 평균을 선으로, 시드 간 최솟값~최댓값 범위를 옅은 띠로 그린다."""
    if len(data) == 0:
        return
    smooth = moving_average(data, window) * scale
    x = np.arange(window, window + smooth.shape[1])      # 가로축: 에피소드 번호
    ax.plot(x, smooth.mean(axis=0), label=label)          # 시드 평균
    ax.fill_between(x, smooth.min(axis=0), smooth.max(axis=0), alpha=0.2)   # 시드 간 범위


# ---------- 그림 1: Q-learning과 DQN 비교 ----------
q_success, q_length = load("q_learning")
d_success, d_length = load("dqn")

fig, axes = plt.subplots(2, 2, figsize=(11, 7))
# 두 알고리즘은 학습한 판 수가 달라서(5000판, 600판) 가로축을 따로 둔다
draw(axes[0, 0], q_success, 100, "Q-learning", scale=100)
draw(axes[0, 1], d_success, 50, "DQN", scale=100)
draw(axes[1, 0], q_length, 100, "Q-learning")
draw(axes[1, 1], d_length, 50, "DQN")
axes[0, 0].set_title("Q-learning (moving average of 100 episodes)")
axes[0, 1].set_title("DQN (moving average of 50 episodes)")
for ax in axes[0]:
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(-5, 105)
for ax in axes[1]:
    ax.set_ylabel("Episode length (steps)")
    ax.set_ylim(100, 205)
    ax.set_xlabel("Episode")
for ax in axes.flat:
    ax.grid(alpha=0.3)
fig.suptitle("MountainCar-v0: Q-learning vs DQN (mean and min-max over seeds)")
fig.tight_layout()
fig.savefig("results/fig_algorithms.png", dpi=150)
print("저장 완료: results/fig_algorithms.png")

# ---------- 그림 2: 보상 함수 변경 전후 비교 (Q-learning) ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for prefix, label in [("q_learning", "Original (-1 per step)"),
                      ("q_learning_velocity", "Velocity bonus"),
                      ("q_learning_height", "Height bonus")]:
    success, length = load(prefix)
    draw(axes[0], success, 100, label, scale=100)
    draw(axes[1], length, 100, label)
axes[0].set_ylabel("Success rate (%)")
axes[0].set_ylim(-5, 105)
axes[1].set_ylabel("Episode length (steps)")
axes[1].set_ylim(100, 205)
for ax in axes:
    ax.set_xlabel("Episode")
    ax.grid(alpha=0.3)
    ax.legend()
fig.suptitle("Q-learning with modified rewards (mean and min-max over seeds)")
fig.tight_layout()
fig.savefig("results/fig_rewards.png", dpi=150)
print("저장 완료: results/fig_rewards.png")