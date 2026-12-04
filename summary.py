# ============================================================
# summary.py
# Q-learning 실험 결과(CSV)를 보상 종류별, 시드별로 요약해 출력하는 코드
# 실행: python summary.py
# ============================================================

import csv
import os

REWARDS = [("원래 보상", ""), ("속도 보너스", "_velocity"), ("높이 보너스", "_height")]
SEEDS = [0, 1, 2, 3]

for name, tag in REWARDS:
    print(f"\n[{name}]")
    for seed in SEEDS:
        path = f"results/q_learning{tag}_seed{seed}.csv"
        if not os.path.exists(path):                 # 아직 돌리지 않은 실험은 건너뛴다
            print(f"  seed {seed}: 파일 없음 ({path})")
            continue

        rows = list(csv.DictReader(open(path)))
        success = [int(r["success"]) for r in rows]  # 판마다 성공 여부 (1 또는 0)
        length = [int(r["length"]) for r in rows]    # 판마다 걸린 스텝 수

        # 처음 성공한 판 번호 (한 번도 없으면 -1)
        first = success.index(1) if 1 in success else -1
        # 1000판 단위 구간별 성공률(%)
        blocks = [round(sum(success[i:i + 1000]) / 10) for i in range(0, len(rows), 1000)]
        # 마지막 100판의 성공률과 평균 길이
        last_rate = sum(success[-100:])
        last_len = sum(length[-100:]) / 100

        print(f"  seed {seed}: 첫 성공 {first}번째 판, "
              f"1000판 구간별 성공률 {blocks}, "
              f"마지막 100판 성공률 {last_rate}%, 평균 길이 {last_len:.1f}")