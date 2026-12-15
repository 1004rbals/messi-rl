"""최종 선택 요약: runs/final_select의 후보 리그전(rr_*.json) → 승점 행렬, 후보별 평균/최악, 상위 2개(TOP 줄).
--full이면 단계 B(스타일+규칙), C(강건성), D(결정적/확률적)도 요약한다."""
import json
import sys
from pathlib import Path

import numpy as np

O = Path("runs/final_select")
C = O.joinpath("candidates.txt").read_text().split()


def short(p):
    return p.split("/")[1].replace("league_", "") if p.startswith("champions") else p.split("/")[1][-3:] + "_" + Path(p).stem


n = len(C)
pts = np.full((n, n), np.nan)
gd = np.full((n, n), np.nan)
for f in O.glob("rr_*.json"):
    i = int(f.stem.split("_")[1])
    d = json.loads(f.read_text())
    for opp in {g["opp"] for g in d["matches"]}:
        j = C.index(opp)
        m = [g for g in d["matches"] if g["opp"] == opp]
        gf = np.array([g["goals_for"] for g in m]); ga = np.array([g["goals_against"] for g in m])
        pts[i, j] = float(((gf > ga) * 3 + (gf == ga)).mean())
        pts[j, i] = float(((ga > gf) * 3 + (gf == ga)).mean())
        gd[i, j], gd[j, i] = float((gf - ga).mean()), float((ga - gf).mean())
names = [short(c) for c in C]
print("승점 행렬 (행이 열을 상대로, 쌍당 48경기, seed 900024~900047)")
print(" " * 18 + "".join(f"{x[:9]:>10s}" for x in names))
for i in range(n):
    cells = ["         -" if i == j else (f"{pts[i, j]:10.2f}" if not np.isnan(pts[i, j]) else "         ?") for j in range(n)]
    print(f"{names[i][:18]:18s}" + "".join(cells))
off = ~np.eye(n, dtype=bool)
avg = np.array([np.nanmean(pts[i][off[i]]) for i in range(n)])
worst = np.array([np.nanmin(pts[i][off[i]]) for i in range(n)])
gavg = np.array([np.nanmean(gd[i][off[i]]) for i in range(n)])
order = sorted(range(n), key=lambda i: (-int(worst[i] >= 1.3), -avg[i]))
print("\n순위 (평균 승점, 최악 승점, 평균 골득실)")
for r, i in enumerate(order):
    print(f"{r + 1}. {names[i]:24s} avg {avg[i]:.2f}  worst {worst[i]:.2f}  GD {gavg[i]:+.2f}")
for i in order[:2]:
    print("TOP", C[i])

if "--full" in sys.argv:
    for k in (0, 1):
        f = O / f"B_{k}.json"
        if f.exists():
            d = json.loads(f.read_text())
            print(f"\n[B{k}] 스타일+규칙: {d['summary']}")
            for key, v in d["table"].items():
                print(f"  {key[-55:]:55s} pts {v['points_per_match']:.2f} GD {v['goal_diff']:+.2f}")
        f = O / f"C_{k}.json"
        if f.exists():
            d = json.loads(f.read_text())
            print(f"\n[C{k}] {d['ckpt']} 강건성")
            for key, v in d["table"].items():
                print(f"  {key[-55:]:55s} pts {v['points']:.2f} GD {v['goal_diff']:+.2f}")
    f = O / "D.json"
    if f.exists():
        d = json.loads(f.read_text())
        print(f"\n[D] 결정적/확률적: {d['summary']}")
        for key, v in d["table"].items():
            print(f"  {key[-55:]:55s} pts {v['points_per_match']:.2f} GD {v['goal_diff']:+.2f}")
