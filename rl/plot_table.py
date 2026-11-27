"""평가 JSON → 히트맵 PNG (행 참가자 관점: 승률, 평균 골득실)."""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

src, out = sys.argv[1], sys.argv[2]
d = json.load(open(src))
P = d["players"]
short = [p.split(":")[-1][:12] for p in P]
W = np.full((len(P), len(P)), np.nan); G = W.copy()
for i, x in enumerate(P):
    for j, y in enumerate(P):
        r = d["table"].get(f"{x} vs {y}")
        if r:
            W[i, j] = r["win"] + 0.5 * r["draw"]; G[i, j] = r["goal_diff"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), dpi=140)
for ax, M, title, cmap, lim in ((axes[0], W, "score rate (win + draw/2)", "RdBu", (0, 1)),
                                (axes[1], G, "mean goal diff", "RdBu", (-2.5, 2.5))):
    im = ax.imshow(M, cmap=cmap, vmin=lim[0], vmax=lim[1])
    for i in range(len(P)):
        for j in range(len(P)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_xticks(range(len(P)), short, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(P)), short, fontsize=8)
    ax.set_title(title, fontsize=10); ax.set_xlabel("opponent")
fig.suptitle(f"row vs column; n = {d['table'][f'{P[0]} vs {P[1]}']['n']} per cell "
             f"(diagonal: kickoff team view, n = {d['table'][f'{P[0]} vs {P[0]}']['n']})", fontsize=9)
fig.tight_layout(); fig.savefig(out); print(out)
