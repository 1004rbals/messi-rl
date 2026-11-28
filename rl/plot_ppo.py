"""PPO metrics.csv (+ matches.csv) → PNG 1장."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

run, out = Path(sys.argv[1]), sys.argv[2]
r = list(csv.DictReader(open(run / "metrics.csv")))
it = np.array([int(x["iteration"]) for x in r])
g = lambda k: np.array([float(x[k]) for x in r])
def sm(y, w=20):
    return np.convolve(y, np.ones(w) / w, mode="valid") if len(y) > w else y
X = lambda y: it[len(it) - len(y):]
fig, ax = plt.subplots(2, 3, figsize=(13, 7), dpi=120)
panels = [("reward per row per segment", ["r_goal_per_row", "r_shape_per_row"]),
          ("PPO", ["approx_kl", "clipfrac", "kl_bc"]), ("entropy (disc) / std", ["ent_disc", "std_mean"]),
          ("value loss", ["v_loss"]), ("intent share (non-MOVE)", ["frac_CONTROL", "frac_PASS", "frac_SHOT", "frac_CLEAR", "frac_CHALLENGE"])]
for a, (title, keys) in zip(ax.flat, panels):
    for k in keys:
        y = sm(g(k)); a.plot(X(y), y, label=k)
    a.set_title(title, fontsize=9); a.legend(fontsize=7); a.grid(alpha=.3)
a = ax.flat[5]
mp = run / "matches.csv"
if mp.exists():
    m = list(csv.DictReader(open(mp)))
    if m:
        pts = np.array([3 * (int(x["goals_for"]) > int(x["goals_against"])) + (x["goals_for"] == x["goals_against"]) for x in m], float)
        mi = np.array([int(x["iteration"]) for x in m])
        w = min(100, len(pts))
        y = np.convolve(pts, np.ones(w) / w, mode="valid")
        a.plot(mi[w - 1:], y, label=f"points/match (rolling {w}, stochastic)")
        a.axhline(0.62, ls=":", c="gray", label="BC v3 stoch eval")
        a.legend(fontsize=7)
a.set_title("finished training matches", fontsize=9); a.grid(alpha=.3)
fig.tight_layout(); fig.savefig(out); print(out)
