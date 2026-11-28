"""BC metrics.csv → PNG 1장 (검증 지표, 50 segment 이동평균)."""
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

src, out = sys.argv[1], sys.argv[2]
r = list(csv.DictReader(open(src)))
x = (np.array([float(v["elapsed_s"]) for v in r]) / 60)[49:]
sm = lambda k: np.convolve([float(v[k]) for v in r], np.ones(50) / 50, mode="valid")
dag = next((float(v["elapsed_s"]) / 60 for v in r if v["dagger"] == "1"), None)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), dpi=140)
for k in ("val_acc_multi", "recall_CONTROL", "recall_PASS", "prec_PASS", "recall_SHOT", "recall_CLEAR", "recall_CHALLENGE"):
    ax[0].plot(x, sm(k), label=k.replace("val_", ""))
ax[0].set_title("intent (held-out new segment)"); ax[0].set_ylim(0, 1); ax[0].legend(fontsize=7)
for k in ("val_mse_move", "val_mse_contact"):
    ax[1].plot(x, sm(k), label=k)
ax[1].set_title("continuous MSE (sum of 7 dims)"); ax[1].legend(fontsize=8)
for a in ax:
    a.set_xlabel("minutes"); a.grid(alpha=0.3)
    if dag: a.axvline(dag, color="gray", ls="--", lw=1)
fig.suptitle("BC (teacher: gegenpress); dashed = DAgger start", fontsize=9)
fig.tight_layout(); fig.savefig(out); print(out)
