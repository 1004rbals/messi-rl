"""Step 0 처리량 그래프 (PNG 1장)."""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src, out = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(src)]
series = {
    "vmap (no manager)": [r for r in rows if r["mode"] == "vmap"],
    "lax.map (library default)": [r for r in rows if r["mode"] == "advance"],
    "managed + vmap, chunk 100": [r for r in rows if r["mode"] == "managed_vmap" and r.get("chunk") == 100],
    "managed + vmap, chunk 300": [r for r in rows if r["mode"] == "managed_vmap" and r.get("chunk") == 300],
}
fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
for name, rs in series.items():
    rs = sorted(rs, key=lambda r: r["batch"])
    if rs:
        ax.plot([r["batch"] for r in rs], [r["env_steps_per_s"] for r in rs], "o-", label=name)
ax.set_xscale("log", base=2); ax.set_yscale("log")
ax.set_xlabel("parallel matches (B)"); ax.set_ylabel("env steps / s (1 step = 22 players, 0.1 s)")
ax.set_title("11v11 throughput, RTX 4070 Ti")
ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(out)
print(out)
