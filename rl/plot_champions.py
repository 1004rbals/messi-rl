"""champion 계보 그래프 (발표용 PNG 1장, 두 패널: 규칙 전술 평균 승점 / 이전 champion 상대 승점)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# (이름, 규칙 전술 5개 상대 평균 승점, 직전 champion 상대 승점 또는 None) — 결정적 모드, 상대당 48경기
ROWS = [
    ("BC v3", 0.89, None),
    ("PPO 1h", 2.20, None),
    ("PPO 2h", 2.39, None),
    ("PPO 3h", 2.86, None),
    ("stab1", 2.88, 1.67),
    ("PPO 8h", 2.93, 1.54),
    ("league c01", 2.96, 1.62),
    ("league c04", 2.98, 1.75),
    ("c05 (attn)", 3.00, 2.40),
    ("c06 (attn)", 3.00, 1.77),
    ("c08 (attn)", 3.00, 2.10),
    ("c09 (attn)", 3.00, 2.33),
    ("c11 (attn)", 3.00, 1.75),
    ("c14 (attn)", 3.00, 1.73),
    ("c20 (attn)", 3.00, 1.90),
    ("c22 (attn)", 3.00, 1.62),
    ("c23 (attn)", 3.00, 1.79),
    ("c24 (attn)", 3.00, 1.62),
    ("c25 (attn)", 3.00, 1.77),
    ("c29 (attn)", 3.00, 1.77),
    ("ft759 (attn)", 3.00, 1.42),
]
BLUE, INK, INK2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"
names = [r[0] for r in ROWS]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150, gridspec_kw=dict(width_ratios=[1.3, 1]))
for ax in (a1, a2):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
x = range(len(ROWS))
a1.bar(x, [r[1] for r in ROWS], width=0.6, color=BLUE)
a1.axhline(1.76, color=INK2, lw=1, ls="--")
a1.axhline(1.92, color=INK2, lw=1, ls=":")
for i, r in enumerate(ROWS):
    if i in (0, 3, len(ROWS) - 1):
        a1.text(i, r[1] + 0.05, f"{r[1]:.2f}", ha="center", fontsize=8, color=INK)
a1.set_xticks(list(x), names, rotation=30, ha="right"); a1.set_ylim(0, 3.2)
a1.set_title("Points per match vs 5 rule tactics (max 3)\n"
             "dashed = teacher (rule gegenpress) 1.76,  dotted = best rule tactic 1.92", fontsize=9, color=INK, loc="left")
sub = [r for r in ROWS if r[2] is not None]
xs = range(len(sub))
a2.bar(xs, [r[2] for r in sub], width=0.55, color=BLUE)
a2.axhline(1.5, color=INK2, lw=1, ls="--")
for i, r in enumerate(sub):
    a2.text(i, r[2] + 0.03, f"{r[2]:.2f}", ha="center", fontsize=8, color=INK)
a2.set_xticks(list(xs), [r[0] for r in sub], rotation=30, ha="right"); a2.set_ylim(0, 2.2)
a2.set_title("Points vs previous champion (head-to-head)\ndashed = parity 1.5", fontsize=9, color=INK, loc="left")
fig.tight_layout(); fig.savefig("reports/champion_lineage.png"); print("ok")
