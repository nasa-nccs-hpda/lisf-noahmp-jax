"""Pie charts: porting status of Noah-MP 5.0 on main versus this branch (docs/PORT_INVENTORY.md section 2, D excluded).
usage: python3 make_port_pies.py  -> ../figures/port_status_pies.png   (numbers typed in from git show main:docs/PORT_INVENTORY.md and the current file)"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
NAVY, INK, MUTED = "#14212C", "#F8FAFC", "#94A3B8"
COL = {"T": "#4ADE80", "P": "#FBBF24", "N": "#F97316"}
# (title, T, P, N)
PIES = [("Files, main", 99, 31, 70), ("Files, now", 114, 16, 70),
        ("Physics modules, main", 92, 15, 4), ("Physics modules, now", 107, 0, 4)]

fig, axs = plt.subplots(1, 4, figsize=(12.4, 3.5), facecolor=NAVY)
for ax, (t, *v) in zip(axs, PIES):
    tot = sum(v)
    keep = [(k, n) for k, n in zip("TPN", v) if n]
    w, _ = ax.pie([n for _, n in keep], colors=[COL[k] for k, _ in keep], startangle=90, counterclock=False,
                  wedgeprops=dict(edgecolor=NAVY, linewidth=2))
    for wd, (k, n) in zip(w, keep):
        import numpy as np
        a = np.deg2rad((wd.theta1 + wd.theta2) / 2)
        r = 0.62 if n / tot > 0.08 else 1.17
        c = "#0F172A" if r < 1 else INK
        ax.text(r * np.cos(a), r * np.sin(a), "%s %d\n%.1f%%" % (k, n, 100 * n / tot), ha="center", va="center", fontsize=10.5, color=c, fontweight="bold")
    ax.set_title("%s (%d)" % (t, tot), color=INK, fontsize=12, pad=8)
fig.tight_layout()
out = os.path.join(HERE, "..", "figures", "port_status_pies.png")
fig.savefig(out, dpi=150, facecolor=NAVY); print("wrote", out)
