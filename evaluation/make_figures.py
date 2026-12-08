"""Build the paper figures from evaluation/results/*.json (run the evals first)."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "evaluation", "results")
OUT = os.path.join(ROOT, "docs", "paper", "figures")
os.makedirs(OUT, exist_ok=True)
BLUE, GRAY, INK, INK2, GRID = "#007AFF", "#8E8E93", "#1D1D1F", "#6E6E73", "#E5E5EA"
fam = "Inter" if any("Inter" in f.name for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
plt.rcParams.update({"font.family": fam, "font.size": 8, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6,
                     "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 300})

eth = json.load(open(os.path.join(RES, "ethucy_results.json")))
vid = json.load(open(os.path.join(RES, "video_results.json")))
scenes = ["eth", "hotel", "univ", "zara1", "zara2", "avg"]
names = ["ETH", "HOTEL", "UNIV", "ZARA1", "ZARA2", "AVG"]

# Fig: ADE per scene
fig, ax = plt.subplots(figsize=(3.4, 2.0))
x = np.arange(len(scenes)); w = .36
cv = [eth["results"]["CV (last step)"][s][0] for s in scenes]
bm = [eth["results"]["Behind Motion + Memory"][s][0] for s in scenes]
ax.bar(x - w/2 - .01, cv, w, color=GRAY, label="Constant velocity")
ax.bar(x + w/2 + .01, bm, w, color=BLUE, label="Behind Motion")
ax.set_xticks(x, names); ax.set_ylabel("ADE (m)"); ax.grid(axis="x", visible=False)
ax.legend(loc="upper right", fontsize=7, handlelength=1)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_ethucy.png")); plt.close(fig)

# Fig: error vs horizon + coverage
st = eth["error_per_step_m"]; t = np.arange(1, 13) * 0.4
fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.4, 1.8))
a1.plot(t, st["cv"], color=GRAY, lw=2, label="Constant velocity")
a1.plot(t, st["bm"], color=BLUE, lw=2, label="Behind Motion")
a1.set_xlabel("Horizon (s)"); a1.set_ylabel("Mean error (m)"); a1.legend(fontsize=6.5, loc="lower right", handlelength=1)
a2.plot(t, np.array(eth["coverage_per_step"]) * 100, color=BLUE, lw=2, marker="o", ms=3)
a2.set_ylim(0, 100); a2.set_xlabel("Horizon (s)"); a2.set_ylabel("Inside cone (%)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_horizon.png")); plt.close(fig)

# Fig: Steady Frame
m = vid["moving_camera"]
fig, ax = plt.subplots(figsize=(3.4, 1.9))
groups = ["1s", "2s"]; x = np.arange(2); w = .26
ax.bar(x - w - .02, [m["no_compensation"][g] for g in groups], w, color=GRAY, label="Moving camera, no compensation")
ax.bar(x, [m["steady_frame"][g] for g in groups], w, color=BLUE, label="Moving camera + Steady Frame")
ax.bar(x + w + .02, [m["static_camera"][g] for g in groups], w, color="white", edgecolor=GRAY, hatch="////", label="Fixed camera (reference)")
for i, g in enumerate(groups):
    for dx, k in ((-w - .02, "no_compensation"), (0, "steady_frame"), (w + .02, "static_camera")):
        ax.text(i + dx, m[k][g] + 1.5, f"{m[k][g]:.1f}", ha="center", fontsize=6.5, color=INK)
ax.set_xticks(x, ["1 s ahead", "2 s ahead"]); ax.set_ylabel("Mean error (px)"); ax.grid(axis="x", visible=False)
ax.set_ylim(0, max(m["no_compensation"].values()) * 1.5)
ax.legend(fontsize=6.3, loc="upper left", handlelength=1.2)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_steady.png")); plt.close(fig)
print("figures written")
