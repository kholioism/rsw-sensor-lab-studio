"""Figures for the Milestone 4 data sheet (static PNGs)."""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src, out = sys.argv[1], sys.argv[2]
COL = {"A  fixed limits": "#7a5cb0", "B  absolute RF": "#c8811a", "C  drift-aware RF": "#008fa6"}
INK, INK2, GRID = "#1d2327", "#5b6770", "#e6e9eb"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#c9d0d4", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True})

# ---------------- Figure A: R error per estimator, 240 welds
s = pd.read_csv(f"{src}/sensor_level_test.csv")
est = [("Rerr_twoscale", "two-scale (ours)"), ("Rerr_period", "period mean"), ("Rerr_pointwise", "point-wise v/i"), ("Rerr_RLS", "single RLS (λ=0.995)")]
fig, ax = plt.subplots(figsize=(8, 3.2), dpi=200)
rng = np.random.default_rng(0)
for k, (c, lab) in enumerate(est):
    y = np.full(len(s), k) + rng.uniform(-0.18, 0.18, len(s))
    ours = k == 0
    ax.scatter(s[c], y, s=9, color="#008fa6" if ours else "#9aa5ab", alpha=0.55, linewidths=0)
    med, p95 = s[c].median(), s[c].quantile(0.95)
    ax.plot([med, med], [k - 0.3, k + 0.3], color=INK, lw=2)
    ax.text(p95 * 1.12, k, f"median {med:.2f} · p95 {p95:.2f} µΩ", va="center", fontsize=9, color=INK)
ax.set_xscale("log"); ax.set_xlim(0.08, 40)
ax.set_yticks(range(len(est))); ax.set_yticklabels([e[1] for e in est]); ax.invert_yaxis()
ax.set_xlabel("R estimation error per weld [µΩ rms, log scale]")
ax.grid(axis="y", visible=False)
ax.set_title("Resistance estimation error per weld, 240 test welds", fontsize=10, color=INK, loc="left")
fig.tight_layout(); fig.savefig(f"{out}/m4_fig_rerror.png"); plt.close(fig)

# ---------------- Figure B: monitors compared, baseline, 5 seeds
runs = pd.read_csv(f"{src}/system_level_runs.csv")
base = runs[runs.tag == "baseline"]
metrics = [("false_alarm_rate", "False alarms on good welds", "lower is better"),
           ("undersized_missed", "Undersized welds missed", "lower is better"),
           ("expulsion_recall", "Expulsions caught", "higher is better")]
mons = list(COL)
fig, axs = plt.subplots(1, 3, figsize=(9, 3.0), dpi=200, sharey=False)
for ax, (m, title, sub) in zip(axs, metrics):
    g = base.groupby("monitor")[m]
    mean, sd = g.mean().reindex(mons) * 100, g.std().reindex(mons) * 100
    x = np.arange(3)
    ax.bar(x, mean, color=[COL[k] for k in mons], width=0.62, edgecolor="white", linewidth=2)
    ax.errorbar(x, mean, yerr=sd, fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    for xi, v, e in zip(x, mean, sd):
        ax.text(xi, v + e + (2 if m != "expulsion_recall" else 1.5), f"{v:.1f} %", ha="center", fontsize=9, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(["A fixed\nlimits", "B absolute\nRF", "C drift-\naware RF"], fontsize=9)
    ax.set_title(f"{title}\n({sub})", fontsize=10, color=INK, loc="left")
    ax.grid(axis="x", visible=False)
    if m == "expulsion_recall":
        ax.set_ylim(80, 109)
    else:
        ax.set_ylim(0, max(25, (mean + sd).max() * 1.3))
    ax.set_ylabel("%")
fig.tight_layout(); fig.savefig(f"{out}/m4_fig_monitors.png"); plt.close(fig)

# ---------------- Figure C: robustness (dot plot), B vs C (and A)
order = ["baseline", "noise x3", "noise x10", "loop 150 cm2", "period-mean estimator, loop 150 cm2", "no drift (control)", "no shunting faults"]
labels = ["Baseline design (5 runs)", "Noise ×3", "Noise ×10", "Tap loop 150 cm²", "Period-mean estimator, loop 150 cm²",
          "No drift (control)", "No shunting faults"]
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), dpi=200, sharey=True)
for ax, (m, title) in zip(axs, [("false_alarm_rate", "False alarms on good welds [%]"), ("undersized_missed", "Undersized welds missed [%]")]):
    for j, mon in enumerate(mons):
        vals = [runs[(runs.tag == t) & (runs.monitor == mon)][m].mean() * 100 for t in order]
        y = np.arange(len(order)) + (j - 1) * 0.22
        ax.scatter(vals, y, s=36, color=COL[mon], edgecolors="white", linewidths=1.2, zorder=3, label=mon.replace("  ", " "))
    ax.set_yticks(range(len(order))); ax.set_yticklabels(labels, fontsize=9)
    ax.set_title(title, fontsize=10, color=INK, loc="left"); ax.set_xlim(left=-0.5)
    ax.grid(axis="y", visible=False)
axs[0].invert_yaxis()
axs[1].legend(loc="upper right", fontsize=8.5, frameon=False)
fig.tight_layout(); fig.savefig(f"{out}/m4_fig_robust.png"); plt.close(fig)
print("ok")
