"""One-line view of the Education Dialogue BERTopic student tuning: best coherence available per topic count.

For every number of topics n, the line is the best UMass among passing settings (>= 4 topics, <= 40%
outliers, diversity >= 0.7) that produce n topics or fewer, so it shows how much coherence each extra topic
buys. Faint dots are the individual passing settings. The rule's pick, a candidate and the chosen setting
(the override in bertopic_pipeline.py) are labelled.

    python src/fig_bertopic_student_coherence.py
Output: results/figures/bertopic_education_dialogue_student_coherence_line.png
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "results" / "education_dialogue" / "bertopic"
FIG = ROOT / "results" / "figures"
INK, SOFT, GRID, LINE, DOT, PICK = "#14213D", "#4A5568", "#E3DFD6", "#2F6DB5", "#B9C8DD", "#B5531F"
MARKED = {("30", "5", "1", "5"): "Rule pick: 128", ("30", "10", "1", "15"): "A: 43",
          ("15", "10", "None", "10"): "Chosen: 55"}

rows = [r for r in csv.DictReader(open(D / "tune_metrics.csv")) if r["role"] == "student"]
ok = [r for r in rows if int(r["n_topics"]) >= 4 and float(r["outlier_share"]) <= 0.40 and float(r["diversity"]) >= 0.70]
pts = sorted((int(r["n_topics"]), float(r["umass"])) for r in ok)

xs, ys, best = [], [], float("-inf")
for n, u in pts:
    best = max(best, u)
    if xs and xs[-1] == n:
        ys[-1] = best
    else:
        xs.append(n); ys.append(best)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 16, "axes.edgecolor": SOFT,
                     "axes.labelcolor": INK, "xtick.color": SOFT, "ytick.color": SOFT,
                     "xtick.labelsize": 15, "ytick.labelsize": 15})
fig, ax = plt.subplots(figsize=(10, 6.2))
bad = [r for r in rows if r not in ok]
ax.scatter([int(r["n_topics"]) for r in bad], [float(r["umass"]) for r in bad], s=40, facecolors="none",
           edgecolors="#A8A29A", linewidths=1.2, zorder=1, label=f"Fails the rule ({len(bad)})")
ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=40, color=DOT, zorder=2,
           label=f"Passes the rule ({len(pts)})")
ax.step(xs, ys, where="post", color=LINE, lw=2.6, zorder=3, label="Best passing coherence")
# label offsets (points) chosen so no label sits on the line, a dot or another label
OFFSETS = {"Chosen": (-70, 58, "right"), "A:": (14, -34, "left"), "Rule": (-40, 26, "right")}
box = dict(boxstyle="round,pad=0.25", fc="#FBFAF6", ec="none", alpha=0.9)
for r in ok:
    key = (r["n_neighbors"], r["n_components"], r["min_samples"], r["min_cluster_size"])
    if key in MARKED:
        n, u = int(r["n_topics"]), float(r["umass"])
        cur = MARKED[key].startswith("Chosen")
        dx, dy, ha = next(v for k, v in OFFSETS.items() if MARKED[key].startswith(k))
        ax.scatter([n], [u], s=190, facecolors="none", edgecolors=PICK if cur else INK, linewidths=2.4, zorder=4)
        ax.annotate(MARKED[key], (n, u), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                    fontweight="bold", color=PICK if cur else INK, bbox=box, zorder=5,
                    arrowprops=dict(arrowstyle="-", color=PICK if cur else INK, lw=1.2))
ax.axvline(77, color=SOFT, ls="--", lw=1.2, zorder=1)
ax.text(80, -1.86, "77 lessons", color=SOFT, fontsize=14)
ax.set_xscale("log")
ax.set_xticks([2, 5, 12, 20, 30, 43, 55, 77, 128])
ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel("Number of topics (log scale)")
ax.set_ylabel("UMass coherence (higher = better)")
ax.grid(True, color=GRID, lw=0.8, zorder=0)
ax.spines[["top", "right"]].set_visible(False)
ax.set_ylim(-1.92, -1.12)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False, fontsize=14,
          handletextpad=0.4, columnspacing=1.4)
FIG.mkdir(parents=True, exist_ok=True)
fig.savefig(FIG / "bertopic_education_dialogue_student_coherence_line.png", dpi=160, bbox_inches="tight", facecolor="#FBFAF6")
print("saved", FIG / "bertopic_education_dialogue_student_coherence_line.png")
