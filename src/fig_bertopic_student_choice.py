"""Decision chart for the Education Dialogue BERTopic student model: how many topics?

All 144 tuning settings (UMAP x HDBSCAN) from results/education_dialogue/bertopic/tune_metrics.csv,
plotted against the number of topics they produce, in three stacked panels that share the x-axis:
UMass coherence, outlier share, and the share of documents in the largest topic.
Solid blue = passes the selection rule (>= 4 topics, <= 40% outliers, diversity >= 0.7); hollow grey = fails.
The rule's current pick and candidate overrides are labelled; the dashed line marks the 77 lessons in the data.

    python src/fig_bertopic_student_choice.py
Output: results/figures/bertopic_education_dialogue_choose_student_topics.png
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "results" / "education_dialogue" / "bertopic"
FIG = ROOT / "results" / "figures"
INK, SOFT, GRID, PASS, FAIL, PICK = "#14213D", "#4A5568", "#E3DFD6", "#2F6DB5", "#A8A29A", "#B5531F"
N_LESSONS = 77

# (n_neighbors, n_components, min_samples, min_cluster_size) -> label
MARKED = {
    ("30", "5", "1", "5"): "Current: 128",
    ("30", "10", "1", "15"): "A: 43",
    ("10", "10", "None", "15"): "B: 33",
    ("30", "5", "1", "20"): "C: 32",
}

rows = [r for r in csv.DictReader(open(D / "tune_metrics.csv")) if r["role"] == "student"]
for r in rows:
    r["n"] = int(r["n_topics"])
    r["ok"] = r["n"] >= 4 and float(r["outlier_share"]) <= 0.40 and float(r["diversity"]) >= 0.70

panels = [("umass", "UMass coherence\n(higher = better)", 1),
          ("outlier_share", "Outliers\n(% of documents)", 100),
          ("largest_topic_share", "Largest topic\n(% of documents)", 100)]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": SOFT,
                     "axes.labelcolor": INK, "xtick.color": SOFT, "ytick.color": SOFT})
fig, axes = plt.subplots(3, 1, figsize=(11, 10.5), sharex=True, gridspec_kw={"hspace": 0.12})
for ax, (col, label, scale) in zip(axes, panels):
    for ok in (False, True):
        pts = [r for r in rows if r["ok"] == ok]
        ax.scatter([r["n"] for r in pts], [float(r[col]) * scale for r in pts], s=46,
                   facecolors=PASS if ok else "none", edgecolors=PASS if ok else FAIL, linewidths=1.4,
                   label="Passes the rule" if ok else "Fails the rule", zorder=3 if ok else 2)
    for r in rows:
        key = (r["n_neighbors"], r["n_components"], r["min_samples"], r["min_cluster_size"])
        if key in MARKED:
            y = float(r[col]) * scale
            cur = MARKED[key].startswith("Current")
            ax.scatter([r["n"]], [y], s=180, facecolors="none", edgecolors=PICK if cur else INK,
                       linewidths=2.2, zorder=4)
            ax.annotate(MARKED[key], (r["n"], y), xytext=(8, 8), textcoords="offset points", fontsize=11,
                        fontweight="bold", color=PICK if cur else INK, zorder=5)
    ax.axvline(N_LESSONS, color=SOFT, ls="--", lw=1.2, zorder=1)
    ax.set_ylabel(label)
    ax.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].text(N_LESSONS * 1.03, axes[0].get_ylim()[1], "77 lessons in the data", color=SOFT, va="top", fontsize=10)
axes[1].axhline(40, color=FAIL, lw=1, ls=":")
axes[1].text(2.1, 41, "rule limit 40%", color=SOFT, fontsize=10)
axes[0].legend(loc="lower left", frameon=False)
axes[-1].set_xscale("log")
axes[-1].set_xticks([2, 5, 10, 20, 30, 50, 77, 100, 150])
axes[-1].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
axes[-1].set_xlabel("Number of topics (log scale)")
fig.suptitle("Education Dialogue, BERTopic student model: all 144 tuning settings", fontsize=14,
             color=INK, x=0.07, ha="left", y=0.93)
FIG.mkdir(parents=True, exist_ok=True)
fig.savefig(FIG / "bertopic_education_dialogue_choose_student_topics.png", dpi=160, bbox_inches="tight", facecolor="#FBFAF6")
print("saved", FIG / "bertopic_education_dialogue_choose_student_topics.png")
