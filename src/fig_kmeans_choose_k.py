"""2x4 figure: silhouette (top) and WCSS (bottom) vs. k for the four k-means runs (two datasets x two speakers).

The values are parsed from the step 3 tables in results/<dataset>/kmeans/DECISIONS.md (written by kmeans_pipeline.py).

Usage:
    python src/fig_kmeans_choose_k.py [results_dir] [out.png]
    defaults: results/ and results/figures/kmeans_choose_k.png
"""
import re, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import kmeans_pipeline as kp

RES = Path(sys.argv[1]) if len(sys.argv) > 1 else kp.RESULTS
out = Path(sys.argv[2]) if len(sys.argv) > 2 else kp.RESULTS / "figures" / "kmeans_choose_k.png"
INK, MUTED, CARD = "#1C2633", "#4A5562", "#FBFAF6"
COL = {"student": "#2F6FB0", "tutor": "#C4631C"}

def tables(ds):
    txt = open(RES / ds / "kmeans" / "DECISIONS.md").read()
    s3 = txt.split("## Step 3")[1].split("## Step 4")[0]
    out = {}
    for role, block in re.findall(r"### (Student|Tutor): \*\*k = \d+\*\*(.*?)(?=### |\Z)", s3, re.S):
        k_chosen = int(re.search(rf"### {role}: \*\*k = (\d+)", s3).group(1))
        rows = re.findall(r"^\| (\d+) \| ([\d.]+) \| ([\d.]+) \|", block, re.M)
        out[role.lower()] = (k_chosen, [int(r[0]) for r in rows], [float(r[1]) for r in rows], [float(r[2]) for r in rows])
    return out

runs = [("Education Dialogue", "education_dialogue", "student", "flat curve: weak choice"),
        ("Education Dialogue", "education_dialogue", "tutor", "peak + elbow agree"),
        ("StudyChat", "studychat", "student", "plateau 12–15"),
        ("StudyChat", "studychat", "tutor", "plateau 8–12")]
T = {ds: tables(ds) for ds in ("education_dialogue", "studychat")}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#B9B4A8",
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(2, 4, figsize=(12.0, 4.0), facecolor=CARD, sharex=True)
for j, (name, ds, role, verdict) in enumerate(runs):
    k, ks, sil, wcss = T[ds][role]
    c = COL[role]
    for i, (y, lab) in enumerate([(sil, "Silhouette ↑"), (wcss, "WCSS (elbow)")]):
        ax = axes[i, j]; ax.set_facecolor(CARD)
        ax.axvspan(1.5, 3.5, color="#E2DED4", lw=0)
        ax.plot(ks, y, color=c, lw=1.8, marker="o", ms=3)
        ax.axvline(k, color=INK, ls="--", lw=1)
        ax.plot([k], [y[ks.index(k)]], "o", ms=7, mfc="white", mec=INK, mew=1.6, zorder=5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#E2DED4", lw=0.6)
        ax.set_xticks([2, 5, 10, 15, 20])
        if j == 0: ax.set_ylabel(lab, fontsize=10)
        if i == 0:
            ax.set_title(f"{name}, {role}", fontsize=10.5, color=c, fontweight="bold", loc="left", pad=30)
            ax.text(0, 1.03, f"k = {k}, silhouette {sil[ks.index(k)]:.2f}\n{verdict}", transform=ax.transAxes,
                    fontsize=9, color=INK, va="bottom", linespacing=1.3)
            if j == 0:
                ax.text(2.5, min(sil) + 0.02 * (max(sil) - min(sil)), "k 2–3\nexcluded", fontsize=7.5, color=MUTED, ha="center", va="bottom")
        else:
            ax.set_xlabel("k", fontsize=10)
fig.tight_layout(w_pad=1.6, h_pad=0.6)
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=220, facecolor=CARD)
print("saved", out)
