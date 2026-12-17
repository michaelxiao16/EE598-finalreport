"""Summary figures for the LDA, NMF and LSA topic models, read from results/<dataset>/<model>/.

Run topic_models_pipeline.py tune and final first. For each model it draws
    <model>_choose_n.png        tuning metrics vs. number of topics for the four runs (dataset x speaker),
                                with the rule's pick and the final n marked
    <model>_speaker_share.png   one model fit on both speakers: share of each topic's weight from student
                                documents (not drawn for LSA, whose weights can be negative)
Each figure also gets a compact _slide version with larger type. All go to results/figures/.

    python src/fig_word_models.py [lda nmf lsa]

Topic counts (the rule's pick and the final n) come from topic_models_pipeline.py itself, so the figures
match DECISIONS.md.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import kmeans_pipeline as kp
import topic_models_pipeline as tm

RES = kp.RESULTS
OUT = kp.RESULTS / "figures"
OUT.mkdir(parents=True, exist_ok=True)

INK, MUTED, CARD, GRID = "#1C2633", "#4A5562", "#FBFAF6", "#E2DED4"
COL = {"student": "#2F6FB0", "tutor": "#C4631C"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#B9B4A8",
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})

RUNS = [("Ed. Dialogue", "education_dialogue", "student"), ("Ed. Dialogue", "education_dialogue", "tutor"),
        ("StudyChat", "studychat", "student"), ("StudyChat", "studychat", "tutor")]
# rows of the choose-n figure per model: (column in tune_metrics.csv, y label)
ROWS = {"lda": [("umass", "UMass ↑"), ("diversity", "Diversity ↑")],
        "nmf": [("reconstruction error", "Reconstruction\nerror ↓"), ("umass", "UMass ↑")],
        "lsa": [("singular_value", "Singular value\n(scree)"), ("umass", "UMass ↑")]}
SCREE_MAX = 30   # LSA scree: components shown (the Education Dialogue tutor SVD runs to 150)


def choose_n(model, slide=False):
    """2 x 4: the model's tuning metrics vs number of topics, one column per run.

    slide=True draws a compact version with large type (<model>_choose_n_slide.png).
    """
    fs = 16 if slide else 10   # base font size
    fig, axes = plt.subplots(2, 4, figsize=(10.4, 5.2) if slide else (12.0, 4.6), facecolor=CARD)
    for j, (name, ds, role) in enumerate(RUNS):
        T = pd.read_csv(RES / ds / model / "tune_metrics.csv")
        t = T[T["role"] == role].sort_values("n")
        n_rule = tm.pick_n(t)
        n_used = tm.N_TOPICS.get((ds, model, role), n_rule)
        c = COL[role]
        for i, (col, lab) in enumerate(ROWS[model]):
            ax = axes[i, j]
            ax.set_facecolor(CARD)
            if col == "singular_value":   # LSA scree: x = component number, from singular_values.csv
                S = pd.read_csv(RES / ds / model / "singular_values.csv")
                t_plot = S[(S["role"] == role) & (S["component"] <= SCREE_MAX)].rename(
                    columns={"component": "n"}).sort_values("n")
            else:
                t_plot = t
                ax.axvspan(1.5, tm.MIN_N - 0.5, color=GRID, lw=0)
            if col == "diversity":
                ax.axhline(0.7, color=MUTED, ls=":", lw=1)
            ax.plot(t_plot["n"], t_plot[col], color=c, lw=2.4 if slide else 1.8, marker="o", ms=4 if slide else 3)
            if n_rule != n_used:
                ax.axvline(n_rule, color=MUTED, ls=":", lw=1.2)
            ax.axvline(n_used, color=INK, ls="--", lw=1)
            y = t_plot.loc[t_plot["n"] == n_used, col].iloc[0]
            ax.plot([n_used], [y], "o", ms=7, mfc="white", mec=INK, mew=1.6, zorder=5)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color=GRID, lw=0.6)
            xmax = t_plot["n"].max()
            if slide:
                ax.set_xticks([2, 75, 150] if xmax > 40 else [1, 15, 30] if xmax > 20 else [2, 10, 20])
                ax.tick_params(labelsize=fs - 2)
            else:
                ax.set_xticks([2, 50, 100, 150] if xmax > 40 else [1, 10, 20, 30] if xmax > 20 else [2, 5, 10, 15, 20])
            if j == 0:
                ax.set_ylabel(lab, fontsize=fs)
            if i == 0:
                ax.set_title(f"{name}, {role}", fontsize=fs + 0.5, color=c, fontweight="bold", loc="left",
                             pad=fs * 1.8)
                if slide:
                    note = f"final {n_used}" + (f", rule pick {n_rule}" if n_rule != n_used else "")
                else:
                    note = f"final n = {n_used}" + (f"  (quality pick: {n_rule})" if n_rule != n_used else "")
                ax.text(0, 1.02, note, transform=ax.transAxes, fontsize=fs - 1.5, color=INK, va="bottom")
            if i == len(ROWS[model]) - 1:
                ax.set_xlabel("Topics (n)" if slide else "Number of topics", fontsize=fs - 0.5)
            elif col == "singular_value":
                ax.set_xlabel("Component", fontsize=fs - 0.5)
    # no line legend in either version; the line styles are explained where the figure is shown
    fig.tight_layout(w_pad=0.8 if slide else 1.4, h_pad=0.8)
    path = OUT / f"{model}_choose_n{'_slide' if slide else ''}.png"
    fig.savefig(path, dpi=220, facecolor=CARD)
    plt.close(fig)
    print("saved", path)


def speaker_share(model, slide=False):
    """One model fit on both speakers: share of each topic's weight from student documents (H1).

    slide=True draws it with large type (<model>_speaker_share_slide.png).
    """
    k = 1.5 if slide else 1.0   # font scale
    sets = [("Ed. Dialogue", "education_dialogue"), ("StudyChat", "studychat")]
    fig, axes = plt.subplots(2, 1, figsize=(7.6, 3.5) if slide else (7.6, 3.9), facecolor=CARD, sharex=True)
    for ax, (name, ds) in zip(axes, sets):
        J = pd.read_csv(RES / ds / model / "joint_speaker_share.csv")
        s = J["student share %"].values
        ax.set_facecolor(CARD)
        ax.axvspan(0, 10, color="#F3DCCB", lw=0)
        ax.axvspan(90, 100, color="#D5E2F1", lw=0)
        ax.axvline(50, color=MUTED, ls="--", lw=1)
        colors = [COL["tutor"] if v < 50 else COL["student"] for v in s]
        jitter = [((k * 37) % 11 - 5) / 14 for k in range(len(s))]
        ax.scatter(s, jitter, c=colors, s=70 if slide else 46, alpha=0.85, edgecolors="white", linewidths=0.6, zorder=3)
        ax.set_ylim(-0.6, 1.1) if slide else ax.set_ylim(-0.75, 0.75)
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
        n_tut, n_stu = int((s < 10).sum()), int((s > 90).sum())
        ax.set_title(f"{name}: {len(s)} topics, {n_tut} tutor-only, {n_stu} student-only", fontsize=10.5 * k,
                     color=INK, fontweight="bold", loc="left")
    ly = 1.05 if slide else 0.62
    axes[0].text(5, ly, "tutor-only\n< 10%", fontsize=8 * k, color=COL["tutor"], ha="center", va="top")
    axes[0].text(95, ly, "student-only\n> 90%", fontsize=8 * k, color=COL["student"], ha="center", va="top")
    axes[1].set_xlim(0, 100)
    axes[1].set_xlabel("Share of the topic’s weight from student documents (%)", fontsize=9.5 * k)
    axes[1].tick_params(labelsize=10 * k)
    fig.tight_layout(h_pad=0.6)
    path = OUT / f"{model}_speaker_share{'_slide' if slide else ''}.png"
    fig.savefig(path, dpi=220, facecolor=CARD)
    plt.close(fig)
    print("saved", path)


if __name__ == "__main__":
    for m in sys.argv[1:] or ["lda", "nmf", "lsa"]:
        choose_n(m)
        choose_n(m, slide=True)
        if m != "lsa":   # LSA weights can be negative, so no student share
            speaker_share(m)
            speaker_share(m, slide=True)
