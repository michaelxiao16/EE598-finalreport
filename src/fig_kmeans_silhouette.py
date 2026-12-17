"""1x4 silhouette plots (Education Dialogue and StudyChat, student and tutor), same settings as kmeans_pipeline.py.

Refits PCA and k-means on the cached preprocessed text (data/processed/<dataset>/preprocessed_docs.json) and checks
that the clusters match results/<dataset>/kmeans/kMeans_Results.xlsx, which also gives k and the cluster names.
Run kmeans_pipeline.py first.

Usage:
    python src/fig_kmeans_silhouette.py [out.png]      default: results/figures/kmeans_silhouette.png
"""
import sys, numpy as np, pandas as pd
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples
import kmeans_pipeline as kp

INK, MUTED = "#14213D", "#4A5568"
COL = {"student": ("#2F6DB5", "#9DB9DD"), "tutor": ("#B0521C", "#E2B597")}
runs = [("education_dialogue", "student", "Education Dialogue, student"), ("education_dialogue", "tutor", "Education Dialogue, tutor"),
        ("studychat", "student", "StudyChat, student"), ("studychat", "tutor", "StudyChat, tutor")]
cache = {}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": "#B9B4A8",
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(1, 4, figsize=(16.6, 3.3), facecolor="white")
for ax, (ds, role, title) in zip(axes, runs):
    cfg = kp.DATASETS[ds]
    if ds not in cache:
        p = cfg["processed"]
        d = pd.concat([pd.read_json(p / f"{r}_docs.json") for r in kp.ROLES], ignore_index=True)
        d["clean"] = pd.read_json(p / "preprocessed_docs.json")["clean"].fillna("")
        params = dict(kp.TFIDF, stop_words=[kp.CODE_TOKEN]) if cfg.get("tfidf_drop_code_token") else kp.TFIDF
        cache[ds] = (d, TfidfVectorizer(**params).fit_transform(d["clean"]))
    d, X = cache[ds]
    Xr = X[(d["role"] == role).values]
    saved = pd.read_excel(kp.RESULTS / ds / "kmeans" / "kMeans_Results.xlsx", sheet_name=f"{role} assignments")
    k = saved["cluster"].nunique()
    Z = PCA(n_components=cfg["n_components"], svd_solver="arpack", random_state=kp.SEED).fit_transform(Xr)
    lab = KMeans(n_clusters=k, random_state=kp.SEED, n_init=10).fit(Z).labels_ + 1
    assert (lab == saved["cluster"].values).all(), f"{ds} {role}: clusters differ from saved results"
    s = silhouette_samples(Z, lab)
    names = saved.groupby("cluster")["cluster_name"].first()
    order = sorted(range(1, k + 1), key=lambda c: s[lab == c].mean(), reverse=True)
    y = 0
    dark, light = COL[role]
    for i, c in enumerate(order):
        v = np.sort(s[lab == c])
        ax.fill_betweenx(np.arange(y, y + len(v)), 0, v, color=dark if i % 2 == 0 else light, lw=0)
        if i in (0, len(order) - 1):
            ax.text(0.98, y + len(v) / 2, f"{names[c]} {v.mean():.2f}", ha="right", va="center", fontsize=11,
                    color=INK, transform=ax.get_yaxis_transform())
        y += len(v) + 12
    avg = s.mean()
    ax.axvline(avg, color=INK, ls="--", lw=1.2)
    ax.set_title(f"{title}: k = {k}, average {avg:.2f}", fontsize=14, color=dark, fontweight="bold", loc="left")
    ax.set_xlim(-0.3, 1.0); ax.set_ylim(y, 0); ax.set_yticks([])
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.axvline(0, color="#B9B4A8", lw=0.8)
    ax.set_xlabel("silhouette", fontsize=12, color=MUTED)
fig.tight_layout(w_pad=1.5)
out = Path(sys.argv[1]) if len(sys.argv) > 1 else kp.RESULTS / "figures" / "kmeans_silhouette.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=200, facecolor="white")
print("saved", out)
