"""BERTopic for student vs. tutor documents.

Uses the same documents, speakers and vocabulary as k-means, LSA, NMF and LDA (common.py). Each speaker is
modeled separately, and one joint model on both speakers gives the H1 measure (student share of each topic).

BERTopic = sentence embeddings -> UMAP -> HDBSCAN clusters -> c-TF-IDF top words per cluster:
  * embeddings: all-MiniLM-L6-v2 on the original wording, long documents chunked and averaged (common.py)
  * UMAP: n_neighbors and n_components are tuned together with HDBSCAN, because they shape the clusters as much
    as min_cluster_size does (few neighbours = local structure = more, smaller topics). min_dist 0, cosine and
    random_state 42 stay fixed (BERTopic defaults).
  * HDBSCAN: min_cluster_size and min_samples are tuned. BERTopic has no "number of topics" setting; HDBSCAN
    decides it, so the number of topics is a result of the sweep. Documents HDBSCAN cannot place go to
    topic -1 (outliers).
  * c-TF-IDF: the shared vocabulary of the other topic models (preprocessed text plus custom stopwords,
    unigrams and bigrams), so topic words, UMass and the tutor-student cosine are comparable with LDA/NMF/LSA.
No dataset labels are used anywhere.

    python src/bertopic_pipeline.py tune  <dataset|all>   # sweep UMAP + HDBSCAN settings, save metrics + plots
    python src/bertopic_pipeline.py final <dataset|all>   # fit the chosen setting, save topics + sheets
    python src/bertopic_pipeline.py plots <dataset|all>   # redraw tuning figures from the CSV

Outputs: results/<dataset>/bertopic/
    tune_metrics.csv                         n topics, outlier %, UMass, diversity per setting
    tune_n_topics.png, tune_outliers.png,    student and tutor side by side, one line per UMAP setting
    tune_umass.png, tune_diversity.png
    topics_<role>.md                         top words per topic
    LABELING_<role>.md                       top words and representative documents per topic
    wordclouds/<role>/topic_NN.png           one word cloud per topic
    intertopic_map_<role>.html, hierarchy_<role>.html   BERTopic's interactive figures
    BERTopic_Results.xlsx                    topic info + per-document assignments, per speaker
    joint_speaker_share.png / .csv           one model on both speakers: student share of each topic (H1)
    compare_tutor_student.png / .csv         tutor topic vs. closest student topic (c-TF-IDF cosine)
    DECISIONS.md                             each decision and the numbers behind it
"""

import sys
import time
import warnings

import matplotlib
if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import common as cm
from common import DATASETS, OUT, ROLE_COLORS, ROLES, SEED, md_table, save_excel, save_fig, write_bytes_safely
tm = cm.tm
# c-TF-IDF divides by zero for vocabulary terms absent from this speaker's documents; those terms get weight 0
warnings.filterwarnings("ignore", message="divide by zero", category=RuntimeWarning)

MODEL = "bertopic"
MCS_RANGE = [5, 10, 15, 20, 30, 40, 50, 75, 100]   # HDBSCAN min_cluster_size values swept
MIN_SAMPLES = [1, None]   # 1 = looser clusters, fewer outliers; None = HDBSCAN default (= min_cluster_size)
MIN_N = tm.MIN_N          # same floor as LDA/NMF: 2-3 topics only split off one generic group
MAX_OUTLIERS = 0.40       # rule ignores settings that leave more than 40% of documents unassigned
N_TOP = tm.N_TOP          # top words per topic for UMass and diversity (10, as for LDA/NMF/LSA)
N_NEIGHBORS = [10, 15, 30, 50]   # UMAP n_neighbors swept: small = local structure (more, smaller topics)
N_COMPONENTS = [5, 10]           # UMAP dimensions swept: HDBSCAN needs few dims, 2 merges distinct topics
UMAP_FIXED = dict(min_dist=0.0, metric="cosine", random_state=SEED)   # min_dist 0 packs similar docs for HDBSCAN


def umap_params(nn, nc):
    return dict(n_neighbors=nn, n_components=nc, **UMAP_FIXED)


# Chosen setting: {(dataset, role): (n_neighbors, n_components, min_cluster_size, min_samples)}. Missing -> the rule.
# The reason for each override is in NOTES.
# role "joint" = the one model on both speakers; default = the tutor setting.
SETTINGS = {
    ("education_dialogue", "student"): (15, 10, 10, None),   # 55 topics; the rule picks 128
}
NOTES = {
    ("education_dialogue", "student"): (
        "Override to 55 topics (rule picks 128, the smallest clusters allowed). UMass keeps rising as clusters "
        "shrink, so the rule always prefers the most topics; 128 is far more than the 77 lessons in the data and "
        "too many to read. On the best-coherence-per-topic-count line (results/figures/bertopic_education_dialogue_student_coherence_line.png) coherence jumps "
        "at about 33 and 55 topics and then rises slowly (+0.14 from 55 to 128). This setting is the best passing "
        "run between 30 and 70 topics without a catch-all topic: UMass -1.39, 20% outliers, largest topic 5%, "
        "diversity 0.88. Chosen after reading the topics, over 43 topics (UMass -1.50) and 128."),
}

# Optional seeded BERTopic: {(dataset, role): [["word", ...], ...]}. Seeds nudge, not force.
SEED_TOPICS = {}

# Optional: reassign outlier documents (-1) to their closest topic by embedding after fitting.
REDUCE_OUTLIERS = False


def vectorizer(corpus):
    """Fixed shared vocabulary, so topic-word vectors line up with corpus.vocab and corpus.binary."""
    return CountVectorizer(vocabulary=list(corpus.vocab), ngram_range=tm.VEC["ngram_range"])


def build(corpus, nn, nc, mcs, ms, reduced=False, seeds=None):
    """BERTopic with the given UMAP + HDBSCAN setting. reduced=True: embeddings passed in are already UMAP-reduced
    (used in the sweep so UMAP runs once per speaker and UMAP setting instead of once per HDBSCAN setting)."""
    from bertopic import BERTopic
    from bertopic.dimensionality import BaseDimensionalityReduction
    from hdbscan import HDBSCAN
    from umap import UMAP
    return BERTopic(
        umap_model=BaseDimensionalityReduction() if reduced else UMAP(**umap_params(nn, nc)),
        hdbscan_model=HDBSCAN(min_cluster_size=mcs, min_samples=ms, metric="euclidean",
                              cluster_selection_method="eom", prediction_data=True),
        vectorizer_model=vectorizer(corpus), embedding_model=cm.encoder(),
        top_n_words=20, seed_topic_list=seeds, calculate_probabilities=False, verbose=False)


def topic_ids(model):
    return sorted(t for t in model.get_topics() if t != -1)


def topic_word_idx(model, corpus, n_top=N_TOP):
    """Indices into corpus.vocab of each topic's top c-TF-IDF words (topics in topic_ids order)."""
    pos = {w: i for i, w in enumerate(corpus.vocab)}
    return [[pos[w] for w, s in model.get_topic(t)[:n_top] if w in pos and s > 0] for t in topic_ids(model)]


def ctfidf_rows(model):
    """c-TF-IDF matrix rows for topics in topic_ids order (row 0 is the outlier topic when it exists)."""
    off = 1 if -1 in model.get_topics() else 0
    return model.c_tf_idf_[[t + off for t in topic_ids(model)]].toarray()


def setting_of(key, role, T=None):
    if (key, role) in SETTINGS:
        return SETTINGS[(key, role)], "override (SETTINGS)"
    if role == "joint":
        return setting_of(key, "tutor", T)[0], "tutor setting"
    if T is None:
        T = pd.read_csv(OUT / key / MODEL / "tune_metrics.csv")
    return pick(T[T["role"] == role]), "rule"


def ms_value(v):
    return None if v is None or pd.isna(v) or str(v) in ("", "None") else int(float(v))


def ms_label(ms):
    return "min_samples = min_cluster_size (default)" if ms is None else f"min_samples = {ms}"


def setting_label(s):
    nn, nc, mcs, ms = s
    return f"UMAP n_neighbors = {nn}, n_components = {nc}; min_cluster_size = {mcs}, {ms_label(ms)}"


def pick(t):
    """Rule: among settings with >= MIN_N topics, <= MAX_OUTLIERS outliers and diversity >= 0.7, the highest
    UMass (2 decimals); ties go to the setting with more topics. Falls back to highest UMass with >= MIN_N."""
    t = t.copy()
    ok = t[(t["n_topics"] >= MIN_N) & (t["outlier_share"] <= MAX_OUTLIERS) & (t["diversity"] >= 0.7)]
    if ok.empty:
        ok = t[t["n_topics"] >= MIN_N] if (t["n_topics"] >= MIN_N).any() else t
    best = ok["umass"].round(2).max()
    row = ok[ok["umass"].round(2) == best].sort_values(
        ["n_topics", "min_cluster_size", "n_neighbors", "n_components"], ascending=[False, True, True, True]).iloc[0]
    return (int(row["n_neighbors"]), int(row["n_components"]), int(row["min_cluster_size"]),
            ms_value(row["min_samples"]))


# Stage 1: tune
def tune(corpus):
    from umap import UMAP
    out = OUT / corpus.key / MODEL
    rows = []
    for r in ROLES:
        docs = corpus.docs[r]["model_text"].tolist()
        for nn in N_NEIGHBORS:
            for nc in N_COMPONENTS:
                t0 = time.time()
                Z = UMAP(**umap_params(nn, nc)).fit_transform(corpus.emb[r])
                print(f"[{corpus.key}/{MODEL}] {r}: UMAP nn={nn} nc={nc} done in {time.time() - t0:.0f}s", flush=True)
                for ms in MIN_SAMPLES:
                    for mcs in MCS_RANGE:
                        t0 = time.time()
                        m = build(corpus, nn, nc, mcs, ms, reduced=True)
                        topics, _ = m.fit_transform(docs, embeddings=Z)
                        tops = topic_word_idx(m, corpus)
                        coh = [tm.umass(corpus.binary[r], idx) for idx in tops if len(idx) > 1]
                        topics = np.asarray(topics)
                        sizes = np.bincount(topics[topics >= 0]) if (topics >= 0).any() else np.array([0])
                        rows.append({"role": r, "n_neighbors": nn, "n_components": nc, "min_cluster_size": mcs,
                                     "min_samples": "None" if ms is None else ms,
                                     "n_topics": len(tops), "outlier_share": float((topics == -1).mean()),
                                     "largest_topic_share": float(sizes.max() / len(topics)),
                                     "umass": np.nanmean(coh) if coh else np.nan,
                                     "umass_worst_topic": np.nanmin(coh) if coh else np.nan,
                                     "diversity": tm.diversity(tops) if tops else np.nan,
                                     "seconds": time.time() - t0})
                        x = rows[-1]
                        print(f"[{corpus.key}/{MODEL}] {r} nn={nn} nc={nc} mcs={mcs} ms={ms}: {x['n_topics']} topics, "
                              f"outliers {x['outlier_share']:.0%}, UMass {x['umass']:.2f}, "
                              f"diversity {x['diversity']:.2f}", flush=True)
    T = pd.DataFrame(rows)
    write_bytes_safely(out / "tune_metrics.csv", T.to_csv(index=False).encode())
    plot_tuning(corpus.key)
    print(f"[{corpus.key}/{MODEL}] tuning saved to {out}", flush=True)
    return T


TUNE_FIGS = {  # file -> (column, y label, share y between speakers)
    "tune_n_topics.png": ("n_topics", "Number of topics found", False),
    "tune_outliers.png": ("outlier_share", "Share of documents left as outliers (topic -1)", True),
    "tune_umass.png": ("umass", "UMass coherence (closer to 0 = better)", True),
    "tune_diversity.png": ("diversity", "Topic diversity (1 = no repeated top words)", True),
}


def plot_tuning(key):
    out = OUT / key / MODEL
    T = pd.read_csv(out / "tune_metrics.csv")
    T["ms"] = T["min_samples"].map(lambda v: str(ms_value(v)))
    for name, (col, ylabel, sharey) in TUNE_FIGS.items():
        fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), sharey=sharey)
        for ax, r in zip(axes, ROLES):
            (nn, nc, mcs, ms), how = setting_of(key, r, T)
            t = T[(T["role"] == r) & (T["ms"] == str(ms))]   # lines at the chosen min_samples, one per UMAP setting
            shades = np.linspace(0.35, 1.0, len(N_NEIGHBORS))
            for (nnv, ncv), g in t.groupby(["n_neighbors", "n_components"]):
                g = g.sort_values("min_cluster_size")
                ax.plot(g["min_cluster_size"], g[col], marker="o", ms=4, color=ROLE_COLORS[r],
                        alpha=float(shades[N_NEIGHBORS.index(nnv)]) if nnv in N_NEIGHBORS else 0.6,
                        ls="-" if ncv == N_COMPONENTS[0] else "--", label=f"nn {nnv}, {ncv} dims")
            sel = t[(t["min_cluster_size"] == mcs) & (t["n_neighbors"] == nn) & (t["n_components"] == nc)]
            if len(sel):
                y = sel[col].iloc[0]
                ax.plot([mcs], [y], marker="o", ms=12, mfc="none", mec="black", mew=2, ls="none",
                        label=f"chosen ({how}): nn {nn}, {nc} dims, mcs {mcs}, {sel['n_topics'].iloc[0]} topics")
            ax.set_title(f"{r.capitalize()} ({ms_label(ms)})", color=ROLE_COLORS[r], fontsize=12)
            if col == "outlier_share":
                ax.axhline(MAX_OUTLIERS, color="grey", ls=":", label=f"rule limit ({MAX_OUTLIERS:.0%})")
                ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
            ax.set_xlabel("HDBSCAN min_cluster_size"); ax.grid(True, alpha=0.4); ax.legend(fontsize=7, ncol=2)
            ax.tick_params(labelleft=True)
        axes[0].set_ylabel(ylabel)
        fig.suptitle(f"{DATASETS[key]['title']}: BERTopic, {ylabel.split(' (')[0]} by HDBSCAN setting", fontsize=14)
        fig.tight_layout()
        save_fig(fig, out / name)
    print(f"[{key}/{MODEL}] figures: {', '.join(TUNE_FIGS)}", flush=True)


# Stage 2: final topics, labeling sheets, tutor vs. student comparison
def fit_final(corpus, docs, E, setting, seeds=None):
    m = build(corpus, *setting, seeds=seeds)
    topics, probs = m.fit_transform(docs, embeddings=E)
    if REDUCE_OUTLIERS and -1 in topics:
        topics = m.reduce_outliers(docs, topics, strategy="embeddings", embeddings=E)
        m.update_topics(docs, topics=topics, vectorizer_model=vectorizer(corpus), top_n_words=20)
    return m, np.asarray(topics), np.asarray(probs, dtype=float)


def save_html(fig, path):
    write_bytes_safely(path, fig.to_html(include_plotlyjs="cdn").encode("utf-8"))


def final(corpus, tutor_only_threshold=0.2):
    from wordcloud import WordCloud
    out = OUT / corpus.key / MODEL
    T = pd.read_csv(out / "tune_metrics.csv")
    log = [f"# BERTopic Decisions: {corpus.title}", "",
           f"Generated by `bertopic_pipeline.py`. Embeddings: {cm.EMBED_MODEL} on the original wording "
           f"(code removed; documents chunked into {cm.CHUNK_WORDS}-word pieces and averaged). UMAP {UMAP_FIXED}; n_neighbors {N_NEIGHBORS} and n_components {N_COMPONENTS} tuned "
           f"together with HDBSCAN. "
           f"Topic words: c-TF-IDF over the shared vocabulary ({len(corpus.vocab):,} unigram + bigram terms after "
           f"the k-means preprocessing plus {len(tm.CUSTOM_STOPWORDS)} custom stopwords). Each speaker is modeled "
           f"separately. Outlier reduction: {'on (embeddings)' if REDUCE_OUTLIERS else 'off'}.", ""]
    models, names, sheets = {}, {}, {}
    for r in ROLES:
        s, how = setting_of(corpus.key, r, T)
        seeds = SEED_TOPICS.get((corpus.key, r))
        D = corpus.docs[r]
        m, topics, probs = fit_final(corpus, D["model_text"].tolist(), corpus.emb[r], s, seeds)
        models[r] = m
        ids = topic_ids(m)
        n = len(ids)
        tops20 = topic_word_idx(m, corpus, 20)
        coh = [tm.umass(corpus.binary[r], idx[:N_TOP]) if len(idx) > 1 else np.nan for idx in tops20]
        share = np.array([(topics == t).mean() for t in ids])
        outl = float((topics == -1).mean())
        names[r] = [", ".join(corpus.vocab[idx[:3]]) for idx in tops20]

        table = pd.DataFrame({"topic": [t + 1 for t in ids], "% of docs": (share * 100).round(1),
                              "UMass": np.round(coh, 2),
                              "top words": [", ".join(corpus.vocab[idx[:10]]) for idx in tops20]})
        log += [f"## {r.capitalize()}: **{setting_label(s)} → {n} topics**", "",
                f"- Chosen by: {how}. Rule = highest UMass among settings with ≥ {MIN_N} topics, ≤ "
                f"{MAX_OUTLIERS:.0%} outliers and topic diversity ≥ 0.7 (ties → more topics).",
                f"- Note: {NOTES.get((corpus.key, r), 'none.')}",
                f"- Outliers (topic -1, no topic): **{outl:.1%}** of documents. Mean UMass {np.nanmean(coh):.2f}, "
                f"diversity {tm.diversity([i[:N_TOP] for i in tops20]):.2f}.",
                f"- Seed topics: {seeds if seeds else 'none'}.",
                "- Figures: `tune_n_topics.png`, `tune_outliers.png`, `tune_umass.png`, `tune_diversity.png`.", "",
                md_table(table, 2), ""]
        write_bytes_safely(out / f"topics_{r}.md", (f"# {corpus.title}, BERTopic, {r} ({n} topics, "
                                                   f"{outl:.1%} outliers)\n\n" + md_table(table, 2)).encode())

        # labeling sheet: top words + documents closest to the topic's centroid in embedding space
        E = corpus.emb[r]
        lines = [f"# Label the {r} topics: {corpus.title}, BERTopic ({n} topics)", "",
                 "Name each topic from its words and documents. Topic numbers are BERTopic's + 1 (topic 1 is the "
                 "largest); outliers are left out. Documents shown are the closest to the topic's centre "
                 "(cosine to the mean embedding of its documents).", ""]
        for j, t in enumerate(ids):
            members = np.where(topics == t)[0]
            cen = E[members].mean(axis=0)
            sims = E[members] @ (cen / np.linalg.norm(cen))
            lines += [f"## Topic {t + 1}  ({share[j] * 100:.1f}% of documents, UMass {coh[j]:.2f})", "",
                      "**Top 20 words:** " + ", ".join(corpus.vocab[tops20[j]]), "",
                      "**Most representative documents:**", ""]
            for i, s in sorted(zip(members, sims), key=lambda p: -p[1])[:5]:
                lines.append(f"- `{D.loc[i, 'conversation_id']}` ({s:.2f}): {cm.excerpt(D.loc[i, 'text'])}")
            lines.append("")
        write_bytes_safely(out / f"LABELING_{r}.md", "\n".join(lines).encode("utf-8"))

        # word clouds from c-TF-IDF weights
        wc_dir = out / "wordclouds" / r
        for old in wc_dir.glob("topic_*.png"):
            old.unlink()
        rows = ctfidf_rows(m)
        for j, t in enumerate(ids):
            w = rows[j]
            freqs = {corpus.vocab[k]: float(w[k]) for k in w.argsort()[::-1][:80] if w[k] > 0}
            if not freqs:
                continue
            wc = WordCloud(width=900, height=500, background_color="white", random_state=SEED,
                           prefer_horizontal=0.95).generate_from_frequencies(freqs)
            fig = plt.figure(figsize=(9, 5))
            plt.imshow(wc, interpolation="bilinear"); plt.axis("off")
            plt.title(f"{corpus.title} BERTopic, {r} topic {t + 1} ({share[j] * 100:.0f}% of docs)",
                      fontsize=13, color=ROLE_COLORS[r])
            save_fig(fig, wc_dir / f"topic_{t + 1:02d}.png")

        # BERTopic's own interactive figures; they need a few topics to draw
        try:
            save_html(m.visualize_topics(), out / f"intertopic_map_{r}.html")
        except Exception as e:  # noqa: BLE001
            print(f"[{corpus.key}/{MODEL}] {r}: intertopic map skipped ({e})", flush=True)
        try:
            docs = D["model_text"].tolist()
            save_html(m.visualize_hierarchy(hierarchical_topics=m.hierarchical_topics(docs)),
                      out / f"hierarchy_{r}.html")
        except Exception as e:  # noqa: BLE001
            print(f"[{corpus.key}/{MODEL}] {r}: hierarchy skipped ({e})", flush=True)

        info = m.get_topic_info().drop(columns=["Representative_Docs"], errors="ignore")
        info["Representation"] = info["Representation"].map(lambda ws: ", ".join(ws))
        info.insert(1, "Topic (as in md files)", info["Topic"].map(lambda t: t + 1 if t >= 0 else "outlier"))
        assign = pd.DataFrame({"doc_id": D["doc_id"], "conversation_id": D["conversation_id"],
                               "topic": [t + 1 if t >= 0 else -1 for t in topics], "probability": probs.round(3),
                               "text (excerpt)": D["text"].map(lambda x: cm.excerpt(x, 500))})
        sheets[f"{r}_topics"] = (info, False)
        sheets[f"{r}_assignments"] = (assign, False)
    save_excel(out / "BERTopic_Results.xlsx", sheets)

    # H1, main measure: one model on both speakers' documents. BERTopic assigns each document to one topic,
    # so a topic's student share = share of its documents written by students. Both speakers have the same
    # number of documents, so 50% = shared equally. Outliers are left out.
    sj, how = setting_of(corpus.key, "joint", T)
    mj, tj, _ = fit_final(corpus, corpus.data["model_text"].tolist(), corpus.emb_all, sj)
    idj = topic_ids(mj)
    is_stu = corpus.role == "student"
    words = [", ".join(corpus.vocab[idx[:8]]) for idx in topic_word_idx(mj, corpus, 8)]
    joint = pd.DataFrame({"topic": [t + 1 for t in idj],
                          "student share %": [round(100 * is_stu[tj == t].mean(), 1) for t in idj],
                          "documents": [int((tj == t).sum()) for t in idj], "top words": words}
                         ).sort_values("student share %")
    write_bytes_safely(out / "joint_speaker_share.csv", joint.to_csv(index=False).encode())
    n_j = len(idj)
    n_tut, n_stu = int((joint["student share %"] < 10).sum()), int((joint["student share %"] > 90).sum())
    if n_j:
        fig, ax = plt.subplots(figsize=(10, 0.32 * n_j + 1.8))
        lab = [f"{t}: {', '.join(w.split(', ')[:3])}" for t, w in zip(joint["topic"], joint["top words"])]
        ax.barh(lab, joint["student share %"], color=[ROLE_COLORS["tutor"] if s < 10 else ROLE_COLORS["student"]
                                                      if s > 90 else "#999999" for s in joint["student share %"]])
        for x in (10, 50, 90):
            ax.axvline(x, color="grey", ls=":" if x != 50 else "--")
        ax.set_xlim(0, 100); ax.set_xlabel("Share of the topic's documents written by students (%)")
        ax.tick_params(axis="y", labelsize=8)
        ax.set_title(f"{corpus.title} BERTopic: one model on both speakers ({n_j} topics)")
        fig.tight_layout()
        save_fig(fig, out / "joint_speaker_share.png")
    log += ["## H1 (main measure): one model on both speakers", "",
            f"Setting: {setting_label(sj)} ({how}) → {n_j} topics; "
            f"{(tj == -1).mean():.1%} of documents are outliers "
            f"(students {(tj[is_stu] == -1).mean():.1%}, tutors {(tj[~is_stu] == -1).mean():.1%}). "
            f"Tutor-only topics (student share < 10%): **{n_tut} of {n_j}**. "
            f"Student-only topics (student share > 90%): **{n_stu} of {n_j}**. 50% = used equally.", "",
            md_table(joint, 1), "", "Figure: `joint_speaker_share.png`", ""]

    # Secondary: cosine between c-TF-IDF topic vectors of the separate student and tutor models (same vocabulary)
    Ht, Hs = ctfidf_rows(models["tutor"]), ctfidf_rows(models["student"])
    if len(Ht) and len(Hs):
        cos = cosine_similarity(Ht, Hs)
        best = cos.argmax(axis=1)
        it, is_ = topic_ids(models["tutor"]), topic_ids(models["student"])
        comp = pd.DataFrame({"tutor topic": [f"{it[i] + 1}: {names['tutor'][i]}" for i in range(len(best))],
                             "closest student topic": [f"{is_[j] + 1}: {names['student'][j]}" for j in best],
                             "cosine": cos.max(axis=1)}).sort_values("cosine")
        write_bytes_safely(out / "compare_tutor_student.csv", comp.to_csv(index=False).encode())
        fig, ax = plt.subplots(figsize=(10, 0.45 * len(comp) + 1.5))
        ax.barh(comp["tutor topic"], comp["cosine"], color=ROLE_COLORS["tutor"])
        ax.axvline(tutor_only_threshold, color="grey", ls=":", label=f"tutor-only threshold ({tutor_only_threshold})")
        ax.set_xlim(0, 1); ax.set_xlabel("Cosine similarity (c-TF-IDF) to closest student topic")
        ax.legend(loc="lower right"); ax.tick_params(axis="y", labelsize=8)
        ax.set_title(f"{corpus.title} BERTopic: does each tutor topic have a student counterpart?")
        fig.tight_layout()
        save_fig(fig, out / "compare_tutor_student.png")
        n_only = int((comp["cosine"] < tutor_only_threshold).sum())
        log += ["## Tutor vs. student topics, separate models (secondary)", "",
                f"{n_only} of {len(comp)} tutor topics have cosine < {tutor_only_threshold} to every student topic. "
                "Threshold from k-means, not calibrated for c-TF-IDF vectors; use the joint measure for H1.", "",
                md_table(comp, 2), "", "Figure: `compare_tutor_student.png`", ""]
    write_bytes_safely(out / "DECISIONS.md", "\n".join(log).encode("utf-8"))
    print(f"[{corpus.key}/{MODEL}] final topics saved to {out}", flush=True)


if __name__ == "__main__":
    stage, target = (sys.argv[1:] + [None, None])[:2]
    if stage not in ("tune", "final", "plots") or target is None:
        sys.exit(__doc__)
    datasets = list(DATASETS) if target == "all" else [target]
    for d in datasets:
        if stage == "plots":
            plot_tuning(d)
            continue
        corpus = cm.load(d)
        (tune if stage == "tune" else final)(corpus)
