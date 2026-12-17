"""LSA, NMF and LDA topic models for student vs. tutor documents (RQ1 / H1).

Follows the k-means pipeline (kmeans_pipeline.py): same documents, same cached preprocessing, one shared
vocabulary for both speakers, each speaker modeled separately. Two differences, both motivated by the
k-means results: custom stopwords (generic classroom/chat words and StudyChat template/data tokens, see
CUSTOM_STOPWORDS), and the number of topics is chosen with label-free metrics (UMass coherence, topic
diversity, and each model's own curve), then checked by reading the topics. No dataset labels are used.

Two stages, so the number of topics is a recorded decision:
    python src/topic_models_pipeline.py tune  <dataset|all> [lsa nmf lda]   # sweep n, save metrics and plots
    python src/topic_models_pipeline.py final <dataset|all> [lsa nmf lda]   # fit chosen n, save topics and sheets
    python src/topic_models_pipeline.py plots <dataset|all> [lsa nmf lda]   # redraw tuning figures from the CSV
    python src/topic_models_pipeline.py fixedpriors <dataset|all>           # LDA sweep with fixed alpha/beta

Outputs: results/<dataset>/<model>/   (beside results/<dataset>/kmeans/)
    tune_metrics.csv                         metrics vs. number of topics
    tune_umass.png, tune_diversity.png,      student and tutor side by side; the third figure is the
    tune_<model metric>.png                  model's own metric (perplexity / reconstruction error / variance)
    lsa/singular_values.csv, lsa/tune_singular_values.png   LSA scree: singular value per component
    topics_<role>.md                         top words per topic (n chosen in N_TOPICS or by the rule)
    LABELING_<role>.md                       evidence for naming each topic by hand
    wordclouds/<role>/topic_NN.png           one word cloud per topic
    compare_tutor_student.png / .csv         tutor topic vs. closest student topic (H1)
    DECISIONS.md                             each decision and the numbers behind it
"""

import sys
import time

import matplotlib
if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from sklearn.decomposition import NMF, LatentDirichletAllocation, TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import kmeans_pipeline as kp
from kmeans_pipeline import CODE_TOKEN, DATASETS, ROLE_COLORS, ROLES, SEED, md_table, save_fig, write_bytes_safely

OUT = kp.RESULTS
MODELS = ["lsa", "nmf", "lda"]
N_RANGE = list(range(2, 21))
N_RANGE_EXTRA = {("education_dialogue", "tutor"): [25, 30, 40, 50, 60, 70, 80, 100, 120, 150]}
# The Education Dialogue tutor range goes past 60 so the curves show where coherence turns down.
N_TOP = 10              # top words per topic used for coherence and diversity
MIN_N = 4               # same reasoning as k-means: 2-3 topics only split off one generic group
VEC = dict(max_df=0.6, min_df=2, ngram_range=(1, 2))   # same as k-means (TF-IDF adds sublinear_tf)

# Custom stopwords, picked from the k-means catch-all and noise clusters. Removed from the preprocessed
# text before vectorizing. Kept on purpose: words that carry the Education Dialogue students' preferences
# (rather, story, game, boring, explain, understand, example, discussion, need, know, tell).
CUSTOM_STOPWORDS = {
    # generic classroom talk (k-means Education Dialogue tutor catch-alls: let, today, go, try, great, excellent, glad)
    "let", "today", "go", "try", "great", "excellent", "glad", "awesome", "job", "start", "pay", "attention",
    # generic verbs / fillers (k-means Education Dialogue student catch-all: get, think, understand; understand is kept)
    "get", "think", "really", "thing", "way", "also", "one", "lot", "sure", "good", "maybe", "actually",
    "thank", "thanks", "please", "would", "could", "might", "much", "like", "something",
    # StudyChat template and pasted-data tokens (k-means StudyChat catch-all and noise cluster)
    CODE_TOKEN, "todo", "mgsdl", "meql", "rbcnormal", "rbcabnormal", "fa", "fb", "fc", "ii", "iii", "iv",
    # pasted starter-code docstrings and SQL placeholders the code detector misses
    # ("temperature (float, optional): default 1.0", "device='cpu'", "FROM yourTableName").
    # "temperature" and "device" are kept: they are also real RNN / PyTorch content.
    "optional", "default", "cpu", "yourtablename",
}

# Chosen number of topics: {(dataset, model, role): n}. Combinations not listed use the rule in pick_n;
# the reason for each choice is in N_NOTES.
_SC_NOTE = ("Override to n = 10. UMass is nearly flat across n = 5-20 for this run, so the rule's pick swings "
            "between the ends of the range (4, 5, 14, 20 across models); k-means (with repeated template lines "
            "dropped) found stable clusters at k = 14 (student) and 11 (tutor), and one shared n keeps LSA, NMF "
            "and LDA comparable.")
N_TOPICS = {("studychat", m, r): 10 for m in ("lsa", "nmf", "lda") for r in ("student", "tutor")}
N_NOTES = {("studychat", m, r): _SC_NOTE for m in ("lsa", "nmf", "lda") for r in ("student", "tutor")}
N_TOPICS.update({("education_dialogue", "nmf", "tutor"): 60, ("education_dialogue", "lda", "tutor"): 60,
                 ("education_dialogue", "lda", "student"): 6, ("studychat", "lda", "student"): 14,
                 ("studychat", "nmf", "student"): 14, ("studychat", "lsa", "student"): 8, ("studychat", "lsa", "tutor"): 7})
N_NOTES.update({
    ("studychat", "lsa", "student"): "Override to n = 8 (rule picks 4). LSA's own criterion: the singular values "
        "(tune_singular_values.png) drop steeply to 4, then again at 7->8 (0.43), then level off, so 8 is the second "
        "elbow. Read at 4, 8 and 10: 8 adds tensors/RNN, duplicate rows and markdown/tensor topics; 10 only splits "
        "tensor and markdown again, and UMass is better at 8 (-1.17 vs -1.41).",
    ("studychat", "lsa", "tutor"): "Override to n = 7 (rule picks 4): the singular-value elbow (drops 0.39 at 6->7, "
        "then 0.05). 7 adds the AI-essay topic; 10 adds setup commands (3%) but also a duplicate AI-essay topic and "
        "a near-empty junk topic, so 7 is used. LSA repeats topics before it finds small ones.",
    ("education_dialogue", "lsa", "student"): "Rule pick (n = 5): local UMass peak; the singular values level off "
        "after 3, and diversity falls below 0.7 at 7.",
    ("studychat", "nmf", "student"): "Override to n = 14 (rule picks 20, the edge of the sweep: UMass is still "
        "rising there, so it is not a peak). Reconstruction-error elbow is about 8 (8 clean assignment topics). "
        "Read at 8, 10 and 14: 10 adds a noisy markdown-table topic (UMass -2.06); 14 adds a student AI-essay topic "
        "(ai, film, people; 5.8%), which LDA also finds at n = 14, plus renaming, logistic regression and loss-curve "
        "topics. Student and tutor are modeled separately, so their n can differ.",
    ("studychat", "nmf", "tutor"): "Override to n = 10 (rule picks 5, the UMass peak; reconstruction-error elbow "
        "about 5-7). Read at 5, 7 and 10: 5 puts all pandas talk in one topic and has no essay or setup topic; 7 "
        "adds the AI essay; 10 is the first n with the setup-commands topic (environment, install, terminal) and "
        "also separates logistic classification and splits tensors from RNNs.",
    ("studychat", "lda", "student"): "Rule pick (n = 14, best UMass -1.24, diversity 0.85); student and tutor "
        "documents are modeled separately, so their n can differ. 14 separates a student essay topic (people, work, "
        "human; 5%) that n = 10 blurs. Caveat: 6 of the 14 topics are small noise topics (< 3% of documents each: "
        "pasted license text, the assignment template, music transcripts), so about 8 are substantive.",
    ("studychat", "lda", "tutor"): "Override to n = 10 (rule picks 4, the UMass peak). Read at 4, 6 and 10: n = 4 "
        "merges the trie and n-gram assignments and has no essay or setup topic; 6 separates the AI essay and setup "
        "commands; 10 also splits trie from n-gram and regression from model training. UMass declines slowly after 4.",
    ("education_dialogue", "lda", "student"): "Override to n = 6 (rule picks 4, the floor MIN_N: UMass is best at "
        "n = 2 and falls, so the rule's maximum only returns the floor). Read as an elbow instead: UMass drops "
        "from 2 to 5, then levels off; diversity peaks at 5 (0.86) and falls below 0.7 at 7. Within 4-6, chosen "
        "by reading the topics: 5 only adds a lesson-word noise topic; 6 separates wanting explanations from "
        "preferring discussion/lecture, a split NMF also finds. UMass at 6 (-1.87) is close to 4 (-1.80).",
    ("education_dialogue", "nmf", "tutor"): "Override to n = 60 (rule picks 70). Coherence rises from n = 20 to 60, "
        "is flat from 60 to 70 (UMass -0.705 vs -0.704), then falls: at n = 80+ topics start splitting into "
        "near-duplicates and topics that lead almost no documents (n = 100: 6 such topics, 5 duplicate pairs). "
        "60 and 70 are tied, so the smaller n is used; tutor topics are single lessons, in line with k-means.",
    ("education_dialogue", "lda", "tutor"): "Override to n = 60 (rule picks 70), to match NMF. Coherence improves "
        "only slightly from 60 to 70 (-1.44 vs -1.41) and is flat after; topic diversity drops below 0.7 at n = 80.",
    ("education_dialogue", "lsa", "tutor"): "Rule pick (n = 7). The singular-value elbow is about 5, but 7 adds "
        "Angkor Wat and Greek-gods topics and has the best UMass (-1.49). LSA topic diversity falls below 0.7 after "
        "n = 12, so LSA cannot reach lesson-level topics; its first topic is a catch-all leading 69% of documents.",
})

# Regularization is off: alpha_W = alpha_H = 0.001 with l1_ratio 0.5 set every topic to all zeros on this TF-IDF
# (many small weights). nndsvda init (no random fill) is stable across runs.
NMF_PARAMS = dict(init="nndsvda", solver="cd", beta_loss="frobenius", tol=1e-4, max_iter=500,
                  random_state=SEED, alpha_W=0.0, alpha_H=0.0)


class Corpus:
    """Documents for one dataset: cached preprocessing + custom stopwords, shared vocabulary."""

    def __init__(self, dataset):
        run = kp.KMeansRun.__new__(kp.KMeansRun)
        run.key, run.cfg, run.log = dataset, DATASETS[dataset], []
        run.load()
        self.key, self.title = dataset, DATASETS[dataset]["title"]
        data = run.data.copy()
        data["model_text"] = data["clean"].apply(
            lambda t: " ".join(w for w in t.split() if w not in CUSTOM_STOPWORDS))
        self.data = data
        self.docs = {r: data[data["role"] == r].reset_index(drop=True) for r in ROLES}
        mask = {r: (data["role"] == r).values for r in ROLES}
        tfidf = TfidfVectorizer(sublinear_tf=True, **VEC)
        Xt = tfidf.fit_transform(data["model_text"])
        counts = CountVectorizer(vocabulary=tfidf.vocabulary_, ngram_range=VEC["ngram_range"])
        Xc = counts.fit_transform(data["model_text"])
        self.vocab = tfidf.get_feature_names_out()
        self.role = data["role"].values
        self.tfidf_all, self.counts_all = Xt, Xc
        self.tfidf = {r: Xt[mask[r]] for r in ROLES}
        self.counts = {r: Xc[mask[r]] for r in ROLES}
        # document-presence matrix per speaker, for UMass coherence (bigrams are columns too)
        self.binary = {r: (self.counts[r] > 0).astype(np.float32).tocsc() for r in ROLES}

    def matrix(self, model, role):
        return self.counts[role] if model == "lda" else self.tfidf[role]


# Models and metrics
def fit(model, X, n, alpha=None, beta=None):
    """Returns (fitted model, doc-topic matrix, topic-word matrix, model-specific metric).
    LDA priors default to 1/n; pass alpha/beta to hold them fixed across n."""
    if model == "lsa":
        m = TruncatedSVD(n_components=n, random_state=SEED)
        W = m.fit_transform(X)
        return m, W, m.components_, float(m.explained_variance_ratio_.sum())
    if model == "nmf":
        m = NMF(n_components=n, **NMF_PARAMS)
        W = m.fit_transform(X)
        return m, W, m.components_, float(m.reconstruction_err_)
    m = LatentDirichletAllocation(n_components=n, doc_topic_prior=alpha if alpha is not None else 1 / n,
                                  topic_word_prior=beta if beta is not None else 1 / n,
                                  learning_method="batch", max_iter=20, random_state=SEED)   # n_jobs > 1 hung in background runs
    W = m.fit_transform(X)
    return m, W, m.components_, float(m.perplexity(X))


METRIC_NAME = {"lsa": "variance explained", "nmf": "reconstruction error", "lda": "perplexity"}


def top_terms(H, n_top=N_TOP):
    """Indices of each topic's top words (largest positive weights; LSA weights can be negative)."""
    return [row.argsort()[::-1][:n_top] for row in H]


def umass(B, idx):
    """UMass coherence of one topic: mean over word pairs of log((D(wi,wj)+1)/D(wj)),
    wj ranked above wi. B = document-presence matrix (docs x vocab). Closer to 0 = more coherent."""
    sub = B[:, idx]
    co = (sub.T @ sub).toarray()
    df = np.diag(co)
    scores = [np.log((co[i, j] + 1) / df[j]) for i in range(1, len(idx)) for j in range(i) if df[j] > 0]
    return float(np.mean(scores)) if scores else np.nan


def diversity(tops):
    """Share of distinct words among all topics' top words (1 = no topic repeats another's words)."""
    words = [w for t in tops for w in t]
    return len(set(words)) / len(words)


def pick_n(t):
    """Rule: among n >= MIN_N whose topics are distinct (diversity >= 0.7), the highest UMass coherence;
    ties (2 decimals) go to the larger n so topics are not merged. Falls back to the highest diversity."""
    ok = t[(t["n"] >= MIN_N) & (t["diversity"] >= 0.7)]
    if ok.empty:
        return int(t.loc[t["diversity"].idxmax(), "n"])
    best = ok["umass"].round(2).max()
    return int(ok.loc[ok["umass"].round(2) == best, "n"].max())


# Stage 1: sweep the number of topics and save the metrics
def tune(corpus, model):
    out = OUT / corpus.key / model
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in ROLES:
        X = corpus.matrix(model, r)
        for n in N_RANGE + N_RANGE_EXTRA.get((corpus.key, r), []):
            t0 = time.time()
            _, _, H, metric = fit(model, X, n)
            tops = top_terms(H)
            coh = [umass(corpus.binary[r], idx) for idx in tops]
            rows.append({"role": r, "n": n, "umass": np.nanmean(coh), "umass_worst_topic": np.nanmin(coh),
                         "diversity": diversity(tops), METRIC_NAME[model]: metric, "seconds": time.time() - t0})
            print(f"[{corpus.key}/{model}] {r} n={n}: UMass {rows[-1]['umass']:.2f}, "
                  f"diversity {rows[-1]['diversity']:.2f}, {METRIC_NAME[model]} {metric:.3g}", flush=True)
    T = pd.DataFrame(rows)
    write_bytes_safely(out / "tune_metrics.csv", T.to_csv(index=False).encode())
    if model == "lsa":
        lsa_spectrum(corpus)
    plot_tuning(corpus.key, model)
    print(f"[{corpus.key}/{model}] tuning saved to {out}", flush=True)
    return T


TUNE_FIGS = {  # file -> (column, y-axis label, share the y-axis between speakers?)
    "tune_umass.png": ("umass", "UMass coherence (closer to 0 = better)", True),
    "tune_diversity.png": ("diversity", "Topic diversity (1 = no repeated top words)", True),
}


def plot_tuning(key, model):
    """Tuning figures from tune_metrics.csv, student and tutor side by side: one figure for UMass,
    one for topic diversity, one for the model's own metric (perplexity / reconstruction error / variance)."""
    out = OUT / key / model
    T = pd.read_csv(out / "tune_metrics.csv")
    metric = METRIC_NAME[model]
    figs = dict(TUNE_FIGS)
    figs[f"tune_{metric.replace(' ', '_')}.png"] = (metric, metric.capitalize(), False)
    for name, (col, ylabel, sharey) in figs.items():
        fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), sharey=sharey)
        for ax, r in zip(axes, ROLES):
            t = T[T["role"] == r].sort_values("n")
            n_rule = pick_n(t)
            n_used = N_TOPICS.get((key, model, r), n_rule)
            ax.plot(t["n"], t[col], marker="o", color=ROLE_COLORS[r])
            ax.axvline(n_rule, color="gray", ls=":", label=f"rule picks n = {n_rule}")
            if n_used != n_rule:
                ax.axvline(n_used, color="black", ls="--", label=f"used n = {n_used} (override)")
            y = t.loc[t["n"] == n_used, col]
            if len(y):
                ax.plot([n_used], [y.iloc[0]], marker="o", ms=12, mfc="none", mec="black", mew=2, ls="none",
                        label=f"chosen: {y.iloc[0]:,.0f}" if abs(y.iloc[0]) >= 100 else f"chosen: {y.iloc[0]:.3g}")
            ax.set_title(r.capitalize(), color=ROLE_COLORS[r], fontsize=13)
            ax.set_xlabel("Number of topics"); ax.grid(True, alpha=0.4); ax.legend(fontsize=9)
            ax.tick_params(labelleft=True)
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        axes[0].set_ylabel(ylabel)
        fig.suptitle(f"{DATASETS[key]['title']}: {model.upper()}, {ylabel.split(' (')[0]} by number of topics",
                     fontsize=14)
        fig.tight_layout()
        save_fig(fig, out / name)
    if model == "lsa" and (out / "singular_values.csv").exists():
        plot_singular_values(key)
        figs["tune_singular_values.png"] = None
    print(f"[{key}/{model}] figures: {', '.join(figs)}", flush=True)


def lsa_spectrum(corpus):
    """Singular values of the TF-IDF matrix, one SVD per speaker at the largest tested n. LSA components are
    nested (the top-k SVD), so this one fit gives the scree for every n in the sweep."""
    rows = []
    for r in ROLES:
        n_max = max(N_RANGE + N_RANGE_EXTRA.get((corpus.key, r), []))
        m = TruncatedSVD(n_components=n_max, random_state=SEED).fit(corpus.matrix("lsa", r))
        rows += [{"role": r, "component": i + 1, "singular_value": s, "variance_ratio": v}
                 for i, (s, v) in enumerate(zip(m.singular_values_, m.explained_variance_ratio_))]
    write_bytes_safely(OUT / corpus.key / "lsa" / "singular_values.csv", pd.DataFrame(rows).to_csv(index=False).encode())


def plot_singular_values(key):
    """Scree plot: singular value of each LSA component, student and tutor side by side, chosen n marked."""
    out = OUT / key / "lsa"
    S = pd.read_csv(out / "singular_values.csv")
    T = pd.read_csv(out / "tune_metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    for ax, r in zip(axes, ROLES):
        s = S[S["role"] == r]
        n_used = N_TOPICS.get((key, "lsa", r), pick_n(T[T["role"] == r]))
        ax.plot(s["component"], s["singular_value"], marker="o", ms=4, color=ROLE_COLORS[r])
        ax.axvline(n_used, color="black", ls="--", label=f"n used = {n_used}")
        ax.set_title(r.capitalize(), color=ROLE_COLORS[r], fontsize=13)
        ax.set_xlabel("Component"); ax.grid(True, alpha=0.4); ax.legend(fontsize=9)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    axes[0].set_ylabel("Singular value")
    fig.suptitle(f"{DATASETS[key]['title']}: LSA singular values (scree)", fontsize=14)
    fig.tight_layout()
    save_fig(fig, out / "tune_singular_values.png")


# Stage 1b (LDA only): the same sweep with alpha and beta held fixed, to separate the effect of n
# from the 1/n priors (which change with n). Same n values, iterations and seed as `tune`.
FIXED_PRIORS = {"sparse": (0.1, 0.01), "dense": (0.5, 0.1)}   # name -> (alpha, beta)


def tune_fixed_priors(corpus):
    out = OUT / corpus.key / "lda"
    path = out / "tune_fixed_priors.csv"
    rows = []
    for name, (a, b) in FIXED_PRIORS.items():
        for r in ROLES:
            X = corpus.matrix("lda", r)
            for n in N_RANGE + N_RANGE_EXTRA.get((corpus.key, r), []):
                t0 = time.time()
                _, _, H, metric = fit("lda", X, n, alpha=a, beta=b)
                tops = top_terms(H)
                coh = [umass(corpus.binary[r], idx) for idx in tops]
                rows.append({"priors": name, "alpha": a, "beta": b, "role": r, "n": n, "umass": np.nanmean(coh),
                             "diversity": diversity(tops), "perplexity": metric, "seconds": time.time() - t0})
                print(f"[{corpus.key}/lda {name}] {r} n={n}: UMass {rows[-1]['umass']:.2f}, "
                      f"diversity {rows[-1]['diversity']:.2f}", flush=True)
            write_bytes_safely(path, pd.DataFrame(rows).to_csv(index=False).encode())   # keep partial results
    plot_fixed_priors(corpus.key)
    return pd.DataFrame(rows)


def plot_fixed_priors(key):
    """UMass (top) and diversity (bottom) vs n per speaker: the 1/n sweep and each fixed-prior sweep."""
    out = OUT / key / "lda"
    F = pd.read_csv(out / "tune_fixed_priors.csv")
    T = pd.read_csv(out / "tune_metrics.csv").assign(priors="1/n (default)")
    styles = {"1/n (default)": ("-", 1.0), "sparse": ("--", 0.9), "dense": (":", 0.9)}
    labels = {"1/n (default)": "α = β = 1/n (used)",
              **{k: f"{k}: α = {a}, β = {b}" for k, (a, b) in FIXED_PRIORS.items()}}
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.4), sharex="col")
    for j, r in enumerate(ROLES):
        n_used = N_TOPICS.get((key, "lda", r), pick_n(T[T["role"] == r]))
        for i, col in enumerate(["umass", "diversity"]):
            ax = axes[i, j]
            for name, D in [("1/n (default)", T)] + [(k, F[F["priors"] == k]) for k in FIXED_PRIORS]:
                t = D[D["role"] == r].sort_values("n")
                if t.empty:
                    continue
                ls, alpha = styles[name]
                ax.plot(t["n"], t[col], ls=ls, marker="o", ms=3, alpha=alpha, label=labels[name],
                        color=ROLE_COLORS[r] if name.startswith("1/n") else ("#14213D" if name == "sparse" else "#7A869A"))
            ax.axvline(n_used, color="black", ls="--", lw=0.8)
            if col == "diversity":
                ax.axhline(0.7, color="grey", ls=":", lw=0.8)
                ax.set_xlabel("Number of topics")
            ax.set_ylabel("UMass (closer to 0 = better)" if col == "umass" else "Topic diversity")
            ax.grid(True, alpha=0.4)
            if i == 0:
                ax.set_title(f"{r.capitalize()} (final n = {n_used})", color=ROLE_COLORS[r], fontsize=13)
                ax.legend(fontsize=9)
    fig.suptitle(f"{DATASETS[key]['title']}: LDA with fixed priors vs. 1/n priors", fontsize=14)
    fig.tight_layout()
    save_fig(fig, out / "tune_fixed_priors.png")
    print(f"[{key}/lda] fixed-prior figure saved", flush=True)


# Stage 2: final topics, labeling sheets, tutor vs. student comparison
def final(corpus, model, tutor_only_threshold=0.2):
    from wordcloud import WordCloud
    out = OUT / corpus.key / model
    T = pd.read_csv(out / "tune_metrics.csv")
    log = [f"# {model.upper()} Decisions: {corpus.title}", "",
           f"Generated by `topic_models_pipeline.py`. Input: {'word counts' if model == 'lda' else 'TF-IDF'} "
           f"({len(corpus.vocab):,} unigram + bigram terms, min_df 2, max_df 0.6) after the k-means preprocessing "
           f"plus {len(CUSTOM_STOPWORDS)} custom stopwords. Each speaker is modeled separately.", ""]
    H_all, names = {}, {}
    for r in ROLES:
        t = T[T["role"] == r]
        n_rule = pick_n(t)
        n = N_TOPICS.get((corpus.key, model, r), n_rule)
        X = corpus.matrix(model, r)
        _, W, H, metric = fit(model, X, n)
        H_all[r] = H
        tops = top_terms(H, 20)
        coh = [umass(corpus.binary[r], idx[:N_TOP]) for idx in tops]
        dom = W.argmax(axis=1)
        share = np.bincount(dom, minlength=n) / len(dom)
        names[r] = [", ".join(corpus.vocab[idx[:3]]) for idx in tops]

        table = pd.DataFrame({"topic": range(1, n + 1), "dominant in % of docs": (share * 100).round(1),
                              "UMass": np.round(coh, 2),
                              "top words": [", ".join(corpus.vocab[idx[:10]]) for idx in tops]})
        log += [f"## {r.capitalize()}: **n = {n}**", "",
                f"- Chosen by: {'override (N_TOPICS)' if (corpus.key, model, r) in N_TOPICS else 'rule'}; "
                f"rule = highest UMass among n ≥ {MIN_N} with topic diversity ≥ 0.7 (rule picks n = {n_rule}).",
                f"- Note: {N_NOTES.get((corpus.key, model, r), 'none yet; add one after reading the topics.')}",
                f"- {METRIC_NAME[model].capitalize()} at n = {n}: {metric:.3g}. Figures: `tune_umass.png`, `tune_diversity.png`, `tune_{METRIC_NAME[model].replace(' ', '_')}.png`.", "",
                md_table(table, 2), ""]
        write_bytes_safely(out / f"topics_{r}.md",
                           (f"# {corpus.title}, {model.upper()}, {r} (n = {n})\n\n" + md_table(table, 2)).encode())

        # labeling sheet: top words + the documents that lean most on each topic
        Wn = W / np.clip(W.sum(axis=1, keepdims=True), 1e-12, None) if model != "lsa" else W
        lines = [f"# Label the {r} topics: {corpus.title}, {model.upper()} (n = {n})", "",
                 "Name each topic from its words and documents. "
                 "Documents shown are the ones with the highest weight on the topic.", ""]
        for k in range(n):
            lines += [f"## Topic {k + 1}  (dominant in {share[k] * 100:.1f}% of documents, UMass {coh[k]:.2f})", "",
                      "**Top 20 words:** " + ", ".join(corpus.vocab[tops[k]]), "", "**Most representative documents:**", ""]
            for i in np.argsort(Wn[:, k])[::-1][:5]:
                txt = " ".join(str(corpus.docs[r].loc[i, "text"]).split())[:280]
                lines.append(f"- `{corpus.docs[r].loc[i, 'conversation_id']}` ({Wn[i, k]:.2f}): {txt}")
            lines.append("")
        write_bytes_safely(out / f"LABELING_{r}.md", "\n".join(lines).encode("utf-8"))

        # word clouds (old ones removed first so a smaller n leaves no stale topic files)
        wc_dir = out / "wordclouds" / r
        for old in wc_dir.glob("topic_*.png"):
            old.unlink()
        for k in range(n):
            w = H[k]
            freqs = {corpus.vocab[j]: float(w[j]) for j in w.argsort()[::-1][:80] if w[j] > 0}
            if not freqs:
                continue
            wc = WordCloud(width=900, height=500, background_color="white", random_state=SEED,
                           prefer_horizontal=0.95).generate_from_frequencies(freqs)
            fig = plt.figure(figsize=(9, 5))
            plt.imshow(wc, interpolation="bilinear"); plt.axis("off")
            plt.title(f"{corpus.title} {model.upper()}, {r} topic {k + 1} ({share[k] * 100:.0f}% of docs)",
                      fontsize=13, color=ROLE_COLORS[r])
            save_fig(fig, wc_dir / f"topic_{k + 1:02d}.png")

    # H1, main measure: one model fit on both speakers' documents together (n = the tutor n). For each topic,
    # the share of its weight that comes from student documents (each document's topic weights normalized to
    # sum to 1). Both speakers have the same number of documents, so 50% = shared equally. No threshold has to
    # be calibrated across separately fit models. LSA is skipped: its weights are signed, not shares.
    if model != "lsa":
        n_joint = N_TOPICS.get((corpus.key, model, "tutor"), pick_n(T[T["role"] == "tutor"]))
        X_all = corpus.counts_all if model == "lda" else corpus.tfidf_all
        _, Wj, Hj, _ = fit(model, X_all, n_joint)
        P = Wj / np.clip(Wj.sum(axis=1, keepdims=True), 1e-12, None)
        stu = P[corpus.role == "student"].sum(axis=0)
        tut = P[corpus.role == "tutor"].sum(axis=0)
        joint = pd.DataFrame({"topic": range(1, n_joint + 1),
                              "student share %": (stu / np.clip(stu + tut, 1e-12, None) * 100).round(1),
                              "weight (docs)": (stu + tut).round(1),
                              "top words": [", ".join(corpus.vocab[idx[:8]]) for idx in top_terms(Hj, 8)]}
                             ).sort_values("student share %")
        write_bytes_safely(out / "joint_speaker_share.csv", joint.to_csv(index=False).encode())
        n_tut, n_stu = int((joint["student share %"] < 10).sum()), int((joint["student share %"] > 90).sum())
        fig, ax = plt.subplots(figsize=(10, 0.32 * n_joint + 1.8))
        lab = [f"{t}: {', '.join(w.split(', ')[:3])}" for t, w in zip(joint["topic"], joint["top words"])]
        ax.barh(lab, joint["student share %"], color=[ROLE_COLORS["tutor"] if s < 10 else ROLE_COLORS["student"]
                                                      if s > 90 else "#999999" for s in joint["student share %"]])
        for x in (10, 50, 90):
            ax.axvline(x, color="grey", ls=":" if x != 50 else "--")
        ax.set_xlim(0, 100); ax.set_xlabel("Share of the topic's weight from student documents (%)")
        ax.tick_params(axis="y", labelsize=8)
        ax.set_title(f"{corpus.title} {model.upper()}: one model on both speakers (n = {n_joint})")
        fig.tight_layout()
        save_fig(fig, out / "joint_speaker_share.png")
        log += ["## H1 (main measure): one model on both speakers", "",
                f"n = {n_joint}. Tutor-only topics (student share < 10%): **{n_tut} of {n_joint}**. "
                f"Student-only topics (student share > 90%): **{n_stu} of {n_joint}**. 50% = used equally.", "",
                md_table(joint, 1), "", "Figure: `joint_speaker_share.png`", ""]

    # Secondary: cosine between topic-word vectors of the separate student and tutor models. The 0.2 threshold
    # comes from k-means and is not calibrated for topic vectors; report the numbers, not the count.
    cos = cosine_similarity(np.clip(H_all["tutor"], 0, None), np.clip(H_all["student"], 0, None))
    best = cos.argmax(axis=1)
    comp = pd.DataFrame({"tutor topic": [f"{i + 1}: {names['tutor'][i]}" for i in range(len(best))],
                         "closest student topic": [f"{j + 1}: {names['student'][j]}" for j in best],
                         "cosine": cos.max(axis=1)}).sort_values("cosine")
    write_bytes_safely(out / "compare_tutor_student.csv", comp.to_csv(index=False).encode())
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(comp) + 1.5))
    ax.barh(comp["tutor topic"], comp["cosine"], color=ROLE_COLORS["tutor"])
    ax.axvline(tutor_only_threshold, color="grey", ls=":", label=f"tutor-only threshold ({tutor_only_threshold})")
    ax.set_xlim(0, 1); ax.set_xlabel("Cosine similarity to closest student topic"); ax.legend(loc="lower right")
    ax.set_title(f"{corpus.title} {model.upper()}: does each tutor topic have a student counterpart?")
    fig.tight_layout()
    save_fig(fig, out / "compare_tutor_student.png")
    n_only = int((comp["cosine"] < tutor_only_threshold).sum())
    log += ["## Tutor vs. student topics, separate models (secondary)", "",
            f"{n_only} of {len(comp)} tutor topics have cosine < {tutor_only_threshold} to every student topic. "
            "The threshold comes from k-means and is not calibrated for topic-word vectors, so use the joint "
            "measure above for H1.", "",
            md_table(comp, 2), "", "Figure: `compare_tutor_student.png`", ""]
    write_bytes_safely(out / "DECISIONS.md", "\n".join(log).encode("utf-8"))
    print(f"[{corpus.key}/{model}] final topics saved to {out}", flush=True)


if __name__ == "__main__":
    stage, target, *models = sys.argv[1:] + [None] * (2 - len(sys.argv[1:]))
    if stage not in ("tune", "final", "plots", "fixedpriors") or target is None:
        sys.exit(__doc__)
    datasets = list(DATASETS) if target == "all" else [target]
    if stage == "fixedpriors":   # LDA only
        for d in datasets:
            tune_fixed_priors(Corpus(d))
        sys.exit(0)
    models = [m for m in models if m] or MODELS
    if stage == "plots":
        for d in datasets:
            for m in models:
                plot_tuning(d, m)
        sys.exit(0)
    for d in datasets:
        corpus = Corpus(d)
        for m in models:
            (tune if stage == "tune" else final)(corpus, m)
