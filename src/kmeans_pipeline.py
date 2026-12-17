"""k-Means clustering of student and tutor documents (RQ1 / H1).

Runs the same steps on each dataset and saves every output in decision order:

    results/<dataset>/kmeans/     (beside lsa/, nmf/, lda/ from topic_models_pipeline.py)
        step1_data/            what the cleaned, preprocessed documents look like
        step2_pca/             how many PCA components to keep
        step3_choose_k/        how many clusters (silhouette + WCSS + clusters for each k)
        step4_final_clusters/  the chosen clusters: scatter, silhouette, top words
        step5_compare/         tutor vs. student clusters; what each speaker's clusters align with
        kMeans_Results.xlsx    every table behind the figures
        DECISIONS.md           each decision, the numbers behind it, and the figure to look at

Student and tutor documents are preprocessed and embedded together (one shared TF-IDF vocabulary)
and then clustered separately, each with its own k. Clusters are numbered from 1 in all outputs.

Input: data/processed/<dataset>/student_docs.json and tutor_docs.json from the preprocess_*.py scripts.
The preprocessed text is cached in data/processed/<dataset>/preprocessed_docs.json.

Usage (run the preprocess_*.py scripts first):
    python src/kmeans_pipeline.py education_dialogue
    python src/kmeans_pipeline.py studychat
    python src/kmeans_pipeline.py all          # both datasets + results/SUMMARY.md comparing them
"""

import io
import json
import re
import string
import sys
from collections import Counter
from pathlib import Path

import matplotlib
if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import normalized_mutual_info_score, silhouette_samples, silhouette_score
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
ROLES = ["student", "tutor"]
ROLE_COLORS = {"student": "#2f6db5", "tutor": "#c8642a"}
K_RANGE = range(2, 21)          # k values evaluated in step 3
K_GRID = range(2, 18)           # k values drawn as scatter panels in step 3 (4 x 4 grid)
TFIDF = dict(max_df=0.6, min_df=2, ngram_range=(1, 2), sublinear_tf=True)
SEED = 42
MIN_K = 4                       # k-selection rule: k = 2-3 only split off one generic group, too coarse to compare topics

# Dataset settings.
# k is chosen by the k-selection rule (highest silhouette for k >= MIN_K, ties go to the smaller k), so
# it stays consistent when preprocessing changes. k_override ({role: k}) replaces the rule's choice and
# should come with a reason in k_notes. k_notes records observations from the step 3 review (it is logged).
# labels: (column, display name). The first is the student-side label, the second the content label.
# name_rules are proposed names as (keyword, name); a cluster gets the first rule whose keyword is in its
# top 6 words. cluster_labels (hand-assigned, by cluster number) override them; clusters with neither
# are named by their top 3 words. The labels come from step4_final_clusters/LABELING_<role>.md.
DATASETS = {
    "education_dialogue": {
        "title": "Education Dialogue",
        "processed": DATA / "processed" / "education_dialogue",
        "labels": [("student_preference", "Student's learning preference"), ("topic", "Lesson topic")],
        # Hand-assigned labels, by cluster number (from 1) as shown in LABELING_<role>.md, e.g. {"tutor": {6: "Newton's laws"}}
        "cluster_labels": {"student": {1: "Request explanation", 2: "Engaged", 3: "Don't understand", 4: "Discussion",
                                       5: "Hands-on", 6: "Interactive (story, game)", 7: "Boring", 8: "Sensemaking",
                                       9: "Demand explanation"},
                           "tutor": {11: "Encouragement", 12: "Focus attention"}},
        "n_components": 10,
        "k_override": {},
        "k_notes": {
            "student": "Student silhouette scores are nearly flat across k (see the table), so the student k is "
                       "weakly determined and can move when preprocessing changes; check that the step 5 result "
                       "holds at neighbouring k.",
            "tutor": "k = 2-3 only split one generic group from the rest. WCSS flattens near the chosen k, and "
                     "silhouette levels off around 0.32-0.33 for larger k (checked up to k = 20).",
        },
        "name_rules": {
            "student": [
                ("story", "Make it a story / game"), ("game", "Make it a story / game"),
                ("whatever", "Just tell me what I need to know"),
                ("rather", "I'd rather just listen"),
                ("handson", "Boring, can we do something hands-on?"),
                ("explain", "Explain it again / now I understand"),
                ("example", "Can you give an example?"),
                ("discussion", "Thanks, interesting (discussion)"),
                ("interesting", "Thanks, interesting (discussion)"),
            ],
            "tutor": [
                ("newton", "Newton's laws"), ("respiratory", "Respiratory system"),
                ("principle", "Buoyancy & energy (physics)"),
                ("painting", "Famous painters"), ("neuron", "Neurons / nervous system"),
                ("atom", "Atoms, elements, energy"), ("mythology", "Greek mythology"),
                ("war", "Wars (history)"), ("attention", "Pay attention, this is important"),
                ("joan", "Joan of Arc"), ("pyramid", "Pyramids / building"),
                ("excellent", "Let's start, great job (generic)"), ("glad", "Let's start, great job (generic)"),
                ("today", "Let's start, great job (generic)"),
            ],
        },
    },
    "studychat": {
        "title": "StudyChat",
        "processed": DATA / "processed" / "studychat",
        "labels": [("dialogue_act", "Student dialogue act (majority)"), ("assignment", "Assignment")],
        # Lines found word for word in this many conversations are pasted templates/boilerplate: removed
        "drop_repeated_lines": 5,
        # Exclude the code placeholder from TF-IDF so it cannot form bigrams ("use codeblock")
        "tfidf_drop_code_token": True,
        "cluster_labels": {"student": {1: "Task-oriented", 2: "Python/pandas help", 3: "N-gram", 4: "Database query",
                                       5: "Health data", 6: "Regression", 7: "Autocomplete", 8: "Data cleaning",
                                       9: "Model training", 10: "Frequency table", 11: "Tensors", 12: "Data formatting",
                                       13: "General (mixed)", 14: "Hyperparameters"},
                           "tutor": {1: "Writing", 2: "Data preprocessing", 3: "Incoherent (formatting help)", 4: "N-gram",
                                     5: "Autocomplete", 6: "RNN", 7: "Model training", 8: "Regression", 9: "Tensors",
                                     10: "Coding commands", 11: "Data format"}},
        "n_components": 10,
        "k_override": {},
        "k_notes": {
            "student": "Sharp silhouette peak: the score drops by about 0.1 at the next k.",
            "tutor": "Silhouette is nearly flat around the chosen k (neighbouring k within about 0.01).",
        },
        "name_rules": {
            "student": [
                ("blood", "Kidney-disease data (blood cells)"),
                ("rbcnormal", "Data cleaning: columns & outliers"), ("outlier", "Data cleaning: columns & outliers"),
                ("epoch", "Training loop & loss (PyTorch)"),
                ("rnn", "RNN text generation"), ("logit", "RNN text generation"),
                ("possible class", "Classification report questions"),
                ("prefix", "Prefix tree / autocomplete"),
                ("regression", "Regression with sklearn"), ("sklearn", "Regression with sklearn"),
                ("ngram", "N-gram frequency tables"), ("frequency table", "N-gram frequency tables"),
                ("python", "General Python / pandas help"), ("panda", "General Python / pandas help"),
            ],
            "tutor": [
                ("job", "AI, jobs & society (writing)"),
                ("tensor", "PyTorch tensors & shapes"),
                ("trie", "Tries / prefix trees"),
                ("rename", "pandas: rename, group, query"),
                ("duplicate", "pandas: rows & duplicates"),
                ("polynomial", "Polynomial regression & cross-validation"),
                ("ngram", "N-gram probabilities"),
                ("rnn", "RNNs: batches & hidden state"),
                ("accuracy", "Model training & accuracy"),
                ("format", "Formatting & code examples (generic)"), ("provide", "Formatting & code examples (generic)"),
            ],
        },
    },
}

# Chat fillers removed with the stopwords (affect words such as "fun", "boring", "great" are kept)
CHAT_FILLERS = {"oh", "okay", "ok", "um", "uh", "hmm", "hm", "yeah", "ah", "wow", "huh", "alright",
                "gonna", "ugh", "yay", "whoa", "hey", "hello", "hi", "sure", "well"}
CODE_TOKEN = "codeblock"   # placeholder for pasted code; lower-case so it survives lowercasing


def write_bytes_safely(path, data, attempts=5):
    """Write a file in one step; retries transient write errors on synced folders."""
    import time
    for i in range(attempts):
        try:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_bytes(data)
            return
        except (TimeoutError, OSError):
            if i == attempts - 1:
                raise
            time.sleep(2 * (i + 1))


def save_fig(fig, path):
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    write_bytes_safely(path, buffer.getvalue())


def save_excel(path, sheets):
    """Write .xlsx in memory first, then to disk in one step."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for sheet_name, (frame, keep_index) in sheets.items():
            frame.to_excel(writer, sheet_name=sheet_name[:31], index=keep_index)
    write_bytes_safely(path, buffer.getvalue())


def md_table(df, floatfmt=3):
    """Small DataFrame -> Markdown table without extra dependencies."""
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: f"{v:.{floatfmt}f}" if pd.notna(v) else "")
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


# Code detection. Students often paste code or data without ``` fences, and after punctuation removal
# it turns into fake words (self.root becomes "selfroot"). A line counts as code if it opens a code
# block, is a numeric data row, contains an HTML tag, or shows at least 2 code signals.
_CODE_SIGNALS = [
    re.compile(r"\b[A-Za-z_]\w*\s*(\[[^\]]*\])?\s*[+\-*/]?=\s*[^=\s]"),   # assignment x = ..., x += ...
    re.compile(r"\b[A-Za-z_][\w.]*\([^()]*\)"),                          # call f(...)
    re.compile(r"[\[\]{};]"),                                            # brackets / braces / semicolons
    re.compile(r"\b(def|import|return|self|None|True|False|elif|lambda|np|pd|torch|nn|plt)\b"),
    re.compile(r"\b[a-z_]\w*\.[a-z_]\w*"),                               # attribute access obj.attr
    re.compile(r"\b[a-z]+_[a-z_]+\b"),                                   # snake_case
    re.compile(r":\s*$"),                                                # ends with a colon (block opener)
    re.compile(r"^\s{4,}\S"),                                            # indented 4+ spaces
]
_CODE_START = re.compile(r"^(def |class |import |from \S+ import|for \w+ in |while |if .*:$|return\b|print\(|@)")
_DATA_ROW = re.compile(r"^[\s\d.,;:|\-+eE%()\[\]]*\d[\s\d.,;:|\-+eE%()\[\]]*$")
_HTML_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
_DATA_VALUES = {"true", "false", "nan", "none", "null", "na"}
_CODE_CHARS = set("()[]{}:=<>|_*#@\\/")
_TEMPLATE_LINE = re.compile(r"^\s*#*\s*(todo|hint)\b", re.I)            # assignment template: "# TODO: ...", "Hint: ..."
_NAME_VALUE_ROW = re.compile(r"^\s*[\w.\-]+(?:\s{2,}|\t+)(\S+)\s*$")    # printed Series row: "hemo     -2.90"


def _is_value_row(s):
    """A row of pasted data values: numbers and True/False/NaN only (e.g. a printed DataFrame)."""
    tokens = [t for t in re.split(r"[\s,;|()\[\]]+", s) if t]
    if len(tokens) < 2:
        return False
    return all(t.lower() in _DATA_VALUES or re.fullmatch(r"[-+]?\d*\.?\d+(e[-+]?\d+)?%?", t, re.I) for t in tokens) \
        and any(t.lower() in _DATA_VALUES for t in tokens)


def _is_code_line(line):
    s = line.strip()
    if not s:
        return False
    # Long lines made mostly of ordinary words are prose, even if they contain "False" or "x = y"
    words = s.split()
    if len(words) > 25 and sum(w.strip(".,?!;:'\"()").isalpha() for w in words) / len(words) > 0.7:
        return False
    if (_DATA_ROW.match(s) and len(s) >= 3) or _is_value_row(s) or _HTML_TAG.search(s) or _CODE_START.match(s):
        return True
    # Printed data: a "name  value" row (pandas Series), a short tab-separated table row, or a line that is
    # mostly symbols (a printed dict / tuple list such as "('oa', 'o'): 1379, ('a ', 'a'): 13326")
    m = _NAME_VALUE_ROW.match(line)
    if m and (m.group(1).lower() in _DATA_VALUES or re.fullmatch(r"[-+]?\d*\.?\d+(e[-+]?\d+)?%?", m.group(1), re.I)):
        return True
    if "\t" in line and len(words) <= 8:                     # tab-separated table row (tabs may be leading/trailing)
        return True
    if s.count("|") >= 2:                                     # markdown table row
        return True
    if len(re.findall(r"\S(?:\s{2,}|\t)\S", s)) >= 3:         # columns aligned with runs of spaces (printed DataFrame)
        return True
    if len(re.findall(r"\w,\w", s)) >= 3 or len(re.findall(r"'[^'\s]{1,20}'", s)) >= 4:   # a,b,c,d or ['a', 'b', ...]
        return True
    dense = s.replace(" ", "")
    if len(s) >= 15 and sum(c in _CODE_CHARS or c.isdigit() for c in dense) / len(dense) >= 0.3:
        return True
    return sum(bool(p.search(line)) for p in _CODE_SIGNALS) >= 2


def replace_code(text):
    """Fenced blocks, then inline `code`, then unfenced code/data lines -> one CODE_TOKEN per run.
    Assignment template lines (TODO / Hint) are dropped."""
    text = re.sub(r"```.*?```", f"\n{CODE_TOKEN}\n", text, flags=re.S)
    text = re.sub(r"`[^`\n]+`", f" {CODE_TOKEN} ", text)
    lines = [l for l in text.split("\n") if not _TEMPLATE_LINE.match(l)]
    text = "\n".join(CODE_TOKEN if _is_code_line(l) else l for l in lines)
    return re.sub(rf"(?:\b{CODE_TOKEN}\b\s*){{2,}}", f"{CODE_TOKEN} ", text)


def drop_repeated_lines(texts, groups, min_conversations, min_chars=30):
    """Remove lines that appear word for word in >= min_conversations different conversations
    (pasted assignment instructions, tutor boilerplate). Short lines are kept: they are ordinary chat."""
    def key(line):
        return re.sub(r"\s+", " ", line.strip().lower())
    seen = {}
    for text, g in zip(texts, groups):
        for k in {key(l) for l in str(text).split("\n") if len(key(l)) >= min_chars}:
            seen.setdefault(k, set()).add(g)
    repeated = {k for k, gs in seen.items() if len(gs) >= min_conversations}
    out, n_lines, n_chars = [], 0, 0
    for text in texts:
        kept = []
        for l in str(text).split("\n"):
            if key(l) in repeated:
                n_lines += 1; n_chars += len(l)
            else:
                kept.append(l)
        out.append("\n".join(kept))
    total_chars = sum(len(str(t)) for t in texts)
    return out, {"distinct repeated lines": len(repeated), "lines removed": n_lines,
                 "share of characters removed": n_chars / max(total_chars, 1)}


# Text preprocessing: code replacement, cleaning, lemmatization, stopword removal
def preprocess_texts(texts):
    import contractions
    import nltk
    import spacy
    from cleantext import clean
    from nltk.corpus import stopwords

    nltk.download("stopwords", quiet=True)
    s = pd.Series(texts, dtype=str)
    s = s.apply(replace_code)
    s = s.str.lower()
    s = s.str.replace(r"\[?end of (?:the )?conversation\]?", " ", regex=True)   # with or without brackets
    s = s.apply(contractions.fix)
    s = s.apply(lambda t: clean(t, no_urls=True, replace_with_url="", no_emails=True,
                                replace_with_email="", lower=True))
    s = s.apply(lambda t: "".join(ch for ch in t if ch not in string.punctuation))
    s = s.str.replace(r"\d+", " ", regex=True)

    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    nlp.max_length = max(nlp.max_length, int(s.str.len().max()) + 1000)
    lemmatized = [" ".join(tok.lemma_ for tok in doc if not tok.is_space)
                  for doc in nlp.pipe(s, batch_size=64)]

    stop = set(stopwords.words("english")) | CHAT_FILLERS
    return [" ".join(w for w in t.split() if w not in stop and len(w) > 1) for t in lemmatized]


class KMeansRun:
    def __init__(self, dataset):
        if dataset not in DATASETS:
            raise ValueError(f"Unknown dataset {dataset!r}; choose from {list(DATASETS)}")
        self.key = dataset
        self.cfg = DATASETS[dataset]
        self.out = RESULTS / dataset / "kmeans"
        self.dirs = {s: self.out / s for s in
                     ["step1_data", "step2_pca", "step3_choose_k", "step4_final_clusters", "step5_compare"]}
        self.dirs["step4_cluster_wordclouds"] = self.out / "step4_final_clusters" / "cluster_wordclouds"
        for d in self.dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        self.log = []          # Markdown lines for DECISIONS.md
        self.figures = []      # (step, path, caption) in the order they were made
        self.tables = {}       # sheet name -> (DataFrame, keep_index)

    def _save(self, fig, step, name, caption):
        path = self.dirs[step] / name
        save_fig(fig, path)
        self.figures.append((step, path, caption))
        return path

    def figures_for(self, step):
        return [(p, c) for s, p, c in self.figures if s == step]

    def name(self, role, c):
        """Cluster name: hand-assigned label (cluster_labels, numbered from 1) if set, else the
        proposed name from name_rules, else the top 3 words."""
        hand = self.cfg.get("cluster_labels", {}).get(role, {}).get(c + 1)
        return hand or self.cluster_names[role].get(c) or ", ".join(self.top_words[role][c][:3])

    def _cluster_wordclouds(self, r, max_terms=80):
        """One word cloud per cluster, sized by the cluster's mean TF-IDF weight (unigrams + bigrams).
        Saved as step4_final_clusters/cluster_wordclouds/<role>/cluster_01.png, cluster_02.png, ...
        Titles show only the cluster number and size, so they can be read before labeling."""
        from wordcloud import WordCloud
        k, lab = self.k[r], self.labels[r]
        width = len(str(k)) if k >= 10 else 2
        for c in range(k):
            weights = self.centroids[r][c]
            order = weights.argsort()[::-1]
            freqs = {}
            for j in order:
                term = self.feature_names[j]
                if weights[j] <= 0 or len(freqs) >= max_terms:
                    break
                if CODE_TOKEN not in term.split():
                    freqs[term] = float(weights[j])
            wc = WordCloud(width=900, height=500, background_color="white", min_font_size=9,
                           random_state=SEED, prefer_horizontal=0.95).generate_from_frequencies(freqs)
            fig = plt.figure(figsize=(9, 5))
            plt.imshow(wc, interpolation="bilinear")
            plt.axis("off")
            plt.title(f"{self.cfg['title']}: {r.capitalize()} Cluster {c + 1} of {k}  "
                      f"({int((lab == c).sum())} documents)", fontsize=14, color=ROLE_COLORS[r])
            self._save(fig, "step4_cluster_wordclouds", f"{r}/cluster_{c + 1:0{width}d}.png",
                       f"{r.capitalize()} cluster {c + 1}")

    def _write_labeling_sheet(self, r, n_words=20, n_distinct=10, n_rep=10, n_border=2, excerpt=280):
        """Evidence for labeling each cluster by hand, written to LABELING_<role>.md and the Excel file.

        Top words have the highest mean TF-IDF in the cluster. Distinctive words have the largest gap
        between the cluster's mean TF-IDF and that of all other documents, so they set the cluster apart.
        Representative documents are closest to the centroid (PCA space); borderline ones have the lowest
        silhouette. Dataset labels are shown last and collapsed, so they inform the label but do not drive it.
        """
        k, lab, s = self.k[r], self.labels[r], self.sil[r]
        X = self.X[r]
        dist = np.linalg.norm(self.Z[r] - self.models[r].cluster_centers_[lab], axis=1)
        texts = self.docs[r]["text"].tolist()

        def show(i):
            t = re.sub(r"\s+", " ", replace_code(texts[i])).strip()
            return t[:excerpt] + ("…" if len(t) > excerpt else "")

        lines = [f"# Labeling sheet: {self.cfg['title']}, {r} clusters (k = {k})", "",
                 "Each cluster's hand label is assigned from the words and documents below and stored in "
                 f"`DATASETS['{self.key}']['cluster_labels']['{r}']` as `{{cluster number: \"label\"}}`; "
                 "re-run after changing it. Cluster numbers can change if preprocessing, k, or PCA settings change.", "",
                 "Code and pasted data are shown as `codeblock`.", ""]
        rows = []
        for c in range(k):
            idx = np.where(lab == c)[0]
            others = np.where(lab != c)[0]
            mean_in = np.asarray(X[idx].mean(axis=0)).ravel()
            mean_out = np.asarray(X[others].mean(axis=0)).ravel() if len(others) else 0
            top = self.feature_names[mean_in.argsort()[::-1][:n_words]]
            distinct = self.feature_names[(mean_in - mean_out).argsort()[::-1][:n_distinct]]
            rep = idx[np.argsort(dist[idx])[:n_rep]]
            border = idx[np.argsort(s[idx])[:n_border]]
            proposed = self.cluster_names[r].get(c, "(none)")
            hand = self.cfg.get("cluster_labels", {}).get(r, {}).get(c + 1, "")
            lines += [f"## Cluster {c + 1}  ({len(idx)} documents, mean silhouette {s[idx].mean():.2f})", "",
                      f"- **Hand label:** {hand or '_not set_'}",
                      f"- Proposed name: {proposed}",
                      f"- **Top {n_words} words:** {', '.join(top)}",
                      f"- **Distinctive words** (vs. other clusters): {', '.join(distinct)}", "",
                      f"**{n_rep} most representative documents** (closest to the centroid):", ""]
            lines += [f"{j + 1}. `{self.docs[r].loc[i, 'conversation_id']}`: {show(i)}" for j, i in enumerate(rep)]
            lines += ["", f"**{n_border} borderline documents** (lowest silhouette in this cluster):", ""]
            lines += [f"- `{self.docs[r].loc[i, 'conversation_id']}` (silhouette {s[i]:.2f}): {show(i)}" for i in border]
            label_bits = []
            for col, disp in self.cfg["labels"]:
                vc = self.docs[r].loc[idx, col].fillna("missing").astype(str).value_counts(normalize=True).head(3)
                label_bits.append(f"{disp}: " + "; ".join(f"{v} {p:.0%}" for v, p in vc.items()))
            lines += ["", "<details><summary>Dataset labels (check after labeling from the words and documents)</summary>", "",
                      *[f"- {b}" for b in label_bits], "", "</details>", ""]
            rows.append({"cluster": c + 1, "docs": len(idx), "mean silhouette": s[idx].mean(),
                         "hand label": hand, "proposed name": proposed,
                         "top words": ", ".join(top), "distinctive words": ", ".join(distinct),
                         **{f"representative {j + 1}": show(i) for j, i in enumerate(rep)},
                         **{f"borderline {j + 1}": show(i) for j, i in enumerate(border)},
                         "dataset labels": " | ".join(label_bits)})
        path = self.dirs["step4_final_clusters"] / f"LABELING_{r}.md"
        write_bytes_safely(path, "\n".join(lines).encode("utf-8"))
        self.tables[f"step4 {r} labeling"] = (pd.DataFrame(rows), False)

    def label(self, role, c):
        """Display label, numbered from 1."""
        return f"{c + 1}: {self.name(role, c)}"

    def _label_slide(self, col, disp, table, n_conv, letter, n_cols=4):
        """16:9 image listing every value of a long label table (no grouping), in columns, sorted by count."""
        n_rows = int(np.ceil(len(table) / n_cols))
        fig = plt.figure(figsize=(13.33, 7.5))
        fig.text(0.03, 0.95, f"{self.cfg['title']}: {len(table)} {disp.lower()}s in {n_conv:,} conversations",
                 fontsize=17, weight="bold", va="top")
        fig.text(0.03, 0.905, "Number = conversations with that value, sorted from most to fewest.",
                 fontsize=10, color="#555", va="top")
        line_h = min(0.04, 0.82 / n_rows)
        fs = min(9.5, line_h * 7.5 * 72 * 0.55)   # small enough that the longest names clear the counts
        for i, (name, n) in enumerate(zip(table[disp], table["Conversations"])):
            c, r = divmod(i, n_rows)
            x, y = 0.03 + c * 0.245, 0.86 - r * line_h
            fig.text(x, y, f"{i + 1}.", fontsize=fs, va="top", color="#888")
            fig.text(x + 0.022, y, name, fontsize=fs, va="top")
            fig.text(x + 0.225, y, str(n), fontsize=fs, va="top", ha="right", color="#555")
        self._save(fig, "step1_data", f"1{letter}_{col}_slide.png", f"{disp}: all values on one slide")

    # Step 0: load and preprocess (cached in preprocessed_docs.json)
    def load(self):
        proc = self.cfg["processed"]
        frames = [pd.read_json(proc / f"{r}_docs.json") for r in ROLES]
        self.data = pd.concat(frames, ignore_index=True)
        cache = proc / "preprocessed_docs.json"
        if cache.exists():
            cached = pd.read_json(cache)
            if list(cached["doc_id"]) == list(self.data["doc_id"]):
                self.data["clean"] = cached["clean"].fillna("")
                print(f"[{self.key}] loaded preprocessed text from cache ({cache.name})")
        texts = self.data["text"].tolist()
        self.repeat_stats = None
        if self.cfg.get("drop_repeated_lines"):
            texts, self.repeat_stats = drop_repeated_lines(texts, self.data["conversation_id"].tolist(),
                                                           self.cfg["drop_repeated_lines"])
        if "clean" not in self.data:
            print(f"[{self.key}] preprocessing {len(self.data)} documents (spaCy; this can take a few minutes)...")
            self.data["clean"] = preprocess_texts(texts)
            self.data[["doc_id", "clean"]].to_json(cache, orient="records", force_ascii=False)
        self.docs = {r: self.data[self.data["role"] == r].reset_index(drop=True) for r in ROLES}

        n_conv = self.data["conversation_id"].nunique()
        self.log += [f"# k-Means Decisions: {self.cfg['title']}", "",
                     "Generated by `kmeans_pipeline.py`. Read the steps in order; each names the figure(s) to check.", "",
                     "## Step 0: Data", "",
                     f"- {n_conv} conversations → {len(self.docs['student'])} student documents and "
                     f"{len(self.docs['tutor'])} tutor documents (one document per speaker per conversation, paired by conversation ID).", ""]
        rows = []
        for r in ROLES:
            raw = self.docs[r]["text"].str.split().str.len()
            cln = self.docs[r]["clean"].str.split().str.len()
            rows.append({"speaker": r, "documents": len(raw), "turns": int(self.docs[r]["n_turns"].sum()),
                         "median words (raw)": int(raw.median()), "median words (preprocessed)": int(cln.median()),
                         "99th pct words (raw)": int(raw.quantile(0.99)), "max words (raw)": int(raw.max())})
        self.size_table = pd.DataFrame(rows)
        self.log += [md_table(self.size_table), "",
                     "Length outliers above the 99th percentile are kept (inspected in the preprocess script output). "
                     "Sublinear TF-IDF limits how much a very long document can dominate.", ""]
        return self

    # Step 1: data figures
    def step1_data(self):
        from wordcloud import WordCloud
        letter = iter("abcdefghijklmnop")
        # Word clouds for single words, bigrams and trigrams, one figure each per speaker.
        # Each speaker's three clouds share one letter (1a = student, 1b = tutor) so they sort together.
        # n-grams are counted within each document (never across two conversations), after
        # preprocessing, so stopwords are already gone ("newton third law"). The codeblock
        # placeholder is left out because it stands for code, not words.
        ngram_names = {1: "Single Words", 2: "Bigrams (2-word phrases)", 3: "Trigrams (3-word phrases)"}
        self.ngram_counts = {}
        for r in ROLES:
            L = next(letter)
            for n in (1, 2, 3):
                counts = Counter()
                for doc in self.docs[r]["clean"]:
                    toks = doc.split()
                    counts.update(" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)
                                  if CODE_TOKEN not in toks[i:i + n])
                self.ngram_counts[(r, n)] = counts
                wc = WordCloud(width=1000, height=500, background_color="white", min_font_size=10,
                               max_words=100 if n == 1 else 60, random_state=SEED,
                               prefer_horizontal=0.9 if n == 1 else 0.95
                               ).generate_from_frequencies(dict(counts.most_common(300)))
                fig = plt.figure(figsize=(10, 5))
                plt.imshow(wc, interpolation="bilinear")
                plt.axis("off")
                plt.title(f"{self.cfg['title']}: {r.capitalize()} {ngram_names[n]} (n = {len(self.docs[r])} documents)",
                          fontsize=15, color=ROLE_COLORS[r])
                suffix = {1: "wordcloud", 2: "wordcloud_bigrams", 3: "wordcloud_trigrams"}[n]
                self._save(fig, "step1_data", f"1{L}_{r}_{suffix}.png",
                           f"Word cloud, {ngram_names[n].lower()}, {r} documents")
        for r in ROLES:
            words = " ".join(self.docs[r]["clean"]).split()
            counts = Counter(words).most_common(15)
            fig, ax = plt.subplots(figsize=(7, 5.5))
            bars = ax.barh([w for w, _ in counts][::-1], [c / len(words) * 100 for _, c in counts][::-1],
                           color=ROLE_COLORS[r])
            ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
            ax.set_xlabel("% of all words after preprocessing")
            ax.set_title(f"{self.cfg['title']}: Top 15 Words, {r.capitalize()}", fontsize=13, color=ROLE_COLORS[r])
            ax.spines[["top", "right"]].set_visible(False)
            self._save(fig, "step1_data", f"1{next(letter)}_{r}_top_words.png", f"Top 15 words, {r} documents")
        # Copy-paste tables of every dataset label (e.g. all lesson topics), one row per value
        n_conv = self.docs["student"]["conversation_id"].nunique()
        self.label_tables = {}
        for col, disp in self.cfg["labels"]:
            counts = self.docs["student"][col].fillna("missing").astype(str).value_counts()
            table = pd.DataFrame({disp: counts.index, "Conversations": counts.values,
                                  "% of conversations": (counts.values / n_conv * 100).round(1)})
            table = table.sort_values(["Conversations", disp], ascending=[False, True]).reset_index(drop=True)
            table.index = table.index + 1
            self.label_tables[col] = table
            stem = f"1{next(letter)}_{col}_table"
            write_bytes_safely(self.dirs["step1_data"] / f"{stem}.tsv",
                               table.to_csv(sep="\t", index_label="#").encode("utf-8"))
            md = (f"# {self.cfg['title']}: {disp} ({len(table)} values, {n_conv} conversations)\n\n"
                  + md_table(table.reset_index().rename(columns={"index": "#"}), 1) + "\n")
            write_bytes_safely(self.dirs["step1_data"] / f"{stem}.md", md.encode("utf-8"))
            self.tables[f"step1 {col}"] = (table, True)
            if len(table) > 15:     # too long for a slide as a plain table: also make a slide-sized image
                self._label_slide(col, disp, table, n_conv, next(letter))

        self.log += ["## Step 1: Cleaned, preprocessed, segmented data", "",
                     "Preprocessing: code and printed data (code lines, `name  value` rows, tab-separated rows, symbol-heavy lines such as "
                     "printed dicts) → `codeblock` token, drop assignment template lines (TODO / Hint), lowercase, remove the \"end of conversation\" "
                     "marker (with or without brackets), expand contractions, remove URLs/emails, punctuation and numbers, spaCy lemmatization, "
                     "remove stopwords + chat fillers."
                     + (" The `codeblock` token is excluded from TF-IDF so it cannot form bigrams."
                        if self.cfg.get("tfidf_drop_code_token") else ""), "",
                     *([f"Repeated lines (30+ characters found word for word in ≥ {self.cfg['drop_repeated_lines']} conversations: pasted "
                        f"instructions, boilerplate) removed before preprocessing: {self.repeat_stats['distinct repeated lines']:,} distinct lines, "
                        f"{self.repeat_stats['lines removed']:,} occurrences, {self.repeat_stats['share of characters removed']:.1%} of all characters.", ""]
                       if self.repeat_stats else []),
                     "Figures: " + ", ".join(f"`step1_data/{p.name}`" for p, _ in self.figures_for("step1_data")), "",
                     "Label tables (copy-paste: `.tsv` into Excel/Word, `.md` into Markdown): "
                     + ", ".join(f"`step1_data/1*_{c}_table.tsv` ({len(tb)} values)" for c, tb in self.label_tables.items()), ""]
        return self

    def embed(self):
        params = dict(TFIDF, stop_words=[CODE_TOKEN]) if self.cfg.get("tfidf_drop_code_token") else TFIDF
        vec = TfidfVectorizer(**params)
        X = vec.fit_transform(self.data["clean"])
        self.feature_names = vec.get_feature_names_out()
        self.X = {r: X[(self.data["role"] == r).values] for r in ROLES}
        self.log += [f"TF-IDF (unigrams + bigrams, min_df = 2, max_df = 0.6) fit on student and tutor documents together: "
                     f"{X.shape[1]:,} terms shared by both speakers.", ""]
        return self

    def step2_pca(self, max_components=50):
        n = self.cfg["n_components"]
        self.Z = {}
        rows = []
        for i, r in enumerate(ROLES):
            pca_full = PCA(n_components=max_components, svd_solver="arpack", random_state=SEED).fit(self.X[r])
            ratio = pca_full.explained_variance_ratio_
            self.Z[r] = PCA(n_components=n, svd_solver="arpack", random_state=SEED).fit_transform(self.X[r])
            rows.append({"speaker": r, "components kept": n, "variance kept (%)": ratio[:n].sum() * 100,
                         f"variance with {max_components} (%)": ratio.sum() * 100})
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
            comps = range(1, max_components + 1)
            a1.plot(comps, ratio * 100, marker="o", ms=3, color=ROLE_COLORS[r])
            a1.set_title("Variance explained per component"); a1.set_ylabel("%")
            a2.plot(comps, np.cumsum(ratio) * 100, marker="o", ms=3, color=ROLE_COLORS[r])
            a2.set_title("Cumulative variance explained"); a2.set_ylabel("%")
            for a in (a1, a2):
                a.axvline(n, color="red", ls="--", label=f"kept: {n} components")
                a.set_xlabel("Principal component"); a.legend(); a.grid(True)
            fig.suptitle(f"{self.cfg['title']}: PCA Scree Plot, {r.capitalize()}", fontsize=14, color=ROLE_COLORS[r])
            fig.tight_layout()
            self._save(fig, "step2_pca", f"2{'ab'[i]}_{r}_scree.png", f"Scree plot, {r}")
        self.pca_table = pd.DataFrame(rows)
        self.tables["step2 PCA"] = (self.pca_table, False)
        self.log += ["## Step 2: Decision: number of PCA components", "",
                     f"**Decision: {n} components** for both speakers (k-means runs on these, not on the full TF-IDF).", "",
                     md_table(self.pca_table, 1), "",
                     "The scree curves have no sharp elbow, so this is a convenience cut. Check that the step 5 result holds "
                     "with more components before relying on it.", "",
                     "Figures: " + ", ".join(f"`step2_pca/{p.name}`" for p, _ in self.figures_for("step2_pca")), ""]
        return self

    def step3_choose_k(self):
        self.tuning, self.k, self.k_auto, fits = {}, {}, {}, {}
        for r in ROLES:
            rows = []
            fits[r] = {}
            for k in K_RANGE:
                km = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit(self.Z[r])
                fits[r][k] = km
                raw_sil = silhouette_score(self.X[r], km.labels_, metric="cosine")
                rows.append({"k": k, "silhouette (PCA)": silhouette_score(self.Z[r], km.labels_),
                             "WCSS (PCA)": km.inertia_, "silhouette (full TF-IDF, cosine)": raw_sil})
            self.tuning[r] = pd.DataFrame(rows)
            t = self.tuning[r][self.tuning[r]["k"] >= MIN_K]
            best = t["silhouette (PCA)"].round(3).max()
            self.k_rule = getattr(self, "k_rule", {})
            self.k_rule[r] = int(t.loc[t["silhouette (PCA)"].round(3) == best, "k"].min())
            override = self.cfg.get("k_override", {}).get(r)
            self.k_auto[r] = override is not None      # True = k was overridden by hand
            self.k[r] = override if override is not None else self.k_rule[r]
        self._fits = fits

        letter = iter("abcdefgh")
        for r in ROLES:
            t = self.tuning[r]
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
            a1.plot(t["k"], t["silhouette (PCA)"], marker="o", color=ROLE_COLORS[r])
            a1.set_title("Average silhouette score (higher = better separated)"); a1.set_ylabel("Silhouette")
            a2.plot(t["k"], t["WCSS (PCA)"], marker="o", color=ROLE_COLORS[r])
            a2.set_title("WCSS (look for the elbow)"); a2.set_ylabel("Within-cluster sum of squares")
            for a in (a1, a2):
                a.axvline(self.k[r], color="red", ls="--", label=f"chosen k = {self.k[r]}" + (" (override)" if self.k_auto[r] else ""))
                a.set_xlabel("Number of clusters (k)"); a.set_xticks(list(K_RANGE)); a.legend(); a.grid(True)
            fig.suptitle(f"{self.cfg['title']}: Choosing k, {r.capitalize()}", fontsize=14, color=ROLE_COLORS[r])
            fig.tight_layout()
            self._save(fig, "step3_choose_k", f"3{next(letter)}_{r}_silhouette_wcss.png", f"Silhouette and WCSS vs. k, {r}")

            n_cols = 4
            n_rows = int(np.ceil(len(K_GRID) / n_cols))
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3.6 * n_rows), sharex=True, sharey=True)
            for ax, k in zip(axes.ravel(), K_GRID):
                km = fits[r][k]
                ax.scatter(self.Z[r][:, 0], self.Z[r][:, 1], c=km.labels_, cmap="tab20", s=4, alpha=0.6)
                ax.scatter(km.cluster_centers_[:, 0], km.cluster_centers_[:, 1], s=70, marker="X", c="red")
                sil = t.set_index("k").loc[k, "silhouette (PCA)"]
                chosen = k == self.k[r]
                ax.set_title(f"k = {k}  (silhouette {sil:.3f})" + ("  ← chosen" if chosen else ""),
                             fontsize=11, color="red" if chosen else "black")
                if chosen:
                    for sp in ax.spines.values():
                        sp.set_edgecolor("red"); sp.set_linewidth(2.5)
                ax.set_xticks([]); ax.set_yticks([])
            for ax in axes.ravel()[len(K_GRID):]:
                ax.axis("off")
            fig.suptitle(f"{self.cfg['title']}: k-Means Clusters for k = {K_GRID[0]} to {K_GRID[-1]}, "
                         f"{r.capitalize()} (PC1 vs. PC2)", fontsize=15, color=ROLE_COLORS[r])
            fig.supxlabel("Principal component 1"); fig.supylabel("Principal component 2")
            fig.tight_layout()
            self._save(fig, "step3_choose_k", f"3{next(letter)}_{r}_clusters_k{K_GRID[0]}-{K_GRID[-1]}.png",
                       f"Clusters for each k, {r}")
            self.tables[f"step3 {r} tuning"] = (t, False)

        self.log += ["## Step 3: Decision: number of clusters (k), separately for each speaker", "",
                     f"k-selection rule: highest average silhouette (PCA) among k ≥ {MIN_K}; ties (to 3 decimals) go to the "
                     "smaller k. k = 2-3 are excluded because they only split one generic group from the rest, which is too "
                     "coarse to compare topics. Then check the clusters for that k in the step 3 scatter grid.", ""]
        for r in ROLES:
            t = self.tuning[r]
            best = t.loc[t["silhouette (PCA)"].idxmax()]
            if self.k_auto[r]:
                how = f"Manual override (the rule would choose k = {self.k_rule[r]})."
            else:
                how = "k-selection rule."
            self.log += [f"### {r.capitalize()}: **k = {self.k[r]}**" + (" (override)" if self.k_auto[r] else ""), "",
                         f"- Chosen by: {how}",
                         f"- Review note: {self.cfg.get('k_notes', {}).get(r, '(none yet: check the step 3 figures)')}",
                         f"- Highest silhouette overall: k = {int(best['k'])} ({best['silhouette (PCA)']:.3f}).",
                         f"- Without PCA the silhouette stays between {t['silhouette (full TF-IDF, cosine)'].min():.3f} and "
                         f"{t['silhouette (full TF-IDF, cosine)'].max():.3f}, which is why k-means runs on the PCA components.", "",
                         md_table(t), ""]
        self.log += ["Figures: " + ", ".join(f"`step3_choose_k/{p.name}`" for p, _ in self.figures_for("step3_choose_k")), ""]
        return self

    def step4_final_clusters(self):
        from yellowbrick.cluster import SilhouetteVisualizer
        self.labels, self.models, self.centroids, self.top_words, self.cluster_names, self.sil = {}, {}, {}, {}, {}, {}
        for r in ROLES:
            km = self._fits[r][self.k[r]]
            self.models[r], self.labels[r] = km, km.labels_
            k = self.k[r]
            self.centroids[r] = np.vstack([np.asarray(self.X[r][km.labels_ == c].mean(axis=0)).ravel() for c in range(k)])
            self.top_words[r] = [list(self.feature_names[self.centroids[r][c].argsort()[::-1][:10]]) for c in range(k)]
            names, used = {}, set()
            for c in range(k):
                top6 = set(self.top_words[r][c][:6])
                for kw, nm in self.cfg["name_rules"].get(r, []):
                    if kw in top6 and nm not in used:
                        names[c] = nm; used.add(nm); break
            self.cluster_names[r] = names
            self.docs[r]["cluster"] = km.labels_ + 1
            self.docs[r]["cluster_name"] = [self.name(r, c) for c in km.labels_]
            self.sil[r] = silhouette_samples(self.Z[r], km.labels_)

        letter = iter("abcdefgh")
        self.cluster_tables = {}
        for r in ROLES:
            k, lab, s = self.k[r], self.labels[r], self.sil[r]
            cmap = plt.get_cmap("tab20")
            # (a) PCA scatter with names
            fig, ax = plt.subplots(figsize=(10, 6))
            for c in range(k):
                pts = self.Z[r][lab == c]
                ax.scatter(pts[:, 0], pts[:, 1], s=8, alpha=0.7, color=cmap(c % 20),
                           label=f"{self.label(r, c)} ({len(pts)})")
            ax.scatter(self.models[r].cluster_centers_[:, 0], self.models[r].cluster_centers_[:, 1],
                       s=60, marker="X", c="red", edgecolors="white", linewidths=0.8, label="Centroids")
            ax.legend(title="Cluster (documents)", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9, markerscale=2)
            ax.set_xlabel("Principal component 1"); ax.set_ylabel("Principal component 2")
            ax.set_title(f"{self.cfg['title']}: Final Clusters, {r.capitalize()} (k = {k})", fontsize=14, color=ROLE_COLORS[r])
            fig.tight_layout()
            self._save(fig, "step4_final_clusters", f"4{next(letter)}_{r}_clusters.png", f"Final clusters, {r}")
            # (b) silhouette plot
            fig, ax = plt.subplots(figsize=(8, 5))
            viz = SilhouetteVisualizer(KMeans(n_clusters=k, random_state=SEED, n_init=10), colors="yellowbrick", ax=ax,
                                       force_model=True)
            viz.fit(self.Z[r]); viz.finalize()
            # yellowbrick numbers clusters from 0; relabel from 1 to match the other figures
            ticks = ax.get_yticks()
            tick_labels = [t.get_text() for t in ax.get_yticklabels()]
            ax.set_yticks(ticks, [str(int(t) + 1) if t.lstrip("-").isdigit() else t for t in tick_labels])
            ax.set_title(f"{self.cfg['title']}: Silhouette Plot, {r.capitalize()} (k = {k})", color=ROLE_COLORS[r])
            ax.set_ylabel("cluster")
            self._save(fig, "step4_final_clusters", f"4{next(letter)}_{r}_silhouette.png", f"Silhouette plot, {r}")
            # (c) top words per cluster
            n_cols = 4
            n_rows = int(np.ceil(k / n_cols))
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.3 * n_cols, 3 * n_rows), squeeze=False)
            for c, ax in enumerate(axes.ravel()):
                if c >= k:
                    ax.axis("off"); continue
                idx = self.centroids[r][c].argsort()[::-1][:8][::-1]
                ax.barh(self.feature_names[idx], self.centroids[r][c][idx], color=ROLE_COLORS[r])
                ax.set_title(f"{self.label(r, c)}\n({(lab == c).sum()} docs, silhouette {s[lab == c].mean():.2f})", fontsize=10)
                ax.tick_params(axis="x", labelsize=7); ax.spines[["top", "right"]].set_visible(False)
            fig.suptitle(f"{self.cfg['title']}: Top Words per Cluster, {r.capitalize()} (mean TF-IDF)",
                         fontsize=15, color=ROLE_COLORS[r])
            fig.tight_layout()
            self._save(fig, "step4_final_clusters", f"4{next(letter)}_{r}_top_words.png", f"Top words per cluster, {r}")

            rows = []
            for c in range(k):
                sc = s[lab == c]
                rows.append({"cluster": c + 1, "name": self.name(r, c), "docs": len(sc),
                             "mean silhouette": sc.mean(), "% negative": (sc < 0).mean() * 100,
                             "% border (0-0.1)": ((sc >= 0) & (sc < 0.1)).mean() * 100,
                             "top words": ", ".join(self.top_words[r][c][:6])})
            self.cluster_tables[r] = pd.DataFrame(rows)
            self.tables[f"step4 {r} clusters"] = (self.cluster_tables[r], False)
            self._write_labeling_sheet(r)
            self._cluster_wordclouds(r)

        self.log += ["## Step 4: Check and label the chosen clusters", "",
                     "Label each cluster from the evidence in `step4_final_clusters/LABELING_student.md` and "
                     "`LABELING_tutor.md` (top 20 words, distinctive words, representative and borderline documents). "
                     "Names shown in figures are proposals until they are replaced in `cluster_labels` in DATASETS. "
                     "A cluster with a low mean silhouette or many negative values is weak: consider a different k, "
                     "or report it as a catch-all.", ""]
        for r in ROLES:
            s = self.sil[r]
            self.log += [f"### {r.capitalize()} (k = {self.k[r]}): {(s < 0).mean():.1%} of documents negative, "
                         f"{((s >= 0) & (s < 0.1)).mean():.1%} on a border", "", md_table(self.cluster_tables[r], 2), ""]
        self.log += ["Figures: " + ", ".join(f"`step4_final_clusters/{p.name}`" for p, _ in self.figures_for("step4_final_clusters")), "",
                     "Word cloud per cluster: `step4_final_clusters/cluster_wordclouds/student/cluster_NN.png` and "
                     "`.../tutor/cluster_NN.png` (sized by mean TF-IDF; numbered like the clusters).", ""]
        return self

    # Step 5: compare tutor and student clusters
    def step5_compare(self, tutor_only_threshold=0.2):
        cos = cosine_similarity(self.centroids["tutor"], self.centroids["student"])
        jac = np.array([[len(set(t) & set(s)) / len(set(t) | set(s)) for s in self.top_words["student"]]
                        for t in self.top_words["tutor"]])
        t_idx = [self.label("tutor", c) for c in range(self.k["tutor"])]
        s_idx = [self.label("student", c) for c in range(self.k["student"])]
        self.cos_df = pd.DataFrame(cos, index=t_idx, columns=s_idx)
        jac_df = pd.DataFrame(jac, index=t_idx, columns=s_idx)
        best = cos.argmax(axis=1)
        self.match = pd.DataFrame({
            "tutor cluster": t_idx, "docs": np.bincount(self.labels["tutor"], minlength=self.k["tutor"]),
            "closest student cluster": [s_idx[j] for j in best], "cosine": cos.max(axis=1),
            "top-10 Jaccard": [jac[i, j] for i, j in enumerate(best)],
        }).sort_values("cosine").reset_index(drop=True)

        nmi_rows = []
        for r in ROLES:
            for col, disp in self.cfg["labels"]:
                y = self.docs[r][col].fillna("missing").astype(str)
                nmi_rows.append({"speaker": r, "label": disp, "NMI": normalized_mutual_info_score(y, self.labels[r])})
        self.nmi = pd.DataFrame(nmi_rows)
        label_names = [d for _, d in self.cfg["labels"]]

        # (a) NMI
        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        x, w = np.arange(len(label_names)), 0.36
        for i, r in enumerate(ROLES):
            vals = [self.nmi.query("speaker == @r and label == @l")["NMI"].item() for l in label_names]
            bars = ax.bar(x + (i - 0.5) * w, vals, w, color=ROLE_COLORS[r], label=f"{r.capitalize()} clusters")
            ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=11)
        ax.set_xticks(x, [l.replace(" (", "\n(") for l in label_names], fontsize=11)
        ax.set_ylabel("Alignment of clusters with label (NMI, 0 to 1)")
        ax.set_ylim(0, max(0.05, self.nmi["NMI"].max()) * 1.3)
        ax.set_title(f"{self.cfg['title']}: What Each Speaker's Clusters Align With", fontsize=13, loc="left")
        ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        self._save(fig, "step5_compare", "5a_nmi_by_speaker.png", "Cluster alignment with dataset labels (NMI)")

        # (b) closest student match per tutor cluster
        fig, ax = plt.subplots(figsize=(10, 0.45 * len(self.match) + 1.8))
        ax.barh(self.match["tutor cluster"], self.match["cosine"], color=ROLE_COLORS["tutor"])
        for y, (v, s) in enumerate(zip(self.match["cosine"], self.match["closest student cluster"])):
            ax.text(v + 0.01, y, f"{v:.2f}  ↔ {s}", va="center", fontsize=9, color="#444")
        ax.axvline(tutor_only_threshold, color="gray", ls=":", label=f"tutor-only threshold ({tutor_only_threshold})")
        ax.set_xlim(0, 1); ax.set_xlabel("Cosine similarity to closest student cluster (TF-IDF centroids)")
        ax.set_title(f"{self.cfg['title']}: Does Each Tutor Cluster Have a Student Counterpart?", fontsize=13, loc="left")
        ax.legend(loc="lower right", frameon=False); ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        self._save(fig, "step5_compare", "5b_tutor_closest_student.png", "Closest student cluster for each tutor cluster")

        # (c) full heatmap
        fig, ax = plt.subplots(figsize=(1.2 * len(s_idx) + 4, 0.55 * len(t_idx) + 2.5))
        im = ax.imshow(cos, cmap="Oranges", vmin=0, vmax=max(0.5, cos.max()))
        ax.set_xticks(range(len(s_idx)), s_idx, rotation=35, ha="right")
        ax.set_yticks(range(len(t_idx)), t_idx)
        for i in range(cos.shape[0]):
            for j in range(cos.shape[1]):
                ax.text(j, i, f"{cos[i, j]:.2f}", ha="center", va="center", fontsize=8)
        ax.set_xlabel("Student clusters"); ax.set_ylabel("Tutor clusters")
        ax.set_title(f"{self.cfg['title']}: Tutor vs. Student Cluster Similarity (cosine)")
        fig.colorbar(im, ax=ax, shrink=0.8)
        fig.tight_layout()
        self._save(fig, "step5_compare", "5c_similarity_heatmap.png", "Tutor x student cluster similarity matrix")

        # (d) summary = (a) + (b) side by side
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, max(6, 0.42 * len(self.match) + 2)),
                                     gridspec_kw={"width_ratios": [1, 1.4]})
        for i, r in enumerate(ROLES):
            vals = [self.nmi.query("speaker == @r and label == @l")["NMI"].item() for l in label_names]
            bars = a1.bar(x + (i - 0.5) * w, vals, w, color=ROLE_COLORS[r], label=f"{r.capitalize()} clusters")
            a1.bar_label(bars, fmt="%.2f", padding=3, fontsize=11)
        a1.set_xticks(x, [l.replace(" (", "\n(") for l in label_names], fontsize=11)
        a1.set_ylabel("Alignment of clusters with label (NMI)")
        a1.set_ylim(0, max(0.05, self.nmi["NMI"].max()) * 1.3)
        a1.set_title("Clusters line up with different things", fontsize=14, loc="left")
        a1.legend(frameon=False); a1.spines[["top", "right"]].set_visible(False)
        a2.barh(self.match["tutor cluster"], self.match["cosine"], color=ROLE_COLORS["tutor"])
        for y, (v, s) in enumerate(zip(self.match["cosine"], self.match["closest student cluster"])):
            a2.text(v + 0.01, y, f"{v:.2f}  ↔ {s}", va="center", fontsize=9, color="#444")
        a2.set_xlim(0, 1); a2.set_xlabel("Cosine similarity to closest student cluster")
        a2.set_title("How close is each tutor topic to a student topic?", fontsize=14, loc="left")
        a2.spines[["top", "right"]].set_visible(False)
        fig.suptitle(f"{self.cfg['title']}: k-Means Result (student k = {self.k['student']}, tutor k = {self.k['tutor']})",
                     fontsize=15, x=0.01, ha="left")
        fig.tight_layout()
        self._save(fig, "step5_compare", "5d_summary.png", "Summary figure: (a) and (b) side by side")

        self.tables["step5 NMI"] = (self.nmi, False)
        self.tables["step5 tutor-student match"] = (self.match, False)
        self.tables["step5 cosine matrix"] = (self.cos_df, True)
        self.tables["step5 jaccard matrix"] = (jac_df, True)

        tutor_only = self.match[self.match["cosine"] < tutor_only_threshold]
        piv = self.nmi.pivot(index="label", columns="speaker", values="NMI").reset_index()
        self.log += ["## Step 5: Compare tutor and student clusters", "",
                     "### What each speaker's clusters align with (NMI: 0 = unrelated, 1 = identical)", "",
                     md_table(piv), "",
                     "### Closest student cluster for each tutor cluster", "",
                     md_table(self.match), "",
                     f"Tutor clusters with cosine < {tutor_only_threshold} to every student cluster (candidate tutor-only topics, H1): "
                     + (", ".join(tutor_only["tutor cluster"]) if len(tutor_only) else "none") + ".", "",
                     "Figures: " + ", ".join(f"`step5_compare/{p.name}`" for p, _ in self.figures_for("step5_compare")), ""]
        return self

    def export(self):
        cols = ["conversation_id", "role", "cluster", "cluster_name"] + [c for c, _ in self.cfg["labels"]] + ["text"]
        sheets = {"step0 sizes": (self.size_table, False)}
        sheets.update(self.tables)
        for r in ROLES:
            frame = self.docs[r][cols].copy()
            frame["text"] = frame["text"].str.slice(0, 32000)   # Excel cell limit
            sheets[f"{r} assignments"] = (frame, False)
        save_excel(self.out / "kMeans_Results.xlsx", sheets)
        write_bytes_safely(self.out / "DECISIONS.md", "\n".join(self.log).encode("utf-8"))
        print(f"[{self.key}] wrote {self.out / 'DECISIONS.md'} and kMeans_Results.xlsx; "
              f"{len(self.figures)} figures in {self.out}")
        return self

    def run_all(self):
        return (self.load().step1_data().embed().step2_pca().step3_choose_k()
                .step4_final_clusters().step5_compare().export())


# Cross-dataset summary (results/SUMMARY.md), written when both datasets are run
def write_summary(runs):
    out = RESULTS
    fig, axes = plt.subplots(1, len(runs), figsize=(7.5 * len(runs), 5.5), squeeze=False)
    lines = ["# k-Means Summary: Education Dialogue vs. StudyChat", "",
             "Same pipeline on both datasets (`kmeans_pipeline.py`). Details and figures: `results/<dataset>/kmeans/DECISIONS.md`.", "",
             "| | " + " | ".join(r.cfg["title"] for r in runs) + " |", "|---|" + "---|" * len(runs)]
    def row(name, fn):
        lines.append(f"| {name} | " + " | ".join(fn(r) for r in runs) + " |")
    row("Conversations", lambda r: str(r.data["conversation_id"].nunique()))
    row("Median words per student doc (raw)", lambda r: str(int(r.size_table.set_index("speaker").loc["student", "median words (raw)"])))
    row("Median words per tutor doc (raw)", lambda r: str(int(r.size_table.set_index("speaker").loc["tutor", "median words (raw)"])))
    row("PCA variance kept, student / tutor", lambda r: " / ".join(f"{v:.1f}%" for v in r.pca_table["variance kept (%)"]))
    row("Chosen k, student / tutor", lambda r: " / ".join(f"{r.k[x]}{' (override)' if r.k_auto[x] else ''}" for x in ROLES))
    row("Silhouette at chosen k, student / tutor",
        lambda r: " / ".join(f"{r.sil[x].mean():.3f}" for x in ROLES))
    for i, lbl in enumerate(["student-side label", "content label"]):
        row(f"NMI with {lbl}, student / tutor clusters", lambda r, i=i: (
            f"{r.cfg['labels'][i][1]}: " + " / ".join(
                f"{r.nmi.query('speaker == @x and label == @l')['NMI'].item():.2f}" for x in ROLES for l in [r.cfg['labels'][i][1]])))
    row("Max tutor→student cosine", lambda r: f"{r.match['cosine'].max():.2f}")
    row("Tutor clusters with cosine < 0.2", lambda r: str(int((r.match['cosine'] < 0.2).sum())))

    for ax, r in zip(axes[0], runs):
        names = [d for _, d in r.cfg["labels"]]
        x, w = np.arange(len(names)), 0.36
        for i, role in enumerate(ROLES):
            vals = [r.nmi.query("speaker == @role and label == @l")["NMI"].item() for l in names]
            bars = ax.bar(x + (i - 0.5) * w, vals, w, color=ROLE_COLORS[role], label=f"{role.capitalize()} clusters")
            ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set_xticks(x, [l.replace(" (", "\n(") for l in names])
        ax.set_title(r.cfg["title"], fontsize=14, loc="left")
        ax.set_ylabel("NMI"); ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    ymax = max(r.nmi["NMI"].max() for r in runs) * 1.3
    for ax in axes[0]:
        ax.set_ylim(0, ymax)
    fig.suptitle("What student and tutor clusters align with, by dataset", fontsize=15, x=0.01, ha="left")
    fig.tight_layout()
    save_fig(fig, out / "summary_nmi_by_dataset.png")
    plt.close(fig)
    lines += ["", "Figure: `results/summary_nmi_by_dataset.png`", ""]
    write_bytes_safely(out / "SUMMARY.md", "\n".join(lines).encode("utf-8"))
    print(f"wrote {out / 'SUMMARY.md'}")


if __name__ == "__main__":
    targets = sys.argv[1:] or ["all"]
    if targets == ["all"]:
        targets = list(DATASETS)
    runs = [KMeansRun(t).run_all() for t in targets]
    if len(runs) > 1:
        write_summary(runs)
