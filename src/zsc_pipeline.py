"""Zero-shot classification (ZSC) of student and tutor documents with the BERTopic topic names as labels.

The documents are the same as for k-means, LDA and BERTopic. The candidate labels are the joint BERTopic topics
(fit on student and tutor documents together), so one label set is shared by both speakers and each label's
student share can be compared directly with BERTopic's (H1). The label is the reviewed topic name ("final name"
if non-empty, else "draft name") from annotations/<dataset>/topic_names.csv; the label description is the
topic's top words. Dataset label columns (learning preference, lesson topic, assignment, dialogue act) are never
used.

Two ZSC methods:
  * embedding (default): latent embedding similarity. Each document and each "label. description" are embedded
    with all-MiniLM-L6-v2 (the same cached document embeddings BERTopic uses, documents split into 200-word
    chunks); the label with the highest cosine similarity wins.
  * nli: natural language inference. Each document is the premise; each label becomes a hypothesis via
    NLI_TEMPLATE ("This text is about {}."); the label with the highest entailment probability wins.
    Model NLI_MODEL (downloaded on first use, about 1.6 GB). Reads only the first NLI_MAX_WORDS (300) words of a
    document.
Embedding ZSC uses the same MiniLM document embeddings BERTopic clustered, so its results largely reproduce
BERTopic's grouping; NLI (a different model) and the hand codes are the independent checks.

Stages, in order:
    1. python src/zsc_pipeline.py sample <dataset|all>
           draw a random sample per speaker into CODING_<role>.xlsx (never overwrites an existing sheet)
    2. python src/coding_app.py
           code the sample by hand: one label (or NONE) per document, without seeing ZSC predictions
    3. python src/zsc_pipeline.py export-codes <dataset|all>
           copy the coded rows to annotations/<dataset>/hand_codes_<role>.csv
    4. python src/zsc_pipeline.py classify <dataset|all> [embedding|nli] [--coded-only]
    5. python src/zsc_pipeline.py evaluate <dataset|all> [embedding|nli] [--codes=blind]
           Cohen's kappa and F1 against the hand codes; --codes=blind uses hand_codes_<role>_blind.csv (the codes
           before post-hoc review) and adds a _blind suffix to the outputs

Inputs:
    annotations/<dataset>/topic_names.csv          topic names and top words (the labels)
    annotations/<dataset>/hand_codes_<role>.csv    hand codes: doc_id, human_label, notes
    annotations/<dataset>/hand_codes_<role>_blind.csv   codes before review (only for revised sheets)

Outputs: results/<dataset>/zsc/
    CODING_<role>.xlsx                         hand-coding sheet (ZSC predictions are not shown, to avoid bias)
    <method>/predictions_<role>.csv            predicted label, score, margin to 2nd label, score per label
    <method>/run_info_<role>.json              settings and label texts of the run
    <method>/label_distribution.png            share of documents per label, student and tutor
    <method>/TOP_DOCS_<role>.md                highest-scoring documents per label, to check the labels read right
    <method>/speaker_share.csv, SPEAKER_SHARE.md   student share per label (H1), next to BERTopic's share
    <method>/EVALUATION_<role>.md, confusion_<role>.png   agreement with the hand codes
    ITERATIONS.csv                             one row per evaluation: labels used, codes, kappa, macro F1, accuracy
"""

import hashlib
import json
import sys
import time

import matplotlib
if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as cm
from common import DATASETS, OUT, ROLE_COLORS, ROLES, SEED, md_table, save_excel, save_fig, write_bytes_safely

METHODS = ["embedding", "nli"]
N_CODE = 100            # documents per speaker per dataset in the coding sample (the project asks for >= 100 in total)
MIN_LABELS = 3          # label sets smaller than this are skipped (not a usable set)
NLI_MODEL = "facebook/bart-large-mnli"
NLI_TEMPLATE = "This text is about {}."
NLI_MAX_WORDS = 300
NLI_BATCH = 96          # premise-hypothesis pairs scored together: all of a document's labels in one pass (speed only)
CHECKPOINT_EVERY = 100  # NLI progress saved every this many documents
CODE_EXCERPT = 3000     # characters of each document shown in the coding sheet

# Hand codes used by evaluate: revised (default, hand_codes_<role>.csv) or blind (hand_codes_<role>_blind.csv).
CODES = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--codes=")), "revised")
if CODES not in ("revised", "blind"):
    sys.exit(f"--codes must be revised or blind, not {CODES}")


def name_file(dataset):
    return cm.ANNOTATIONS / dataset / "topic_names.csv"


def codes_file(dataset, role, blind=False):
    return cm.ANNOTATIONS / dataset / f"hand_codes_{role}{'_blind' if blind else ''}.csv"


def _from_bertopic_joint(dataset):
    """Label per topic ("final name" if non-empty, else "draft name") and its description (the top words)."""
    t = pd.read_csv(name_file(dataset))
    names = t["draft name"].astype(str).str.strip()
    final = t["final name"].fillna("").astype(str).str.strip()
    names = final.where(final != "", names)
    if names.str.lower().duplicated().any():
        sys.exit(f"{dataset}: duplicate topic names in {name_file(dataset)}: "
                 f"{sorted(set(names[names.str.lower().duplicated(keep=False)]))}; rename them first")
    return list(names), dict(zip(names, "Top words: " + t["top words"].astype(str)))


def zsc_dir(key):
    return OUT / key / "zsc"


# Candidate labels and their descriptions, {(dataset, role): ...}; the same set for both speakers.
LABELS, DESCRIPTIONS = {}, {}
for _d in DATASETS:
    _names, _desc = _from_bertopic_joint(_d)
    for _r in ROLES:
        LABELS[(_d, _r)], DESCRIPTIONS[(_d, _r)] = _names, _desc


def label_texts(key, role):
    """Text embedded for each label: 'label. description' (or just the label)."""
    desc = DESCRIPTIONS.get((key, role), {})
    return [f"{l}. {desc[l]}" if desc.get(l) else l for l in LABELS[(key, role)]]


def label_hash(key, role):
    return hashlib.sha1("\n".join(label_texts(key, role)).encode()).hexdigest()[:8]


def usable(key, role):
    labels = LABELS.get((key, role), [])
    if len(labels) < MIN_LABELS:
        print(f"[{key}/zsc] {role}: skipped, only {len(labels)} label(s) in LABELS (need >= {MIN_LABELS}): "
              f"{labels}", flush=True)
        return False
    return True


def sample(corpus):
    """Write a random coding sample per speaker to CODING_<role>.xlsx."""
    out = zsc_dir(corpus.key)
    texts = pd.Series(cm.embed_text(corpus), index=corpus.data.index)
    rng = np.random.default_rng(SEED)
    for r in ROLES:
        path = out / f"CODING_{r}.xlsx"
        if path.exists():
            print(f"[{corpus.key}/zsc] {path.name} exists; not overwritten (delete it to draw a new sample)", flush=True)
            continue
        idx = np.where(corpus.role == r)[0]
        pick = np.sort(rng.choice(idx, size=min(N_CODE, len(idx)), replace=False))
        D = corpus.data.iloc[pick]
        code = pd.DataFrame({"doc_id": D["doc_id"].values, "conversation_id": D["conversation_id"].values,
                             "text": [t[:CODE_EXCERPT] + (" [...]" if len(t) > CODE_EXCERPT else "")
                                      for t in texts.iloc[pick]],
                             "human_label": "", "notes": ""})
        labels = pd.DataFrame({"label": LABELS[(corpus.key, r)],
                               "description": [DESCRIPTIONS.get((corpus.key, r), {}).get(l, "")
                                               for l in LABELS[(corpus.key, r)]]})
        howto = pd.DataFrame({"instructions": [
            f"Random sample of {len(code)} {r} documents (seed {SEED}). Code each one before looking at ZSC output.",
            "Put exactly one label from the 'labels' tab in human_label (copy it exactly).",
            "If no label fits, write NONE; these rows count against ZSC and show where the label set has gaps.",
            "If a label is renamed later, rename it here too (evaluate warns about codes that match no label).",
            f"Text: code removed, repeated template lines removed, first {CODE_EXCERPT} characters."]})
        save_excel(path, {"code": (code, False), "labels": (labels, False), "how_to": (howto, False)})
        print(f"[{corpus.key}/zsc] wrote {path} ({len(code)} documents)", flush=True)


def export_codes(key):
    """Copy the coded rows of CODING_<role>.xlsx to annotations/<dataset>/hand_codes_<role>.csv."""
    for r in ROLES:
        src = zsc_dir(key) / f"CODING_{r}.xlsx"
        if not src.exists():
            print(f"[{key}/zsc] {src.name} not found; skipped", flush=True)
            continue
        codes = pd.read_excel(src, sheet_name="code", dtype={"doc_id": str}, keep_default_na=False)
        codes["human_label"] = codes["human_label"].astype(str).str.strip()
        codes = codes.loc[codes["human_label"] != "", ["doc_id", "human_label", "notes"]]
        dest = codes_file(key, r)
        write_bytes_safely(dest, codes.to_csv(index=False).encode())
        print(f"[{key}/zsc] wrote {dest} ({len(codes)} coded documents)", flush=True)


def read_codes(key, role, blind=False):
    """Hand codes as a DataFrame (doc_id, human_label, notes), or None if the file does not exist."""
    path = codes_file(key, role, blind)
    if not path.exists():
        return None
    codes = pd.read_csv(path, dtype={"doc_id": str}, keep_default_na=False)   # keeps the label "NONE" and empty notes
    codes["human_label"] = codes["human_label"].astype(str).str.strip()
    return codes[codes["human_label"] != ""]


def scores_embedding(corpus, role, rows):
    L = cm.encode(label_texts(corpus.key, role))
    return corpus.emb[role][rows] @ L.T            # cosine (both unit length)


_NLI = None


def nli_labels(key, role):
    """NLI hypotheses use the label name only ("This text is about {name}."). The top-words description is for
    the embedding method; inside an NLI hypothesis it turns entailment into keyword matching."""
    return list(LABELS[(key, role)])


def _checkpoint(corpus, role, rows):
    """Checkpoint file and a key that changes whenever the labels, template, model or document rows change."""
    key = hashlib.sha1("\n".join(nli_labels(corpus.key, role) + [NLI_TEMPLATE, NLI_MODEL, str(NLI_MAX_WORDS)]
                                 + [str(r) for r in rows]).encode()).hexdigest()[:12]
    return zsc_dir(corpus.key) / "nli" / f"checkpoint_{role}.npz", key


def scores_nli(corpus, role, rows):
    """Entailment score per document and label. Progress is saved every CHECKPOINT_EVERY documents to
    nli/checkpoint_<role>.npz; a re-run with the same labels and documents resumes from it."""
    import io
    global _NLI
    if _NLI is None:
        import torch
        from transformers import pipeline
        dev = "mps" if torch.backends.mps.is_available() else -1
        _NLI = pipeline("zero-shot-classification", model=NLI_MODEL, device=dev)
    texts = np.array(cm.embed_text(corpus), dtype=object)[corpus.role == role][rows]
    texts = [" ".join(t.split()[:NLI_MAX_WORDS]) for t in texts]
    labels = nli_labels(corpus.key, role)
    S, start = np.zeros((len(texts), len(labels))), 0
    path, key = _checkpoint(corpus, role, rows)
    if path.exists():
        z = np.load(path, allow_pickle=False)
        if str(z["key"]) == key:
            S, start = z["S"], int(z["done"])
            print(f"[{corpus.key}/zsc/nli] {role}: resuming from checkpoint at {start}/{len(texts)}", flush=True)
        else:
            print(f"[{corpus.key}/zsc/nli] {role}: checkpoint is for other labels/documents; starting over", flush=True)

    def save(done):
        buf = io.BytesIO()
        np.savez(buf, S=S, done=done, key=key, labels=np.array(labels))
        write_bytes_safely(path, buf.getvalue())

    t0 = time.time()
    for i in range(start, len(texts)):
        t = texts[i]
        if t.strip():   # empty after code removal: no label (classify marks it "(no text)")
            res = _NLI(t, candidate_labels=labels, hypothesis_template=NLI_TEMPLATE, multi_label=True,
                       batch_size=NLI_BATCH)
            S[i] = [dict(zip(res["labels"], res["scores"]))[l] for l in labels]
        if (i + 1) % CHECKPOINT_EVERY == 0 or i + 1 == len(texts):
            save(i + 1)
            print(f"[{corpus.key}/zsc/nli] {role}: {i + 1}/{len(texts)} ({time.time() - t0:.0f}s), checkpoint saved",
                  flush=True)
    return S   # independent entailment probability per label (multi_label=True), argmax = prediction


def coded_rows(corpus, role):
    codes = read_codes(corpus.key, role)
    if codes is None:
        sys.exit(f"{codes_file(corpus.key, role)} not found: run `python src/zsc_pipeline.py export-codes "
                 f"{corpus.key}` first")
    ids = set(codes["doc_id"].astype(str))
    return np.where(corpus.docs[role]["doc_id"].astype(str).isin(ids).values)[0]


def classify(corpus, method, coded_only=False):
    out = zsc_dir(corpus.key) / method
    dist, counts = {}, {}
    for r in ROLES:
        if not usable(corpus.key, r):
            continue
        D = corpus.docs[r]
        rows = coded_rows(corpus, r) if coded_only else np.arange(len(D))
        S = (scores_embedding if method == "embedding" else scores_nli)(corpus, r, rows)
        labels = LABELS[(corpus.key, r)]
        order = np.argsort(-S, axis=1)
        pred = pd.DataFrame({"doc_id": D["doc_id"].values[rows], "conversation_id": D["conversation_id"].values[rows],
                             "predicted": [labels[i] for i in order[:, 0]],
                             "score": S[np.arange(len(S)), order[:, 0]].round(4),
                             "margin": (S[np.arange(len(S)), order[:, 0]] - S[np.arange(len(S)), order[:, 1]]).round(4),
                             "label_set": label_hash(corpus.key, r), "coded_only": coded_only})
        for j, l in enumerate(labels):
            pred[f"score: {l}"] = S[:, j].round(4)
        # documents with no text after code removal (pasted code only) get no label rather than an arbitrary one
        texts = np.array(cm.embed_text(corpus), dtype=object)[corpus.role == r][rows]
        empty = np.array([not str(t).strip() for t in texts])
        if empty.any():
            pred.loc[empty, ["predicted", "score", "margin"]] = ["(no text)", np.nan, np.nan]
            print(f"[{corpus.key}/zsc/{method}] {r}: {empty.sum()} document(s) with no text after code removal "
                  "marked (no text)", flush=True)
        write_bytes_safely(out / f"predictions_{r}.csv", pred.to_csv(index=False).encode())
        info = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "dataset": corpus.key, "role": r, "method": method,
                "n_documents": int(len(pred)), "coded_only": coded_only, "label_set": label_hash(corpus.key, r),
                "label_texts_used": (nli_labels(corpus.key, r) if method == "nli" else label_texts(corpus.key, r)),
                "embed_model": cm.EMBED_MODEL}
        nf = name_file(corpus.key)
        info["name_file"] = str(nf.relative_to(cm.ANNOTATIONS.parent))
        info["name_file_sha256"] = hashlib.sha256(nf.read_bytes()).hexdigest()
        if method == "nli":
            info.update(nli_model=NLI_MODEL, nli_template=NLI_TEMPLATE, nli_max_words=NLI_MAX_WORDS,
                        nli_batch=NLI_BATCH, multi_label=True)
        write_bytes_safely(out / f"run_info_{r}.json", json.dumps(info, indent=1, ensure_ascii=False).encode())
        dist[r] = pred["predicted"].value_counts(normalize=True).reindex(labels, fill_value=0)
        counts[r] = pred["predicted"].value_counts().reindex(labels, fill_value=0)

        lines = [f"# {corpus.title} ZSC ({method}), {r}: highest-scoring documents per label", "",
                 f"Label set {label_hash(corpus.key, r)}. Check that each label picks up the intended documents; "
                 "if not, reword its final name in annotations/<dataset>/topic_names.csv.", ""]
        for j, l in enumerate(labels):
            hits = np.where(order[:, 0] == j)[0]
            lines += [f"## {l}  ({len(hits)} documents, {len(hits) / len(S):.1%})", "",
                      f"Label text: `{label_texts(corpus.key, r)[j]}`", ""]
            for i in hits[np.argsort(-S[hits, j])][:5]:
                lines.append(f"- `{D['conversation_id'].values[rows][i]}` ({S[i, j]:.3f}, margin {pred['margin'][i]:.3f}): "
                             f"{cm.excerpt(D['text'].values[rows][i])}")
            lines.append("")
        write_bytes_safely(out / f"TOP_DOCS_{r}.md", "\n".join(lines).encode("utf-8"))
        print(f"[{corpus.key}/zsc/{method}] {r}: {len(pred)} documents classified with "
              f"{len(labels)} labels (set {label_hash(corpus.key, r)})", flush=True)

    if dist:
        fig, axes = plt.subplots(1, len(dist), figsize=(7 * len(dist), 0.35 * max(len(v) for v in dist.values()) + 2))
        for ax, (r, v) in zip(np.atleast_1d(axes), dist.items()):
            v = v.iloc[::-1]
            ax.barh(v.index, v.values * 100, color=ROLE_COLORS[r])
            ax.set_xlabel("% of documents"); ax.set_title(r.capitalize(), color=ROLE_COLORS[r], fontsize=13)
            ax.tick_params(axis="y", labelsize=9)
        fig.suptitle(f"{corpus.title}: ZSC ({method}) predicted labels"
                     + (" (coded sample only)" if coded_only else ""), fontsize=14)
        fig.tight_layout()
        save_fig(fig, out / "label_distribution.png")

    # Shared label set: the same labels on both speakers, so each label's student share tests H1 directly, with
    # the same cut-offs as the topic models (< 10% student = tutor-only, > 90% = student-only). Compared with
    # BERTopic's own student share for the same topic.
    if set(counts) == set(ROLES) and not coded_only:
        # BERTopic's own share per topic, joined on the label names actually used (same rule as _from_bertopic_joint)
        bt = pd.read_csv(name_file(corpus.key))
        bt["draft name"] = _from_bertopic_joint(corpus.key)[0]
        share = pd.DataFrame({"label": LABELS[(corpus.key, "student")],
                              "student docs": counts["student"].values, "tutor docs": counts["tutor"].values})
        share["docs"] = share["student docs"] + share["tutor docs"]
        share["student share %"] = (100 * share["student docs"] / share["docs"].where(share["docs"] > 0)).round(1)
        share = share.merge(bt[["draft name", "topic", "student share %", "documents"]]
                            .rename(columns={"draft name": "label", "student share %": "BERTopic student share %",
                                             "documents": "BERTopic docs"}), on="label", how="left")
        share = share.sort_values("student share %")
        write_bytes_safely(out / "speaker_share.csv", share.to_csv(index=False).encode())
        used = share[share["docs"] > 0]
        tut, stu = used[used["student share %"] < 10], used[used["student share %"] > 90]
        lines = [f"# {corpus.title} ZSC ({method}): student share per shared label (H1)", "",
                 f"Shared label set: {len(share)} BERTopic joint topics; {len(used)} received at least one document.",
                 f"Tutor-only labels (< 10% student): **{len(tut)}**. Student-only labels (> 90% student): "
                 f"**{len(stu)}**. 50% = used equally (both speakers have the same number of documents).", "",
                 md_table(share, 1)]
        write_bytes_safely(out / "SPEAKER_SHARE.md", "\n".join(lines).encode("utf-8"))
        print(f"[{corpus.key}/zsc/{method}] shared labels: {len(used)} used; tutor-only {len(tut)}, "
              f"student-only {len(stu)}", flush=True)


def evaluate(key, method):
    """Agreement of the ZSC predictions with the hand codes (revised, or blind with --codes=blind)."""
    from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                                 cohen_kappa_score, f1_score)
    out = zsc_dir(key)
    blind = CODES == "blind"
    sfx = "_blind" if blind else ""
    rows = []
    for r in ROLES:
        if not usable(key, r):
            continue
        cpath, ppath = codes_file(key, r, blind), out / method / f"predictions_{r}.csv"
        if blind and not cpath.exists():
            print(f"[{key}/zsc/{method}] {r}: no {cpath.name} (these codes were not revised); skipped", flush=True)
            continue
        if not cpath.exists() or not ppath.exists():
            print(f"[{key}/zsc/{method}] {r}: need {cpath.name} and {method}/{ppath.name}; skipped", flush=True)
            continue
        codes = read_codes(key, r, blind)
        if codes.empty:
            print(f"[{key}/zsc/{method}] {r}: no coded documents in {cpath.name}; skipped", flush=True)
            continue
        pred = pd.read_csv(ppath, dtype={"doc_id": str, "label_set": str})  # "30e71283" would parse as a float
        if pred["label_set"].iloc[0] != label_hash(key, r):
            sys.exit(f"{ppath} was made with a different label set; re-run classify {key} {method} first")
        labels = LABELS[(key, r)]
        unknown = sorted(set(codes["human_label"]) - set(labels) - {"NONE"})
        m = codes.merge(pred[["doc_id", "predicted", "score", "margin"]], on="doc_id", how="inner")
        y, p = m["human_label"], m["predicted"]
        cats = labels + (["NONE"] if (y == "NONE").any() else []) + unknown
        res = {"time": time.strftime("%Y-%m-%d %H:%M"), "dataset": key, "role": r, "method": method,
               "label_set": label_hash(key, r), "codes": CODES, "n_coded": len(m),
               "cohen_kappa": cohen_kappa_score(y, p),
               # macro F1 over labels that occur in the codes or predictions (NONE included): averaging over all
               # candidate labels would count every label absent from a 25-document sample as F1 = 0 (ED has 85)
               "macro_f1": f1_score(y, p, labels=sorted(set(y) | set(p)), average="macro", zero_division=0),
               "weighted_f1": f1_score(y, p, labels=sorted(set(y) | set(p)), average="weighted", zero_division=0),
               "accuracy": accuracy_score(y, p), "labels": " | ".join(label_texts(key, r))}
        rows.append(res)
        report = pd.DataFrame(classification_report(y, p, labels=labels, zero_division=0, output_dict=True)).T
        fig, ax = plt.subplots(figsize=(0.55 * len(cats) + 4, 0.5 * len(cats) + 3))
        ConfusionMatrixDisplay.from_predictions(y, p, labels=cats, ax=ax, colorbar=False, cmap="Blues",
                                                xticks_rotation=60)
        ax.set_xlabel("ZSC prediction"); ax.set_ylabel("Hand code")
        ax.set_title(f"{DATASETS[key]['title']} ZSC ({method}), {r}: κ = {res['cohen_kappa']:.2f}, "
                     f"macro F1 = {res['macro_f1']:.2f} (n = {len(m)})")
        fig.tight_layout()
        save_fig(fig, out / method / f"confusion_{r}{sfx}.png")
        miss = m[m["human_label"] != m["predicted"]].sort_values("score", ascending=False)
        lines = [f"# {DATASETS[key]['title']} ZSC ({method}) vs. hand codes ({CODES}), {r}", "",
                 f"Label set {res['label_set']}, {len(m)} coded documents ({cpath.name}).", "",
                 f"- Cohen's kappa: **{res['cohen_kappa']:.3f}**", f"- Macro F1: **{res['macro_f1']:.3f}**",
                 f"- Weighted F1: {res['weighted_f1']:.3f}", f"- Accuracy: {res['accuracy']:.3f}",
                 f"- Coded NONE (no label fits): {(y == 'NONE').sum()}", ""]
        if unknown:
            lines += [f"**Codes that match no current label** (renamed or typo?): {unknown}", ""]
        lines += ["## Per label", "", md_table(report.reset_index().rename(columns={"index": "label"}), 2), "",
                  "Figure: `confusion_" + r + sfx + ".png`", "",
                  "## Disagreements, most confident ZSC first (where to reword labels)", ""]
        for _, x in miss.head(25).iterrows():
            lines.append(f"- `{x['doc_id']}` hand code: **{x['human_label']}**, ZSC: **{x['predicted']}** "
                         f"(score {x['score']:.3f}, margin {x['margin']:.3f})")
        write_bytes_safely(out / method / f"EVALUATION_{r}{sfx}.md", "\n".join(lines).encode("utf-8"))
        print(f"[{key}/zsc/{method}] {r} ({CODES} codes): n = {len(m)}, kappa {res['cohen_kappa']:.3f}, "
              f"macro F1 {res['macro_f1']:.3f}, accuracy {res['accuracy']:.3f}", flush=True)
    if rows:
        path = out / "ITERATIONS.csv"
        old = pd.read_csv(path) if path.exists() else pd.DataFrame()
        write_bytes_safely(path, pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(index=False).encode())


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    stage, target = (args + [None, None])[:2]
    method = args[2] if len(args) > 2 else "embedding"
    if stage not in ("sample", "export-codes", "classify", "evaluate") or target is None or method not in METHODS:
        sys.exit(__doc__)
    datasets = list(DATASETS) if target == "all" else [target]
    for d in datasets:
        if stage == "evaluate":
            evaluate(d, method)
        elif stage == "export-codes":
            export_codes(d)
        elif stage == "sample":
            sample(cm.tm.Corpus(d))
        else:
            classify(cm.load(d), method, coded_only="--coded-only" in sys.argv)
