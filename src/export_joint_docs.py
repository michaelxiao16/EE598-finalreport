"""Save example documents for each joint BERTopic topic, as input for topic naming (label_topics.py).

The `final` stage of bertopic_pipeline.py fits the joint model (one BERTopic model on both speakers) but saves
only its topic words and student shares (joint_speaker_share.csv). This script refits it with the same setting
and seed and checks that every topic's document count and student share match the saved file before writing
anything, so the topics are the same ones used for H1 and as zero-shot classification labels.

    python src/export_joint_docs.py [education_dialogue|studychat|all]

Output: results/<dataset>/bertopic/joint_topic_docs.json
    [{topic, student share %, documents, words (top 10), docs: [{speaker, text}]}]
    docs = the 2 most probable student and 2 most probable tutor documents of the topic (fewer if a speaker
    has none), original wording, first 400 characters.
"""

import json
import sys

import numpy as np
import pandas as pd

import bertopic_pipeline as bp
import common as cm

N_WORDS, PER_SPEAKER, CHARS = 10, 2, 400


def run(key):
    corpus = cm.load(key)
    out = cm.OUT / key / bp.MODEL
    saved = pd.read_csv(out / "joint_speaker_share.csv").set_index("topic")
    T = pd.read_csv(out / "tune_metrics.csv")
    sj, _ = bp.setting_of(key, "joint", T)
    m, tj, probs = bp.fit_final(corpus, corpus.data["model_text"].tolist(), corpus.emb_all, sj)
    ids = bp.topic_ids(m)
    is_stu = np.asarray(corpus.role == "student")
    # same topic numbering as the pipeline: topic = model id + 1
    for t in ids:
        n, share = int((tj == t).sum()), round(100 * is_stu[tj == t].mean(), 1)
        row = saved.loc[t + 1]
        if n != int(row["documents"]) or abs(share - float(row["student share %"])) > 0.05:
            sys.exit(f"[{key}] refit differs from joint_speaker_share.csv at topic {t + 1}: "
                     f"{n} docs / {share}% vs {row['documents']} / {row['student share %']}%. Nothing written.")
    if len(ids) != len(saved):
        sys.exit(f"[{key}] refit has {len(ids)} topics, saved file {len(saved)}. Nothing written.")
    texts = np.array(cm.embed_text(corpus), dtype=object)
    word_idx = bp.topic_word_idx(m, corpus, N_WORDS)
    rows = []
    for t, idx in zip(ids, word_idx):
        docs = []
        for spk in ("student", "tutor"):
            mine = np.where((tj == t) & (np.asarray(corpus.role) == spk))[0]
            for i in mine[np.argsort(-probs[mine])][:PER_SPEAKER]:
                docs.append({"speaker": spk, "text": " ".join(str(texts[i]).split())[:CHARS]})
        row = saved.loc[t + 1]
        rows.append({"topic": t + 1, "student share %": float(row["student share %"]),
                     "documents": int(row["documents"]), "words": [str(w) for w in corpus.vocab[idx]],
                     "docs": docs})
    path = out / "joint_topic_docs.json"
    cm.write_bytes_safely(path, json.dumps(rows, ensure_ascii=False, indent=1).encode("utf-8"))
    print(f"[{key}] refit matches saved joint model ({len(ids)} topics); wrote {path}", flush=True)


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "all"
    for k in (list(cm.DATASETS) if target == "all" else [target]):
        run(k)
