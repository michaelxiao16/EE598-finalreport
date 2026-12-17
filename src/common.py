"""Shared setup for the BERTopic and zero-shot classification (ZSC) pipelines.

Reuses the k-means and topic-model pipelines so every model sees the same documents:
  * kmeans_pipeline.py      -> datasets, roles, colors, file-writing helpers, code detection
  * topic_models_pipeline.py -> Corpus: cached preprocessing + custom stopwords + one shared vocabulary

On top of those, this module adds cached sentence embeddings for each document, used by BERTopic and by
latent-embedding ZSC.

Long documents: all-MiniLM-L6-v2 reads at most 256 word pieces (~200 words) and silently cuts the rest.
StudyChat tutor documents have a median of ~2,100 words, so embedding the whole text would keep only the
opening. Each document is therefore split into ~CHUNK_WORDS-word chunks, each chunk is embedded, and the
document embedding is the mean of its chunk embeddings (then re-normalized).
Before chunking, code/data lines are replaced by one CODE token and (StudyChat) lines repeated word for word
across conversations are removed, the same cleaning the k-means / LDA text had.
"""

import numpy as np

import kmeans_pipeline as kp
import topic_models_pipeline as tm
from kmeans_pipeline import (DATASETS, ROLE_COLORS, ROLES, SEED, md_table, save_excel, save_fig,  # noqa: F401
                             write_bytes_safely)

OUT = kp.RESULTS
ANNOTATIONS = kp.ROOT / "annotations"
EMBED_MODEL = "all-MiniLM-L6-v2"
CHUNK_WORDS = 200


def embed_text(corpus):
    """Text given to the sentence encoder: original wording (not lemmatized), code -> CODE token,
    repeated template lines dropped (StudyChat). One string per row of corpus.data."""
    texts = corpus.data["text"].astype(str).tolist()
    n = DATASETS[corpus.key].get("drop_repeated_lines")
    if n:
        texts, _ = kp.drop_repeated_lines(texts, corpus.data["conversation_id"].tolist(), n)
    texts = [kp.replace_code(t) for t in texts]
    # the CODE token carries no meaning for the encoder; drop it rather than embed the word "codeblock"
    return [" ".join(w for w in t.split() if w != kp.CODE_TOKEN) for t in texts]


def chunks(text, size=CHUNK_WORDS):
    words = text.split()
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words), 1), size)] or [""]


_ENCODER = None


def encoder():
    global _ENCODER
    if _ENCODER is None:
        from sentence_transformers import SentenceTransformer
        _ENCODER = SentenceTransformer(EMBED_MODEL)
    return _ENCODER


def encode(texts, batch_size=64):
    """Unit-length sentence embeddings for a list of short texts (labels, chunks)."""
    return encoder().encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                            show_progress_bar=len(texts) > 500)


def embeddings(corpus):
    """Document embeddings (rows aligned with corpus.data), cached in results/<dataset>/embeddings/.
    The cache is reused only if it was built for the same documents, model and chunk size."""
    cache = OUT / corpus.key / "embeddings" / f"{EMBED_MODEL}_chunk{CHUNK_WORDS}.npz"
    ids = corpus.data["doc_id"].astype(str).to_numpy(dtype="U")
    if cache.exists():
        z = np.load(cache, allow_pickle=True)   # trusted local cache; doc_id may be stored as objects
        if np.array_equal(z["doc_id"].astype(str), ids):
            print(f"[{corpus.key}] loaded document embeddings from {cache.name}", flush=True)
            return z["E"]
    texts = embed_text(corpus)
    pieces, owner = [], []
    for i, t in enumerate(texts):
        c = chunks(t)
        pieces += c
        owner += [i] * len(c)
    print(f"[{corpus.key}] embedding {len(texts)} documents as {len(pieces)} chunks of <= {CHUNK_WORDS} words "
          f"with {EMBED_MODEL} (one-time; cached afterwards)...", flush=True)
    C = encode(pieces)
    owner = np.asarray(owner)
    E = np.zeros((len(texts), C.shape[1]), dtype=np.float32)
    np.add.at(E, owner, C)
    E /= np.clip(np.linalg.norm(E, axis=1, keepdims=True), 1e-12, None)
    import io
    buf = io.BytesIO()
    np.savez_compressed(buf, E=E, doc_id=ids)
    write_bytes_safely(cache, buf.getvalue())
    return E


def load(dataset):
    """Topic-model Corpus (preprocessed text, shared vocabulary) plus document embeddings per speaker."""
    corpus = tm.Corpus(dataset)
    E = embeddings(corpus)
    corpus.emb_all = E
    corpus.emb = {r: E[corpus.role == r] for r in ROLES}
    return corpus


def excerpt(text, n=280):
    return " ".join(str(text).split())[:n]
