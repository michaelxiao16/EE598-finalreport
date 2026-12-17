"""Clean, sample, and segment the Education Dialogue data.

Clean (on the full file, before sampling)
  - Drop exact duplicate conversations
  - Drop empty turns (non-responses)
  - Keep only conversations with >= 2 student turns and >= 2 tutor turns
  - Spelling / grammar left as written
  - Report (do not drop) conversation-level documents above the top 1% of length

Sample
  - Assign a stable conversation ID from each conversation's index in the original file
  - Randomly sample N cleaned conversations (default 2,000, seed 42)

Segment
  - Standardize speaker labels from each turn's role field: Student -> student, Teacher -> tutor
  - Conversation-level documents: all of one speaker's turns in a conversation joined into
    one document, paired across speakers by conversation_id

Input: data/raw/education_dialogue/conversations_train1.json
Output (data/processed/education_dialogue/): sampled_conversations.json, student_docs.json, tutor_docs.json

Usage:
    python src/preprocess_education_dialogue.py [--n 2000] [--seed 42] [--input PATH] [--outdir DIR]
"""

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent   # same as kmeans_pipeline.ROOT (not imported, to avoid its heavy imports)
DATA = ROOT / "data"
ROLE_MAP = {"Student": "student", "Teacher": "tutor"}
MIN_TURNS_PER_ROLE = 2


def clean(conversations):
    """Apply the cleaning steps and print what each step removed."""
    print("== Cleaning ==")
    print(f"Start: {len(conversations)} conversations")

    # 1. Exact duplicate conversations (same turns, same order)
    seen, deduped = set(), []
    for conv in conversations:
        key = json.dumps(conv["conversation"], sort_keys=True)
        if key not in seen:
            seen.add(key)
            deduped.append(conv)
    print(f"Duplicate conversations dropped: {len(conversations) - len(deduped)}")

    # 2. Empty turns (non-responses)
    empty = 0
    for conv in deduped:
        kept = [t for t in conv["conversation"] if t.get("text", "").strip()]
        empty += len(conv["conversation"]) - len(kept)
        conv["conversation"] = kept
    print(f"Empty turns dropped: {empty}")

    # 3. Unknown roles would break segmentation; fail loudly rather than guess
    for conv in deduped:
        for t in conv["conversation"]:
            if t["role"] not in ROLE_MAP:
                raise ValueError(f"{conv['conversation_id']}: unexpected role {t['role']!r}")

    # 4. Minimum turns per speaker
    def enough(conv):
        roles = [ROLE_MAP[t["role"]] for t in conv["conversation"]]
        return all(roles.count(r) >= MIN_TURNS_PER_ROLE for r in ("student", "tutor"))

    kept = [c for c in deduped if enough(c)]
    print(f"Conversations with < {MIN_TURNS_PER_ROLE} student or tutor turns dropped: "
          f"{len(deduped) - len(kept)}")
    print(f"After cleaning: {len(kept)} conversations")
    return kept


def report_length_outliers(docs, role):
    """Print documents above the 99th percentile of word count (inspected, not dropped)."""
    lengths = sorted(len(d["text"].split()) for d in docs)
    cutoff = lengths[int(0.99 * (len(lengths) - 1))]
    outliers = [d for d in docs if len(d["text"].split()) > cutoff]
    print(f"{role}: median {lengths[len(lengths) // 2]} words, 99th pct {cutoff}, "
          f"max {lengths[-1]}; {len(outliers)} documents above the top 1%")
    for d in sorted(outliers, key=lambda d: -len(d["text"].split()))[:3]:
        print(f"   {d['conversation_id']} ({len(d['text'].split())} words): {d['text'][:120]}...")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=DATA / "raw" / "education_dialogue" / "conversations_train1.json")
    p.add_argument("--outdir", type=Path, default=DATA / "processed" / "education_dialogue")
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    with open(args.input, encoding="utf-8") as f:
        data = json.load(f)

    # Stable IDs from original position, assigned before cleaning so they trace back to the file
    conversations = [{"conversation_id": f"conv_{i:05d}", **conv} for i, conv in enumerate(data)]
    conversations = clean(conversations)

    rng = random.Random(args.seed)
    sampled = rng.sample(conversations, args.n)
    sampled.sort(key=lambda c: c["conversation_id"])
    print(f"\n== Sampling ==\nSampled {len(sampled)} of {len(conversations)} conversations (seed={args.seed})")

    docs = {"student": [], "tutor": []}
    for conv in sampled:
        cid = conv["conversation_id"]
        info = conv.get("background_info", {})
        meta = {
            "topic": info.get("topic"),
            "student_preference": info.get("student_prefrences"),  # sic: spelling in source data
            "tutor_preference": info.get("teacher_prefrences"),
        }
        counters = {"student": 0, "tutor": 0}
        texts = {"student": [], "tutor": []}
        for turn in conv["conversation"]:
            role = ROLE_MAP[turn["role"]]
            counters[role] += 1
            texts[role].append(turn["text"])
        for role in ("student", "tutor"):
            docs[role].append({
                "doc_id": f"{cid}_{role}",
                "conversation_id": cid,
                "role": role,
                "n_turns": counters[role],
                "text": "\n".join(texts[role]),
                **meta,
            })

    print("\n== Length outliers (conversation-level documents) ==")
    for role in ("student", "tutor"):
        report_length_outliers(docs[role], role)

    args.outdir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "sampled_conversations.json": sampled,
        "student_docs.json": docs["student"],
        "tutor_docs.json": docs["tutor"],
    }
    for name, obj in outputs.items():
        with open(args.outdir / name, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)

    print("\n== Segmenting ==")
    print(f"Conversation-level docs: {len(docs['student'])} student, {len(docs['tutor'])} tutor")
    print(f"Wrote to {args.outdir}/")


if __name__ == "__main__":
    main()
