"""Clean and segment the StudyChat data.

Raw files: f24_labeled_dialogues.jsonl (Fall 2024) and s25_labeled_dialogues.jsonl (Spring 2025).
Each row is one exchange: a student prompt and the LLM tutor's response, with
chatId, interactionCount (0-based position in the chat), topic (assignment a1-a7),
and llm_label (dialogue act of the student prompt, e.g. "conceptual_questions>Python Library").

The `messages` field is not used: it is a truncated context window, not the full chat.
Conversations are rebuilt by grouping rows on chatId and ordering by interactionCount.

Clean
  - Drop exact duplicate exchanges (same chatId, prompt, response)
  - Drop empty prompts / responses (non-responses)
  - Keep only conversations with >= 2 student and >= 2 tutor turns
  - Spelling / grammar left as written
  - Report (do not drop) conversation-level documents above the top 1% of length
Sample
  - All conversations kept after cleaning (no sampling)
Segment
  - Speaker labels: prompt -> student, response -> tutor
  - Conversation-level docs: all of one speaker's turns in a conversation joined into one document

Input: data/raw/studychat/f24_labeled_dialogues.jsonl, s25_labeled_dialogues.jsonl
Output (data/processed/studychat/): student_docs.json, tutor_docs.json

Usage:
    python src/preprocess_studychat.py [--inputs PATH ...] [--outdir DIR]
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent   # same as kmeans_pipeline.ROOT (not imported, to avoid its heavy imports)
DATA = ROOT / "data"
MIN_TURNS_PER_ROLE = 2


def report_length_outliers(docs, role):
    lengths = sorted(len(d["text"].split()) for d in docs)
    cutoff = lengths[int(0.99 * (len(lengths) - 1))]
    outliers = [d for d in docs if len(d["text"].split()) > cutoff]
    print(f"{role}: median {lengths[len(lengths) // 2]} words, 99th pct {cutoff}, "
          f"max {lengths[-1]}; {len(outliers)} documents above the top 1%")
    for d in sorted(outliers, key=lambda d: -len(d["text"].split()))[:3]:
        print(f"   {d['conversation_id']} ({len(d['text'].split())} words): {d['text'][:100]!r}...")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", type=Path, nargs="+",
                   default=[DATA / "raw" / "studychat" / "f24_labeled_dialogues.jsonl",
                            DATA / "raw" / "studychat" / "s25_labeled_dialogues.jsonl"])
    p.add_argument("--outdir", type=Path, default=DATA / "processed" / "studychat")
    args = p.parse_args()

    rows = []
    for path in args.inputs:
        semester = "fall_2024" if path.name.startswith("f24") else "spring_2025" if path.name.startswith("s25") else path.stem
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    r["semester"] = semester
                    rows.append(r)

    print("== Cleaning ==")
    print(f"Start: {len(rows)} exchanges in {len({r['chatId'] for r in rows})} conversations")

    seen, deduped = set(), []
    for r in rows:
        key = (r["chatId"], r["prompt"], r["response"])
        if key not in seen:
            seen.add(key)
            deduped.append(r)
    print(f"Duplicate exchanges dropped: {len(rows) - len(deduped)}")

    # A missing prompt or response is a missing turn for that speaker; the other side of the exchange is kept
    empty_prompts = sum(1 for r in deduped if not (r.get("prompt") or "").strip())
    empty_responses = sum(1 for r in deduped if not (r.get("response") or "").strip())
    print(f"Empty student turns dropped: {empty_prompts}; empty tutor turns dropped: {empty_responses}")

    chats = defaultdict(list)
    for r in deduped:
        chats[r["chatId"]].append(r)

    conversations = []
    for chat_id, exchanges in chats.items():
        exchanges.sort(key=lambda r: r["interactionCount"])
        turns = []
        for r in exchanges:
            label = (r.get("llm_label") or {}).get("label")
            if (r.get("prompt") or "").strip():
                turns.append({"role": "student", "text": r["prompt"], "dialogue_act": label})
            if (r.get("response") or "").strip():
                turns.append({"role": "tutor", "text": r["response"], "dialogue_act": None})
        conversations.append({
            "chat_id": chat_id,
            "user_id": exchanges[0]["userId"],
            "semester": exchanges[0]["semester"],
            "assignment": exchanges[0]["topic"],
            "chat_title": exchanges[0].get("chatTitle"),
            "turns": turns,
        })

    def enough(conv):
        roles = [t["role"] for t in conv["turns"]]
        return all(roles.count(r) >= MIN_TURNS_PER_ROLE for r in ("student", "tutor"))

    kept = [c for c in conversations if enough(c)]
    print(f"Conversations with < {MIN_TURNS_PER_ROLE} student or tutor turns dropped: {len(conversations) - len(kept)}")
    print(f"After cleaning: {len(kept)} conversations "
          f"({Counter(c['semester'] for c in kept)})")

    # Stable conversation IDs, sorted by semester then chatId
    kept.sort(key=lambda c: (c["semester"], c["chat_id"]))
    docs_out = {"student": [], "tutor": []}
    for i, conv in enumerate(kept):
        cid = f"sc_{i:05d}"
        student_acts = [t["dialogue_act"] for t in conv["turns"] if t["role"] == "student" and t["dialogue_act"]]
        # Conversation-level dialogue act: most common top-level act among the student's turns
        top_level = Counter(a.split(">")[0] for a in student_acts)
        meta = {
            "chat_id": conv["chat_id"],
            "user_id": conv["user_id"],
            "semester": conv["semester"],
            "assignment": conv["assignment"],
            "dialogue_act": top_level.most_common(1)[0][0] if top_level else None,
        }
        counters = {"student": 0, "tutor": 0}
        texts = {"student": [], "tutor": []}
        for t in conv["turns"]:
            role = t["role"]
            counters[role] += 1
            texts[role].append(t["text"])
        for role in ("student", "tutor"):
            docs_out[role].append({
                "doc_id": f"{cid}_{role}",
                "conversation_id": cid,
                "role": role,
                "n_turns": counters[role],
                "text": "\n\n".join(texts[role]),
                **meta,
            })

    print("\n== Length outliers (conversation-level documents) ==")
    for role in ("student", "tutor"):
        report_length_outliers(docs_out[role], role)

    args.outdir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "student_docs.json": docs_out["student"],
        "tutor_docs.json": docs_out["tutor"],
    }
    for name, obj in outputs.items():
        with open(args.outdir / name, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)

    print("\n== Segmenting ==")
    print(f"Conversation-level docs: {len(docs_out['student'])} student, {len(docs_out['tutor'])} tutor")
    print(f"Wrote to {args.outdir}/")


if __name__ == "__main__":
    main()
