"""Draft names for the joint BERTopic topics (the zero-shot classification labels) from a local LLM.

Method:
  * model: Qwen/Qwen2.5-7B-Instruct, run locally (no data leaves the machine), greedy decoding
  * input per topic: its top 10 words, 2 student and 2 tutor example documents (joint_topic_docs.json, written
    by export_joint_docs.py from a refit checked against the saved joint model), and every other topic's top
    words, so the names stay distinct
  * prompt: one neutral instruction, to write the short description that most closely matches the topic's top
    words, adding nothing the words and examples do not show
  * output: JSON {"name": ...}; a regex fallback handles replies with extra text around the JSON
Identical names are flagged in the "note" column; nothing is renamed automatically.

The drafts were then reviewed by hand. The reviewed names are in annotations/<dataset>/topic_names.csv
(columns "draft name" and "final name"); the label used downstream is the final name when set, else the draft
name.

Runs in a separate environment with torch and transformers (it does not import the other src modules):
    python src/label_topics.py [education_dialogue|studychat|all]

Outputs, everything needed to reproduce or audit the run: results/<dataset>/bertopic/topic_names/
    prompts.jsonl          the exact chat messages sent for each topic (one JSON object per line)
    raw_outputs.jsonl      the model's raw reply for each topic, before parsing
    topic_names_draft.csv  topic, student share %, documents, draft name, top words, note
    run_info.json          model id + snapshot revision, library versions, generation settings, input file
                           hash, start/end time
"""

import csv
import hashlib
import json
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
MODEL = "Qwen/Qwen2.5-7B-Instruct"
N_WORDS, DOC_CHARS, OTHER_WORDS = 10, 300, 5
GEN = dict(max_new_tokens=40, do_sample=False)
DATASETS = {
    "education_dialogue": "Education Dialogue: simulated school lessons. A teacher (tutor) teaches one subject per "
                          "conversation (history, science, art, literature, mythology, economics, ...). Students "
                          "often react to how they are taught or say how they prefer to learn.",
    "studychat": "StudyChat: university students in an AI course ask an LLM tutor for help with programming "
                 "assignments (pandas, n-grams and tries, regression, neural networks) and an essay about AI.",
}
SYSTEM = """You describe one topic found by a topic model in tutoring conversations.
Dataset: {context}

Write the short description (1 to 6 words) that most closely matches the topic's top words; the example
documents show how the words are used. Write a description, not a list of the words. Describe only what the
words and examples show, and add nothing they do not show. The description must tell this topic apart from the
other topics listed.

Reply with JSON only: {{"name": "<description>"}}"""


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_model():
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16 if dev == "mps" else torch.float32)
    model.to(dev).eval()
    return tok, model, dev


def generate(tok, model, dev, messages):
    enc = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    ids, mask = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
    with torch.no_grad():
        out = model.generate(ids, attention_mask=mask, pad_token_id=tok.eos_token_id, **GEN)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()


def parse(raw):
    """JSON reply -> (name, note). Falls back to a regex if the model added text around the JSON."""
    m = re.search(r"\{.*?\}", raw, re.S)
    try:
        d = json.loads(m.group(0) if m else raw)
        return str(d.get("name", "")).strip(), ""
    except (json.JSONDecodeError, AttributeError):
        n = re.search(r'"name"\s*:\s*"([^"]+)"', raw)
        return (n.group(1) if n else raw[:60]), "not valid JSON; regex fallback"


def run(key, tok, model, dev):
    d = OUT / key / "bertopic"
    final = d / "topic_names"
    # write to a local temp folder, then copy into place; the copy retries transient write errors on synced folders
    out = Path(tempfile.mkdtemp(prefix=f"topic_names_{key}_"))
    src = d / "joint_topic_docs.json"
    topics = json.loads(src.read_text(encoding="utf-8"))
    from huggingface_hub import constants   # commit hash of the cached model, from the cache's refs/main
    ref = Path(constants.HF_HUB_CACHE) / ("models--" + MODEL.replace("/", "--")) / "refs" / "main"
    revision = ref.read_text().strip() if ref.exists() else None
    info = {"dataset": key, "model": MODEL, "model_revision": revision,
            "device": dev, "dtype": str(model.dtype), "torch": torch.__version__,
            "transformers": transformers.__version__, "generation": GEN, "n_words": N_WORDS,
            "doc_chars": DOC_CHARS, "other_topic_words": OTHER_WORDS, "system_prompt": SYSTEM,
            "inputs": {src.name: sha256(src)},
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    rows, t0 = [], time.time()
    with (out / "prompts.jsonl").open("w", encoding="utf-8") as fp, \
            (out / "raw_outputs.jsonl").open("w", encoding="utf-8") as fr:
        for t in topics:
            others = "\n".join(f"- topic {o['topic']}: {', '.join(o['words'][:OTHER_WORDS])}"
                               for o in topics if o["topic"] != t["topic"])
            docs = "\n".join(f"Example ({x['speaker']}): {x['text'][:DOC_CHARS]}" for x in t["docs"])
            user = (f"Topic {t['topic']}. Top words, most important first: {', '.join(t['words'][:N_WORDS])}.\n"
                    f"{docs}\n\nOther topics in this dataset (top words):\n{others}\n\nJSON:")
            messages = [{"role": "system", "content": SYSTEM.format(context=DATASETS[key])},
                        {"role": "user", "content": user}]
            raw = generate(tok, model, dev, messages)
            name, note = parse(raw)
            fp.write(json.dumps({"topic": t["topic"], "messages": messages}, ensure_ascii=False) + "\n")
            fr.write(json.dumps({"topic": t["topic"], "raw": raw}, ensure_ascii=False) + "\n")
            fp.flush(); fr.flush()
            rows.append([t["topic"], t["student share %"], t["documents"], name,
                         ", ".join(t["words"][:N_WORDS]), note])
            print(f"[{key}] {t['topic']:>3} {name}", flush=True)
    names = [r[3].lower() for r in rows]
    for r in rows:   # flag duplicates for review; nothing is renamed automatically
        if names.count(r[3].lower()) > 1:
            r[5] = (r[5] + "; " if r[5] else "") + "duplicate name"
    with (out / "topic_names_draft.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["topic", "student share %", "documents", "draft name", "top words", "note"])
        w.writerows(rows)
    info.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), seconds=round(time.time() - t0),
                n_topics=len(rows), n_duplicates=sum("duplicate" in r[5] for r in rows),
                n_parse_fallbacks=sum("regex" in r[5] for r in rows))
    (out / "run_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    for attempt in range(5):
        try:
            shutil.copytree(out, final, dirs_exist_ok=True)
            break
        except OSError as e:
            print(f"[{key}] copy to {final} failed ({e}); retrying", flush=True)
            time.sleep(10 * (attempt + 1))
    else:
        sys.exit(f"[{key}] could not copy results into {final}; they are in {out}")
    print(f"[{key}] {len(rows)} topics named in {info['seconds']}s; saved to {final} (local copy {out})", flush=True)


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "all"
    tok, model, dev = load_model()
    for k in (list(DATASETS) if target == "all" else [target]):
        run(k, tok, model, dev)
