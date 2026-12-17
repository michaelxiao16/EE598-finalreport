# Do Tutors Bring Their Own Topics?

When a tutor and a student talk, does the tutor raise topics the student never does? This project tests that
hypothesis on two tutoring-dialogue datasets with five topic models and zero-shot classification.

**Hypothesis (H1):** tutors introduce topics that students do not raise.

**Test:** fit one model on both speakers' documents and measure each topic's student share, the share of the
topic that comes from student documents. Under 10% is a tutor-only topic (what H1 predicts), over 90% is
student-only, and anything between is shared.

**Result:** H1 is mostly not supported. Lesson and assignment topics are shared by both speakers. The only
tutor-only topics are two small BERTopic lessons and one zero-shot label. The clearly one-sided topics belong to
students: reactions to how they are taught ("history is boring", "can we play a game instead?"), which tutors
never echo.

| | Education Dialogue | StudyChat |
|---|---|---|
| Source | Simulated: Gemini plays a teacher and a student in school lessons | Real: 203 university students ask an AI tutor about programming assignments |
| Conversations used | 2,000 (random sample, seed 42) | 1,727 |
| Documents | One per speaker per conversation: 4,000 | 3,454 |

## Method

1. **Clean and split.** Drop duplicate and short conversations, replace pasted code and data with a placeholder,
   remove assignment template lines and (StudyChat) lines repeated word for word in 5 or more conversations.
   Everything one speaker said in one conversation becomes one document.
2. **Preprocess for the word models.** Lowercase, expand contractions, lemmatize (spaCy), remove stopwords, and
   keep unigrams and bigrams that appear in at least 2 and at most 60% of documents.
3. **Topic models.** k-means (on PCA of TF-IDF), LDA, NMF and LSA. The number of topics is chosen with UMass
   coherence and top-10 topic diversity, then checked by reading the topics.
4. **BERTopic** on sentence embeddings (all-MiniLM-L6-v2, 200-word chunks averaged per document), with UMAP and
   HDBSCAN settings tuned over 144 combinations.
5. **Student share.** LDA and NMF add up each document's topic weights (normalized to sum to 1 per document);
   BERTopic counts documents, since it gives each document one topic. LSA is not used for this measure because
   its weights are signed.
6. **Topic names.** A local language model (Qwen2.5-7B-Instruct) drafts a name for each joint BERTopic topic
   from its top words and example documents. Every draft was reviewed by hand.
7. **Zero-shot classification.** Every document is labeled with one of the reviewed BERTopic topic names, by
   sentence-embedding similarity and by natural language inference (facebook/bart-large-mnli, hypothesis
   "This text is about {}."). Both are scored against 103 hand-coded documents with Cohen's kappa and macro F1.

## Repository layout

```
src/                     all scripts, run from the repository root as python src/<script>.py
annotations/<dataset>/   hand-made inputs (committed)
    topic_names.csv          draft and reviewed name of each joint BERTopic topic (the zero-shot labels)
    hand_codes_<role>.csv    hand codes used for kappa (doc_id, human_label, notes)
    hand_codes_<role>_blind.csv   hand codes before post-hoc review, for the sheets that were revised
results/                 pipeline outputs; only the key tables and figures are committed
data/                    datasets (not committed, see below)
```

## Setup

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Topic naming (`src/label_topics.py`) runs in a separate environment, because its library versions conflict with
the main one:

```
pip install -r requirements-naming.txt
```

### Data

Download the two datasets into `data/raw/`:

| Dataset | Source | Files |
|---|---|---|
| Education Dialogue | https://github.com/google-research-datasets/Education-Dialogue-Dataset | `data/raw/education_dialogue/conversations_train1.json` |
| StudyChat | https://huggingface.co/datasets/wmcnicho/StudyChat | `data/raw/studychat/f24_labeled_dialogues.jsonl`, `data/raw/studychat/s25_labeled_dialogues.jsonl` |

Check each dataset's license before redistributing any of its text.

## Running the pipeline

Run the steps in order from the repository root. Each step writes to `results/<dataset>/<step>/`, including a
`DECISIONS.md` that records every choice and the numbers behind it.

```
# 1. Clean and split
python src/preprocess_education_dialogue.py
python src/preprocess_studychat.py

# 2. k-means (also caches the preprocessed text used by every later model)
python src/kmeans_pipeline.py all

# 3. LDA, NMF, LSA: sweep the number of topics, then fit the chosen one
python src/topic_models_pipeline.py tune all
python src/topic_models_pipeline.py final all

# 4. BERTopic: sweep UMAP and HDBSCAN settings, then fit the chosen setting
python src/bertopic_pipeline.py tune all
python src/bertopic_pipeline.py final all

# 5. Topic names (naming environment), then review them in annotations/<dataset>/topic_names.csv
python src/export_joint_docs.py all
python src/label_topics.py all

# 6. Zero-shot classification
python src/zsc_pipeline.py sample all              # coding sheets for hand coding
python src/coding_app.py                           # code them in the browser at http://127.0.0.1:8765
python src/zsc_pipeline.py export-codes all        # copy the codes to annotations/
python src/zsc_pipeline.py classify all embedding
python src/zsc_pipeline.py classify all nli
python src/zsc_pipeline.py evaluate all embedding
python src/zsc_pipeline.py evaluate all nli
python src/zsc_pipeline.py evaluate all embedding --codes=blind
python src/zsc_pipeline.py evaluate all nli --codes=blind
python src/zsc_share_check.py

# 7. Figures
python src/fig_dot_strips.py                       # student share of every topic, one row per model
python src/fig_word_models.py lda nmf lsa
python src/fig_kmeans_choose_k.py
python src/fig_kmeans_silhouette.py
python src/fig_bertopic_student_choice.py
python src/fig_bertopic_student_coherence.py
```

The committed annotations let you skip the hand-made steps: with `annotations/` in place, step 5 and the
`sample`, coding and `export-codes` parts of step 6 are only needed to redo the naming or the hand coding.

The slow steps are the sweeps (`tune`) and NLI classification, which runs one model pass per label (85 labels
for Education Dialogue). Embeddings and NLI scores are cached in `results/`, so interrupted runs resume.

## Key results

Joint models, number of topics that are tutor-only (under 10% student) and student-only (over 90%):

| Model | Education Dialogue | StudyChat |
|---|---|---|
| LDA | 60 topics: 0 tutor-only, 3 student-only | 10 topics: 0, 0 |
| NMF | 60 topics: 0, 3 | 10 topics: 0, 0 |
| BERTopic | 85 topics: 2, 9 | 6 topics: 0, 0 |
| Zero-shot, embedding | 85 labels: 1, 9 | 6 labels: 0, 0 |

Zero-shot classification against the hand codes (Cohen's kappa):

| Hand-coded sheet | n | Embedding | NLI |
|---|---|---|---|
| Education Dialogue, students | 25 | 0.70 | 0.31 |
| Education Dialogue, tutors | 28 | 0.96 | 0.89 |
| StudyChat, students | 25 | 0.70 | 0.52 |
| StudyChat, tutors | 25 | 0.72 | 0.73 |

The NLI method sends 64% of Education Dialogue student documents to one label ("Reacts with interest, asks to
discuss"), which makes 37 lessons look tutor-only; the hand codes show that this is an error of the method.

## Notes on the hand codes

- The hand codes were made without seeing predictions. After the first evaluation, 20 of the 103 codes were
  corrected on review of the disagreements, so the kappas above are somewhat optimistic. Kappa with the codes
  before review (`--codes=blind`): Education Dialogue students 0.52 (embedding) and 0.20 (NLI), StudyChat
  students 0.44 and 0.37. Education Dialogue tutor codes were never revised.
- `annotations/studychat/hand_codes_tutor_blind.csv` is the earliest saved copy of the StudyChat tutor codes. One
  code had already changed before it was saved, so it gives kappa 0.373 (embedding) and 0.353 (NLI) instead of
  the first-evaluation values of 0.376 and 0.354.
- A label of `NONE` means no topic fits; zero-shot classification has no such option, so these count as misses.

## Limitations

- Who starts a topic is inferred from the setting (the tutor opens every Education Dialogue lesson; the student
  brings every StudyChat assignment), not measured turn by turn.
- Education Dialogue is simulated, so its tutors and students follow assigned roles.
- The 10% and 90% cut-offs are a choice of this project, not a standard.
- BERTopic was run with one random seed; topic stability across seeds was not checked.
- The embedding classifier uses the same sentence encoder as BERTopic, so it is not an independent check; NLI is.
