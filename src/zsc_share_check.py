"""Robustness check of the ZSC H1 counts: does the number of tutor-only and student-only labels depend on how
documents are counted?

zsc_pipeline.py counts each document under its top label only. NLI (multi_label=True) scores every label
independently, so a document can also be counted under every label with entailment >= a threshold. This script
recounts from the saved predictions (no model is run) by top label and by thresholds 0.5, 0.8 and 0.9.
It also reports how concentrated each speaker's top labels are, embedding-vs-NLI agreement per document, and the
correlation of each label's student share with BERTopic's share for the same topic.

Input:  results/<dataset>/zsc/<method>/predictions_<role>.csv and speaker_share.csv (from zsc_pipeline.py classify)
Output: results/<dataset>/zsc/SHARE_CHECK.md
Run:    python src/zsc_share_check.py
"""

import numpy as np
import pandas as pd

import common as cm

THRESHOLDS = (0.5, 0.8, 0.9)
LO, HI, MIN_DOCS = 10, 90, 10


def counts(df, labels, rule):
    if rule == "top":
        return df["predicted"].value_counts().reindex(labels, fill_value=0)
    return pd.Series({l: int((df["score: " + l] >= rule).sum()) for l in labels})


def run(key):
    base = cm.OUT / key / "zsc"
    lines = [f"# {key}: ZSC H1 counts under different counting rules", "",
             "Tutor-only = < 10% of a label's documents are student; student-only = > 90%. "
             f"In brackets: labels with at least {MIN_DOCS} documents.", ""]
    for method in ("embedding", "nli"):
        p = {r: pd.read_csv(base / method / f"predictions_{r}.csv") for r in ("student", "tutor")}
        labels = [c[7:] for c in p["student"].columns if c.startswith("score: ")]
        bt = pd.read_csv(base / method / "speaker_share.csv").set_index("label")["BERTopic student share %"]
        lines += [f"## {method}", "", "| counting rule | labels per student doc | labels per tutor doc | "
                  "tutor-only | student-only | corr. with BERTopic share | tutor-only labels |", "|---|---|---|---|---|---|---|"]
        for rule in ("top",) + (THRESHOLDS if method == "nli" else ()):
            s, t = counts(p["student"], labels, rule), counts(p["tutor"], labels, rule)
            n = s + t
            share = (100 * s / n.where(n > 0)).dropna()
            tut, stu = share[share < LO], share[share > HI]
            big = lambda x: int((n[x.index] >= MIN_DOCS).sum())
            per = lambda r: 1.0 if rule == "top" else (p[r][["score: " + l for l in labels]] >= rule).sum(axis=1).mean()
            corr = np.corrcoef(share, bt[share.index])[0, 1]
            lines.append(f"| {'top label' if rule == 'top' else f'score >= {rule}'} | {per('student'):.2f} | "
                         f"{per('tutor'):.2f} | {len(tut)} ({big(tut)}) | {len(stu)} ({big(stu)}) | {corr:.2f} | "
                         f"{', '.join(tut.index) if len(tut) <= 12 else f'{len(tut)} labels'} |")
        top = {r: p[r]["predicted"].value_counts(normalize=True).head(3) for r in p}
        lines += ["", *[f"Most frequent top labels, {r}: " + ", ".join(f"{l} ({100 * v:.0f}%)" for l, v in top[r].items())
                        for r in top], ""]
    e = {r: pd.read_csv(base / "embedding" / f"predictions_{r}.csv").set_index("doc_id")["predicted"] for r in ("student", "tutor")}
    n = {r: pd.read_csv(base / "nli" / f"predictions_{r}.csv").set_index("doc_id")["predicted"] for r in ("student", "tutor")}
    lines += ["## Embedding vs. NLI, same document", ""]
    for r in e:
        ids = e[r].index[e[r] != "(no text)"].intersection(n[r].index)
        lines.append(f"- {r}: same top label for {100 * (e[r][ids] == n[r][ids]).mean():.1f}% of {len(ids)} documents")
    out = base / "SHARE_CHECK.md"
    cm.write_bytes_safely(out, "\n".join(lines).encode("utf-8"))
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    for k in cm.DATASETS:
        run(k)
