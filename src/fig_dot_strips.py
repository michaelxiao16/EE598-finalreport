"""Dot strips of every topic's student share, one row per model (the main figure of the project).

Each dot is one topic (or zero-shot label), placed by the share of its documents (BERTopic, zero-shot) or of its
topic weight (LDA, NMF) that comes from student documents. Under 10% is tutor-only (orange), over 90% is
student-only (blue), anything between is shared (grey).

Inputs (run the topic models and zero-shot classification first):
    results/<dataset>/lda/joint_speaker_share.csv
    results/<dataset>/nmf/joint_speaker_share.csv
    results/<dataset>/bertopic/joint_speaker_share.csv
    results/<dataset>/zsc/embedding/speaker_share.csv
    results/<dataset>/zsc/nli/speaker_share.csv
Output:
    results/figures/dot_strips_<dataset>.svg

Usage:
    python src/fig_dot_strips.py
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
DATASETS = {"education_dialogue": "Education Dialogue", "studychat": "StudyChat"}
ROWS = [("LDA", "lda/joint_speaker_share.csv"),
        ("NMF", "nmf/joint_speaker_share.csv"),
        ("BERTopic", "bertopic/joint_speaker_share.csv"),
        ("Zero-shot, embedding", "zsc/embedding/speaker_share.csv"),
        ("Zero-shot, NLI", "zsc/nli/speaker_share.csv")]
TUTOR, STUDENT, SHARED = "#C8642A", "#2F6DB5", "#4A5568"
LABEL_W, STRIP_W, STRIP_H, GAP, PAD = 260, 880, 60, 16, 10


def shares(path):
    with open(path, encoding="utf-8") as f:
        return [float(r["student share %"]) for r in csv.DictReader(f) if r.get("student share %") not in ("", None)]


def x(v):
    return LABEL_W + PAD + v / 100 * (STRIP_W - 2 * PAD)


def strip(top, values):
    """One row: background with the tutor-only and student-only bands, a 50% line and one dot per topic."""
    parts = [f'<rect x="{LABEL_W}" y="{top}" width="{STRIP_W}" height="{STRIP_H}" rx="8" fill="#FBFAF6"/>',
             f'<rect x="{LABEL_W}" y="{top}" width="{x(10) - LABEL_W:.1f}" height="{STRIP_H}" fill="#F6DCCB"/>',
             f'<rect x="{x(90):.1f}" y="{top}" width="{LABEL_W + STRIP_W - x(90):.1f}" height="{STRIP_H}" fill="#D3E1F2"/>',
             f'<line x1="{x(50):.1f}" y1="{top + 4}" x2="{x(50):.1f}" y2="{top + STRIP_H - 4}" stroke="#C9C4B8" '
             f'stroke-width="2" stroke-dasharray="6 6"/>']
    for i, v in enumerate(sorted(values)):
        color = TUTOR if v < 10 else STUDENT if v > 90 else SHARED
        y = top + 14 + (i * 37) % 33   # spread overlapping dots vertically
        parts.append(f'<circle cx="{x(v):.1f}" cy="{y}" r="7" fill="{color}" fill-opacity="0.8"/>')
    return parts


def figure(dataset, title):
    rows = [(name, shares(RESULTS / dataset / rel)) for name, rel in ROWS if (RESULTS / dataset / rel).exists()]
    height = 60 + len(rows) * (STRIP_H + GAP) + 50
    width = LABEL_W + STRIP_W + 20
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
             f'font-family="Inter, Arial, sans-serif">',
             f'<rect width="{width}" height="{height}" fill="white"/>',
             f'<text x="0" y="28" font-size="22" font-weight="700" fill="#14213D">{title}: student share of each topic</text>']
    top = 60
    for name, values in rows:
        n_tut, n_stu = sum(v < 10 for v in values), sum(v > 90 for v in values)
        parts.append(f'<text x="0" y="{top + 26}" font-size="18" font-weight="600" fill="#14213D">{name}</text>')
        parts.append(f'<text x="0" y="{top + 48}" font-size="14" fill="#4A5568">{len(values)} topics: '
                     f'{n_tut} tutor-only, {n_stu} student-only</text>')
        parts += strip(top, values)
        top += STRIP_H + GAP
    for v in (0, 10, 50, 90, 100):
        parts.append(f'<text x="{x(v):.1f}" y="{top + 8}" font-size="14" text-anchor="middle" fill="#4A5568">{v}%</text>')
    parts.append(f'<text x="{x(50):.1f}" y="{top + 34}" font-size="15" text-anchor="middle" fill="#14213D">'
                 f'Share of the topic from student documents</text>')
    parts.append("</svg>")
    out = RESULTS / "figures" / f"dot_strips_{dataset}.svg"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts), encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)} ({len(rows)} rows)")


if __name__ == "__main__":
    for key, title in DATASETS.items():
        figure(key, title)
