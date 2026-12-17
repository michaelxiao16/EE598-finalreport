# StudyChat ZSC (nli) vs. hand codes (revised), tutor

Label set 30e71283, 25 coded documents (hand_codes_tutor.csv).

- Cohen's kappa: **0.732**
- Macro F1: **0.606**
- Weighted F1: 0.797
- Accuracy: 0.800
- Coded NONE (no label fits): 1

## Per label

| label | precision | recall | f1-score | support |
|---|---|---|---|---|
| N-gram frequencies and tries | 1.00 | 0.67 | 0.80 | 9.00 |
| Pandas dataframes | 0.73 | 1.00 | 0.84 | 8.00 |
| Deep Learning and Neural Networks | 1.00 | 0.67 | 0.80 | 3.00 |
| Regression and model evaluation | 1.00 | 1.00 | 1.00 | 2.00 |
| AI in Employment and Society | 0.67 | 1.00 | 0.80 | 2.00 |
| Markdown Table Formatting | 0.00 | 0.00 | 0.00 | 0.00 |
| micro avg | 0.80 | 0.83 | 0.82 | 24.00 |
| macro avg | 0.73 | 0.72 | 0.71 | 24.00 |
| weighted avg | 0.88 | 0.83 | 0.83 | 24.00 |

Figure: `confusion_tutor.png`

## Disagreements, most confident ZSC first (where to reword labels)

- `sc_00257_tutor` hand code: **NONE**, ZSC: **Markdown Table Formatting** (score 0.359, margin 0.198)
- `sc_00032_tutor` hand code: **Deep Learning and Neural Networks**, ZSC: **Pandas dataframes** (score 0.301, margin 0.002)
- `sc_00276_tutor` hand code: **N-gram frequencies and tries**, ZSC: **Pandas dataframes** (score 0.214, margin 0.042)
- `sc_00141_tutor` hand code: **N-gram frequencies and tries**, ZSC: **Pandas dataframes** (score 0.184, margin 0.000)
- `sc_00158_tutor` hand code: **N-gram frequencies and tries**, ZSC: **AI in Employment and Society** (score 0.083, margin 0.016)