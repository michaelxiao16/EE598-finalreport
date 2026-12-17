# StudyChat ZSC (embedding) vs. hand codes (revised), tutor

Label set 30e71283, 25 coded documents (hand_codes_tutor.csv).

- Cohen's kappa: **0.721**
- Macro F1: **0.604**
- Weighted F1: 0.774
- Accuracy: 0.800
- Coded NONE (no label fits): 1

## Per label

| label | precision | recall | f1-score | support |
|---|---|---|---|---|
| N-gram frequencies and tries | 0.75 | 1.00 | 0.86 | 9.00 |
| Pandas dataframes | 1.00 | 0.88 | 0.93 | 8.00 |
| Deep Learning and Neural Networks | 1.00 | 0.33 | 0.50 | 3.00 |
| Regression and model evaluation | 0.50 | 1.00 | 0.67 | 2.00 |
| AI in Employment and Society | 1.00 | 0.50 | 0.67 | 2.00 |
| Markdown Table Formatting | 0.00 | 0.00 | 0.00 | 0.00 |
| micro avg | 0.80 | 0.83 | 0.82 | 24.00 |
| macro avg | 0.71 | 0.62 | 0.60 | 24.00 |
| weighted avg | 0.86 | 0.83 | 0.81 | 24.00 |

Figure: `confusion_tutor.png`

## Disagreements, most confident ZSC first (where to reword labels)

- `sc_00431_tutor` hand code: **Deep Learning and Neural Networks**, ZSC: **Regression and model evaluation** (score 0.457, margin 0.236)
- `sc_00316_tutor` hand code: **Pandas dataframes**, ZSC: **N-gram frequencies and tries** (score 0.368, margin 0.200)
- `sc_00032_tutor` hand code: **Deep Learning and Neural Networks**, ZSC: **Regression and model evaluation** (score 0.351, margin 0.108)
- `sc_00110_tutor` hand code: **AI in Employment and Society**, ZSC: **N-gram frequencies and tries** (score 0.248, margin 0.083)
- `sc_00257_tutor` hand code: **NONE**, ZSC: **N-gram frequencies and tries** (score 0.091, margin 0.034)