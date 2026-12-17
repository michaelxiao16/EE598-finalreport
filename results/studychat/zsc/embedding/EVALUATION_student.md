# StudyChat ZSC (embedding) vs. hand codes (revised), student

Label set 30e71283, 25 coded documents (hand_codes_student.csv).

- Cohen's kappa: **0.700**
- Macro F1: **0.581**
- Weighted F1: 0.679
- Accuracy: 0.760
- Coded NONE (no label fits): 3

## Per label

| label | precision | recall | f1-score | support |
|---|---|---|---|---|
| N-gram frequencies and tries | 0.86 | 0.86 | 0.86 | 7.00 |
| Pandas dataframes | 0.75 | 1.00 | 0.86 | 6.00 |
| Deep Learning and Neural Networks | 0.00 | 0.00 | 0.00 | 2.00 |
| Regression and model evaluation | 0.80 | 1.00 | 0.89 | 4.00 |
| AI in Employment and Society | 0.50 | 1.00 | 0.67 | 1.00 |
| Markdown Table Formatting | 0.67 | 1.00 | 0.80 | 2.00 |
| micro avg | 0.76 | 0.86 | 0.81 | 22.00 |
| macro avg | 0.60 | 0.81 | 0.68 | 22.00 |
| weighted avg | 0.71 | 0.86 | 0.77 | 22.00 |

Figure: `confusion_student.png`

## Disagreements, most confident ZSC first (where to reword labels)

- `sc_00321_student` hand code: **Deep Learning and Neural Networks**, ZSC: **Regression and model evaluation** (score 0.313, margin 0.019)
- `sc_00275_student` hand code: **N-gram frequencies and tries**, ZSC: **Pandas dataframes** (score 0.230, margin 0.028)
- `sc_00326_student` hand code: **Deep Learning and Neural Networks**, ZSC: **Markdown Table Formatting** (score 0.210, margin 0.005)
- `sc_00274_student` hand code: **NONE**, ZSC: **AI in Employment and Society** (score 0.107, margin 0.013)
- `sc_00535_student` hand code: **NONE**, ZSC: **N-gram frequencies and tries** (score 0.090, margin 0.015)
- `sc_00154_student` hand code: **NONE**, ZSC: **Pandas dataframes** (score 0.068, margin 0.011)