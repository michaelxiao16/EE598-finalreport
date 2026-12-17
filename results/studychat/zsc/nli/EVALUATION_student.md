# StudyChat ZSC (nli) vs. hand codes (revised), student

Label set 30e71283, 25 coded documents (hand_codes_student.csv).

- Cohen's kappa: **0.517**
- Macro F1: **0.506**
- Weighted F1: 0.559
- Accuracy: 0.600
- Coded NONE (no label fits): 3

## Per label

| label | precision | recall | f1-score | support |
|---|---|---|---|---|
| N-gram frequencies and tries | 0.75 | 0.43 | 0.55 | 7.00 |
| Pandas dataframes | 0.83 | 0.83 | 0.83 | 6.00 |
| Deep Learning and Neural Networks | 0.50 | 0.50 | 0.50 | 2.00 |
| Regression and model evaluation | 0.50 | 1.00 | 0.67 | 4.00 |
| AI in Employment and Society | 0.33 | 1.00 | 0.50 | 1.00 |
| Markdown Table Formatting | 0.50 | 0.50 | 0.50 | 2.00 |
| micro avg | 0.60 | 0.68 | 0.64 | 22.00 |
| macro avg | 0.57 | 0.71 | 0.59 | 22.00 |
| weighted avg | 0.66 | 0.68 | 0.64 | 22.00 |

Figure: `confusion_student.png`

## Disagreements, most confident ZSC first (where to reword labels)

- `sc_00166_student` hand code: **Pandas dataframes**, ZSC: **Markdown Table Formatting** (score 0.794, margin 0.421)
- `sc_00140_student` hand code: **N-gram frequencies and tries**, ZSC: **Deep Learning and Neural Networks** (score 0.739, margin 0.325)
- `sc_00301_student` hand code: **N-gram frequencies and tries**, ZSC: **Pandas dataframes** (score 0.640, margin 0.277)
- `sc_00326_student` hand code: **Deep Learning and Neural Networks**, ZSC: **Regression and model evaluation** (score 0.638, margin 0.497)
- `sc_00274_student` hand code: **NONE**, ZSC: **N-gram frequencies and tries** (score 0.535, margin 0.046)
- `sc_00535_student` hand code: **NONE**, ZSC: **Regression and model evaluation** (score 0.364, margin 0.112)
- `sc_00152_student` hand code: **N-gram frequencies and tries**, ZSC: **Regression and model evaluation** (score 0.230, margin 0.001)
- `sc_00154_student` hand code: **NONE**, ZSC: **AI in Employment and Society** (score 0.021, margin 0.010)
- `sc_00275_student` hand code: **N-gram frequencies and tries**, ZSC: **Regression and model evaluation** (score 0.019, margin 0.010)
- `sc_00129_student` hand code: **Markdown Table Formatting**, ZSC: **AI in Employment and Society** (score 0.005, margin 0.003)