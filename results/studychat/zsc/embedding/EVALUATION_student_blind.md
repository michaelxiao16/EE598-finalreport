# StudyChat ZSC (embedding) vs. hand codes (blind), student

Label set 30e71283, 25 coded documents (hand_codes_student_blind.csv).

- Cohen's kappa: **0.444**
- Macro F1: **0.439**
- Weighted F1: 0.494
- Accuracy: 0.560
- Coded NONE (no label fits): 3

## Per label

| label | precision | recall | f1-score | support |
|---|---|---|---|---|
| N-gram frequencies and tries | 0.57 | 0.80 | 0.67 | 5.00 |
| Pandas dataframes | 0.62 | 0.56 | 0.59 | 9.00 |
| Deep Learning and Neural Networks | 0.00 | 0.00 | 0.00 | 2.00 |
| Regression and model evaluation | 0.60 | 1.00 | 0.75 | 3.00 |
| AI in Employment and Society | 0.50 | 1.00 | 0.67 | 1.00 |
| Markdown Table Formatting | 0.33 | 0.50 | 0.40 | 2.00 |
| micro avg | 0.56 | 0.64 | 0.60 | 22.00 |
| macro avg | 0.44 | 0.64 | 0.51 | 22.00 |
| weighted avg | 0.52 | 0.64 | 0.56 | 22.00 |

Figure: `confusion_student_blind.png`

## Disagreements, most confident ZSC first (where to reword labels)

- `sc_00412_student` hand code: **Pandas dataframes**, ZSC: **N-gram frequencies and tries** (score 0.627, margin 0.345)
- `sc_00113_student` hand code: **Markdown Table Formatting**, ZSC: **Pandas dataframes** (score 0.532, margin 0.370)
- `sc_00152_student` hand code: **Pandas dataframes**, ZSC: **N-gram frequencies and tries** (score 0.377, margin 0.086)
- `sc_00129_student` hand code: **Pandas dataframes**, ZSC: **Markdown Table Formatting** (score 0.360, margin 0.037)
- `sc_00496_student` hand code: **Pandas dataframes**, ZSC: **Regression and model evaluation** (score 0.320, margin 0.056)
- `sc_00321_student` hand code: **Deep Learning and Neural Networks**, ZSC: **Regression and model evaluation** (score 0.313, margin 0.019)
- `sc_00275_student` hand code: **N-gram frequencies and tries**, ZSC: **Pandas dataframes** (score 0.230, margin 0.028)
- `sc_00326_student` hand code: **Deep Learning and Neural Networks**, ZSC: **Markdown Table Formatting** (score 0.210, margin 0.005)
- `sc_00274_student` hand code: **NONE**, ZSC: **AI in Employment and Society** (score 0.107, margin 0.013)
- `sc_00535_student` hand code: **NONE**, ZSC: **N-gram frequencies and tries** (score 0.090, margin 0.015)
- `sc_00154_student` hand code: **NONE**, ZSC: **Pandas dataframes** (score 0.068, margin 0.011)