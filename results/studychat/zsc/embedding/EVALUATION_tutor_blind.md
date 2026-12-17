# StudyChat ZSC (embedding) vs. hand codes (blind), tutor

Label set 30e71283, 25 coded documents (hand_codes_tutor_blind.csv).

- Cohen's kappa: **0.373**
- Macro F1: **0.392**
- Weighted F1: 0.434
- Accuracy: 0.480
- Coded NONE (no label fits): 1

## Per label

| label | precision | recall | f1-score | support |
|---|---|---|---|---|
| N-gram frequencies and tries | 0.25 | 1.00 | 0.40 | 3.00 |
| Pandas dataframes | 0.86 | 0.86 | 0.86 | 7.00 |
| Deep Learning and Neural Networks | 1.00 | 0.11 | 0.20 | 9.00 |
| Regression and model evaluation | 0.25 | 0.33 | 0.29 | 3.00 |
| AI in Employment and Society | 1.00 | 1.00 | 1.00 | 1.00 |
| Markdown Table Formatting | 0.00 | 0.00 | 0.00 | 1.00 |
| micro avg | 0.48 | 0.50 | 0.49 | 24.00 |
| macro avg | 0.56 | 0.55 | 0.46 | 24.00 |
| weighted avg | 0.73 | 0.50 | 0.45 | 24.00 |

Figure: `confusion_tutor_blind.png`

## Disagreements, most confident ZSC first (where to reword labels)

- `sc_00038_tutor` hand code: **Deep Learning and Neural Networks**, ZSC: **N-gram frequencies and tries** (score 0.583, margin 0.276)
- `sc_00301_tutor` hand code: **Regression and model evaluation**, ZSC: **N-gram frequencies and tries** (score 0.518, margin 0.327)
- `sc_00334_tutor` hand code: **Regression and model evaluation**, ZSC: **Pandas dataframes** (score 0.504, margin 0.179)
- `sc_00431_tutor` hand code: **Deep Learning and Neural Networks**, ZSC: **Regression and model evaluation** (score 0.457, margin 0.236)
- `sc_00130_tutor` hand code: **Deep Learning and Neural Networks**, ZSC: **N-gram frequencies and tries** (score 0.425, margin 0.148)
- `sc_00069_tutor` hand code: **Deep Learning and Neural Networks**, ZSC: **N-gram frequencies and tries** (score 0.379, margin 0.190)
- `sc_00316_tutor` hand code: **Markdown Table Formatting**, ZSC: **N-gram frequencies and tries** (score 0.368, margin 0.200)
- `sc_00032_tutor` hand code: **Deep Learning and Neural Networks**, ZSC: **Regression and model evaluation** (score 0.351, margin 0.108)
- `sc_00447_tutor` hand code: **Deep Learning and Neural Networks**, ZSC: **Regression and model evaluation** (score 0.323, margin 0.082)
- `sc_00110_tutor` hand code: **Deep Learning and Neural Networks**, ZSC: **N-gram frequencies and tries** (score 0.248, margin 0.083)
- `sc_00158_tutor` hand code: **Pandas dataframes**, ZSC: **N-gram frequencies and tries** (score 0.239, margin 0.069)
- `sc_00141_tutor` hand code: **Deep Learning and Neural Networks**, ZSC: **N-gram frequencies and tries** (score 0.226, margin 0.089)
- `sc_00257_tutor` hand code: **NONE**, ZSC: **N-gram frequencies and tries** (score 0.091, margin 0.034)