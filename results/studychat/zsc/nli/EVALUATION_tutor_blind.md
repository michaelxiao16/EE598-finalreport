# StudyChat ZSC (nli) vs. hand codes (blind), tutor

Label set 30e71283, 25 coded documents (hand_codes_tutor_blind.csv).

- Cohen's kappa: **0.353**
- Macro F1: **0.339**
- Weighted F1: 0.439
- Accuracy: 0.480
- Coded NONE (no label fits): 1

## Per label

| label | precision | recall | f1-score | support |
|---|---|---|---|---|
| N-gram frequencies and tries | 0.33 | 0.67 | 0.44 | 3.00 |
| Pandas dataframes | 0.55 | 0.86 | 0.67 | 7.00 |
| Deep Learning and Neural Networks | 1.00 | 0.22 | 0.36 | 9.00 |
| Regression and model evaluation | 0.50 | 0.33 | 0.40 | 3.00 |
| AI in Employment and Society | 0.33 | 1.00 | 0.50 | 1.00 |
| Markdown Table Formatting | 0.00 | 0.00 | 0.00 | 1.00 |
| micro avg | 0.48 | 0.50 | 0.49 | 24.00 |
| macro avg | 0.45 | 0.51 | 0.40 | 24.00 |
| weighted avg | 0.65 | 0.50 | 0.46 | 24.00 |

Figure: `confusion_tutor_blind.png`

## Disagreements, most confident ZSC first (where to reword labels)

- `sc_00447_tutor` hand code: **Deep Learning and Neural Networks**, ZSC: **Regression and model evaluation** (score 0.979, margin 0.543)
- `sc_00069_tutor` hand code: **Deep Learning and Neural Networks**, ZSC: **N-gram frequencies and tries** (score 0.549, margin 0.016)
- `sc_00334_tutor` hand code: **Regression and model evaluation**, ZSC: **Pandas dataframes** (score 0.536, margin 0.315)
- `sc_00301_tutor` hand code: **Regression and model evaluation**, ZSC: **N-gram frequencies and tries** (score 0.416, margin 0.152)
- `sc_00316_tutor` hand code: **Markdown Table Formatting**, ZSC: **Pandas dataframes** (score 0.366, margin 0.033)
- `sc_00257_tutor` hand code: **NONE**, ZSC: **Markdown Table Formatting** (score 0.359, margin 0.198)
- `sc_00032_tutor` hand code: **Deep Learning and Neural Networks**, ZSC: **Pandas dataframes** (score 0.301, margin 0.002)
- `sc_00130_tutor` hand code: **Deep Learning and Neural Networks**, ZSC: **N-gram frequencies and tries** (score 0.257, margin 0.101)
- `sc_00276_tutor` hand code: **N-gram frequencies and tries**, ZSC: **Pandas dataframes** (score 0.214, margin 0.042)
- `sc_00141_tutor` hand code: **Deep Learning and Neural Networks**, ZSC: **Pandas dataframes** (score 0.184, margin 0.000)
- `sc_00110_tutor` hand code: **Deep Learning and Neural Networks**, ZSC: **AI in Employment and Society** (score 0.152, margin 0.068)
- `sc_00038_tutor` hand code: **Deep Learning and Neural Networks**, ZSC: **N-gram frequencies and tries** (score 0.128, margin 0.038)
- `sc_00158_tutor` hand code: **Pandas dataframes**, ZSC: **AI in Employment and Society** (score 0.083, margin 0.016)