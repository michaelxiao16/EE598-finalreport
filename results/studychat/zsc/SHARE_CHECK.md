# studychat: ZSC H1 counts under different counting rules

Tutor-only = < 10% of a label's documents are student; student-only = > 90%. In brackets: labels with at least 10 documents.

## embedding

| counting rule | labels per student doc | labels per tutor doc | tutor-only | student-only | corr. with BERTopic share | tutor-only labels |
|---|---|---|---|---|---|---|
| top label | 1.00 | 1.00 | 0 (0) | 0 (0) | 0.46 |  |

Most frequent top labels, student: N-gram frequencies and tries (29%), Pandas dataframes (28%), Regression and model evaluation (17%)
Most frequent top labels, tutor: N-gram frequencies and tries (31%), Pandas dataframes (23%), Regression and model evaluation (19%)

## nli

| counting rule | labels per student doc | labels per tutor doc | tutor-only | student-only | corr. with BERTopic share | tutor-only labels |
|---|---|---|---|---|---|---|
| top label | 1.00 | 1.00 | 0 (0) | 0 (0) | -0.31 |  |
| score >= 0.5 | 0.80 | 0.89 | 0 (0) | 0 (0) | -0.81 |  |
| score >= 0.8 | 0.46 | 0.51 | 0 (0) | 0 (0) | -0.66 |  |
| score >= 0.9 | 0.31 | 0.36 | 0 (0) | 0 (0) | -0.71 |  |

Most frequent top labels, student: Regression and model evaluation (31%), N-gram frequencies and tries (19%), Pandas dataframes (19%)
Most frequent top labels, tutor: Pandas dataframes (28%), N-gram frequencies and tries (17%), Deep Learning and Neural Networks (17%)

## Embedding vs. NLI, same document

- student: same top label for 57.6% of 1714 documents
- tutor: same top label for 60.8% of 1726 documents