# education_dialogue: ZSC H1 counts under different counting rules

Tutor-only = < 10% of a label's documents are student; student-only = > 90%. In brackets: labels with at least 10 documents.

## embedding

| counting rule | labels per student doc | labels per tutor doc | tutor-only | student-only | corr. with BERTopic share | tutor-only labels |
|---|---|---|---|---|---|---|
| top label | 1.00 | 1.00 | 1 (1) | 9 (9) | 0.95 | Pablo Picasso and Cubism |

Most frequent top labels, student: Student preference for interactive learning over lectures (14%), Finds history boring (8%), Short replies to comprehension checks (6%)
Most frequent top labels, tutor: Causes of the World Wars (3%), Joan of Arc and French History (2%), Respiratory System (2%)

## nli

| counting rule | labels per student doc | labels per tutor doc | tutor-only | student-only | corr. with BERTopic share | tutor-only labels |
|---|---|---|---|---|---|---|
| top label | 1.00 | 1.00 | 37 (35) | 6 (5) | 0.85 | 37 labels |
| score >= 0.5 | 7.92 | 3.05 | 0 (0) | 7 (7) | 0.07 |  |
| score >= 0.8 | 2.07 | 1.60 | 8 (8) | 4 (4) | 0.64 | Archimedes' Principle and Buoyancy, Hercules' Labors, Salvador Dali and Surrealism, Newton's First Law of Motion, Newton's Third Law of Motion, Nelson Mandela and Apartheid, Pythagorean Theorem and Right Triangles, Newton's Second Law of Motion |
| score >= 0.9 | 1.16 | 1.16 | 17 (16) | 6 (6) | 0.83 | 17 labels |

Most frequent top labels, student: Reacts with interest, asks to discuss (64%), Finds history boring (8%), Short replies, asks for story or discussion (5%)
Most frequent top labels, tutor: Reacts with interest, asks to discuss (11%), Greek Mythology and War (2%), Respiratory System (2%)

## Embedding vs. NLI, same document

- student: same top label for 19.8% of 2000 documents
- tutor: same top label for 83.0% of 2000 documents