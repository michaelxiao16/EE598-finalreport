# k-Means Summary: Education Dialogue vs. StudyChat

Same pipeline on both datasets (`kmeans_pipeline.py`). Details and figures: `results/<dataset>/kmeans/DECISIONS.md`.

| | Education Dialogue | StudyChat |
|---|---|---|
| Conversations | 2000 | 1727 |
| Median words per student doc (raw) | 59 | 349 |
| Median words per tutor doc (raw) | 115 | 2144 |
| PCA variance kept, student / tutor | 5.7% / 5.7% | 7.6% / 8.9% |
| Chosen k, student / tutor | 9 / 12 | 14 / 11 |
| Silhouette at chosen k, student / tutor | 0.167 / 0.370 | 0.411 / 0.398 |
| NMI with student-side label, student / tutor clusters | Student's learning preference: 0.35 / 0.02 | Student dialogue act (majority): 0.07 / 0.09 |
| NMI with content label, student / tutor clusters | Lesson topic: 0.08 / 0.52 | Assignment: 0.44 / 0.53 |
| Max tutor→student cosine | 0.41 | 0.65 |
| Tutor clusters with cosine < 0.2 | 5 | 0 |

Figure: `results/summary_nmi_by_dataset.png`
