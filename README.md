\# Psychological Disorder Detection (Research Prototype)



Academic research prototype that analyses written text and flags linguistic patterns associated with dataset labels. \*\*It does not diagnose anyone and does not replace a psychologist.\*\*



\## Dataset

\- \*\*Name:\*\* MentalDistress: A Multi-Class Social Media Text Dataset for Mental Distress Classification

\- \*\*Source:\*\* https://data.mendeley.com/datasets/twbypxgzym/1

\- \*\*License:\*\* CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)

\- \*\*Changes:\*\* Loaded as CSV, `text` and `label` columns used; `locked\_split` used for train/validation/test.



\## Results (baseline, from real runs)

\- Model: TF-IDF + Logistic Regression

\- Test accuracy: 0.80, test macro F1: 0.79

\- See `evaluation/model\_comparison.csv` for all models.



\## Limitations

\- Labels are dataset categories, not clinical diagnoses.

\- Dataset may contain third-party content that needs separate permission.

\- Text length differs by label, so the model may partly learn length.

\- Results may not generalise beyond this dataset.

