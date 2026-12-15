# Fairness–Performance Trade-offs in AI Systems: Intersectional Fairness on COMPAS

MSc Data Analytics dissertation project, Dublin City University (2026).

## What this project does
Evaluates whether fairness fixes that look good on race alone still hide
unfairness for race-by-sex subgroups, using the public COMPAS recidivism dataset
(5,278 records).

- Compares a Logistic Regression baseline with 14 fairness-enhanced models
  (Reweighing, Exponentiated Gradient, Threshold Optimizer) from Fairlearn.
- Tests each method targeting race only vs race-by-sex intersections.
- Runs 5 matched random seeds with paired Wilcoxon signed-rank tests.

## Key results
- Mean intersectional fairness gap fell from 0.363 to 0.138 (about 62%),
  with accuracy dropping from 0.676 to 0.628.
- Six race-only models looked fair at race level (gap <= 0.10) but still had an
  intersectional gap >= 0.15.

![Accuracy vs intersectional gap](figures/accuracy_vs_intersection_gap.png)

## Run it
    pip install -r requirements.txt
    python run_experiment.py

Python 3.11+. Outputs are written to `outputs/` and `figures/`.

## Limitations
Five seeds give limited statistical power, and results apply to this dataset
and design only. The dataset comes from ProPublica's COMPAS analysis and is
not original work. Code is MIT licensed.

## Tech
Python, Pandas, NumPy, SciPy, Scikit-learn, Fairlearn, Matplotlib
