# Validation report

Validation was performed in a new virtual environment using the exact versions in `requirements.txt`.

## Environment

- Python 3.13.5
- NumPy 2.3.5
- pandas 2.2.3
- scikit-learn 1.8.0
- Fairlearn 0.13.0
- SciPy 1.15.3
- Matplotlib 3.10.8

## Execution checks

- `python run_experiment.py --seeds 1`: passed.
- `python run_experiment.py --seeds 5`: passed.
- Five-seed duration in the validation environment: approximately 39 seconds.
- Completed seeds: 5.
- Completed configurations: 15.
- Main result rows: 75.
- Subgroup result rows: 600.
- All expected output and figure files were created.
- Execution from a different working directory with custom absolute data, output and figure paths: passed.

## Result-preservation checks

The refactored five-seed outputs were compared with the original saved implementation.

The following files matched exactly in shape, column order, text values and numeric values:

- `all_seed_results.csv`
- `subgroup_results.csv`
- `model_summary.csv`
- `paired_tests.csv`
- `proof_table.csv`
- `baseline_vs_best_subgroups.csv`
- `generated_conclusion.txt`

The four original PNG figures were pixel-identical:

- `accuracy_vs_intersection_gap.png`
- `race_gap_vs_intersection_gap.png`
- `intersection_gap_across_seeds.png`
- `subgroup_fpr_baseline_vs_best.png`

A fifth figure, `subgroup_counts.png`, was added to preserve the subgroup-count visualisation that previously existed only in the notebook.

## Headline reproduced results

- Baseline mean accuracy: 0.676.
- Baseline mean intersectional fairness gap: 0.363.
- Best model inside the five-percentage-point accuracy-loss budget: `TO_EO_Intersection`.
- Selected-model mean accuracy: 0.628.
- Selected-model mean intersectional fairness gap: 0.138.
- Race-targeted configurations meeting the disclosed aggregate-masking criterion: 6.
