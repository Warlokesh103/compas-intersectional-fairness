# COMPAS Intersectional Fairness Research Project

## Project description

This project evaluates aggregate and intersectional fairness in recidivism prediction using the public COMPAS two-year dataset. It compares a Logistic Regression baseline with 14 fairness-enhanced configurations across repeated, matched train-validation-test splits.

The evaluated intervention families are:

- Reweighing as a pre-processing method;
- Exponentiated Gradient under Demographic Parity and Equalized Odds constraints;
- Threshold Optimizer under Demographic Parity and Equalized Odds constraints;
- Reweighing followed by Threshold Optimizer.

Each applicable intervention is targeted either at race alone or at race-by-sex intersectional groups. The research logic, fairness metrics, statistical tests, model-selection rule and experiment design are unchanged from the original implementation.

The project is fully script-driven. A Jupyter notebook is not required.

## Methodology and metrics

The workflow applies the established COMPAS screening filters, retains the declared predictive features, and uses `two_year_recid` as the binary adverse outcome. Each seed creates a 60/20/20 train-validation-test split stratified by outcome and race-by-sex intersection. The same split seed is used for paired race-only and intersection-aware comparisons.

Predictive performance is measured with accuracy, balanced accuracy and F1-score. Fairness is evaluated at race, sex and race-by-sex levels using selection-rate gap (SPD), disparate-impact ratio, true-positive-rate gap (EOD), false-positive-rate gap (PED) and subgroup accuracy gap. The project-specific Average Fairness Gap is reported alongside the individual metrics. Race-only and intersection-aware method pairs are compared across matched seeds using Wilcoxon signed-rank tests, and practical model selection uses the declared five-percentage-point accuracy-loss budget.

### Refactoring scope

This package is the portable version of the principal COMPAS project containing `compas_fairness.py`, `create_figures.py`, the 15-configuration experiment and its saved outputs. The separate experimental framework supplied in `masters_fairness_project_complete` was not merged because it uses different model grids and hyperparameters; merging it would change the defined experiment rather than refactor it.

## Folder structure

```text
project/
├── data/
│   └── compas-scores-two-years.csv
├── outputs/
├── figures/
├── compas_fairness.py
├── create_figures.py
├── run_experiment.py
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
├── REFACTORING_NOTES.md
└── VALIDATION_REPORT.md
```

`outputs/` and `figures/` are created automatically if they are missing.

## Requirements

- Python 3.11 or newer required by the pinned dependency set
- Windows, macOS or Linux
- Internet access for the initial dependency installation
- Approximately several minutes for the five-seed run, depending on the machine

The submitted dependency versions are pinned in `requirements.txt` to improve reproducibility.

## Installation

Open a terminal in the project folder and create an isolated environment.

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Google Colab

Upload or clone the repository, change into the project directory, and run:

```python
%cd /content/your-project-folder
!python -m pip install -r requirements.txt
!python run_experiment.py --data data/compas-scores-two-years.csv --seeds 5
```

After dependency installation, restart the Colab runtime only if Colab reports that imported packages were already loaded. The experiment itself does not depend on notebook-only code.

## Dataset placement

Place the COMPAS CSV at:

```text
data/compas-scores-two-years.csv
```

The script validates that the file exists and contains all required columns before starting the experiment.

### Dataset provenance and licence scope

The file `compas-scores-two-years.csv` originates from ProPublica's public `compas-analysis` / Machine Bias materials. It is included for reproducibility and is not claimed as original project work. The repository's MIT License applies to the original source code only; the dataset retains its original provenance and any applicable source terms.

## Execution

Run the complete submitted five-seed experiment:

```bash
python run_experiment.py
```

Equivalent explicit command:

```bash
python run_experiment.py \
  --data data/compas-scores-two-years.csv \
  --output outputs \
  --figure-dir figures \
  --seeds 5
```

On Windows Command Prompt, enter the same command on one line:

```cmd
python run_experiment.py --data data\compas-scores-two-years.csv --output outputs --figure-dir figures --seeds 5
```

For a quick one-seed smoke run:

```bash
python run_experiment.py --seeds 1
```

The `--seeds` argument is the number of sequential seeds beginning at zero. For example, `--seeds 5` runs seeds `0, 1, 2, 3, 4`.

## Command-line arguments

| Argument | Default | Purpose |
|---|---|---|
| `--data` | `data/compas-scores-two-years.csv` | COMPAS CSV path |
| `--output` | `outputs/` | CSV, text and metadata directory |
| `--seeds` | `5` | Number of random seeds |
| `--figure-dir` | `figures/` | Figure destination |

Default paths are anchored to the location of `run_experiment.py`, so the default command works even when called from another directory. Explicit relative paths are interpreted by the operating system from the current terminal directory.

## Generated outputs

A successful run creates at least:

```text
outputs/all_seed_results.csv
outputs/subgroup_results.csv
outputs/model_summary.csv
outputs/paired_tests.csv
outputs/proof_table.csv
outputs/generated_conclusion.txt
outputs/experiment_metadata.json
```

Additional reproducibility artifacts are also created:

```text
outputs/subgroup_profile.csv
outputs/experiment_configurations.csv
outputs/baseline_vs_best_subgroups.csv
```

`experiment_metadata.json` records:

- execution start and finish time in UTC;
- Python version and operating-system information;
- NumPy, pandas, scikit-learn, Fairlearn, SciPy and Matplotlib versions;
- random seeds;
- dataset SHA-256 hash;
- completed result counts;
- generated figure paths;
- execution duration and completion status.

## Expected figures

```text
figures/subgroup_counts.png
figures/accuracy_vs_intersection_gap.png
figures/race_gap_vs_intersection_gap.png
figures/intersection_gap_across_seeds.png
figures/subgroup_fpr_baseline_vs_best.png
```

The plotting module uses a non-interactive Matplotlib backend, so figure generation works on desktop machines, remote servers and continuous-integration systems without a display.

## Reproducibility notes

- The principal submitted experiment uses five seeds: `0` through `4`.
- The 15 model configurations and their ordering are fixed in `compas_fairness.py`.
- Randomized Fairlearn predictions receive the same seed used for the data split.
- The dependency versions are pinned.
- The dataset hash is stored after each run.
- Metadata paths are project-relative for files inside the repository and absolute only for explicitly supplied external paths.
- Existing outputs are overwritten by a fresh run in the selected output directories.

Small floating-point differences can occur across CPU architectures, BLAS implementations or dependency versions. Using the pinned requirements provides the closest reproducibility to the submitted environment.

## Troubleshooting

### Dataset not found

Error:

```text
COMPAS dataset not found
```

Confirm that the file is named exactly `compas-scores-two-years.csv`, or pass its location:

```bash
python run_experiment.py --data /full/path/to/compas-scores-two-years.csv
```

### Missing required columns

The supplied file is not the expected ProPublica COMPAS two-year CSV or has been modified. Replace it with the original dataset used by the project.

### `ModuleNotFoundError`

Activate the environment and reinstall dependencies:

```bash
pip install -r requirements.txt
```

### Permission error

Choose writable output locations:

```bash
python run_experiment.py --output ./my_outputs --figure-dir ./my_figures
```

### The run takes time

The complete run fits 15 configurations for every seed. Use one seed to verify the environment quickly:

```bash
python run_experiment.py --seeds 1
```

Then run the submitted five-seed experiment.

### Running on a server

No graphical desktop is needed. Figures are saved directly as PNG files using Matplotlib's `Agg` backend.


## Limitations

- The COMPAS data reflects a specific historical and institutional context and does not support universal conclusions.
- The analysis is restricted to African-American and Caucasian defendants to obtain stable race-by-sex subgroup sizes, which limits generalisability.
- Fairness definitions can conflict; improving one metric can worsen another.
- The Average Fairness Gap and aggregate-masking thresholds are project-specific analytical conventions, not universal standards.
- Threshold Optimizer uses sensitive group information during prediction.
- Randomised mitigation methods can produce small run-to-run differences.
- Five paired seeds provide limited statistical power, so non-significant Wilcoxon results must not be described as proof of no effect.
- Observed group disparities do not by themselves establish causal or intentional discrimination.

## GitHub repository contents

Commit the source files, `requirements.txt`, documentation, dataset, canonical five-seed outputs and final figures. The `.gitignore` excludes virtual environments, caches, editor files, logs and local secret files while intentionally keeping `data/`, `outputs/` and `figures/` versioned for research traceability.

Before pushing, run `git status` and confirm that no personal notes, credentials or machine-specific temporary files are staged.

## Main source files

- `compas_fairness.py`: data cleaning, splitting, model fitting, fairness metrics, statistical comparisons, model selection and output summaries.
- `create_figures.py`: validated, path-configurable figure generation with no import-time side effects.
- `run_experiment.py`: complete command-line workflow, folder creation, validation, logging and metadata capture.

## License

The original code is released under the MIT License. The included dataset retains its original provenance and terms.
