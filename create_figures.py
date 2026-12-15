"""Generate project figures from saved COMPAS experiment outputs.

The module has no import-time side effects. Call :func:`generate_figures` from
``run_experiment.py`` or invoke this file directly.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib

# A non-interactive backend makes figure creation work on servers and CI systems.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from compas_fairness import select_best_practical_model  # noqa: E402

logger = logging.getLogger(__name__)

SUMMARY_FILE = "model_summary.csv"
RAW_RESULTS_FILE = "all_seed_results.csv"
SUBGROUP_RESULTS_FILE = "subgroup_results.csv"
SUBGROUP_PROFILE_FILE = "subgroup_profile.csv"


def _require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"Required experiment output not found: '{path}'. "
            "Run run_experiment.py before generating figures."
        )
    if not path.is_file():
        raise ValueError(f"Expected a file but found a non-file path: '{path}'.")


def _require_columns(frame: pd.DataFrame, columns: set[str], source: Path) -> None:
    missing = sorted(columns.difference(frame.columns))
    if missing:
        raise ValueError(f"'{source}' is missing required columns: {missing}")


def generate_figures(output_dir: str | Path, figure_dir: str | Path) -> dict[str, Path]:
    """Create all report figures from the saved experiment CSV files.

    Parameters
    ----------
    output_dir:
        Directory containing the CSV files written by ``save_outputs`` and the
        subgroup profile written by ``run_experiment.py``.
    figure_dir:
        Destination directory for PNG figures.

    Returns
    -------
    dict[str, Path]
        Mapping from logical figure names to generated file paths.
    """
    output_dir = Path(output_dir).expanduser()
    figure_dir = Path(figure_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / SUMMARY_FILE
    raw_path = output_dir / RAW_RESULTS_FILE
    subgroup_path = output_dir / SUBGROUP_RESULTS_FILE
    profile_path = output_dir / SUBGROUP_PROFILE_FILE
    for path in (summary_path, raw_path, subgroup_path, profile_path):
        _require_file(path)

    summary = pd.read_csv(summary_path)
    raw = pd.read_csv(raw_path)
    subgroups = pd.read_csv(subgroup_path)
    subgroup_profile = pd.read_csv(profile_path)

    _require_columns(
        summary,
        {
            "Model",
            "Accuracy_Mean",
            "Race_Average_Fairness_Gap_Mean",
            "Intersection_Average_Fairness_Gap_Mean",
        },
        summary_path,
    )
    _require_columns(
        raw,
        {"Model", "Seed", "Intersection_Average_Fairness_Gap"},
        raw_path,
    )
    _require_columns(
        subgroups,
        {
            "Model",
            "Level",
            "Group",
            "selection_rate",
            "true_positive_rate",
            "false_positive_rate",
            "accuracy",
        },
        subgroup_path,
    )
    _require_columns(
        subgroup_profile,
        {"intersection", "Count", "Observed_Recidivism_Rate"},
        profile_path,
    )

    generated: dict[str, Path] = {}

    # Notebook Figure: intersectional subgroup counts.
    fig, ax = plt.subplots(figsize=(9, 5))
    profile = subgroup_profile.set_index("intersection")
    profile["Count"].plot(kind="bar", ax=ax)
    ax.set_title("COMPAS Intersectional Subgroup Counts")
    ax.set_xlabel("Race × sex subgroup")
    ax.set_ylabel("Number of records")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    path = figure_dir / "subgroup_counts.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    generated["subgroup_counts"] = path

    # 1. Accuracy-fairness trade-off.
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.scatter(summary["Intersection_Average_Fairness_Gap_Mean"], summary["Accuracy_Mean"])
    for _, row in summary.iterrows():
        ax.annotate(
            row["Model"],
            (row["Intersection_Average_Fairness_Gap_Mean"], row["Accuracy_Mean"]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7,
        )
    ax.set_xlabel("Mean intersectional fairness gap (lower is better)")
    ax.set_ylabel("Mean predictive accuracy (higher is better)")
    ax.set_title("Accuracy–Intersectional Fairness Trade-off")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = figure_dir / "accuracy_vs_intersection_gap.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    generated["accuracy_vs_intersection_gap"] = path

    # 2. Aggregate race gap versus intersectional gap.
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.scatter(
        summary["Race_Average_Fairness_Gap_Mean"],
        summary["Intersection_Average_Fairness_Gap_Mean"],
    )
    for _, row in summary.iterrows():
        ax.annotate(
            row["Model"],
            (row["Race_Average_Fairness_Gap_Mean"], row["Intersection_Average_Fairness_Gap_Mean"]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7,
        )
    max_axis = max(
        summary["Race_Average_Fairness_Gap_Mean"].max(),
        summary["Intersection_Average_Fairness_Gap_Mean"].max(),
    ) * 1.05
    ax.plot([0, max_axis], [0, max_axis], linestyle="--", linewidth=1)
    ax.set_xlim(0, max_axis)
    ax.set_ylim(0, max_axis)
    ax.set_xlabel("Mean race-level fairness gap")
    ax.set_ylabel("Mean race × sex fairness gap")
    ax.set_title("Aggregate Evaluation Can Understate Intersectional Disparity")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = figure_dir / "race_gap_vs_intersection_gap.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    generated["race_gap_vs_intersection_gap"] = path

    # 3. Distribution across seeds for the same selected models as the original project.
    selected = [
        "Baseline",
        "TO_DP_Race",
        "TO_DP_Intersection",
        "TO_EO_Race",
        "TO_EO_Intersection",
    ]
    missing_models = sorted(set(selected).difference(raw["Model"].unique()))
    if missing_models:
        raise ValueError(f"Raw results are missing models required for the seed plot: {missing_models}")
    plot_data = [
        raw.loc[raw["Model"] == model, "Intersection_Average_Fairness_Gap"].dropna().values
        for model in selected
    ]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.boxplot(plot_data, tick_labels=selected)
    ax.set_ylabel("Intersectional fairness gap")
    ax.set_title("Intersectional Fairness Across Repeated Splits")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    path = figure_dir / "intersection_gap_across_seeds.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    generated["intersection_gap_across_seeds"] = path

    # 4. Baseline versus the best practical model subgroup rates.
    # Reuse the canonical selection function so figure generation cannot drift
    # from the experiment's declared model-selection rule.
    best_model = str(select_best_practical_model(summary)["Model"])

    sub = subgroups.loc[
        (subgroups["Level"] == "Intersection")
        & (subgroups["Model"].isin(["Baseline", best_model]))
    ]
    if sub.empty:
        raise ValueError("No intersectional subgroup rows were found for the baseline and best model.")
    sub_mean = (
        sub.groupby(["Model", "Group"], as_index=False)[
            ["selection_rate", "true_positive_rate", "false_positive_rate", "accuracy"]
        ]
        .mean()
    )
    sub_mean.to_csv(output_dir / "baseline_vs_best_subgroups.csv", index=False)

    pivot = sub_mean.pivot(index="Group", columns="Model", values="false_positive_rate")
    fig, ax = plt.subplots(figsize=(10, 6))
    pivot.plot(kind="bar", ax=ax)
    ax.set_ylabel("Mean false-positive rate")
    ax.set_xlabel("Race × sex subgroup")
    ax.set_title(f"Intersectional False-Positive Rates: Baseline vs {best_model}")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    path = figure_dir / "subgroup_fpr_baseline_vs_best.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    generated["subgroup_fpr_baseline_vs_best"] = path

    logger.info("Created %s figures in %s", len(generated), figure_dir)
    logger.info("Best practical model: %s", best_model)
    return generated


def _parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Generate figures from saved COMPAS outputs.")
    parser.add_argument("--output", type=Path, default=project_root / "outputs")
    parser.add_argument("--figure-dir", type=Path, default=project_root / "figures")
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = _parse_args()
    generate_figures(args.output, args.figure_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
