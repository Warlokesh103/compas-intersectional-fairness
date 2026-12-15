"""Portable command-line entry point for the COMPAS fairness experiment."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import logging
from pathlib import Path
import platform
import sys
import time
from typing import Any

import fairlearn
import matplotlib
import numpy as np
import pandas as pd
import scipy
import sklearn

from compas_fairness import (
    CONFIGS,
    TARGET,
    create_conclusion_text,
    load_and_clean_compas,
    run_experiments,
    save_outputs,
)
from create_figures import generate_figures

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "compas-scores-two-years.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_FIGURE_DIR = PROJECT_ROOT / "figures"
DEFAULT_SEED_COUNT = 5
METADATA_FILENAME = "experiment_metadata.json"

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line options without relying on the current directory."""
    parser = argparse.ArgumentParser(
        description=(
            "Run the complete COMPAS intersectional-fairness experiment and "
            "generate all CSV outputs, metadata and figures."
        )
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help=f"Path to the COMPAS CSV (default: {DEFAULT_DATA_PATH}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for CSV/text/JSON outputs (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=DEFAULT_SEED_COUNT,
        help=(
            "Number of sequential random seeds to run, starting at 0 "
            f"(default: {DEFAULT_SEED_COUNT}, matching the submitted study)."
        ),
    )
    parser.add_argument(
        "--figure-dir",
        type=Path,
        default=DEFAULT_FIGURE_DIR,
        help=f"Directory for generated figures (default: {DEFAULT_FIGURE_DIR}).",
    )
    return parser.parse_args()


def _normalise_path(path: Path) -> Path:
    """Expand user markers and return an absolute platform-independent path."""
    return path.expanduser().resolve()


def _ensure_writable_directory(path: Path) -> None:
    """Create a directory and verify that the process can write to it."""
    path.mkdir(parents=True, exist_ok=True)
    if not path.is_dir():
        raise NotADirectoryError(f"Output path is not a directory: '{path}'.")
    probe = path / ".write_test"
    try:
        probe.write_text("ok", encoding="utf-8")
    except OSError as exc:
        raise PermissionError(f"Directory is not writable: '{path}'.") from exc
    finally:
        probe.unlink(missing_ok=True)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _package_version(distribution: str, fallback: str) -> str:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return fallback


def _metadata_path(path: Path) -> str:
    """Return a portable project-relative path when possible."""
    try:
        return str(path.relative_to(PROJECT_ROOT)) or "."
    except ValueError:
        return str(path)


def _base_metadata(data_path: Path, output_dir: Path, figure_dir: Path, seeds: list[int]) -> dict[str, Any]:
    return {
        "status": "running",
        "execution_started_utc": datetime.now(timezone.utc).isoformat(),
        "random_seeds": seeds,
        "seed_count": len(seeds),
        "configuration_count": len(CONFIGS),
        "paths": {
            "project_root": ".",
            "data": _metadata_path(data_path),
            "output": _metadata_path(output_dir),
            "figure_dir": _metadata_path(figure_dir),
        },
        "environment": {
            "python": sys.version,
            "python_implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "fairlearn": _package_version("fairlearn", getattr(fairlearn, "__version__", "unknown")),
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }


def _write_metadata(metadata: dict[str, Any], output_dir: Path) -> None:
    (output_dir / METADATA_FILENAME).write_text(
        json.dumps(metadata, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _validate_expected_outputs(output_dir: Path, figure_dir: Path) -> tuple[list[str], list[str]]:
    expected_outputs = [
        "all_seed_results.csv",
        "subgroup_results.csv",
        "model_summary.csv",
        "paired_tests.csv",
        "proof_table.csv",
        "generated_conclusion.txt",
        "experiment_metadata.json",
        "subgroup_profile.csv",
        "experiment_configurations.csv",
        "baseline_vs_best_subgroups.csv",
    ]
    expected_figures = [
        "subgroup_counts.png",
        "accuracy_vs_intersection_gap.png",
        "race_gap_vs_intersection_gap.png",
        "intersection_gap_across_seeds.png",
        "subgroup_fpr_baseline_vs_best.png",
    ]
    missing_outputs = [
        name
        for name in expected_outputs
        if not (output_dir / name).is_file() or (output_dir / name).stat().st_size == 0
    ]
    missing_figures = [
        name
        for name in expected_figures
        if not (figure_dir / name).is_file() or (figure_dir / name).stat().st_size == 0
    ]
    return missing_outputs, missing_figures


def run(args: argparse.Namespace) -> None:
    """Execute the complete experiment pipeline."""
    if args.seeds < 1:
        raise ValueError("--seeds must be at least 1.")

    data_path = _normalise_path(args.data)
    output_dir = _normalise_path(args.output)
    figure_dir = _normalise_path(args.figure_dir)
    seeds = list(range(args.seeds))

    # Create all standard folders. The data folder is created even when the
    # dataset is absent so the error message points to a ready-to-use location.
    data_path.parent.mkdir(parents=True, exist_ok=True)
    _ensure_writable_directory(output_dir)
    _ensure_writable_directory(figure_dir)

    metadata = _base_metadata(data_path, output_dir, figure_dir, seeds)
    started = time.perf_counter()
    _write_metadata(metadata, output_dir)

    try:
        if not data_path.exists():
            raise FileNotFoundError(
                f"COMPAS dataset not found at '{data_path}'. "
                "Download compas-scores-two-years.csv and place it there, "
                "or supply a different location with --data."
            )

        metadata["data_sha256"] = _file_sha256(data_path)
        logger.info("Loading COMPAS dataset from %s", data_path)
        clean_data = load_and_clean_compas(data_path)
        logger.info("Clean dataset shape: %s rows x %s columns", *clean_data.shape)

        subgroup_profile = (
            clean_data.groupby(["race", "sex", "intersection"])[TARGET]
            .agg(Count="size", Observed_Recidivism_Rate="mean")
            .reset_index()
        )
        subgroup_profile.to_csv(output_dir / "subgroup_profile.csv", index=False)
        pd.DataFrame([asdict(config) for config in CONFIGS]).to_csv(
            output_dir / "experiment_configurations.csv", index=False
        )

        logger.info("Running %s configurations for seeds %s", len(CONFIGS), seeds)
        results, subgroup_results = run_experiments(clean_data, seeds=seeds)
        summary, tests = save_outputs(results, subgroup_results, output_dir)

        logger.info("Generating figures")
        generated_figures = generate_figures(output_dir, figure_dir)

        conclusion = create_conclusion_text(summary, tests)
        logger.info("Experiment conclusion:\n%s", conclusion)

        metadata.update(
            {
                "status": "completed",
                "execution_finished_utc": datetime.now(timezone.utc).isoformat(),
                "duration_seconds": round(time.perf_counter() - started, 6),
                "clean_dataset_rows": int(len(clean_data)),
                "completed_result_rows": int(len(results)),
                "completed_subgroup_rows": int(len(subgroup_results)),
                "completed_seed_count": int(results["Seed"].nunique()),
                "completed_configuration_count": int(results["Model"].nunique()),
                "generated_figures": {
                    name: _metadata_path(path) for name, path in generated_figures.items()
                },
            }
        )
        _write_metadata(metadata, output_dir)

        missing_outputs, missing_figures = _validate_expected_outputs(output_dir, figure_dir)
        if missing_outputs or missing_figures:
            raise RuntimeError(
                "The experiment completed but expected artifacts are missing. "
                f"Outputs: {missing_outputs}; figures: {missing_figures}"
            )

        logger.info("All outputs written to %s", output_dir)
        logger.info("All figures written to %s", figure_dir)
    except Exception as exc:
        metadata.update(
            {
                "status": "failed",
                "execution_finished_utc": datetime.now(timezone.utc).isoformat(),
                "duration_seconds": round(time.perf_counter() - started, 6),
                "error_type": type(exc).__name__,
                "error_message": str(exc),
            }
        )
        _write_metadata(metadata, output_dir)
        raise


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    try:
        run(args)
    except Exception:
        logger.exception("Experiment failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
