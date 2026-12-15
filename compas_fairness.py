"""End-to-end COMPAS intersectional fairness experiment.

Research question
-----------------
When fairness interventions are optimized for race alone, do they improve
race-level fairness while leaving disparities across race x sex subgroups,
and can intersection-aware interventions reduce those disparities without an
unacceptable loss of predictive accuracy?

The positive class is two-year recidivism (1), an adverse outcome. Therefore,
selection_rate means the proportion predicted to reoffend.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable
import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

from scipy.stats import wilcoxon
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split

from fairlearn.metrics import (
    MetricFrame,
    selection_rate,
    true_positive_rate,
    false_positive_rate,
    count,
)
from fairlearn.postprocessing import ThresholdOptimizer
from fairlearn.reductions import (
    ExponentiatedGradient,
    DemographicParity,
    EqualizedOdds,
)

RACE_GROUPS = ["African-American", "Caucasian"]
NUMERIC_FEATURES = [
    "age",
    "juv_fel_count",
    "juv_misd_count",
    "juv_other_count",
    "priors_count",
]
CATEGORICAL_FEATURES = ["c_charge_degree"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "two_year_recid"

# Experiment constants are named here to make the design explicit while
# preserving the values used by the original implementation.
LOGISTIC_MAX_ITER = 3000
TEST_FRACTION = 0.20
VALIDATION_FRACTION_OF_TRAINVAL = 0.25
EG_EPS = 0.02
EG_MAX_ITER = 50
THRESHOLD_GRID_SIZE = 200
MASKING_RACE_GAP_MAX = 0.10
MASKING_INTERSECTION_GAP_MIN = 0.15
MASKING_RATIO_MIN = 2.0
DEFAULT_ACCURACY_LOSS_BUDGET = 0.05

REQUIRED_COLUMNS = set(
    FEATURES
    + [TARGET, "race", "sex", "days_b_screening_arrest", "is_recid", "score_text"]
)


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    family: str
    stage: str
    fairness_target: str
    constraint: str


CONFIGS: tuple[ExperimentConfig, ...] = (
    ExperimentConfig("Baseline", "Baseline", "None", "None", "None"),
    ExperimentConfig("RW_Race", "Reweighing", "Pre", "Race", "DP-like"),
    ExperimentConfig("RW_Intersection", "Reweighing", "Pre", "Intersection", "DP-like"),
    ExperimentConfig("EG_DP_Race", "ExponentiatedGradient", "In", "Race", "DP"),
    ExperimentConfig("EG_DP_Intersection", "ExponentiatedGradient", "In", "Intersection", "DP"),
    ExperimentConfig("EG_EO_Race", "ExponentiatedGradient", "In", "Race", "EO"),
    ExperimentConfig("EG_EO_Intersection", "ExponentiatedGradient", "In", "Intersection", "EO"),
    ExperimentConfig("TO_DP_Race", "ThresholdOptimizer", "Post", "Race", "DP"),
    ExperimentConfig("TO_DP_Intersection", "ThresholdOptimizer", "Post", "Intersection", "DP"),
    ExperimentConfig("TO_EO_Race", "ThresholdOptimizer", "Post", "Race", "EO"),
    ExperimentConfig("TO_EO_Intersection", "ThresholdOptimizer", "Post", "Intersection", "EO"),
    ExperimentConfig("RW_Race_TO_DP_Race", "Reweighing+Threshold", "Pre+Post", "Race", "DP"),
    ExperimentConfig(
        "RW_Intersection_TO_DP_Intersection",
        "Reweighing+Threshold",
        "Pre+Post",
        "Intersection",
        "DP",
    ),
    ExperimentConfig("RW_Race_TO_EO_Race", "Reweighing+Threshold", "Pre+Post", "Race", "EO"),
    ExperimentConfig(
        "RW_Intersection_TO_EO_Intersection",
        "Reweighing+Threshold",
        "Pre+Post",
        "Intersection",
        "EO",
    ),
)


def load_and_clean_compas(csv_path: str | Path) -> pd.DataFrame:
    """Load COMPAS and apply the commonly used ProPublica screening filters."""
    csv_path = Path(csv_path).expanduser()
    if not csv_path.exists():
        raise FileNotFoundError(
            f"COMPAS dataset not found at '{csv_path}'. "
            "Place compas-scores-two-years.csv in the data directory or pass --data."
        )
    if not csv_path.is_file():
        raise ValueError(f"The COMPAS dataset path is not a file: '{csv_path}'.")

    try:
        df = pd.read_csv(csv_path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise ValueError(f"Could not parse COMPAS dataset '{csv_path}': {exc}") from exc

    missing = sorted(REQUIRED_COLUMNS.difference(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    mask = (
        df["days_b_screening_arrest"].between(-30, 30)
        & (df["is_recid"] != -1)
        & (df["c_charge_degree"] != "O")
        & (df["score_text"] != "N/A")
        & df["race"].isin(RACE_GROUPS)
        & df["sex"].isin(["Female", "Male"])
    )

    clean = df.loc[mask, FEATURES + [TARGET, "race", "sex"]].copy()
    clean = clean.dropna(subset=[TARGET, "race", "sex"]).reset_index(drop=True)

    if clean.empty:
        raise ValueError("No rows remain after cleaning.")

    try:
        target_values = pd.to_numeric(clean[TARGET], errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Target column '{TARGET}' must contain only binary numeric values.") from exc

    invalid_targets = sorted(target_values.loc[~target_values.isin([0, 1])].unique().tolist())
    if invalid_targets:
        raise ValueError(
            f"Target column '{TARGET}' contains non-binary values after cleaning: "
            f"{invalid_targets}"
        )

    clean[TARGET] = target_values.astype(int)
    clean["intersection"] = clean["race"].astype(str) + " | " + clean["sex"].astype(str)
    if clean[TARGET].nunique() != 2:
        raise ValueError("Target must contain both binary classes after cleaning.")

    return clean


def build_estimator(seed: int) -> Pipeline:
    """Create an interpretable logistic-regression pipeline."""
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ]
    )
    model = LogisticRegression(
        max_iter=LOGISTIC_MAX_ITER,
        solver="liblinear",
        random_state=seed,
    )
    return Pipeline(steps=[("preprocess", preprocessor), ("model", model)])


def split_data(df: pd.DataFrame, seed: int):
    """Create a 60/20/20 train/validation/test split, stratified intersectionally."""
    stratify_all = df[TARGET].astype(str) + "__" + df["intersection"]
    trainval, test = train_test_split(
        df,
        test_size=TEST_FRACTION,
        random_state=seed,
        stratify=stratify_all,
    )
    stratify_trainval = trainval[TARGET].astype(str) + "__" + trainval["intersection"]
    train, val = train_test_split(
        trainval,
        test_size=VALIDATION_FRACTION_OF_TRAINVAL,
        random_state=seed,
        stratify=stratify_trainval,
    )
    return train.copy(), val.copy(), test.copy()


def reweighing_weights(sensitive: pd.Series, y: pd.Series) -> pd.Series:
    """Kamiran-Calders style reweighing: P(A)P(Y)/P(A,Y)."""
    a = pd.Series(sensitive).astype(str).reset_index(drop=True)
    y_s = pd.Series(y).astype(int).reset_index(drop=True)
    n = len(y_s)
    if n == 0:
        raise ValueError("Cannot compute reweighing weights on an empty dataset.")

    n_a = a.value_counts()
    n_y = y_s.value_counts()
    joint = pd.crosstab(a, y_s)

    weights = []
    for ai, yi in zip(a, y_s):
        n_ay = joint.loc[ai, yi]
        weights.append((n_a.loc[ai] * n_y.loc[yi]) / (n * n_ay))

    result = pd.Series(weights, index=y.index, dtype=float)
    # Normalizing to mean 1 does not change the optimum for logistic regression
    # and improves numerical comparability.
    return result / result.mean()


def _safe_gap(values: pd.Series) -> float:
    vals = pd.to_numeric(values, errors="coerce").dropna()
    return float(vals.max() - vals.min()) if len(vals) >= 2 else np.nan


def _safe_ratio(values: pd.Series) -> float:
    vals = pd.to_numeric(values, errors="coerce").dropna()
    if len(vals) < 2:
        return np.nan
    max_val = float(vals.max())
    min_val = float(vals.min())
    if np.isclose(max_val, 0.0):
        return 1.0 if np.isclose(min_val, 0.0) else np.nan
    return min_val / max_val


def group_fairness_metrics(y_true, y_pred, sensitive: pd.Series) -> tuple[dict, pd.DataFrame]:
    """Compute performance and disaggregated fairness metrics for one grouping."""
    metrics: dict[str, Callable] = {
        "count": count,
        "accuracy": accuracy_score,
        "selection_rate": selection_rate,
        "true_positive_rate": true_positive_rate,
        "false_positive_rate": false_positive_rate,
    }
    frame = MetricFrame(
        metrics=metrics,
        y_true=np.asarray(y_true),
        y_pred=np.asarray(y_pred),
        sensitive_features=pd.Series(sensitive).astype(str).to_numpy(),
    )
    by_group = frame.by_group.copy()

    spd_gap = _safe_gap(by_group["selection_rate"])
    di_ratio = _safe_ratio(by_group["selection_rate"])
    eod_gap = _safe_gap(by_group["true_positive_rate"])
    ped_gap = _safe_gap(by_group["false_positive_rate"])
    accuracy_gap = _safe_gap(by_group["accuracy"])

    components = [spd_gap, 1 - di_ratio if pd.notna(di_ratio) else np.nan, eod_gap, ped_gap]
    average_gap = float(np.nanmean(components)) if not np.all(pd.isna(components)) else np.nan

    summary = {
        "SPD_Gap": spd_gap,
        "DI_Ratio": di_ratio,
        "DI_Distance_From_1": abs(1 - di_ratio) if pd.notna(di_ratio) else np.nan,
        "EOD_Gap": eod_gap,
        "PED_Gap": ped_gap,
        "Accuracy_Gap": accuracy_gap,
        "Average_Fairness_Gap": average_gap,
    }
    return summary, by_group


def evaluate_predictions(
    config: ExperimentConfig,
    seed: int,
    y_true: pd.Series,
    y_pred: np.ndarray,
    test: pd.DataFrame,
) -> tuple[dict, list[dict]]:
    """Evaluate one configuration at overall, race, sex and intersection levels."""
    y_pred = np.asarray(y_pred).astype(int)
    result = {
        "Seed": seed,
        "Model": config.name,
        "Family": config.family,
        "Stage": config.stage,
        "Fairness_Target": config.fairness_target,
        "Constraint": config.constraint,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced_Accuracy": balanced_accuracy_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred, zero_division=0),
    }

    subgroup_rows: list[dict] = []
    for level, sensitive in {
        "Race": test["race"],
        "Sex": test["sex"],
        "Intersection": test["intersection"],
    }.items():
        summary, by_group = group_fairness_metrics(y_true, y_pred, sensitive)
        for metric_name, metric_value in summary.items():
            result[f"{level}_{metric_name}"] = metric_value
        for group_name, row in by_group.iterrows():
            subgroup_rows.append(
                {
                    "Seed": seed,
                    "Model": config.name,
                    "Level": level,
                    "Group": str(group_name),
                    **{k: float(v) for k, v in row.to_dict().items()},
                }
            )

    return result, subgroup_rows


def _fit_baseline(train: pd.DataFrame, seed: int, weights: pd.Series | None = None):
    estimator = build_estimator(seed)
    fit_kwargs = {}
    if weights is not None:
        fit_kwargs["model__sample_weight"] = np.asarray(weights)
    estimator.fit(train[FEATURES], train[TARGET], **fit_kwargs)
    return estimator


def _fit_eg(
    train: pd.DataFrame,
    seed: int,
    fairness_target: str,
    constraint_name: str,
):
    sensitive_col = "race" if fairness_target == "Race" else "intersection"
    constraint = DemographicParity() if constraint_name == "DP" else EqualizedOdds()
    estimator = ExponentiatedGradient(
        estimator=build_estimator(seed),
        constraints=constraint,
        eps=EG_EPS,
        max_iter=EG_MAX_ITER,
        sample_weight_name="model__sample_weight",
    )
    estimator.fit(
        train[FEATURES],
        train[TARGET],
        sensitive_features=train[sensitive_col].astype(str),
    )
    return estimator


def _fit_threshold(
    base_estimator,
    val: pd.DataFrame,
    fairness_target: str,
    constraint_name: str,
):
    sensitive_col = "race" if fairness_target == "Race" else "intersection"
    constraint = "demographic_parity" if constraint_name == "DP" else "equalized_odds"
    optimizer = ThresholdOptimizer(
        estimator=base_estimator,
        constraints=constraint,
        objective="balanced_accuracy_score",
        prefit=True,
        predict_method="predict_proba",
        grid_size=THRESHOLD_GRID_SIZE,
    )
    optimizer.fit(
        val[FEATURES],
        val[TARGET],
        sensitive_features=val[sensitive_col].astype(str),
    )
    return optimizer


def run_one_seed(df: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit all configurations for one seed and return summary/subgroup rows."""
    train, val, test = split_data(df, seed)
    y_test = test[TARGET]

    race_w = reweighing_weights(train["race"], train[TARGET])
    int_w = reweighing_weights(train["intersection"], train[TARGET])

    baseline = _fit_baseline(train, seed)
    rw_race = _fit_baseline(train, seed, race_w)
    rw_int = _fit_baseline(train, seed, int_w)

    predictions: dict[str, np.ndarray] = {
        "Baseline": baseline.predict(test[FEATURES]),
        "RW_Race": rw_race.predict(test[FEATURES]),
        "RW_Intersection": rw_int.predict(test[FEATURES]),
    }

    for target in ["Race", "Intersection"]:
        for constraint in ["DP", "EO"]:
            eg_name = f"EG_{constraint}_{target}"
            eg = _fit_eg(train, seed, target, constraint)
            predictions[eg_name] = eg.predict(test[FEATURES], random_state=seed)

            to_name = f"TO_{constraint}_{target}"
            to = _fit_threshold(baseline, val, target, constraint)
            predictions[to_name] = to.predict(
                test[FEATURES],
                sensitive_features=test["race" if target == "Race" else "intersection"].astype(str),
                random_state=seed,
            )

            rw_base = rw_race if target == "Race" else rw_int
            rw_to_name = f"RW_{target}_TO_{constraint}_{target}"
            rw_to = _fit_threshold(rw_base, val, target, constraint)
            predictions[rw_to_name] = rw_to.predict(
                test[FEATURES],
                sensitive_features=test["race" if target == "Race" else "intersection"].astype(str),
                random_state=seed,
            )

    config_lookup = {c.name: c for c in CONFIGS}
    rows: list[dict] = []
    subgroup_rows: list[dict] = []
    for model_name, y_pred in predictions.items():
        if model_name not in config_lookup:
            raise KeyError(f"Missing configuration metadata for {model_name}")
        result, groups = evaluate_predictions(
            config_lookup[model_name], seed, y_test, y_pred, test
        )
        rows.append(result)
        subgroup_rows.extend(groups)

    return pd.DataFrame(rows), pd.DataFrame(subgroup_rows)


def run_experiments(
    df: pd.DataFrame,
    seeds: Iterable[int] = range(10),
    continue_on_error: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all configurations for every seed."""
    seed_values = [int(seed) for seed in seeds]
    if not seed_values:
        raise ValueError("At least one random seed is required.")

    summaries = []
    subgroups = []
    for seed in seed_values:
        try:
            result, group_result = run_one_seed(df, int(seed))
            summaries.append(result)
            subgroups.append(group_result)
            logger.info("Completed seed %s", seed)
        except Exception as exc:
            if not continue_on_error:
                raise
            logger.warning("Seed %s failed: %s", seed, exc)

    if not summaries:
        raise RuntimeError("No experiment completed successfully.")
    return pd.concat(summaries, ignore_index=True), pd.concat(subgroups, ignore_index=True)


def summarize_results(results: pd.DataFrame) -> pd.DataFrame:
    """Aggregate repeated-seed results with means, standard deviations and 95% CIs."""
    metric_cols = [
        "Accuracy",
        "Balanced_Accuracy",
        "F1",
        "Race_SPD_Gap",
        "Race_DI_Ratio",
        "Race_EOD_Gap",
        "Race_PED_Gap",
        "Race_Average_Fairness_Gap",
        "Sex_Average_Fairness_Gap",
        "Intersection_SPD_Gap",
        "Intersection_DI_Ratio",
        "Intersection_EOD_Gap",
        "Intersection_PED_Gap",
        "Intersection_Accuracy_Gap",
        "Intersection_Average_Fairness_Gap",
    ]
    metadata = ["Family", "Stage", "Fairness_Target", "Constraint"]
    grouped = results.groupby("Model", sort=False)
    rows = []
    for model, group in grouped:
        row = {"Model": model, "Runs": len(group)}
        for col in metadata:
            row[col] = group[col].iloc[0]
        for col in metric_cols:
            values = pd.to_numeric(group[col], errors="coerce").dropna()
            mean = values.mean()
            std = values.std(ddof=1) if len(values) > 1 else 0.0
            sem = std / np.sqrt(len(values)) if len(values) > 0 else np.nan
            row[f"{col}_Mean"] = mean
            row[f"{col}_Std"] = std
            row[f"{col}_CI95_Low"] = mean - 1.96 * sem if pd.notna(mean) else np.nan
            row[f"{col}_CI95_High"] = mean + 1.96 * sem if pd.notna(mean) else np.nan
        rows.append(row)

    summary = pd.DataFrame(rows)
    baseline = summary.loc[summary["Model"] == "Baseline"].iloc[0]
    for level in ["Race", "Intersection"]:
        base_gap = baseline[f"{level}_Average_Fairness_Gap_Mean"]
        summary[f"{level}_Fairness_Improvement_Pct"] = (
            (base_gap - summary[f"{level}_Average_Fairness_Gap_Mean"]) / base_gap * 100
            if base_gap > 0
            else np.nan
        )
    base_accuracy = baseline["Accuracy_Mean"]
    summary["Accuracy_Change_Percentage_Points"] = (
        summary["Accuracy_Mean"] - base_accuracy
    ) * 100

    race_gap = summary["Race_Average_Fairness_Gap_Mean"]
    intersection_gap = summary["Intersection_Average_Fairness_Gap_Mean"]
    summary["Intersection_to_Race_Gap_Ratio"] = intersection_gap / race_gap.replace(0, np.nan)

    # Project-specific operational criterion for aggregate masking:
    # race-level average gap appears relatively small (<= 0.10), while the
    # intersectional gap remains substantively larger (>= 0.15 and at least
    # twice the race-level gap). The thresholds must be disclosed as an
    # analytical convention, not a universal definition of fairness.
    summary["Aggregate_Masking_Flag"] = (
        (race_gap <= MASKING_RACE_GAP_MAX)
        & (intersection_gap >= MASKING_INTERSECTION_GAP_MIN)
        & (summary["Intersection_to_Race_Gap_Ratio"] >= MASKING_RATIO_MIN)
    )
    summary["Race_Target_Masking_Flag"] = (
        summary["Aggregate_Masking_Flag"]
        & (summary["Fairness_Target"] == "Race")
    )
    return summary


PAIRS = (
    ("RW_Race", "RW_Intersection", "Reweighing"),
    ("EG_DP_Race", "EG_DP_Intersection", "EG-DP"),
    ("EG_EO_Race", "EG_EO_Intersection", "EG-EO"),
    ("TO_DP_Race", "TO_DP_Intersection", "TO-DP"),
    ("TO_EO_Race", "TO_EO_Intersection", "TO-EO"),
    ("RW_Race_TO_DP_Race", "RW_Intersection_TO_DP_Intersection", "RW+TO-DP"),
    ("RW_Race_TO_EO_Race", "RW_Intersection_TO_EO_Intersection", "RW+TO-EO"),
)


def paired_tests(results: pd.DataFrame) -> pd.DataFrame:
    """Compare race-only and intersection-aware versions using paired seeds."""
    rows = []
    for race_model, int_model, label in PAIRS:
        left = results.loc[
            results["Model"] == race_model,
            ["Seed", "Intersection_Average_Fairness_Gap", "Accuracy"],
        ].rename(
            columns={
                "Intersection_Average_Fairness_Gap": "RaceTarget_Gap",
                "Accuracy": "RaceTarget_Accuracy",
            }
        )
        right = results.loc[
            results["Model"] == int_model,
            ["Seed", "Intersection_Average_Fairness_Gap", "Accuracy"],
        ].rename(
            columns={
                "Intersection_Average_Fairness_Gap": "IntersectionTarget_Gap",
                "Accuracy": "IntersectionTarget_Accuracy",
            }
        )
        paired = left.merge(right, on="Seed", how="inner").dropna()
        if paired.empty:
            continue

        gap_diff = paired["RaceTarget_Gap"] - paired["IntersectionTarget_Gap"]
        acc_diff = paired["IntersectionTarget_Accuracy"] - paired["RaceTarget_Accuracy"]

        def _test(x: pd.Series):
            if len(x) < 2 or np.allclose(x, 0):
                return np.nan, np.nan
            test = wilcoxon(x, alternative="two-sided", zero_method="wilcox")
            return float(test.statistic), float(test.pvalue)

        gap_stat, gap_p = _test(gap_diff)
        acc_stat, acc_p = _test(acc_diff)
        rows.append(
            {
                "Pair": label,
                "Race_Only_Model": race_model,
                "Intersection_Aware_Model": int_model,
                "Paired_Runs": len(paired),
                "Mean_RaceTarget_IntersectionGap": paired["RaceTarget_Gap"].mean(),
                "Mean_IntersectionTarget_IntersectionGap": paired["IntersectionTarget_Gap"].mean(),
                "Mean_Gap_Reduction": gap_diff.mean(),
                "Fraction_IntersectionAware_Better": (gap_diff > 0).mean(),
                "Gap_Wilcoxon_Statistic": gap_stat,
                "Gap_Wilcoxon_PValue": gap_p,
                "Mean_Accuracy_Change": acc_diff.mean(),
                "Accuracy_Wilcoxon_Statistic": acc_stat,
                "Accuracy_Wilcoxon_PValue": acc_p,
            }
        )
    return pd.DataFrame(rows)


def select_best_practical_model(
    summary: pd.DataFrame,
    max_accuracy_loss: float = DEFAULT_ACCURACY_LOSS_BUDGET,
) -> pd.Series:
    """Select the lowest intersection gap within an accuracy-loss budget."""
    baseline_accuracy = summary.loc[summary["Model"] == "Baseline", "Accuracy_Mean"].iloc[0]
    eligible = summary.loc[summary["Accuracy_Mean"] >= baseline_accuracy - max_accuracy_loss].copy()
    if eligible.empty:
        raise RuntimeError("No model satisfies the requested accuracy-loss budget.")
    return eligible.sort_values(
        ["Intersection_Average_Fairness_Gap_Mean", "Accuracy_Mean"],
        ascending=[True, False],
    ).iloc[0]


def create_conclusion_text(summary: pd.DataFrame, tests: pd.DataFrame) -> str:
    """Generate a factual fill-ready conclusion based on computed results."""
    baseline = summary.loc[summary["Model"] == "Baseline"].iloc[0]
    best = select_best_practical_model(summary)
    masked = summary.loc[summary["Race_Target_Masking_Flag"]]

    lines = [
        "EMPIRICAL CONCLUSION (generated from the experiment)",
        "",
        f"The baseline mean accuracy was {baseline['Accuracy_Mean']:.3f}, while its mean "
        f"intersectional fairness gap was {baseline['Intersection_Average_Fairness_Gap_Mean']:.3f}.",
        f"Within a five-percentage-point accuracy-loss budget, the best configuration was "
        f"{best['Model']}, with mean accuracy {best['Accuracy_Mean']:.3f} and mean intersectional "
        f"fairness gap {best['Intersection_Average_Fairness_Gap_Mean']:.3f}.",
    ]
    if len(masked):
        lines.append(
            "The project-specific aggregate-masking criterion was triggered by: "
            + ", ".join(masked["Model"].tolist())
            + ". For these configurations, the race-level average gap was at most 0.10, "
            "while the intersectional gap was at least 0.15 and at least twice as large. "
            "This is evidence that an aggregate race result can make residual intersectional "
            "disparity less visible."
        )
    else:
        lines.append(
            "No configuration met the project-specific aggregate-masking criterion. The claim "
            "that aggregate evaluation masks intersectional disparity was therefore not supported "
            "under the declared thresholds."
        )

    if not tests.empty:
        wins = tests.loc[tests["Fraction_IntersectionAware_Better"] > 0.5]
        if len(wins):
            lines.append(
                "Intersection-aware variants produced lower intersectional gaps in a majority of "
                "paired runs for: " + ", ".join(wins["Pair"].tolist()) + "."
            )
    lines.append(
        "These findings are empirical evidence for this dataset and experimental design; they are "
        "not a universal mathematical proof that every aggregate fairness intervention hides harm."
    )
    return "\n".join(lines)


def create_proof_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Create the auditable aggregate-masking proof table."""
    proof_columns = [
        "Model",
        "Family",
        "Stage",
        "Fairness_Target",
        "Constraint",
        "Accuracy_Mean",
        "Accuracy_Change_Percentage_Points",
        "Race_Average_Fairness_Gap_Mean",
        "Intersection_Average_Fairness_Gap_Mean",
        "Intersection_to_Race_Gap_Ratio",
        "Race_Fairness_Improvement_Pct",
        "Intersection_Fairness_Improvement_Pct",
        "Race_Target_Masking_Flag",
    ]
    missing = [column for column in proof_columns if column not in summary.columns]
    if missing:
        raise ValueError(f"Summary is missing proof-table columns: {missing}")
    return summary[proof_columns].sort_values(
        ["Race_Target_Masking_Flag", "Intersection_Average_Fairness_Gap_Mean"],
        ascending=[False, True],
    )


def save_outputs(
    results: pd.DataFrame,
    subgroup_results: pd.DataFrame,
    output_dir: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Save raw results, summaries, tests and generated conclusion."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize_results(results)
    tests = paired_tests(results)

    results.to_csv(output_dir / "all_seed_results.csv", index=False)
    subgroup_results.to_csv(output_dir / "subgroup_results.csv", index=False)
    summary.to_csv(output_dir / "model_summary.csv", index=False)
    tests.to_csv(output_dir / "paired_tests.csv", index=False)
    create_proof_table(summary).to_csv(output_dir / "proof_table.csv", index=False)
    (output_dir / "generated_conclusion.txt").write_text(
        create_conclusion_text(summary, tests), encoding="utf-8"
    )
    return summary, tests
