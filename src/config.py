"""Settings shared by data preparation, model evaluation, and tuning."""

from pathlib import Path


# Keep every shuffled split and stochastic model reproducible.
RANDOM_STATE = 42
OUTER_FOLDS = 5

# This module lives directly inside the project's src directory.
PROJECT_DIRECTORY = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_DIRECTORY / "data" / "raw" / "adult24.csv"
RESULTS_DIRECTORY = PROJECT_DIRECTORY / "results" / "csv"
CORRELATION_PLOT = (
    PROJECT_DIRECTORY / "figures" / "mental_health_correlation_matrix.png"
)

# Read only the NHIS columns needed by this analysis.
SOURCE_COLUMNS = [
    "AGEP_A",
    "LSATIS4_A",
    "ANXFREQ_A",
    "ANXLEVEL_A",
    "DEPFREQ_A",
    "DEPLEVEL_A",
    "SAD_A",
    "NERVOUS_A",
    "RESTLESS_A",
    "HOPELESS_A",
    "EFFORT_A",
    "WORTHLESS_A",
    "SUPPORT_A",
    "LONELY_A",
    "SLPHOURS_A",
]

# K6 psychological-distress items. the data processing pipeline reverses their codes so
# larger values mean less distress before one-hot encoding.
K6_VARIABLES = [
    "SAD",
    "NERVOUS",
    "RESTLESS",
    "HOPELESS",
    "EFFORT",
    "WORTHLESS",
]

# All predictors are ordinal survey responses. the data processing pipeline aligns their
# directions so larger values are more favorable; the pipeline one-hot encodes
# them so it does not assume equal distances between response levels.
FEATURES = [
    "LSATIS4",
    "ANXFREQ",
    "ANXLEVEL",
    "DEPFREQ",
    "DEPLEVEL",
    *K6_VARIABLES,
    "SUPPORT",
    "LONELY",
]

# Names are shared by GridSearchCV, the CLI, and result-table ranking.
SCORING_METRICS = {
    "MAE": "neg_mean_absolute_error",
    "MAPE": "neg_mean_absolute_percentage_error",
    "RMSE": "neg_root_mean_squared_error",
    "R2": "r2",
}
SELECTION_METRICS = tuple(SCORING_METRICS)


def result_suffix(selection_metric):
    """Return a stable filename suffix for a selection metric."""

    return "" if selection_metric == "RMSE" else f"_{selection_metric.lower()}"


def saved_hyperparameters_path(selection_metric):
    """Return the metric-specific parameter-cache path."""

    suffix = result_suffix(selection_metric)
    return RESULTS_DIRECTORY / f"selected_hyperparameters{suffix}.json"
