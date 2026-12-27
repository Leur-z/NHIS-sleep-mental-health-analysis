"""Tune the regression models and save reusable hyperparameters."""

import argparse
import sys
from pathlib import Path


# Make the modules in src importable without installing a package.
PROJECT_DIRECTORY = Path(__file__).resolve().parent
SOURCE_DIRECTORY = PROJECT_DIRECTORY / "src"
if str(SOURCE_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIRECTORY))

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.neighbors import KNeighborsRegressor

from config import (
    OUTER_FOLDS,
    RANDOM_STATE,
    SCORING_METRICS,
    SELECTION_METRICS,
    result_suffix,
    saved_hyperparameters_path,
)
from data_processing import load_analysis_data
from evaluation import OutputFiles, evaluate_models
from model_setup import build_preprocessor, make_model_pipeline


# Tuning settings live here because the normal program never searches them.
INNER_FOLDS = 3
GRID_SEARCH_JOBS = 4

# These compact grids test defensible model complexity levels while keeping
# nested cross-validation practical on the full dataset.
RIDGE_PARAMETER_GRID = {
    "model__alpha": [10.0, 100.0, 300.0, 600.0, 1000.0]
}
KNN_PARAMETER_GRID = {
    "model__n_neighbors": [100, 250, 500, 750, 1000],
    "model__weights": ["uniform", "distance"],
}
RANDOM_FOREST_PARAMETER_GRID = {
    "model__max_depth": [8, 12, 16],
    "model__min_samples_leaf": [10, 20, 50],
    "model__max_features": ["sqrt", 0.3],
}

# Smaller learning rates receive larger iteration budgets.
BOOSTING_BUDGETS = [(0.015, 500), (0.03, 300), (0.05, 200)]
HIST_GRADIENT_PARAMETER_GRID = [
    {
        "model__learning_rate": [learning_rate],
        "model__max_iter": [max_iterations],
        "model__max_leaf_nodes": [max_leaf_nodes],
        "model__min_samples_leaf": [min_samples_leaf],
    }
    for learning_rate, max_iterations in BOOSTING_BUDGETS
    for max_leaf_nodes in [7, 15]
    for min_samples_leaf in [50, 100]
]
TUNING_GRIDS = {
    "Tuned Ridge Regression": RIDGE_PARAMETER_GRID,
    "Tuned KNN": KNN_PARAMETER_GRID,
    "Tuned Random Forest Regression": RANDOM_FOREST_PARAMETER_GRID,
    "Tuned Hist Gradient Boosting": HIST_GRADIENT_PARAMETER_GRID,
}


def make_grid_search(model, parameter_grid, inner_cv, preprocessor, metric):
    """Build a search fitted only within each outer training fold."""

    return GridSearchCV(
        estimator=make_model_pipeline(model, preprocessor),
        param_grid=parameter_grid,
        scoring=SCORING_METRICS,
        refit=metric,
        cv=inner_cv,
        n_jobs=GRID_SEARCH_JOBS,
        error_score="raise",
    )


def build_tuned_models(preprocessor, selection_metric="RMSE"):
    """Build the benchmarks and four nested hyperparameter searches."""

    inner_cv = KFold(
        n_splits=INNER_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    return {
        "Dummy Regression": DummyRegressor(strategy="mean"),
        "Linear Regression": make_model_pipeline(
            LinearRegression(), preprocessor
        ),
        "Tuned Ridge Regression": make_grid_search(
            Ridge(),
            RIDGE_PARAMETER_GRID,
            inner_cv,
            preprocessor,
            selection_metric,
        ),
        "Tuned KNN": make_grid_search(
            KNeighborsRegressor(p=2, n_jobs=1),
            KNN_PARAMETER_GRID,
            inner_cv,
            preprocessor,
            selection_metric,
        ),
        "Tuned Random Forest Regression": make_grid_search(
            RandomForestRegressor(
                n_estimators=300,
                min_samples_split=2,
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
            RANDOM_FOREST_PARAMETER_GRID,
            inner_cv,
            preprocessor,
            selection_metric,
        ),
        "Tuned Hist Gradient Boosting": make_grid_search(
            HistGradientBoostingRegressor(
                l2_regularization=0.0,
                random_state=RANDOM_STATE,
            ),
            HIST_GRADIENT_PARAMETER_GRID,
            inner_cv,
            preprocessor,
            selection_metric,
        ),
    }


def parse_arguments(arguments=None):
    """Parse the metric used to select hyperparameters."""

    parser = argparse.ArgumentParser(
        description=(
            "Retune the mental-health sleep models with nested "
            "cross-validation."
        )
    )
    parser.add_argument(
        "--selection-metric",
        choices=SELECTION_METRICS,
        default="RMSE",
        help="metric used to select hyperparameters (default: RMSE)",
    )
    return parser.parse_args(arguments)


def build_output_files(selection_metric):
    """Return filenames for tuning evidence and selected parameters."""

    suffix = result_suffix(selection_metric)
    return OutputFiles(
        model_summary=f"nested_cv_model_summary{suffix}.csv",
        fold_metrics=f"nested_cv_fold_metrics{suffix}.csv",
        tuning_summary=f"tuning_summary{suffix}.csv",
        selected_parameters=saved_hyperparameters_path(selection_metric).name,
    )


def main(arguments=None):
    """Run nested tuning and save the most frequently selected settings."""

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    options = parse_arguments(arguments)
    selection_metric = options.selection_metric

    # Preprocessing remains inside every model pipeline to prevent leakage.
    _, features, target = load_analysis_data()
    preprocessor = build_preprocessor()
    models = build_tuned_models(preprocessor, selection_metric)

    # Outer folds estimate generalization; each training fold contains inner CV.
    outer_cv = KFold(
        n_splits=OUTER_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    return evaluate_models(
        features=features,
        target=target,
        models=models,
        outer_cv=outer_cv,
        output_files=build_output_files(selection_metric),
        heading=(
            "Mental Health -> Sleep Duration | "
            f"{selection_metric}-Tuned Nested Cross-Validation"
        ),
        parameter_grids=TUNING_GRIDS,
        selection_metric=selection_metric,
        inner_folds=INNER_FOLDS,
    )


if __name__ == "__main__":
    main()
