"""Evaluate the models using hyperparameters saved by tune_models.py."""

import argparse
import sys
from pathlib import Path


# Make the modules in src importable without installing a package.
PROJECT_DIRECTORY = Path(__file__).resolve().parent
SOURCE_DIRECTORY = PROJECT_DIRECTORY / "src"
if str(SOURCE_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIRECTORY))

from sklearn.model_selection import KFold

from config import (
    OUTER_FOLDS,
    RANDOM_STATE,
    SELECTION_METRICS,
    result_suffix,
)
from data_processing import load_analysis_data
from evaluation import OutputFiles, evaluate_models
from model_setup import (
    build_models_from_saved_parameters,
    build_preprocessor,
)


def parse_arguments(arguments=None):
    """Parse analysis options from the command line."""

    parser = argparse.ArgumentParser(
        description="Evaluate mental-health models for sleep duration."
    )
    parser.add_argument(
        "--selection-metric",
        choices=SELECTION_METRICS,
        default="RMSE",
        help=(
            "saved parameter set to use and metric used for result ranking "
            "(default: RMSE)"
        ),
    )
    return parser.parse_args(arguments)


def build_output_files(selection_metric):
    """Return filenames for an evaluation with saved parameters."""

    suffix = result_suffix(selection_metric)
    return OutputFiles(
        model_summary=f"model_summary{suffix}.csv",
        fold_metrics=f"fold_metrics{suffix}.csv",
    )


def main(arguments=None):
    """Evaluate models using the previously selected hyperparameters."""

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    options = parse_arguments(arguments)
    selection_metric = options.selection_metric

    # Apply the same cleaning and preprocessing rules used during tuning.
    _, features, target = load_analysis_data()
    preprocessor = build_preprocessor()

    # Evaluate the frozen model configurations on reproducible folds.
    outer_cv = KFold(
        n_splits=OUTER_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    try:
        models = build_models_from_saved_parameters(
            preprocessor,
            selection_metric,
        )
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"Configuration error: {error}") from error
    heading = (
        "Mental Health -> Sleep Duration | "
        f"Saved {selection_metric}-Selected Hyperparameters"
    )

    return evaluate_models(
        features=features,
        target=target,
        models=models,
        outer_cv=outer_cv,
        output_files=build_output_files(selection_metric),
        heading=heading,
        parameter_grids={},
        selection_metric=selection_metric,
    )


if __name__ == "__main__":
    main()
