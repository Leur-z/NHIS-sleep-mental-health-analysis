"""Preprocessing, model construction, and saved hyperparameters."""

import json

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from config import (
    FEATURES,
    RANDOM_STATE,
    saved_hyperparameters_path,
)


def build_preprocessor():
    """One-hot encode every ordinal response without assuming equal spacing."""

    ordinal_pipeline = Pipeline([
        (
            "onehot",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        )
    ])
    return ColumnTransformer([
        ("ordinal", ordinal_pipeline, FEATURES),
    ])


def make_model_pipeline(model, preprocessor):
    """Attach the shared preprocessing steps to a regression model."""

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])


def load_saved_hyperparameters(selection_metric):
    """Load and validate hyperparameters produced by tune_models.py."""

    parameter_path = saved_hyperparameters_path(selection_metric)
    if not parameter_path.exists():
        metric_argument = (
            ""
            if selection_metric == "RMSE"
            else f" --selection-metric {selection_metric}"
        )
        raise FileNotFoundError(
            f"No saved {selection_metric} hyperparameters were found at "
            f"{parameter_path}. Run `python tune_models.py{metric_argument}` "
            "first."
        )

    try:
        with parameter_path.open("r", encoding="utf-8") as parameter_file:
            saved_parameters = json.load(parameter_file)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(
            f"Could not read saved parameters at {parameter_path}."
        ) from error

    required_models = {
        "Tuned Ridge Regression",
        "Tuned KNN",
        "Tuned Random Forest Regression",
        "Tuned Hist Gradient Boosting",
    }
    missing_models = required_models.difference(saved_parameters)
    if missing_models:
        raise ValueError(
            f"Saved parameter file {parameter_path} is missing: "
            f"{', '.join(sorted(missing_models))}. Retune the models."
        )
    return saved_parameters


def build_models_from_saved_parameters(preprocessor, selection_metric="RMSE"):
    """Build fixed models from previously selected hyperparameters."""

    saved_parameters = load_saved_hyperparameters(selection_metric)

    def model_parameters(model_name):
        parameters = saved_parameters[model_name]
        return {
            key.removeprefix("model__"): value
            for key, value in parameters.items()
        }

    return {
        "Dummy Regression": DummyRegressor(strategy="mean"),
        "Linear Regression": make_model_pipeline(
            LinearRegression(), preprocessor
        ),
        "Ridge Regression": make_model_pipeline(
            Ridge(**model_parameters("Tuned Ridge Regression")),
            preprocessor,
        ),
        "KNN": make_model_pipeline(
            KNeighborsRegressor(
                p=2,
                n_jobs=-1,
                **model_parameters("Tuned KNN"),
            ),
            preprocessor,
        ),
        "Random Forest Regression": make_model_pipeline(
            RandomForestRegressor(
                n_estimators=300,
                min_samples_split=2,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                **model_parameters("Tuned Random Forest Regression"),
            ),
            preprocessor,
        ),
        "Hist Gradient Boosting": make_model_pipeline(
            HistGradientBoostingRegressor(
                l2_regularization=0.0,
                random_state=RANDOM_STATE,
                **model_parameters("Tuned Hist Gradient Boosting"),
            ),
            preprocessor,
        ),
    }
