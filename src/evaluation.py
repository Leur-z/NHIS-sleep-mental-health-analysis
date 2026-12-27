"""Nested cross-validation, terminal reporting, and result persistence."""

import json
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid, cross_validate

from config import RESULTS_DIRECTORY, SCORING_METRICS


@dataclass(frozen=True)
class OutputFiles:
    """Filenames produced by one evaluation run."""

    model_summary: str
    fold_metrics: str | None = None
    tuning_summary: str | None = None
    selected_parameters: str | None = None


def _normalize_parameter(value):
    if isinstance(value, np.generic):
        return value.item()
    return value


def _selection_details(selection_metric):
    """Return the result column and optimization direction for a metric."""

    columns = {
        "MAE": "MAE",
        "MAPE": "MAPE (%)",
        "RMSE": "RMSE",
        "R2": "R^2",
    }
    return columns[selection_metric], selection_metric == "R2"


def _print_banner(title):
    width = max(78, len(title) + 6)
    border = "+" + "-" * (width - 2) + "+"
    print("\n" + border)
    print("|" + title.center(width - 2) + "|")
    print(border)


def _print_section(title):
    print(f"\n{title}")
    print("-" * len(title))


def _format_metric_table(table, include_rank=False, separate_last_row=False):
    """Build a consistently aligned ASCII table for terminal output."""

    display_table = table.copy()
    if include_rank:
        display_table.insert(0, "Rank", range(1, len(display_table) + 1))

    formatted_columns = {}
    for column_name in display_table.columns:
        if column_name in {"Rank", "Fold"}:
            formatted_columns[column_name] = [
                str(int(value))
                if isinstance(value, (int, float, np.integer, np.floating))
                else str(value)
                for value in display_table[column_name]
            ]
        elif column_name in {"MAPE (%)", "MAPE SD (%)"}:
            formatted_columns[column_name] = [
                value if isinstance(value, str) else f"{value:.2f}%"
                for value in display_table[column_name]
            ]
        elif column_name in {
            "MAE",
            "MAE SD",
            "RMSE",
            "RMSE SD",
            "R^2",
            "R^2 SD",
        }:
            formatted_columns[column_name] = [
                value if isinstance(value, str) else f"{value:.4f}"
                for value in display_table[column_name]
            ]
        else:
            formatted_columns[column_name] = [
                str(value) for value in display_table[column_name]
            ]

    minimum_widths = {
        "Rank": 4,
        "Fold": 4,
        "MAE": 7,
        "MAE SD": 7,
        "MAPE (%)": 8,
        "MAPE SD (%)": 11,
        "RMSE": 7,
        "RMSE SD": 7,
        "R^2": 7,
        "R^2 SD": 7,
    }
    column_widths = {
        column_name: max(
            minimum_widths.get(column_name, 0),
            len(column_name),
            *(len(value) for value in values),
        )
        for column_name, values in formatted_columns.items()
    }

    border = "+" + "+".join(
        "-" * (column_widths[column_name] + 2)
        for column_name in display_table.columns
    ) + "+"
    header = "|" + "|".join(
        f" {column_name.center(column_widths[column_name])} "
        for column_name in display_table.columns
    ) + "|"

    rows = []
    for row_index in range(len(display_table)):
        cells = []
        for column_name in display_table.columns:
            value = formatted_columns[column_name][row_index]
            if column_name == "Model":
                aligned_value = value.ljust(column_widths[column_name])
            elif column_name in {"Rank", "Fold"}:
                aligned_value = value.center(column_widths[column_name])
            else:
                aligned_value = value.rjust(column_widths[column_name])
            cells.append(f" {aligned_value} ")
        rows.append("|" + "|".join(cells) + "|")

    if separate_last_row and len(rows) > 1:
        rows.insert(-1, border)
    return "\n".join([border, header, border, *rows, border])


def _collect_tuning_choice(model_name, scores, parameter_grid):
    selected_parameters = []
    for estimator in scores["estimator"]:
        normalized = {
            key: _normalize_parameter(value)
            for key, value in estimator.best_params_.items()
        }
        selected_parameters.append(json.dumps(normalized, sort_keys=True))

    most_common, selection_count = Counter(selected_parameters).most_common(1)[0]
    summary = {
        "Model": model_name,
        "Candidates Evaluated per Inner Fold": len(ParameterGrid(parameter_grid)),
        "Most Frequently Selected Parameters": most_common,
        "Outer Folds Selecting This Combination": selection_count,
    }
    return json.loads(most_common), summary


def _combine_mean_and_sd(mean_results):
    """Return a presentation-ready summary with mean ± SD in each cell."""

    combined = pd.DataFrame({"Model": mean_results["Model"]})
    combined["MAE"] = mean_results.apply(
        lambda row: f"{row['MAE']:.4f} ± {row['MAE SD']:.4f}",
        axis=1,
    )
    combined["MAPE (%)"] = mean_results.apply(
        lambda row: (
            f"{row['MAPE (%)']:.2f}% ± {row['MAPE SD (%)']:.2f}%"
        ),
        axis=1,
    )
    combined["RMSE"] = mean_results.apply(
        lambda row: f"{row['RMSE']:.4f} ± {row['RMSE SD']:.4f}",
        axis=1,
    )
    combined["R^2"] = mean_results.apply(
        lambda row: f"{row['R^2']:.4f} ± {row['R^2 SD']:.4f}",
        axis=1,
    )
    return combined


def _print_fold_tables(fold_results):
    _print_section("INDIVIDUAL OUTER-FOLD METRICS")
    grouped_results = list(fold_results.groupby("Model", sort=False))
    for model_index, (model_name, model_results) in enumerate(
        grouped_results, start=1
    ):
        print(f"\n[{model_index}/{len(grouped_results)}] {model_name}")
        displayed_results = model_results.drop(columns="Model")
        mean_row = {"Fold": "Mean ± SD"}
        for metric in ["MAE", "RMSE", "R^2"]:
            mean_row[metric] = (
                f"{displayed_results[metric].mean():.4f} ± "
                f"{displayed_results[metric].std(ddof=1):.4f}"
            )
        mean_row["MAPE (%)"] = (
            f"{displayed_results['MAPE (%)'].mean():.2f}% ± "
            f"{displayed_results['MAPE (%)'].std(ddof=1):.2f}%"
        )
        displayed_results = pd.concat(
            [displayed_results, pd.DataFrame([mean_row])], ignore_index=True
        )
        print(_format_metric_table(displayed_results, separate_last_row=True))


def _save_results(
    mean_results,
    fold_results,
    tuning_results,
    selected_parameters,
    output_files,
):
    RESULTS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    mean_results.to_csv(RESULTS_DIRECTORY / output_files.model_summary, index=False)
    if output_files.fold_metrics:
        fold_results.to_csv(
            RESULTS_DIRECTORY / output_files.fold_metrics, index=False
        )
    if output_files.tuning_summary:
        tuning_results.to_csv(
            RESULTS_DIRECTORY / output_files.tuning_summary, index=False
        )
    if output_files.selected_parameters:
        parameter_path = RESULTS_DIRECTORY / output_files.selected_parameters
        with parameter_path.open("w", encoding="utf-8") as parameter_file:
            json.dump(
                selected_parameters,
                parameter_file,
                indent=2,
                sort_keys=True,
            )


def _print_saved_files(output_files):
    _print_section("FILES SAVED")
    print(f"  Model summary : {RESULTS_DIRECTORY / output_files.model_summary}")
    if output_files.tuning_summary:
        print(f"  Tuning summary: {RESULTS_DIRECTORY / output_files.tuning_summary}")
    if output_files.fold_metrics:
        print(f"  Fold metrics  : {RESULTS_DIRECTORY / output_files.fold_metrics}")
    if output_files.selected_parameters:
        print(f"  Parameters    : {RESULTS_DIRECTORY / output_files.selected_parameters}")
    print()


def evaluate_models(
    features,
    target,
    models,
    outer_cv,
    output_files,
    heading,
    parameter_grids,
    selection_metric="RMSE",
    inner_folds=None,
):
    """Evaluate every model on untouched outer folds and save all results."""

    mean_rows = []
    fold_rows = []
    tuning_rows = []
    saved_parameter_choices = {}
    model_count = len(models)

    _print_banner(heading)
    evaluation_type = (
        "Nested cross-validation with inner tuning"
        if parameter_grids
        else "Cross-validation with saved hyperparameters"
    )
    print(f"  Evaluation : {evaluation_type}")
    print(f"  Data       : {len(features):,} rows, {features.shape[1]} features")
    print(f"  Validation : {outer_cv.get_n_splits()} outer folds")
    print(f"  Models     : {model_count}")
    label = "Tuning" if parameter_grids else "Ranking"
    action = "selects hyperparameters" if parameter_grids else "orders results"
    _, prefers_higher = _selection_details(selection_metric)
    direction = "higher is better" if prefers_higher else "lower is better"
    metric_label = "R^2" if selection_metric == "R2" else selection_metric
    print(f"  {label:<10} : {metric_label} {action} ({direction})")

    _print_section("RUNNING MODELS")
    for model_index, (model_name, model) in enumerate(models.items(), start=1):
        is_tuned = model_name in parameter_grids
        if is_tuned:
            candidates = len(ParameterGrid(parameter_grids[model_name]))
            description = f"{candidates} candidates x {inner_folds} inner folds"
        elif model_name in {"Dummy Regression", "Linear Regression"}:
            description = "benchmark"
        else:
            description = "saved hyperparameters"
        print(
            f"  [{model_index}/{model_count}] {model_name} ({description})",
            flush=True,
        )

        # All preprocessing and inner searches are fitted independently per fold.
        scores = cross_validate(
            model,
            features,
            target,
            cv=outer_cv,
            scoring=SCORING_METRICS,
            return_estimator=is_tuned,
            n_jobs=1,
        )
        if is_tuned:
            selected, summary = _collect_tuning_choice(
                model_name, scores, parameter_grids[model_name]
            )
            saved_parameter_choices[model_name] = selected
            tuning_rows.append(summary)

        mean_rows.append({
            "Model": model_name,
            "MAE": -scores["test_MAE"].mean(),
            "MAE SD": (-scores["test_MAE"]).std(ddof=1),
            "MAPE (%)": -scores["test_MAPE"].mean() * 100,
            "MAPE SD (%)": (-scores["test_MAPE"] * 100).std(ddof=1),
            "RMSE": -scores["test_RMSE"].mean(),
            "RMSE SD": (-scores["test_RMSE"]).std(ddof=1),
            "R^2": scores["test_R2"].mean(),
            "R^2 SD": scores["test_R2"].std(ddof=1),
        })
        for fold_index in range(len(scores["test_MAE"])):
            fold_rows.append({
                "Model": model_name,
                "Fold": fold_index + 1,
                "MAE": -scores["test_MAE"][fold_index],
                "MAPE (%)": -scores["test_MAPE"][fold_index] * 100,
                "RMSE": -scores["test_RMSE"][fold_index],
                "R^2": scores["test_R2"][fold_index],
            })

    mean_results = pd.DataFrame(mean_rows)
    ranking_column, prefers_higher = _selection_details(selection_metric)
    mean_results = mean_results.sort_values(
        ranking_column,
        ascending=not prefers_higher,
    )
    display_results = _combine_mean_and_sd(mean_results)
    fold_results = pd.DataFrame(fold_rows)
    tuning_results = pd.DataFrame(tuning_rows)

    _print_section(
        "MEAN CROSS-VALIDATION RESULTS "
        f"(RANKED BY {'R^2' if selection_metric == 'R2' else selection_metric})"
    )
    print(_format_metric_table(display_results, include_rank=True))
    if tuning_rows:
        _print_section("MOST FREQUENTLY SELECTED HYPERPARAMETERS")
        for entry in tuning_rows:
            fold_count = entry["Outer Folds Selecting This Combination"]
            print(f"  {entry['Model']} ({fold_count}/{outer_cv.get_n_splits()} folds)")
            parameters = json.loads(entry["Most Frequently Selected Parameters"])
            for parameter_name, value in parameters.items():
                print(f"    - {parameter_name.removeprefix('model__')}: {value}")

    _save_results(
        display_results,
        fold_results,
        tuning_results,
        saved_parameter_choices,
        output_files,
    )
    if output_files.fold_metrics:
        _print_fold_tables(fold_results)
    _print_saved_files(output_files)
    return mean_results
