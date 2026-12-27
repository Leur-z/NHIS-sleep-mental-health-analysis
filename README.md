# Mental Health and Sleep Duration

This project investigates whether mental-health indicators can predict usual
sleep duration among adults aged 18-65 using the 2024 National Health Interview
Survey (NHIS) adult dataset.

Six regression methods are compared with five-fold cross-validation:

- Dummy regression
- Linear regression
- Ridge regression
- K-nearest neighbors
- Random forest regression
- Histogram gradient boosting

The reported metrics are MAE, MAPE, RMSE, and R-squared. Hyperparameters are
selected inside each outer training fold, keeping the outer test folds untouched.
Selected settings are saved and reused by the normal evaluation command.
All predictors are ordinal survey responses and are one-hot encoded so the
models do not assume equal distances between verbal response levels.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run

Run nested cross-validation to select and save the RMSE hyperparameters:

```powershell
python tune_models.py
```

Subsequent evaluations reuse those saved parameters and run much faster:

```powershell
python program.py
```

Every reported metric can be used for model selection. Replace `METRIC` with
`MAE`, `MAPE`, `RMSE`, or `R2`:

```powershell
python tune_models.py --selection-metric METRIC
python program.py --selection-metric METRIC
```

Run the corresponding tuning command before evaluating a metric for the first
time. RMSE remains the default selection metric.

Generated tables and saved parameters are written to `results/csv/`, which is
created automatically. Final presentation figures are stored in `figures/` and
are not regenerated during model evaluation.

## Project contents

- `program.py`: command-line entry point
- `tune_models.py`: nested cross-validation and hyperparameter selection
- `src/`: data preparation, model construction, configuration, and evaluation
- `data/raw/adult24.csv`: original NHIS 2024 adult data
- `docs/adult-summary.pdf`: NHIS dataset documentation
- `figures/`: saved visualizations
- `results/csv/`: evaluation results, nested-CV evidence, and saved parameters
- `docs/permutation_importance.md`: repeated out-of-fold permutation-importance
  analysis
