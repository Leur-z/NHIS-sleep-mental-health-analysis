# Repeated Permutation Importance

This exploratory analysis measures how much the final Random Forest depends on
each original mental-health feature. It does not change the primary model
evaluation or the frozen results.

## Method

- Model: Random Forest with the saved RMSE-selected hyperparameters
- Evaluation: the same shuffled five-fold cross-validation design as the main
  analysis
- Leakage control: the model was fitted on each training fold, and permutation
  importance was calculated only on that fold's untouched test data
- Repetitions: 20 shuffles per feature per fold, giving 100 measurements per
  feature
- Importance measure: increase in test RMSE after shuffling a feature
- Mean baseline Random Forest RMSE: 1.310380 hours

A positive RMSE change means prediction became worse after the feature was
shuffled. A value near zero means that the fitted Random Forest did not depend
strongly on that feature individually. A negative value means shuffling caused
a very small average improvement; it does not prove that the feature is
invalid.

## Results

![Repeated out-of-fold permutation importance](../figures/permutation_importance.png)

| Rank | Feature | Mean RMSE increase | Fold SD | Positive repetitions | Relative RMSE increase |
|---:|---|---:|---:|---:|---:|
| 1 | RESTLESS | 0.007539 | 0.002392 | 100% | 0.575% |
| 2 | LSATIS4 | 0.004125 | 0.001592 | 98% | 0.315% |
| 3 | SUPPORT | 0.003312 | 0.001507 | 98% | 0.253% |
| 4 | ANXFREQ | 0.001857 | 0.000579 | 97% | 0.142% |
| 5 | LONELY | 0.000205 | 0.000237 | 64% | 0.016% |
| 6 | ANXLEVEL | 0.000088 | 0.000726 | 67% | 0.007% |
| 7 | NERVOUS | -0.000001 | 0.000251 | 50% | -0.000% |
| 8 | SAD | -0.000019 | 0.000149 | 44% | -0.001% |
| 9 | WORTHLESS | -0.000033 | 0.000190 | 47% | -0.003% |
| 10 | EFFORT | -0.000074 | 0.000192 | 47% | -0.006% |
| 11 | DEPLEVEL | -0.000147 | 0.000338 | 36% | -0.011% |
| 12 | DEPFREQ | -0.000264 | 0.000473 | 31% | -0.020% |
| 13 | HOPELESS | -0.000316 | 0.000188 | 4% | -0.024% |

## Interpretation

`RESTLESS`, `LSATIS4`, `SUPPORT`, and `ANXFREQ` produced the clearest and most
consistent increases in RMSE. Even the largest change was only 0.007539 hours,
or 0.575% of the baseline RMSE. Therefore, the model does not rely strongly on
any single mental-health feature. This supports the main finding that the
mental-health indicators contain a consistent but weak predictive signal for
sleep duration.

The remaining features should not be removed automatically. Several indicators
measure overlapping aspects of distress, anxiety, or depression. Correlated
features can substitute for one another, causing individual permutation
importance to appear small. Permutation importance is also specific to the
Random Forest and does not measure causal or clinical importance.

The full 13-feature, theory-driven model remains the primary analysis. A reduced
model using `RESTLESS`, `LSATIS4`, `SUPPORT`, and `ANXFREQ` may be treated as a
separate sensitivity experiment, but it requires a new leakage-safe evaluation.
The archived reduced experiment is not a clean comparison because it also
restricted sleep duration to 3-11 hours.
