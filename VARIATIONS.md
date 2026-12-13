# Result variation and reproducibility notice

Published: 2026-12-13. These observations come from documented reconstruction
experiments on the Breast Cancer Wisconsin (Diagnostic) dataset. They describe
the runs we performed, not guaranteed bounds for future runs or an amendment to
the published article.

**A future run is not required to fall within the ranges below.** A result inside
a range does not establish a correct implementation or reproduce the original
experiment. A result outside a range warrants investigation, but is not by
itself evidence of an error.

## What the ranges mean

- Each group contains five runs on one fixed stratified test split: 114 samples,
  consisting of 72 benign and 42 malignant cases. They are not five independent
  test datasets, cross-validation folds, or clinical validations.
- Minimum and maximum are empirical observations from those five runs. They are
  not confidence intervals, prediction intervals, acceptance criteria, or
  estimates of the full range of possible performance.
- Accuracy and F1 are percentages. F1 below is for the malignant class, not macro
  or weighted F1. AUC is on the 0-1 scale. Rounding is for presentation only;
  machine-readable results retain the underlying values.
- On this test set, one changed correct/incorrect prediction changes accuracy by
  about 0.877 percentage points. Identical confusion matrices can still have
  different AUC values because prediction probability rankings can differ.
- Different metrics' minimum and maximum may come from different runs. The
  endpoints do not describe one combined model result.

## Original uploaded procedure: observed reconstruction ranges

These groups execute the original source from commit `57ce980`. The historical
environment restores Python 3.10, TensorFlow 2.15.1, NumPy 1.26.4, and the uploaded
direct dependency pins. Unpinned dependencies were resolved using the upload
date as a release cutoff; the original complete environment was not recovered.
The modern environment uses Python 3.12 and TensorFlow 2.21 with the same original
source. All groups run on the recorded CPU/WSL setup.

| Group (5 runs each) | Mean accuracy | Observed accuracy range | Observed malignant F1 range | Observed AUC range |
|---|---:|---:|---:|---:|
| Historical environment; original NumPy-only seeding | 97.37% | 95.61-98.25% | 93.67-97.56% | 0.997024-0.998677 |
| Historical environment; added controlled seeds 42-46 | 97.19% | 95.61-98.25% | 93.67-97.56% | 0.992394-0.997685 |
| Modern environment; same controlled seed numbers | 97.89% | 96.49-99.12% | 95.00-98.80% | 0.997354-0.999008 |

**These historical ranges are not a recommended validation protocol.** The
original procedure ran SMOTE before Keras reserved the last 20% of rows for
validation. In these reconstructions, all 114 validation rows were synthetic
malignant cases; the fitted subset contained 285 benign and 171 malignant rows.
The separate test set remained held out, but the validation curves and early
stopping do not describe an independent, naturally distributed validation set.

The five original-seeding runs produced five distinct initial-weight hashes:
the original NumPy seed did not fix TensorFlow/Keras initialization. A separate
diagnostic also found identical tree importance values but different ordering
of tied zero-importance features under NumPy 1.26.4 and 2.5.2, changing four of
the 25 selected features. A shared seed number across dependency versions
therefore does not guarantee identical features, weights, or predictions.

[Historical protocol, complete results, environment locks, and diagnostics](https://github.com/ntious/3-Tier-LSTM/tree/d80c7d5a03931527e36891043dab58720d640850/experiments/historical)

## Controlled reconstruction with independent validation

These separate experiments held out real validation rows before fitting feature
selection/scaling or applying SMOTE: 364 training, 91 validation, and 114 test
rows. Five predeclared training seeds (42-46) were evaluated on the same test
split. The paper architecture has two ReLU LSTMs; the single-LSTM comparator
uses repository settings with documented differences in feature-ranking tie
handling. None is asserted to be the original historical trained model.

| Variant (5 runs each) | Mean accuracy | Observed accuracy range | Observed malignant F1 range | Observed AUC range |
|---|---:|---:|---:|---:|
| Paper architecture, 25 features | 96.14% | 94.74-97.37% | 93.02-96.30% | 0.991071-0.997685 |
| Paper architecture, 30 features | 97.54% | 96.49-98.25% | 95.35-97.56% | 0.998347-0.998677 |
| Controlled single-LSTM comparator, 25 features | 96.32% | 95.61-96.49% | 94.25-95.35% | 0.993056-0.996362 |

Fresh Kaggle and UCI downloads produced identical numerical diagnostic values,
IDs, labels, row order, prepared inputs, and SMOTE samples. Complete repeated
experiment suites produced identical test metrics and saved neural prediction
scores, search outcomes, and SHAP/LIME explanations. Differences in the current
Kaggle versus UCI source did not explain the manuscript discrepancies.

[Controlled protocol and full Kaggle results](https://github.com/ntious/3-Tier-LSTM/tree/6c3624830d8574f11834be4e1d97f4ff622cfb64/experiments/manuscript)

These tables do not establish an expected performance interval for every run of
current `main`. Match the specific experiment's code, feature-selection rules,
environment, and validation procedure before comparing its results.

## Relationship to the manuscript and archived outputs

Observed variation does not resolve reporting inconsistencies:

- The published confusion matrix (TN=71, FP=1, FN=3, TP=39) gives 96.4912%
  accuracy, 95.1220% malignant F1, and 96.1911% macro F1. These must not be
  interchanged with the manuscript's headline F1 of 97%.
- The originally uploaded `metrics.json` and `metrics_numeric.json` disagree.
  Each reconstructed original run generated consistent files from one
  evaluation. Variation between runs does not reconcile conflicting files
  attributed to one completed evaluation.
- The manuscript describes two LSTM layers, while the uploaded code has one.
  Its reported 18,113-parameter model summary implies 30 inputs, whereas the
  stated 25-input paper architecture has 17,793 parameters.
- None of the 15 original-procedure reconstructions matched the published
  confusion matrix and stored AUC together. This finite experiment does not
  establish that such a historical run was impossible.

Do not replace the manuscript's single-run results with a favorable range or
choose a seed, split, threshold, or architecture after inspecting test results
to obtain agreement. Any correction to the article would require its own
evidence review and publication process. This notice records repository
reproducibility findings only.

## How to compare a new run

1. Identify the intended protocol: archived original, current pipeline, or a
   documented experimental variant. Keep its outputs in a fresh run directory.
2. Record the data checksum, code commit and working-tree changes, full
   dependency versions, hardware/backend, seeds, split row positions, selected
   feature names and order, resampling procedure, and validation membership.
3. Compute accuracy, class-specific precision/recall/F1, macro/weighted F1,
   confusion matrix, and AUC from the same saved labels and probability scores.
   Verify that every saved report agrees and saved-model predictions reload.
4. If evaluating variability, declare seeds and selection rules before running
   and report every run, including failures. Report sample size, mean, sample
   standard deviation, and observed minimum/maximum; do not report only the
   best test result. Wider generalization claims need an appropriate additional
   validation design, not only more seeds on the same test set.
5. If results differ, compare actual input values, feature order, split
   membership, initialization, model architecture, optimizer/early stopping,
   dependency versions, and backend before attributing the change to randomness.

A numerical regression tolerance is meaningful only for a specified, pinned
test configuration and metric calculation. The empirical ranges above should
not be used as automated pass/fail thresholds.
