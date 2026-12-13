# An Interpretable Hybrid 3-Tier LSTM Model for Breast Tumor Classification: Balancing Accuracy and Transparency in Clinical Decision Support

This repository contains a **reproducible, modular pipeline** for tumor classification on the Breast Cancer dataset using a **Hybrid 3‑Tier LSTM** model. The pipeline includes:

- Clean data loading and preprocessing (drop `id` and `Unnamed: 32` if present)
- Encode target (`diagnosis`: Malignant **M** = 1, Benign **B** = 0)
- Train/test split with optional stratification
- **SMOTE on training set only**
- **Decision Tree** feature importance (with figure)
- **3‑Tier LSTM** (Dense → LSTM → Dense head) with input reshaped to `(samples, timesteps=1, features)`
- Full evaluation (Accuracy, Precision, Recall, F1, AUC, Confusion Matrix, ROC curve)
- **Explainability**: SHAP and LIME (with actual feature names)
- Reproducible configs via `config.yaml`
- One‑command run via `python main.py`

> **Note**: You need Python 3.12+ and a working TensorFlow environment. GPU is recommended but not required.

> **Result variation and reproducibility:** Reconstructed runs show variation
> across initializations, dependency environments, feature selection, and
> validation procedures. See [VARIATIONS.md](VARIATIONS.md) for measured ranges,
> known historical issues, and unresolved manuscript/artifact discrepancies.
> These are observed ranges, not guaranteed bounds for future runs.

---

## Quickstart

```bash
# (optional) create venv
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt

# Download UCI dataset 17 (or place your Kaggle CSV at data/data.csv)
pip install -r requirements-data.txt
python download_data.py

# Run the full pipeline
python main.py
```

```bash
# Use the ready conda environment
conda env create -f environment.yml
conda activate hybrid_lstm
pip install -r requirements-data.txt
python download_data.py
python main.py
```

Each run is saved separately under `outputs/runs/<UTC timestamp>/`, including
models, figures, reports, configuration, and a reproducibility manifest.
Existing files directly under `outputs/` are historical artifacts; they are not
regenerated or validated by this update. Custom configurations can be passed
with `python main.py --config path/to/config.yaml`. Paths in the configuration
are relative to the working directory. `paths.outputs_dir` controls the run
root; model, report, and figure folders are created inside each run (the older
`model_dir`, `reports_dir`, and `figures_dir` settings are no longer used).

See [data setup](data/README.md) for the exact Kaggle/UCI schema and provenance.

## Saved models and prediction

Every successful training run saves `models/model.keras`, `models/scaler.joblib`,
and `models/schema.json` with the selected feature order, labels, and threshold.
Predict from a CSV or spreadsheet using that run's bundle:

```bash
python predict.py --bundle outputs/runs/<run-id>/models --input data/data.csv --output predictions.csv
```

The output contains `probability_positive` (malignant with the default labels)
and `prediction`, in input row order. Input can include extra columns; all saved
model features must be present with the same units and meaning used in training.
Only load bundles you created or trust: the scaler uses joblib serialization.

## Tests

```bash
pip install pytest
python -m pytest -q
```

Tests use synthetic data without network access and cover preprocessing,
feature-importance alignment, UCI column mapping, split isolation, and a small
training/save/reload/prediction run. They do not reproduce the article's results.

---

## Project Structure

```
.
├── config.yaml
├── main.py
├── requirements.txt
├── .gitignore
├── data/
│   ├── README.md
│   └── data.csv                 # downloaded locally, not committed
├── src/
│   ├── load_data.py
│   ├── preprocess.py
│   ├── evaluate.py
│   ├── explain.py
│   ├── plots.py
│   └── models/
│       └── lstm_model.py
└── outputs/runs/<run-id>/
    ├── config.yaml
    ├── manifest.json
    ├── figures/
    ├── models/
    └── reports/
```

---

## Reproducibility Notes

- SMOTE is applied **only** on the training split to avoid leakage.
- A separate validation set is held out before feature selection, scaling, and
  SMOTE. Early stopping uses those original validation rows.
- Feature selection and scaling are fitted on train only and applied to validation/test.
- Python, NumPy, and TensorFlow random generators are seeded together; TensorFlow
  deterministic operations are enabled. Identical results across different
  hardware or dependency versions are not guaranteed.
- Each manifest records the input file checksum, zero-based row positions for
  each split, full configuration, installed packages, Python version, Git commit,
  and working-tree status. Keep the exact input file with the run.
- Feature names are preserved throughout for correct plotting and explanations.
- SHAP uses a KernelExplainer on a small background sample to keep runtime reasonable on CPUs.
- LIME uses `LimeTabularExplainer` with consistent feature names and classes.
- Set `explainability.enabled: false` for a faster run without explanations.
  Explanation failures are recorded in the run manifest.
- The validation correction and updated dependencies can change measured results;
  this implementation is not a claim of reproducing the archived release's metrics.

---
## Data set source

The study's data was downloaded from [Kaggle](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data).
An alternative is [UCI Breast Cancer Wisconsin (Diagnostic), dataset 17](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic),
retrieved by the optional downloader using the official [ucimlrepo client](https://github.com/uci-ml-repo/ucimlrepo).
Dataset files are not bundled with this repository. Users obtain their own copy
from the source; downloaded data stays outside version control. UCI lists its
distribution under CC BY 4.0. See [data availability, attribution, and licensing](data/README.md#data-availability-and-licensing)
for the dataset citation and the distinction from the MIT code license.

## Cite this repository and article

For this archived software release, cite **3-Tier-LSTM v1.0.0** using the version DOI [10.5281/zenodo.24046766](https://doi.org/10.5281/zenodo.24046766). The concept DOI for the project across versions is [10.5281/zenodo.24046765](https://doi.org/10.5281/zenodo.24046765). See the [v1.0.0 GitHub release](https://github.com/ntious/3-Tier-LSTM/releases/tag/v1.0.0).

## Cite this article
Isaac Kofi Nti, Owusu Nyarko-Boateng, Adib Zaman, and Arjun Remadevi Somanathan. “Interpretable hybrid three tier LSTM model for accurate and transparent breast tumor classification in clinical decision support.” Discover Health Systems 5, 2 (2026). https://doi.org/10.1007/s44250-025-00315-6
