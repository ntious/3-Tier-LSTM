# Dataset setup

The study used the [Kaggle Breast Cancer Wisconsin (Diagnostic) dataset](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data).
Download its `data.csv` and place it here as `data/data.csv`.

Alternatively, retrieve [UCI dataset 17](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic):

```bash
pip install -r requirements-data.txt
python download_data.py
```

The downloader uses `ucimlrepo.fetch_ucirepo(id=17)`, retains sample IDs,
maps UCI feature names explicitly to the Kaggle names, and writes
`data/data.source.json` with source metadata and a SHA-256 checksum.
It refuses to overwrite existing files. Downloading requires internet access;
training and the automated tests do not download data.

Expected input: one row per sample, `diagnosis` containing `M` or `B`, and
30 numeric measurements (radius, texture, perimeter, area, smoothness,
compactness, concavity, concave points, symmetry, fractal dimension; each
with `_mean`, `_se`, and `_worst` suffixes). `id` and `Unnamed: 32` are dropped
if present. Missing/non-finite values and unknown diagnosis labels are rejected.
CSV, XLS, and XLSX inputs are supported through `paths.data_file` in the config.

UCI and Kaggle exports can differ in headers and formatting. Use each run's
checksum and recorded row positions to identify its exact input and splits;
do not assume byte-identical files or identical historical results.

## Data availability and licensing

This repository does not bundle or redistribute the Kaggle dataset. Obtain
your own copy from Kaggle subject to its dataset terms, or run the optional
downloader to retrieve the UCI version directly. Downloaded files are excluded
from Git. Do not attach dataset files to commits, releases, or pull requests.
The automated tests use synthetic examples.

The [UCI source page](https://archive.ics.uci.edu/dataset/17/breast-cancer-wisconsin-diagnostic)
lists dataset 17 under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
That license permits sharing and adaptation with attribution; it is separate
from this repository's MIT code license. This statement describes the UCI
distribution and does not establish the terms of a particular Kaggle export.

UCI's recommended dataset citation:

Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993).
*Breast Cancer Wisconsin (Diagnostic)* [Dataset]. UCI Machine Learning Repository.
[https://doi.org/10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B).

The downloader changes column names to the Kaggle schema and serializes the
UCI data as CSV; its metadata sidecar records provenance. Retain the source
citation, license link, and description of changes with any UCI-derived data
you separately share.
