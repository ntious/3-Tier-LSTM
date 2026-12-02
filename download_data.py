"""Download UCI dataset 17 and normalize its columns to the Kaggle schema."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

MEASURES = ["radius", "texture", "perimeter", "area", "smoothness", "compactness",
            "concavity", "concave points", "symmetry", "fractal_dimension"]


def normalize_uci(dataset):
    features = dataset.data.features.copy()
    expected = [f"{name.replace(' ', '_')}{group}" for group in (1, 2, 3) for name in MEASURES]
    if set(features.columns) != set(expected):
        raise ValueError(f"Unexpected UCI feature schema: {list(features.columns)}")
    mapping = {f"{name.replace(' ', '_')}{group}": f"{name}_{suffix}"
               for group, suffix in ((1, "mean"), (2, "se"), (3, "worst"))
               for name in MEASURES}
    features = features[expected].rename(columns=mapping)
    targets = dataset.data.targets
    if targets.shape[1] != 1 or not targets.iloc[:, 0].isin(["M", "B"]).all():
        raise ValueError("Expected one diagnosis target with M/B labels")
    if not features.index.equals(targets.index):
        raise ValueError("UCI feature and target rows do not align")
    features.insert(0, "diagnosis", targets.iloc[:, 0])
    ids = dataset.data.ids
    if ids is not None:
        if not ids.index.equals(features.index) or ids.shape[1] != 1:
            raise ValueError("Unexpected UCI ID schema")
        features.insert(0, "id", ids.iloc[:, 0])
    if features.isna().any().any():
        raise ValueError("Unexpected missing UCI values")
    return features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/data.csv"))
    args = parser.parse_args()
    metadata_path = args.output.with_suffix(".source.json")
    if args.output.exists() or metadata_path.exists():
        parser.error("Output already exists; choose a new --output path")
    from ucimlrepo import fetch_ucirepo
    dataset = fetch_ucirepo(id=17)
    frame = normalize_uci(dataset)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    metadata = {
        "source": "UCI Machine Learning Repository", "dataset_id": 17,
        "dataset_doi": "https://doi.org/10.24432/C5DW2B",
        "license": "CC BY 4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "changes": "UCI feature names mapped to Kaggle column names; serialized as CSV",
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "rows": len(frame), "columns": list(frame.columns),
        "uci_metadata": dict(dataset.metadata),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    print(f"Saved {len(frame)} rows to {args.output}")


if __name__ == "__main__":
    main()
