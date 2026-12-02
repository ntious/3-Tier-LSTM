"""Predict using a locally trusted saved model bundle."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from src.load_data import load_data


def predict_frame(frame, bundle):
    bundle = Path(bundle)
    schema = json.loads((bundle / "schema.json").read_text(encoding="utf-8"))
    missing = set(schema["feature_names"]) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing model features: {sorted(missing)}")
    features = frame[schema["feature_names"]]
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in features.dtypes):
        raise ValueError("Model features must be numeric")
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("Model features must be finite and non-missing")
    scaler = joblib.load(bundle / "scaler.joblib")
    values = scaler.transform(features)
    model = tf.keras.models.load_model(bundle / "model.keras", compile=False)
    scores = model.predict(values[:, None, :], verbose=0).reshape(-1)
    labels = np.where(scores >= schema["threshold"], schema["labels"]["positive"],
                      schema["labels"]["negative"])
    return pd.DataFrame({"probability_positive": scores, "prediction": labels}, index=frame.index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new path")
    result = predict_frame(load_data(args.input), args.bundle)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
